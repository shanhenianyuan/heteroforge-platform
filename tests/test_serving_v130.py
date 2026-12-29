import asyncio, json, time
import pytest
from aiohttp import web
from app.serving_collector import sample, urls, Config, rates
from app.services.serving_monitor import action
from test_algorithm_evolution_v117 import session as session
from test_dual_engine_v122 import snap, SLO
from scripts.serving_trace import latest


def cfg(**kw):
    return Config(
        **{
            "name": "a",
            "model": "abc",
            "engine": "vllm",
            "api": "http://localhost/v1",
            "slo": SLO,
            **kw,
        }
    )


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_live(engine, tmp_path):
    async def run():
        file = tmp_path / "a.json"
        file.write_text(
            json.dumps(
                {
                    "traceEvents": [
                        {
                            "name": "ncclAllReduce",
                            "cat": "kernel",
                            "ph": "X",
                            "dur": 800,
                            "args": {"prompt": "secret"},
                        },
                        {"name": "other", "cat": "cpu_op", "ph": "X", "dur": 10000},
                    ]
                }
            )
        )
        trace = json.loads(latest(tmp_path, engine, "abc"))
        assert "secret" not in str(trace) and trace["total_us"] == 800
        hits = []

        async def reply(req):
            hits.append(req.path)
            if req.path == "/trace":
                return web.json_response(trace)
            if req.path == "/v1/models":
                return web.json_response({"data": [{"id": "abc"}]})
            return web.Response(text=snap(100, engine))

        app = web.Application()
        app.router.add_get("/{path:.*}", reply)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            base = "http://127.0.0.1:" + str(runner.addresses[0][1])
            c = cfg(engine=engine, api=base + "/v1/chat/completions", server=base)
            policy = {"1": dict.fromkeys(urls(c).values())}
            row, _ = await sample(c, 2, policy, None)
            assert len(row["errors"]) == 3 and not hits
            row, _ = await sample(c, 1, policy, (time.time() - 60, snap(12, engine)))
            assert (
                row["model_visible"]
                and row["probe"]["samples"]["ttft_ms"] == 88
                and len(row["advice"]) == 2
            )
            trace["captured"] -= 1000
            row, _ = await sample(c, 1, policy, (time.time() - 60, snap(99, engine)))
            assert "trace" not in row and "probe" not in row
            row, _ = await sample(c, 1, policy, (time.time() - 60, snap(101, engine)))
            assert "counter reset" in row["errors"]["metrics"]
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_rates():
    a = 'vllm:prompt_tokens_total{model_name="abc"} 100\n'
    b = a.replace("100", "120")
    assert rates(cfg(), a, b, 5) == {"input_tps": 4}
    assert not rates(cfg(), b, a, 5)


def test_crud(session):
    def op(key, **args):
        return action(session, 1, dict(action="monitor_" + key, **args), False)

    op("save", config=cfg().model_dump())
    row = op("list")[0]
    with pytest.raises(ValueError):
        op("delete", id=row["id"], revision="bad")
    with pytest.raises(ValueError):
        action(session, 1, dict(action="monitor_save"), True)
    op("delete", id=row["id"], revision=row["revision"])
    session.flush()
    assert not op("list")


@pytest.mark.parametrize(
    "url", ["file:///tmp", "http://a?token=abc", "http://x:y@host"]
)
def test_url(url):
    with pytest.raises(ValueError):
        cfg(api=url)
