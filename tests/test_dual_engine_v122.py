import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from app.adapters import live_experiment as live
from app.adapters.resident_lab import ResidentCPU
from app.services import dual_engine as d
from app.services.execution_atoms import digest

from scripts.verify_evolution_evidence import verify

ROOT = Path(__file__).resolve().parents[1] / "reports/dual-v122"
SLO = {"ttft_ms": 50, "tpot_ms": 200, "e2e_ms": 500}


def snap(n, engine="vllm", model="abc"):
    return "".join(
        f'{engine}:{m}_bucket{{model_name="{model}",le="{le}"}} {n if le != 0.1 else 0}\n'
        for m in d.DEFAULT_METRICS.values()
        for le in (0.1, 1, "+Inf")
    )


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_probe(engine):
    a = snap(1, engine) + snap(10, engine, "other")
    b = snap(101, engine) + snap(1, engine, "other")
    r = d.probe(engine, "abc", a, b, SLO, 60)
    assert r["trigger"] and r["metric"] == "ttft_ms" and r["samples"]["ttft_ms"] == 100
    assert not d.probe(engine, "abc", a, b, {**SLO, "ttft_ms": 150}, 60)["trigger"]


@pytest.mark.parametrize(
    "a,b",
    [
        (snap(45), snap(2)),
        (snap(1), snap(4)),
        (snap(1), "x 1"),
        (snap(1), snap(50) * 2),
        (snap(1), snap(50).replace(" 50", " NaN")),
    ],
)
def test_invalid(a, b):
    with pytest.raises(ValueError):
        d.probe("vllm", "abc", a, b, SLO, 20)


def test_watch(monkeypatch):
    from contextlib import nullcontext

    class DB:
        count = 0

        def commit(self):
            self.count += 1

    db = DB()
    data = iter(map(snap, [0, 40, 80]))
    monkeypatch.setattr(live, "campaign", lambda db, spec, lab, signal, rounds=6: signal)
    r = live.watch(
        lambda: nullcontext(db),
        {"runtime": {"slo": SLO}},
        SimpleNamespace(experiment=SimpleNamespace(model_name="abc")),
        "vllm",
        lambda: next(data),
        sleep=lambda _: None,
    )
    assert len(r["windows"]) == 2 and db.count == 1


def test_pool_and_rollback(tmp_path):
    req = [{"tenant": "private", "arrival_ms": 0, "priority": 1, "prompt": [0, 1], "max_new_tokens": 2}]
    lab = ResidentCPU(tmp_path / "cpu", req, np.eye(2), np.zeros(2), 2)
    address = lab.pool.ctypes.data
    x = {"tile": 16, "recipe": {"engine": "cpu-linear", "batch": 2, "chunk": 0, "components": ["prefix"]}}
    a = lab.run(None)
    with pytest.raises(RuntimeError):
        with lab.trial(x):
            assert lab.run(x)[0]["output_hash"] == a[0]["output_hash"]
            raise RuntimeError()
    assert lab.active is None and not lab.pool.any()
    with pytest.raises(ValueError):
        lab.run(x)
    with lab.trial(x) as r:
        assert r["compile_cache_hit"] and lab.epoch == 2 and lab.pool.ctypes.data == address
        with pytest.raises(ValueError):
            lab.run(dict(x, tile=32))
    with pytest.raises(ValueError), lab.trial(dict(x, tile=0)):
        pass


def test_rs_control(tmp_path, monkeypatch):
    def entry(name):
        source = tmp_path / name
        source.mkdir()
        (source / "logic.py").write_text("# " + name)
        return {
            "source": source,
            "tree": live.tree_hash(source),
            "world_size": 1,
            "states": {"0": "weights-A"},
            "capture": True,
        }

    a, b = entry("base"), entry("candidate")
    driver = SimpleNamespace(
        instance_id="candidate", model_hash="m", drain=lambda: None, reset_requests=lambda: None
    )
    driver.state = "weights-A"
    driver.rev = a["tree"]
    driver.observe = lambda: {
        "inflight": 0,
        "ranks": [
            {"rank": 0, "state_id": driver.state, "revision": driver.rev, "graph_revision": driver.rev}
        ],
    }
    opt = {"tile": None}
    lab = live.RSInferLab(
        __file__,
        tmp_path,
        a,
        {digest(opt): b},
        SimpleNamespace(instance_id="base", model_hash="m"),
        driver,
        [],
    )
    calls = []

    def command(*args):
        calls.append(args)
        if "--intent" in args:
            driver.rev = live.tree_hash(Path(args[2]))

    monkeypatch.setattr(lab, "command", command)
    with lab.trial(opt):
        assert driver.rev == b["tree"]
        driver.state = "different"
        with pytest.raises(ValueError):
            lab.verify(b)
        driver.state = "weights-A"
    assert driver.rev == a["tree"] and sum("--dry-run" in args for args in calls) == 2

    def timeout(*args):
        if "--intent" in args:
            raise subprocess.TimeoutExpired("apply", 1)

    monkeypatch.setattr(lab, "command", timeout)
    with pytest.raises(subprocess.TimeoutExpired), lab.trial(opt):
        pass
    with pytest.raises(RuntimeError, match="quarantined"), lab.trial(opt):
        pass


def test_canary():
    now = [0]
    allowed = [True]
    route = live.Canary({"key": "key", "fence": 1}, "old", "new", lambda: allowed[0], clock=lambda: now[0])
    ticket = {"key": "key", "fence": 1, "proof": "one", "passed": True}
    assert not route.observe(ticket, lambda *_: False)
    assert route.observe(dict(ticket, proof="two"), lambda *_: True)
    i = next(i for i in range(1000) if route.select(i) == "new")
    now[0] = 60
    assert route.select(i) == "old"
    assert not route.observe(dict(ticket, proof="two"), lambda *_: True)
    assert route.observe(dict(ticket, proof="three"), lambda *_: True)
    allowed[0] = False
    assert route.select(i) == "old"


def test_evidence():
    assert verify(ROOT)["signed_measurements"] == 1
    report = json.loads((ROOT / "experiment.json").read_text())
    assert len({x["change"]["state"] for x in report["lab"]["trials"]}) == 1
    assert len({x["change"]["kernel"] for x in report["lab"]["trials"]}) > 1
    assert report["governance"]["canary_rollback"]
    r = report["governance"]["shadow"]
    r["metrics"]["candidate"]["request_p95_ms"] = 1e7
    rel = {
        "contract": json.loads((ROOT / "2/request.json").read_text())["constraints"][
            "algorithm_validation_contract"
        ],
        "key": r["key"],
        "fence": r["fence"],
    }
    assert not live.evaluate_shadow(rel, r["metrics"], r["proof"])["passed"]


@pytest.mark.parametrize("slow,expected", [(True, "rollback"), (False, "review")])
def test_live_window(monkeypatch, slow, expected):
    import asyncio
    from contextlib import asynccontextmanager, nullcontext
    from app.services import evolution_governance as governance

    rel = {"contract": {"workload": {"engine_config_hash": "base"}}, "key": "k", "fence": 1}
    lifecycle = []

    @asynccontextmanager
    async def route(select):
        lifecycle.append("attach")
        try:
            yield
        finally:
            lifecycle.append("detach")

    async def measure(seconds):
        stats = dict(completed=48, failed=0, request_p95_ms=10, slo_hit_rate=1.0)
        return {"baseline": stats, "candidate": {**stats, "request_p95_ms": 20 if slow else 9}}

    async def shadow(*args):
        return {"proof": "p", "key": "k", "fence": 1, "passed": True}

    monkeypatch.setattr(live, "production_replica", lambda *args: nullcontext((rel, object())))
    monkeypatch.setattr(live, "shadow", shadow)
    monkeypatch.setattr(governance, "active", lambda *args: {"fence": 1})
    gateway = SimpleNamespace(
        baseline=SimpleNamespace(model_hash="m", runtime_hash="base"), route=route, measure=measure
    )
    res = asyncio.run(
        live.supervised_window(
            lambda: nullcontext(SimpleNamespace(close=lambda: None)),
            1,
            "k",
            SimpleNamespace(model_hash="m"),
            None,
            SimpleNamespace(model_hash="m"),
            [],
            gateway,
            lambda *_: True,
        )
    )
    assert res["action"] == expected and not res["full_rollout_authorized"]
    assert lifecycle == ["attach", "detach"]
