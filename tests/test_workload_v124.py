import asyncio, time
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from app.models import Hardware, Project, WorkloadSlice, Base
from app.services import workload as w
from app.services.algorithm_evolution import action
from app.services.dual_engine import decide
from app.adapters.workload_collector import Collector, ProfiledHandle

now = 1800000000
identity = dict(
    project_id=1,
    hardware_id=1,
    model="a/b",
    model_hash="a" * 64,
    engine="vllm",
    version="1",
    service="svc",
    replica="p0",
    origin="production",
    slo=dict(ttft_ms=50, tpot_ms=20, e2e_ms=100),
)
step = dict(kind="step", prefill=4, decode=1, batch=2, kv=[0, 7])
events = [
    step,
    dict(kind="expert", layer="L1", expert=2, tokens=7),
    dict(
        kind="kernel", name="q", shape=[1, 2], dtype="fp16", parents=["k"], us=1, read_bytes=20, write_bytes=0
    ),
    dict(kind="wait", op="all_reduce", us=3.1),
    dict(kind="request", ttft_ms=50, e2e_ms=150),
]


def packet(key="a", t=now, ev=events, **kwargs):
    return dict(identity={**identity, **kwargs}, packet=key, observed=t, events=ev)


@pytest.fixture()
def factory(tmp_path):
    engine = create_engine("sqlite:///" + str(tmp_path / "db"))
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)
    with factory.begin() as s:
        s.add(Hardware(id=1, name="device", vendor="vendor", is_demo=False))
        s.add(Project(id=1, name="p", target_hardware_id=1))
    yield factory
    engine.dispose()


def test_rolling_and_duplicates(factory):
    with factory.begin() as s:
        a = w.ingest(s, packet(), now=now)
        assert not w.ingest(s, packet(), now=now)["accepted"]
        with pytest.raises(ValueError):
            w.ingest(s, packet(ev=[step]), now=now)
        w.ingest(s, packet("b", now - 60, [dict(step, batch=1, kv=None)]), now=now)
        p = w.profile(s, 1, a["stream"], 60, now=now)
        assert all(p["coverage"].values()) and p["packets"] == 1 and p["drift"]["batch"] == 1
        assert p["slo"]["default / ttft_ms"]["misses"] == 0
        assert p["slo"]["default / e2e_ms"]["rate"] == 1
        assert p["totals"]["slo"] == 2 and p["distributions"]["kv"] == {"0": 1, "8": 1}
        assert p["distributions"]["wait_us"] == {"all_reduce ≤4": 1}
        assert p["distributions"]["dependency"] == {"k → q": 1}
        assert p["totals"]["experts"] == 7 and p["totals"]["memory_bytes"] == 20
        assert p["totals"]["phase_tokens"] == 5 and p["focus"]["basis"] == "kernel_us"
        assert not w.profile(s, 1, a["stream"], 60, now=now + 60)["packets"]
        assert w.prune(s, now + 86400) == 2


def test_scope(factory):
    with factory.begin() as s:
        streams = [
            w.ingest(s, packet(**x), now=now)["stream"]
            for x in [{}, {"origin": "lab"}, {"replica": "p1"}, {"version": "2"}]
        ]
        assert len(set(streams)) == len(w.streams(s, 1, now)) == 4
        with pytest.raises(ValueError):
            w.profile(s, 2, streams[0], now=now)
        with pytest.raises(ValueError):
            action(s, dict(action="workload_streams", project_id=1), 2, read_only=True)
        assert not w.streams(s, 2, now)
        with pytest.raises(ValueError):
            w.ingest(s, packet(project_id=2), now=now)
        assert not s.scalar(select(WorkloadSlice)).counters.find("prompt") >= 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(step, prompt=[12]),
        dict(step, kv=[1]),
        dict(step, batch=True),
        dict(kind="wait", op="tp", us=float("nan")),
        dict(kind="request", ttft_ms=20, e2e_ms=10),
    ],
)
def test_invalid(factory, bad):
    with factory.begin() as s:
        with pytest.raises(ValueError):
            w.ingest(s, packet(ev=[bad]), now=now)
        assert not w.streams(s, 1, now)


def test_time_and_rollback(factory):
    with factory() as s:
        for t in [now + 1, now - 86400]:
            with pytest.raises(ValueError):
                w.ingest(s, packet(t=t), now=now)
        w.ingest(s, packet(), now=now)
        s.rollback()
        assert not w.streams(s, 1, now)


def test_priority(factory, monkeypatch):
    monkeypatch.setattr(w.time, "time", lambda: now)
    with factory.begin() as s:
        k = w.ingest(s, packet(ev=[step] * 32), now=now)["stream"]
        spec = dict(
            project_id=1,
            hardware_id=1,
            runtime=dict(slo=identity["slo"]),
            artifacts=dict(model_artifact_hash=identity["model_hash"]),
        )
        signal = dict(model=identity["model"], engine="vllm", trigger=True, hypothesis="decode")
        target = w.attach(s, spec, signal, k, {"1"})
        options = [dict(recipe=dict(batch=b, chunk=0, components=[]), tile=None) for b in [8, 2]]
        assert decide([], options, target, dict(rows=[])) == options[1]
        with pytest.raises(ValueError):
            w.attach(s, spec, signal, k, {"2"})
        monkeypatch.setattr(w.time, "time", lambda: now + 61)
        w.ingest(s, packet("fresh", now + 61, [events[-1]]))
        assert w.attach(s, spec, signal, k, {"1"}) == signal


def test_service(factory):
    class Handle:
        model_hash = identity["model_hash"]

        async def stream(self):
            yield 11
            yield 12

    async def replay(driver):
        return [t async for t in driver.stream()]

    with Collector(factory, identity) as sink:
        assert asyncio.run(replay(ProfiledHandle(Handle(), sink))) == [11, 12]
    assert sink.saved == 1 and sink.failed == 0
    with factory() as s:
        k = action(s, dict(action="workload_streams"), 1, True)[0]["stream"]
        p = action(s, dict(action="workload_profile", stream=k), 1, True)
        assert p["totals"]["slo"] == 3 and not p["coverage"]["kv"]
