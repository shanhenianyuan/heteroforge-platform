import pytest
from app import resource_worker as rw
from app.agent_kernel import resource_hub as hub
from app.models import ExperimentDevice, ExperimentHub
from app.services import algorithm_evolution as ae
from sqlalchemy.orm import sessionmaker
from sqlalchemy.orm.exc import StaleDataError
from test_algorithm_evolution_v117 import session as session
from test_algorithm_evolution_v117 import spec
from test_runtime_synthesis_v118 import config, requests


def call(s, op, **args):
    return ae.action(s, dict(action="hub_" + op, project_id=1, hub_id=1, **args))


def start(s, **kw):
    run = ae.create(s, dict(spec(), runtime=config()))
    limits = {
        "runs": [run["run_id"]],
        "tokens": 100,
        "gpu_ms": 5000,
        "wall_seconds": 60,
        "parallel_agents": 4,
        "parallel_verifiers": 2,
        "trial_seconds": 4,
    }
    view = call(s, "create", limits={**limits, **kw})
    s.commit()
    return view


def jobs(s):
    data = {"request": "pair", "run_id": 1, "strategies": ["latency", "throughput"]}
    v = call(s, "explore", exploration=data)
    assert call(s, "explore", exploration=data)["result"] == v["result"]
    s.commit()
    return v


def verifier(s, name="cpu:1", loader=None):
    b = rw.Binding(
        1,
        spec()["artifacts"]["model_artifact_hash"],
        1,
        requests(),
        "cpu-linear",
        "1",
        loader,
        lambda lab: None,
        frozenset(call(s, "options", run_id=1)),
    )
    return rw.Verifier(sessionmaker(bind=s.get_bind()), 1, 1, [name], [b])


def test_token_idempotency_and_scope(session):
    s = session
    start(s)
    a = {"request": "a1", "name": "agent", "reserve_tokens": 75, "run_id": 1}
    v = call(s, "reserve", agent=a)
    assert v["remaining"]["tokens"] == 25 and not v["devices"]
    with pytest.raises(ValueError):
        call(s, "reserve", agent=dict(a, name="b", request="a2"))
    with pytest.raises(ValueError):
        hub.action(s, 2, {"action": "hub_status", "hub_id": 1})
    with pytest.raises(ValueError):
        call(s, "reserve", agent=dict(a, device="cuda:0"))
    with pytest.raises(ValueError):
        ae.action(s, {"action": "hub_submit", "project_id": 1}, 1, True)
    opt = next(iter(call(s, "options", run_id=1)))
    p = {"ticket": v["result"], "option": opt, "tokens": 41}
    for _ in range(2):
        assert call(s, "submit", proposal=p)["remaining"]["tokens"] == 59
    ticket = call(s, "reserve", agent=dict(a, request="b", reserve_tokens=30))["result"]
    v = call(s, "submit", proposal=dict(p, ticket=ticket, tokens=18))
    assert v["jobs"][ticket]["state"] == "duplicate"
    assert v["remaining"]["tokens"] == 41


def test_generation_race(session):
    s = session
    start(s)
    with sessionmaker(bind=s.get_bind())() as other:
        row, j = hub.read(other, 1, 1)
        call(
            s,
            "reserve",
            agent={"name": "owner", "request": "a", "reserve_tokens": 90, "run_id": 1},
        )
        s.commit()
        hub.reserve(
            j,
            hub.Agent(name="loser", request="b", reserve_tokens=90, run_id=1),
            hub.clock(),
        )
        with pytest.raises(StaleDataError):
            hub.save(other, row, j)
        other.rollback()
    assert call(s, "status")["remaining"]["tokens"] == 10


def test_speculation_fence_and_rollback(session):
    s = session
    start(s)
    jobs(s)
    first = verifier(s)
    second = verifier(s, "cpu:2")
    a = first.claim(s)
    s.commit()
    assert verifier(s).claim(s) is None
    b = second.claim(s)
    s.commit()
    assert a[0] != b[0]
    assert first.finish(s, a, {"eligible": True, "ratio": 0.82}) == "verified"
    s.commit()
    v = call(s, "select", ticket=a[0])
    s.commit()
    head = v["result"]
    assert not v["production_authorized"]
    assert second.finish(s, b, {"eligible": True, "ratio": 0.51}) == "stale"
    with pytest.raises(ValueError):
        call(s, "select", ticket=b[0])
    v = call(s, "rollback", head=head)
    assert v["result"] != v["snapshots"][head]["parent"]
    assert v["snapshots"][v["result"]]["ratio"] == 1
    with pytest.raises(ValueError):
        call(s, "rollback", head=head)


def test_expiry_quarantine(session, monkeypatch):
    s = session
    start(s)
    jobs(s)
    w = verifier(s)
    t = w.claim(s)
    s.commit()
    monkeypatch.setattr(hub, "clock", lambda: t[-1] + 1)
    v = call(s, "reap")
    assert v["devices"][0]["status"] == "quarantined"
    assert v["gpu_ms"] == 0 and v["cpu_ms"] > 0
    with pytest.raises(ValueError):
        w.finish(s, t, {"eligible": True, "ratio": 0.5})
    assert w.claim(s) is None


def test_preload_failure(session):
    s = session
    start(s)
    jobs(s)

    def fail():
        raise OSError("cannot initialize")

    w = verifier(s, loader=fail)
    with pytest.raises(OSError):
        w.step()
    s.expire_all()
    v = call(s, "status")
    assert v["devices"][0]["status"] == "quarantined"
    assert any(x.get("error") == "OSError" for x in v["jobs"].values())


def test_gpu_gang_budget_and_overlap(session, monkeypatch):
    s = session
    start(s)
    jobs(s)
    # Synthetic device identity for the accounting-only test; no device execution.
    monkeypatch.setattr(rw, "check_binding", lambda *a: "scope")
    w = verifier(s, "gpu:card1")
    a = w.claim(s)
    assert call(s, "status")["remaining"]["gpu_ms"] == 1000
    assert verifier(s, "gpu:card2").claim(s) is None
    assert s.get(ExperimentDevice, "gpu:card2") is None
    monkeypatch.setattr(hub, "clock", lambda: a[-1] - 3000)
    assert w.finish(s, a, {"eligible": False}) == "rejected"
    assert call(s, "status")["remaining"]["gpu_ms"] == 4000
    assert verifier(s, "gpu:card2").claim(s)


def test_agent_expired_and_limits(session, monkeypatch):
    s = session
    start(s)
    v = call(
        s,
        "reserve",
        agent={"name": "abandoned", "request": "a", "reserve_tokens": 19, "run_id": 1},
    )
    monkeypatch.setattr(hub, "clock", lambda: v["deadline"] + 1)
    assert call(s, "reap")["remaining"]["tokens"] == 81
    with pytest.raises(ValueError):
        jobs(s)
    assert not call(s, "close")["active"]


def test_resource_rank():
    x = {"priority": 50, "queued": 0}
    assert rw.rank(x, 10, True, 0) > rw.rank(x, 10, False, 0)
    assert rw.rank(x, 300000, False, 0) > rw.rank(
        dict(x, queued=300000), 300000, True, 0
    )


def test_no_cross_scope_and_no_forged_evidence(session):
    s = session
    start(s)
    jobs(s)
    with pytest.raises(ValueError):
        call(s, "finish", report={"eligible": True})
    w = verifier(s)
    from dataclasses import replace

    w.bindings[1] = replace(w.bindings[1], model="wrong")
    with pytest.raises(ValueError):
        w.claim(s)
    assert not s.query(ExperimentDevice).all()


def test_real_agent_pool_independent_transactions(session, tmp_path):
    from threading import Barrier

    from app.db import Base
    from app.models import AlgorithmEvolutionRun, Project
    from sqlalchemy import create_engine

    s = session
    start(s)
    engine = create_engine("sqlite:///" + str(tmp_path / "pool.sqlite"))
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as db:
        db.add(Project(id=1, name="pool"))
        for cls in (AlgorithmEvolutionRun, ExperimentHub):
            db.merge(s.get(cls, 1))
    barrier = Barrier(3)

    def client(i):
        def run(context):
            assert context["token_limit"] == 20 and "device" not in context
            barrier.wait(timeout=4)
            if i == 2:
                raise RuntimeError("upstream")
            return {"option": list(context["options"])[i], "tokens": 7}

        return run

    pool = hub.AgentExplorationPool(sessions, 1, 1)
    agents = [
        (
            {
                "name": f"agent{i}",
                "request": f"start{i}",
                "run_id": 1,
                "reserve_tokens": 20,
            },
            client(i),
        )
        for i in range(3)
    ]
    assert sorted(pool.run(agents).values()) == ["failed", "queued", "queued"]
    with pytest.raises(ValueError):
        pool.run(agents)
    with sessions() as db:
        v = call(db, "status")
        assert v["remaining"]["tokens"] == 66 and v["devices"] == []
    engine.dispose()
