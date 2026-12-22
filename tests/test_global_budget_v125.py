import json
import itertools
from pathlib import Path
import pytest
from test_algorithm_evolution_v117 import session, spec
from test_runtime_synthesis_v118 import config
from app.agent_kernel import optimization_budget as g
from app.services import algorithm_evolution as ae
from app.models import BudgetMember, AgentRun, AgentSession
from app.agent_kernel.super_agent import create_control_plane
from app.services.hardware_jobs import verify_worker_attestation, canonical_hash


def setup(s):
    cfg = dict(name="budget", credits=3, opportunities=[])
    for kind, share, factor, cost in [
        ("kernel", 0.04, 5, 1),
        ("scheduler", 0.6, 2, 2),
        ("memory", 0.3, 1.5, 1),
    ]:
        run = ae.create(s, dict(spec(), experiment=kind, runtime=config(), round_size=1))
        cfg["opportunities"].append(
            dict(
                run_id=run["run_id"],
                kind=kind,
                group="same",
                critical_share=share,
                local_speedup=factor,
                confidence=0.8,
                cost=cost,
            )
        )
    s.commit()
    return cfg


def call(s, name, **args):
    return ae.action(s, dict(action="budget_" + name, project_id=1, **args))


def create(s, cfg):
    p = call(s, "preview", config=cfg)
    b = call(s, "create", config=cfg, identity=p["identity"])
    s.commit()
    return b


def ticket(b):
    return {k: b[k] for k in ["budget_id", "revision", "identity"]}


def test_scope_and_approval(session):
    cfg = setup(session)
    with pytest.raises(ValueError):
        ae.action(session, dict(action="budget_create", config=cfg), 1, True)
    with pytest.raises(ValueError):
        call(session, "create", config=cfg, identity="x")
    b = create(session, cfg)
    with pytest.raises(ValueError):
        ae.action(session, dict(action="budget_status", budget_id=b["budget_id"]), 2, True)
    assert call(session, "create", config=cfg, identity=b["identity"])["budget_id"] == b["budget_id"]
    assert session.query(BudgetMember).count() == 3
    assert not any(t["budget_eligible"] for t in ae.action(session, dict(action="list", project_id=1)))
    ss = AgentSession(project_id=1, title="x")
    session.add(ss)
    session.flush()
    run = AgentRun(session_id=ss.id, user_message="plan")
    session.add(run)
    session.flush()
    control = create_control_plane(session, run, ss)
    assert json.loads(control.plan_json)["optimization_planning"]["budgets"][0]["identity"] == b["identity"]


def test_hard_limits_and_restart(session):
    cfg = setup(session)
    b = create(session, cfg)
    assert b["wave"]["selected"] == [2]
    with pytest.raises(ValueError, match="managed"):
        ae.advance(session, 1, 2, 0)
    v = call(session, "allocate", **ticket(b))
    session.commit()
    assert v["remaining"] == 1 and v["status"] == "waiting" and len(v["pending"]) == 1
    with pytest.raises(ValueError, match="stale"):
        call(session, "allocate", **ticket(b))
    assert call(session, "allocate", **ticket(v))["ledger"] == v["ledger"]
    assert ae.advance(session, 1, 2, 0)[0]["campaign_id"] == v["pending"][0]["campaign_id"]
    with pytest.raises(ValueError):
        ae.advance(session, 1, 2, 1)
    with pytest.raises(ValueError):
        call(session, "preview", config=cfg)


def test_rollback(session, monkeypatch):
    cfg = setup(session)
    cfg["opportunities"][2]["group"] = "other"
    b = create(session, cfg)
    old = ae._advance

    def fail(db, pid, rid, n):
        if rid == 3:
            raise ValueError("injected")
        return old(db, pid, rid, n)

    monkeypatch.setattr(ae, "_advance", fail)
    with pytest.raises(ValueError, match="injected"):
        call(session, "allocate", **ticket(b))
    session.rollback()
    assert call(session, "status", budget_id=b["budget_id"]) == b
    assert not ae.inspect_run(session, 1, 2)["rounds"]


def test_zero_opportunity(session):
    cfg = setup(session)
    b = create(session, dict(cfg, min_gain=0.99))
    assert b["status"] == "stopped" and b["remaining"] == 3
    assert not call(session, "allocate", **ticket(b))["ledger"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("cost", -1),
        ("critical_share", 1.2),
        ("confidence", float("nan")),
        ("run_id", False),
        ("local_speedup", 1),
    ],
)
def test_invalid(session, field, value):
    cfg = setup(session)
    cfg["opportunities"][0][field] = value
    with pytest.raises(ValueError):
        call(session, "preview", config=cfg)


def test_dp():
    items = [
        dict(run_id=i + 1, group=group, reserve=cost, utility=u)
        for i, (group, cost, u) in enumerate([("a", 6, 0.7), ("b", 5, 0.55), ("c", 5, 0.55), ("a", 3, 0.3)])
    ]
    for budget in range(1, 21):
        best = max(
            sum(t["utility"] for t in group)
            for n in range(5)
            for group in itertools.combinations(items, n)
            if len(set(t["group"] for t in group)) == n and sum(t["reserve"] for t in group) <= budget
        )
        assert g.optimize(items, budget)["weighted_score"] == pytest.approx(best)
    assert g.optimize(items, 10)["selected"] == [2, 3]


def test_signed_replay():
    root = Path(__file__).resolve().parents[1] / "reports/budget-v125"
    report = json.loads((root / "experiment.json").read_text())
    assert report["status"]["status"] == "stopped"
    for p in report["measurements"]:
        job = p["job_id"]
        result = json.loads((root / f"{job}.result.json").read_text())
        req = json.loads((root / f"{job}.request.json").read_text())
        sig = result["worker_attestation"]
        assert sig["request_sha256"] == canonical_hash(req)
        assert verify_worker_attestation(sig, (root / "worker.pub").read_text().strip(), evidence=result)
        assert p["baseline"] == result["baseline_metrics"] and p["candidate"] == result["candidate_metrics"]
        assert g.benefit(dict(p, candidate={**p["candidate"], "goodput_rps": 0})) == 0


def test_competing_sessions(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.orm.exc import StaleDataError
    from app import models
    from test_algorithm_evolution_v117 import seed_model_intelligence_catalog, agent

    db = create_engine("sqlite:///" + str(tmp_path / "race.db"))
    models.Base.metadata.create_all(db)
    with Session(db) as first, Session(db) as other:
        seed_model_intelligence_catalog(first)
        first.add(
            models.Hardware(
                vendor=agent.CPU_VENDOR, name="host", device_type="CPU", is_demo=False, status="online"
            )
        )
        first.flush()
        first.add(models.Project(name="p", target_hardware_id=1))
        first.commit()
        b = create(first, setup(first))
        held = other.get(g.Budget, b["budget_id"])
        runs = other.query(models.AlgorithmEvolutionRun).all()
        call(first, "allocate", **ticket(b))
        first.commit()
        assert held.revision == b["revision"] and len(runs) == 3
        with pytest.raises(StaleDataError):
            call(other, "allocate", **ticket(b))
        other.rollback()
        observed = call(other, "status", budget_id=b["budget_id"])
        assert len(observed["ledger"]) == 1 and observed["remaining"] == 1
    db.dispose()
