import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from app import db as store
from app import models
from app.adapters.plugin_overlay import overlay, plugin_session, tree_hash
from app.agent_kernel.implementation import domains, sha
from app.services import algorithm_evolution as ae
from app.services import engine_synthesis as es
from app.services import inference_plugins as ip
from app.services.model_intelligence import seed_model_intelligence_catalog
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from scripts.verify_evolution_evidence import verify

ROOT = Path(__file__).resolve().parents[1] / "reports/plugins-v120"


def read(name):
    return json.loads((ROOT / "2" / (name + ".json")).read_text())


def contract():
    return read("request")["constraints"]["algorithm_validation_contract"]


def chain():
    return read("runtime")["plugins"]


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    store.Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add_all([models.Project(id=i, name=str(i)) for i in [1, 2]])
        seed_model_intelligence_catalog(s)
        s.flush()
        yield s
    engine.dispose()


def test_registration(db):
    items = chain()
    with pytest.raises(ValueError, match="absent"):
        ip.register(db, 1, items[-1]["manifest"])
    for x in items:
        for _ in range(2):
            assert ip.register(db, 1, x["manifest"])["digest"] == x["digest"]
    assert ip.resolve(db, 1, [items[-1]["digest"]]) == items
    with pytest.raises(ValueError, match="absent"):
        ip.resolve(db, 2, [items[-1]["digest"]])
    with pytest.raises(ValueError, match="immutable"):
        ip.register(db, 1, dict(items[0]["manifest"], conflicts=["foo"]))
    with pytest.raises(ValueError, match="operator"):
        ae.action(
            db, {"action": "plugin_register", "manifest": items[0]["manifest"]}, scope=1, read_only=True
        )
    with pytest.raises(ValueError, match="scope"):
        ae.action(db, {"action": "plugin_list", "project_id": 2}, scope=1, read_only=True)
    db.get(models.InferencePlugin, (1, items[0]["digest"])).version = "0.0.0"
    with pytest.raises(ValueError, match="integrity"):
        ip.resolve(db, 1, [items[-1]["digest"]])


def test_conflicts(db):
    a, b = chain()[:2]
    ip.register(db, 1, a["manifest"])
    with pytest.raises(ValueError, match="incompatible"):
        ip.register(db, 1, dict(b["manifest"], conflicts=[a["manifest"]["name"]]))
    with pytest.raises(ValueError, match="duplicate"):
        ip.register(db, 1, dict(a["manifest"], name="other", depends=[a["digest"]]))


@pytest.mark.parametrize(
    "delta",
    [
        {"rollback": "skip"},
        {"version": "dev"},
        {"command": "bad"},
        {"effect": {"kind": "kernel", "backend": "native", "tiles": [3]}},
        {"tests": None},
    ],
)
def test_bad_manifest(delta):
    with pytest.raises(ValueError):
        ip.parse(dict(chain()[0]["manifest"], **delta))


@pytest.mark.parametrize(
    "field,value",
    [
        ("versions", ">=2"),
        ("vendors", ["other"]),
        ("models", ["a" * 64]),
        ("dtypes", ["bf16"]),
        ("devices", ["other"]),
    ],
)
def test_scope(field, value):
    c = contract()
    stack = chain()
    stack[0]["manifest"]["scope"][field] = value
    with pytest.raises(ValueError, match="incompatible"):
        ip.constrain(
            stack,
            SimpleNamespace(vendor="HeteroForge CPU", name="CPU"),
            c["evolution"]["unit"],
            c["workload"],
            {},
            {},
        )


def test_communication_plan(db):
    c = contract()
    u = c["evolution"]["unit"]
    cap = {
        "backend": "ascend",
        "version": "0.1.2",
        "devices": 2,
        "components": sorted(es.BUILTINS["vllm"]),
        "dtypes": ["fp32"],
        "families": ["matmul"],
        "max_batch": 8,
        "max_context": 4096,
    }
    m = chain()[0]["manifest"]
    m["scope"].update(engine="vllm", versions=">=0.1,<1", vendors=["Ascend"])
    m.update(name="tensor", effect={"kind": "communication", "parallel": "tp", "overlap": True})
    entry = ip.register(db, 1, m)
    cfg = read("runtime")

    def solve():
        hw = SimpleNamespace(
            vendor="Ascend", capabilities_json=json.dumps({"runtime_engines": {"vllm": cap}})
        )
        settings = ip.constrain(
            [entry],
            hw,
            u,
            c["workload"],
            {"supported": {"matmul_direct_exact": {}}},
            {"trace": cfg["trace"], "slo": cfg["slo"]},
        )
        return es.synthesize(db, hw, u, {"nodes": []}, settings, "numerical_equivalent")

    with pytest.raises(ValueError, match="unregistered"):
        solve()
    cap["hooks"] = [entry["digest"]]
    assert all(x["tp"] == 2 and "all_reduce" in x["components"] for x in solve()["choices"])
    cap["devices"] = 1
    with pytest.raises(ValueError, match="no feasible"):
        solve()


def test_export(db):
    c = contract()
    del c["evolution"]["runtime"]["plugins"]
    assets = ip.derive(c)
    assert len(assets) == 6
    for item in assets:
        assert ip.register(db, 1, item["manifest"])["digest"] == item["digest"]
    hw = SimpleNamespace(vendor="HeteroForge CPU", name=c["hardware"]["device_sku"])
    search = {"supported": domains(hw, c["workload"], "native")}
    ip.constrain(assets, hw, c["evolution"]["unit"], c["workload"], search, {})
    assert list(search["supported"]) == [c["algorithm"]]
    assert search["supported"][c["algorithm"]]["execution"]["tile"] == [c["execution_config"]["tile"]]


def test_signed():
    verify(ROOT)


@pytest.mark.parametrize("failure", ["receipt", "rollback", "accuracy", "speed", "missing", "drift"])
def test_evidence_gates(failure):
    c = contract()
    r = read("result")
    report = r["algorithm_validation_report"]
    verified = {ip.digest(r["plugin_receipt"])}
    if failure == "receipt":
        r["plugin_receipt"]["removed"].reverse()
    if failure == "rollback":
        report["system"]["rollback_regression"] = False
    if failure == "accuracy":
        report["model"]["mean_kl"] = 1.0
    if failure == "speed":
        r["candidate_metrics"]["requests_per_second"] = 0.1
    if failure == "missing":
        verified.clear()
    if failure == "drift":
        c["evolution"]["runtime"]["plugins"].pop()
    with pytest.raises(ValueError):
        ip.validate(c, r, report, verified)


def patch(root):
    f = root / "engine.py"
    f.write_bytes(b"tile=16")
    return {
        "tree": tree_hash(root),
        "file": f.name,
        "find": "16",
        "replace": "32",
        "before": sha(b"tile=16"),
        "after": sha(b"tile=32"),
    }


def test_overlay(tmp_path):
    p = patch(tmp_path)
    with pytest.raises(RuntimeError), overlay(tmp_path, p) as staged:
        assert (staged / p["file"]).read_bytes() == b"tile=32"
        raise RuntimeError()
    assert not staged.exists() and tree_hash(tmp_path) == p["tree"]
    for delta in [{"file": "../engine.py"}, {"find": "x"}, {"after": "a" * 64}, {"before": "b" * 64}]:
        with pytest.raises(ValueError), overlay(tmp_path, dict(p, **delta)):
            pass
    (tmp_path / "link").symlink_to(tmp_path / "engine.py")
    with pytest.raises(ValueError), overlay(tmp_path, p):
        pass
    (tmp_path / "link").unlink()
    (tmp_path / "extra").touch()
    with pytest.raises(ValueError), overlay(tmp_path, p):
        pass


def test_isolated_session(tmp_path):
    c = contract()
    m = chain()[0]["manifest"]
    m.update(patch=patch(tmp_path))
    m["scope"].update(engine="vllm", versions="==1")
    m = ip.parse(m)
    key = ip.digest(m)
    c["evolution"]["runtime"]["plugins"] = [{"digest": key, "manifest": m}]

    @contextmanager
    def context(stack, stage):
        session = SimpleNamespace(applied=[key], loaded_root=stage)
        yield session
        session.removed = [key]
        session.restored_hash = adapter.restored

    adapter = SimpleNamespace(
        plugin_context=context,
        engine_version="1",
        source_root=tmp_path,
        restored=c["workload"]["engine_config_hash"],
    )
    with pytest.raises(ValueError, match="approved"), plugin_session(c, adapter):
        pass
    adapter.approved_hooks = [key]
    with plugin_session(c, adapter) as handle:
        assert (handle.loaded_root / "engine.py").read_text() == "tile=32"
    assert not handle.loaded_root.exists()
    adapter.engine_version = "2"
    with pytest.raises(ValueError, match="exact"), plugin_session(c, adapter):
        pass
    adapter.engine_version = "1"
    adapter.restored = "bad"
    with pytest.raises(ValueError, match="rollback"), plugin_session(c, adapter):
        pass


def test_pinned_implementation():
    summary = json.loads((ROOT / "experiment.json").read_text())
    control = summary["governance"]
    assert control["revoked_kernel_rejected"]
    assert control["reused_kernel"] in {x["source_hash"] for x in summary["run"]["frontier"]}
    original = contract()
    assert ip.matches_kernel(original, original)
    assert not ip.matches_kernel({**original, "execution_config": {}}, original)
    assert not ip.matches_engine({**read("runtime"), "version": "2"}, original)


def test_prefetch_requires_review_and_bounded_batch():
    c = contract()
    m = chain()[0]["manifest"]
    m["effect"] = {"kind": "memory", "components": ["prefix"], "prefetch_blocks": 4}
    item = {"digest": ip.digest(m), "manifest": ip.parse(m)}
    with pytest.raises(ValueError, match="unregistered"):
        ip.constrain(
            [item], SimpleNamespace(vendor="HeteroForge CPU"), c["evolution"]["unit"], c["workload"], {}, {}
        )
    assert ip.batch_limit(chain()) == 32
    assert ip.batch_limit([]) == 8192
