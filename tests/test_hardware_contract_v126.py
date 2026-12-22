import json
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import pytest
from test_runtime_synthesis_v118 import db, hardware, plan
from app.services import hardware_contract as h
from app.services import algorithm_evolution as ae
from app.services.execution_atoms import digest
from app.models import Hardware, Project
from scripts.verify_evolution_evidence import verify

root = Path(__file__).resolve().parents[1] / "reports/hardware-v126"


def read(filename):
    return json.loads((root / filename).read_text())


def data():
    res = read("2/result.json")
    return h.cpu(res["hardware_fingerprint"]), res["execution_receipt"]["request"]


def negotiate(cap, req):
    return h.negotiate(h.Capabilities.model_validate(cap), h.Request.model_validate(req))


def test_evidence():
    result = verify(root)
    assert result["signed_measurements"] == 6
    for point in read("experiment.json")["run"]["measurements"]:
        d = str(point["job_id"])
        c = read(d + "/request.json")["constraints"]["algorithm_validation_contract"]
        r = read(d + "/result.json")
        h.verify_receipt(c, r)
        proof = r["execution_receipt"]
        assert proof["checked_launches"] > 0
        assert negotiate(h.cpu(r["hardware_fingerprint"]), proof["request"]) == proof["decision"]
        proof["request"]["execution"]["kernel"] = "other"
        with pytest.raises(ValueError):
            h.verify_receipt(c, r)


@pytest.mark.parametrize(
    "field,value",
    [
        ("allocation", 1),
        ("stride", [1, 1]),
        ("stride", [1]),
        ("shape", [0, 2]),
        ("offset_bytes", 2),
        ("dtype", "unknown"),
    ],
)
def test_views(field, value):
    cap, r = data()
    r["tensors"][0][field] = value
    with pytest.raises(ValueError):
        negotiate(cap, r)


@pytest.mark.parametrize(
    "key,v",
    [
        ("max_bytes", 1),
        ("threads", 1),
        ("rounding", []),
        ("accumulators", []),
        ("layouts", []),
        ("metrics", []),
        ("lifetimes", []),
        ("spaces", []),
        ("completion", []),
    ],
)
def test_incompatibility(key, v):
    cap, r = data()
    if key == "threads":
        r["execution"]["block"] = [2]
    cap[key] = v
    assert negotiate(cap, r)["status"] == "blocked"


def test_event_cycle():
    cap, r = data()
    r["synchronization"].update(
        queues=["host", "extra"],
        events=[dict(name="a", record="host", wait="extra"), dict(name="b", record="extra", wait="host")],
    )
    with pytest.raises(ValueError, match="cyclic"):
        negotiate(cap, r)
    r["synchronization"]["events"].pop()
    assert "event:unknown" in negotiate(cap, r)["issues"]
    cap["features"]["event"] = True
    cap["queues"] = 2
    assert negotiate(cap, r)["status"] == "compatible"


def test_graph_choice():
    cap, r = data()
    r["graph"].update(mode="prefer", dynamic=True)
    assert negotiate(cap, r)["graph"]["mode"] == "eager"
    r["graph"]["mode"] = "require"
    assert negotiate(cap, r)["status"] == "blocked"
    cap["features"].update(capture=True, replay=True, dynamic_shape=True)
    assert "unstable_allocation" in negotiate(cap, r)["issues"]
    cap["lifetimes"].append("session")
    r["memory"]["lifetime"] = "session"
    assert negotiate(cap, r)["graph"]["mode"] == "capture"
    r["graph"]["update"] = "allow_recapture"
    cap["features"]["recapture"] = True
    assert "combined_capture:unknown" in negotiate(cap, r)["issues"]
    cap["capture_combinations"] = [["dynamic_shape", "recapture"]]
    assert negotiate(cap, r)["graph"]["update"] == "recapture"


def test_comm():
    cap, r = data()
    r["communication"].update(
        ranks=2,
        collectives=[
            dict(group="tp", op="all_reduce", dtype="fp32", count=512, reduction="sum", stream="host")
        ],
        transfers=[dict(src=0, dst=1, bytes=32, queue="host")],
    )
    assert negotiate(cap, r)["status"] == "blocked"
    cap.update(ranks=2, collectives=["all_reduce"])
    cap["features"].update(p2p=True, reduce_sum=True)
    assert negotiate(cap, r)["status"] == "compatible"
    r["communication"]["transfers"][0]["dst"] = 2
    with pytest.raises(ValueError):
        negotiate(cap, r)


def test_engine_graphs(db):
    cap, _ = data()
    cap.update(backend="ascend", ranks=2, collectives=["all_reduce"])
    cap["features"].update(capture=True, replay=True)

    def synth(required=()):
        hw = hardware()
        hw.capabilities_json = json.dumps(dict(json.loads(hw.capabilities_json), execution_capabilities=cap))
        return plan(db, hw, required, prefer_graph=True)

    result = synth()
    assert all(x["args"]["enforce_eager"] for x in result["choices"])
    assert "vllm/dynamic_shape:unknown" in result["hardware_filter"]["excluded"]
    with pytest.raises(ValueError):
        synth(["graph_capture"])
    cap["features"]["dynamic_shape"] = True
    capture = synth(["graph_capture"])["choices"]
    assert all(x["tp"] == 1 and not x["args"]["enforce_eager"] for x in capture)
    assert not any("graph_capture" in x["components"] for x in plan(db, hardware())["choices"])


def test_fingerprint():
    cap, _ = data()
    c = read("2/request.json")["constraints"]["algorithm_validation_contract"]
    result = read("2/result.json")
    fp = result["hardware_fingerprint"]
    adapter = SimpleNamespace(
        probe=lambda: dict(available=True, hardware_fingerprint=fp, execution_capabilities=cap)
    )
    assert h.admission(adapter, c)["binding"] == result["execution_receipt"]["binding"]
    fp["driver_version"] = "different"
    with pytest.raises(ValueError):
        h.admission(adapter, c)
    cap["fingerprint"] = digest(fp)
    with pytest.raises(ValueError):
        h.admission(adapter, c)


def test_api(db):
    cap, r = data()
    hw = Hardware(name="cpu", vendor="HeteroForge CPU", is_demo=False, capabilities_json="{}")
    db.add(hw)
    db.flush()
    p = Project(name="cpu", target_hardware_id=hw.id)
    db.add(p)
    db.flush()
    args = dict(action="hardware_contract", project_id=p.id, hardware_id=hw.id, request=r)
    assert ae.action(db, args, p.id, True)["status"] == "blocked"
    h.register(
        hw,
        dict(
            available=True,
            hardware_fingerprint=read("2/result.json")["hardware_fingerprint"],
            execution_capabilities=cap,
        ),
    )
    assert ae.action(db, args, p.id, True)["status"] == "compatible"
    with pytest.raises(ValueError):
        ae.action(db, args, p.id + 1, True)
    h.register(hw, dict(available=True))
    assert h.discover(hw) is None
