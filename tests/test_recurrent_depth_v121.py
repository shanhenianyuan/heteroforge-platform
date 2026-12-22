import json
from pathlib import Path

import numpy as np
import pytest
from app import db as store
from app.services import algorithm_reference
from app.services import model_intelligence as mi
from app.services import recurrent_depth as rd
from app.services import semantic_graph as sg
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

ROOT = Path(__file__).resolve().parents[1] / "examples/recurrent-depth"


def sample(name="routed"):
    return json.loads((ROOT / (name + ".json")).read_text())


def run(x):
    return rd.evaluate(x)["reference"]


def test_catalogue():
    engine = create_engine("sqlite://")
    store.Base.metadata.create_all(engine)
    with Session(engine) as db:
        mi.seed_model_intelligence_catalog(db)
        assert mi.seed_model_intelligence_catalog(db)["atoms"] == 0
        atom = mi.get_atom(db, "递归深度计算块")
        assert atom["key"] == rd.KEY
        assert mi.get_atom(db, "错误原子") is None
        assert {i["key"] for i in mi.list_atoms(db, "递归深度")["profiles"]} == {rd.KEY}
        assert {x["algorithm_atom"] for x in atom["algorithm_atom_associations"]} == {
            "depth_fixed",
            "depth_adaptive",
        }
        assert {x["execution_atom"] for x in atom["execution_atom_associations"]} == {
            "exec_depth_loop",
            "exec_halt_mask",
        }
        assert any(
            e["target"] == "algorithm_atom:depth_adaptive" for e in mi.model_graph(db, limit=1000)["edges"]
        )
    engine.dispose()


def test_extraction():
    assert rd.KEY in mi._extract_atoms({"layer_types": ["recurrent_depth_block"]})[0]
    assert rd.KEY in mi._extract_atoms({}, ["RecurrentDepthBlock"])[0]
    for cls in [
        "RecurrentLayer",
        "RecursiveAttention",
        "StateSpaceModel",
        "LSTM",
        "RecurrentDepthBlockHelper",
    ]:
        assert rd.KEY not in mi._extract_atoms({"num_hidden_layers": 32}, [cls])[0]


def test_compact():
    x = sample()
    r = run(x)
    assert r["depths"] == [1, 2, 4]
    assert [t["active"] for t in r["trace"]] == [3, 2, 1, 1]
    assert r["active_updates"] == r["evaluated_updates"] == 7
    x["block"]["layout"] = "masked"
    dense = run(x)
    assert dense["evaluated_updates"] == 12
    np.testing.assert_allclose(r["output"], dense["output"], atol=1e-6)
    for index, steps in enumerate([1, 2, 4]):
        h = np.zeros(2)
        for i in range(steps):
            h = np.tanh(h @ np.array(x["inputs"]["weights"][i % 2]) + x["inputs"]["anchor"][index])
        np.testing.assert_allclose(h, r["output"][index], atol=1e-6)


def test_stopping():
    x = sample()
    x["block"]["policy"] = {"kind": "residual", "minimum": 2, "patience": 2, "tolerance": 1e-6}
    x["inputs"]["anchor"][1] = [0, 0]
    r = run(x)
    assert r["depths"] == [4, 2, 4] and r["exit_reasons"] == ["limit", "residual", "limit"]
    x["block"]["policy"] = {"kind": "act"}
    x["inputs"]["halt_probabilities"] = [
        [0.25, 1.0, 0.0],
        [0.75, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
    r = run(x)
    assert r["depths"] == [2, 1, 4] and r["act_mass"] == [1, 1, 1]
    a = np.tanh([0.1, -0.1])
    b = np.tanh(a @ np.array(x["inputs"]["weights"][1]) + [0.1, -0.1])
    np.testing.assert_allclose(r["output"][0], 0.25 * a + 0.75 * b, atol=1e-6)
    assert r["output"][2] == r["full_output"][2]
    x["block"]["policy"]["minimum"] = 3
    assert min(run(x)["depths"]) >= 3


def test_causal_cache():
    x = sample("kv")
    assert run(x)["max_abs"] > 1e-3
    assert rd.evaluate(x)["plan"]["status"] == "blocked"
    x["block"]["kv_policy"] = "per_depth"
    assert run(x)["max_abs"] == 0
    x["block"]["policy"] = {"kind": "routed", "budgets": [1, 4, 2]}
    r = run(x)
    x["block"]["layout"] = "compact"
    np.testing.assert_allclose(run(x)["output"], r["output"], atol=1e-6)
    x["inputs"]["initial"][2] = [2, -4]
    np.testing.assert_allclose(run(x)["output"][:2], r["output"][:2], atol=1e-6)


def test_device():
    x = sample("plan")
    p = rd.evaluate(x)["plan"]
    assert p["unique_groups"] == 1 and p["unshared_parameters"] == 8 * p["logical_parameters"]
    assert p["memory_bytes"]["kv"] == 8 * 16777216
    assert set(p["blockers"]) == {
        "rank_exit_consensus_required",
        "static_capture_requires_fixed_shapes_and_depth",
    }
    x["target"].update(synchronized_exit=True, capture="off")
    p = rd.evaluate(x)["plan"]
    assert p["status"] == "needs_device_probe" and not p["hardware_verified"]
    x["block"]["layout"] = "compact"
    x["target"].update(free_bytes=1, dtypes=["fp32"])
    assert set(rd.evaluate(x)["plan"]["blockers"]) == {
        "compaction_unavailable",
        "unsupported_dtype",
        "insufficient_memory",
    }


@pytest.mark.parametrize(
    "change",
    [
        {"groups": [0, 0, 0, 2]},
        {"max_depth": 0},
        {"positions": True},
        {"hidden": 1000},
        {"groups": [0, 0, 0, 0]},
        {"dtype": "fp16"},
        {"kv_policy": "shared"},
        {"policy": {"kind": "act"}},
        {"policy": {"kind": "residual", "tolerance": 0}},
        {"policy": {"kind": "routed", "budgets": [1, 2, 5]}},
        {"policy": {"kind": "fixed", "minimum": 5}},
        {"policy": {"kind": "unknown"}},
        {"state": "invalid"},
    ],
)
def test_invalid(change):
    x = sample()
    x["block"].update(change)
    with pytest.raises(ValueError):
        run(x)


def test_numerical_policy():
    x = sample()
    x["inputs"]["initial"][0][0] = float("nan")
    with pytest.raises(ValueError):
        run(x)
    x = sample()
    args = {
        "algorithm": "depth_adaptive",
        "inputs": x["inputs"],
        "parameters": x["block"],
        "operator_budget": {"max_abs": 0.0, "max_relative_l2": 0.0},
    }
    r = algorithm_reference.evaluate(args)
    assert r["operator_budget_status"] == "failed" and r["output"] == r["exact_output"]
    assert not r["model_quality_validated"]
    args["algorithm"] = "depth_fixed"
    with pytest.raises(ValueError):
        algorithm_reference.evaluate(args)
    args["parameters"]["policy"] = {"kind": "fixed"}
    assert algorithm_reference.evaluate(args)["operator_budget_status"] == "passed"


def test_real_onnx():
    from onnx import TensorProto as T
    from onnx import helper as oh
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    x = sample()
    x["block"]["policy"] = {"kind": "fixed"}

    def value(t):
        return oh.make_tensor_value_info(t, T.FLOAT, [3, 2])

    nodes = []
    for i in range(4):
        nodes.extend(
            [
                oh.make_node("MatMul", [f"h{i}", f"w{i % 2}"], [f"p{i}"]),
                oh.make_node("Add", [f"p{i}", "x"], [f"a{i}"]),
                oh.make_node("Tanh", [f"a{i}"], [f"h{i + 1}"]),
            ]
        )
    weights = [
        numpy_helper.from_array(np.array(w, np.float32), f"w{i}")
        for i, w in enumerate(x["inputs"]["weights"])
    ]
    model = oh.make_model(
        oh.make_graph(nodes, "depth", [value("h0"), value("x")], [value("h4")], weights),
        opset_imports=[oh.make_opsetid("", 17)],
    )
    doc = sg.onnx_document(model.SerializeToString())
    result = sg.extract(doc)
    assert result["depth_blocks"][0]["groups"] == [0, 1, 0, 1] and not result["units"]
    expected = ReferenceEvaluator(model).run(
        None, {"h0": np.zeros((3, 2), np.float32), "x": np.asarray(x["inputs"]["anchor"], np.float32)}
    )[0]
    np.testing.assert_allclose(run(x)["output"], expected, atol=1e-6)
    for i in range(2, 4):
        doc["tensors"][f"w{i}"] = dict(doc["tensors"]["w0"])
        doc["nodes"][i * 3]["inputs"][1] = f"w{i}"
    assert not sg.extract(doc).get("depth_blocks")


def test_api(monkeypatch):
    from app import main
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "_persist_audit_event", lambda *a: None)
    url = "/api/model-intelligence/recurrent-depth"
    with TestClient(main.app) as client:
        assert client.post(url, json=sample()).json()["reference"]["depths"] == [1, 2, 4]
        assert client.post(url, json={}).status_code == 422
        assert client.post(url, content=b" " * 2097153).status_code == 413
        resp = client.post(
            "/api/agent/mcp/tools/call",
            json={"name": "hforge_recurrent_depth", "arguments": sample("plan")},
        )
        assert resp.json()["result"]["structuredContent"]["plan"]["status"] == "blocked"
