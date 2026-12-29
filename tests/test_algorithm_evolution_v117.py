import json
import hashlib
import shutil
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import db as store, models
from app.services import algorithm_evolution as ae, semantic_graph as sg
from app.services.model_intelligence import seed_model_intelligence_catalog
from app.agent_kernel import implementation as agent
from app.services.execution_atoms import digest
from app.services import algorithm_atoms as aa


def matrix():
    return dict(
        model_artifact_hash=digest("model"),
        graph_inputs=["x"],
        graph_outputs=["o"],
        nodes=[dict(id="n", op_type="MatMul", inputs=["x", "w"], outputs=["o"])],
        tensors={
            k: dict(shape=v, dtype="fp32", constant=k == "w")
            for k, v in {"x": [16, 64], "w": [64, 10], "o": [16, 10]}.items()
        },
    )


def attention():
    doc = matrix()
    doc.update(
        graph_inputs=["q", "k", "v"],
        nodes=[
            dict(id="transpose", op_type="Transpose", inputs=["k"], outputs=["kt"]),
            dict(id="qk", op_type="MatMul", inputs=["q", "kt"], outputs=["scores"]),
            dict(id="scale", op_type="Mul", inputs=["scores", "s"], outputs=["logits"]),
            dict(id="sm", op_type="Softmax", inputs=["logits"], outputs=["probs"]),
            dict(id="out", op_type="MatMul", inputs=["probs", "v"], outputs=["o"]),
        ],
        decode_contracts={
            "out": dict(
                mask="causal_prefix", post_rope=True, raw_kv_retained=True, kv_heads=1, query_tokens=1
            )
        },
    )
    doc["tensors"] = {
        k: dict(shape=v, dtype="fp32")
        for k, v in dict(
            q=[4, 64],
            k=[128, 64],
            v=[128, 64],
            kt=[64, 128],
            scores=[4, 128],
            logits=[4, 128],
            probs=[4, 128],
            o=[4, 64],
        ).items()
    }
    doc["tensors"]["s"] = dict(shape=[], dtype="fp32", scalar=0.125, constant=True)
    return doc


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    store.Base.metadata.create_all(engine)
    with Session(engine) as s:
        seed_model_intelligence_catalog(s)
        h = models.Hardware(
            vendor=agent.CPU_VENDOR, name="test", device_type="CPU", is_demo=False, status="online"
        )
        s.add(h)
        s.flush()
        s.add(models.Project(name="test", target_hardware_id=h.id))
        s.commit()
        yield s
    engine.dispose()


def spec():
    graph = matrix()
    return dict(
        project_id=1,
        hardware_id=1,
        graph_document=graph,
        unit_id=sg.extract(graph)["units"][0]["unit_id"],
        artifacts={
            **{k: digest(k) for k in aa.HASH_FIELDS},
            "model_artifact_hash": graph["model_artifact_hash"],
            "artifact_refs": dict(
                source_model_artifact_id="source",
                reference_artifact_id="ref",
                evaluation_dataset_artifact_id="dataset",
            ),
        },
        numeric_mode="numerical_equivalent",
        quality_policy=dict(
            operator=dict(max_abs=0.1, max_relative_l2=0.1, min_cases=32),
            system=dict(min_cases=5, min_slo_hit_rate=0.98, max_failure_rate=0.0),
            model=dict(
                min_samples=32,
                max_accuracy_drop=0.01,
                max_mean_kl=0.1,
                max_relative_ppl_increase=0.02,
                min_top1_agreement=0.98,
            ),
        ),
    )


def test_graph_order_and_largest_partition():
    doc = attention()
    doc["nodes"].reverse()
    result = sg.extract(doc)
    (unit,) = result["units"]
    assert unit["nodes"] == ["transpose", "qk", "scale", "sm", "out"]
    assert unit["workload"]["context_tokens"] == 128


@pytest.mark.parametrize(
    "problem",
    [
        "shared",
        "wrong_scale",
        "axis",
        "missing_kv",
        "dtype",
        "shape",
        "control_flow",
        "duplicate",
        "cycle",
        "unbound",
    ],
)
def test_unsafe_partition(problem):
    g = attention()
    if problem == "shared":
        g["graph_outputs"].append("probs")
    if problem == "wrong_scale":
        g["tensors"]["s"]["scalar"] = 1
    if problem == "axis":
        g["nodes"][3]["attributes"] = {"axis": 0}
    if problem == "missing_kv":
        g.pop("decode_contracts")
    if problem == "dtype":
        g["tensors"]["kt"]["dtype"] = "fp16"
    if problem == "shape":
        g["tensors"]["q"]["shape"] = [None, 64]
    if problem == "control_flow":
        g["control_flow"] = [{"kind": "loop"}]
    if problem == "duplicate":
        g["nodes"][0]["outputs"] = ["o"]
    if problem == "cycle":
        g["nodes"][0]["inputs"] = ["o"]
    if problem == "unbound":
        g["nodes"][0]["inputs"] = ["missing"]
    if problem in ["duplicate", "cycle", "control_flow", "unbound"]:
        with pytest.raises(ValueError):
            sg.extract(g)
    else:
        assert not sg.extract(g)["units"]


def test_inference_contract_and_restart(session):
    s = spec()
    a = ae.create(session, s)
    b = ae.create(session, s)
    assert a["run_id"] == b["run_id"]
    batch = ae.advance(session, 1, a["run_id"], 0)
    session.commit()
    assert ae.advance(session, 1, a["run_id"], 0) == batch
    assert not any("approx" in item["algorithm"] for item in batch)
    st = ae.inspect_run(session, 1, a["run_id"])
    assert st["waiting"] and not st["frontier"]
    with pytest.raises(ValueError, match="pending"):
        ae.advance(session, 1, a["run_id"], 1)
    with pytest.raises(ValueError):
        ae.archive(session, 1, a["run_id"], batch[0]["candidate_id"])
    with pytest.raises(ValueError):
        ae.inspect_run(session, 2, a["run_id"])
    with pytest.raises(ValueError):
        ae.action(session, dict(action="advance", project_id=1), 1, True)
    with pytest.raises(ValueError):
        ae.action(session, dict(action="list", project_id=1), 2, True)
    impl = json.loads(session.get(models.AlgorithmCandidate, batch[0]["candidate_id"]).contract_json)[
        "evolution"
    ]["implementation"]
    assert "void hf_kernel" in impl["source"] and impl["source_hash"] == agent.sha(
        impl["source"].encode()
    )


@pytest.mark.parametrize(
    "problem", ["no_quality", "unbound_graph", "bad_unit", "demo", "drift", "unknown_backend"]
)
def test_fail_closed(session, problem):
    s = spec()
    hw = session.get(models.Hardware, 1)
    if problem == "no_quality":
        del s["quality_policy"]["model"]
    if problem == "unbound_graph":
        s["artifacts"]["model_artifact_hash"] = digest("changed")
    if problem == "bad_unit":
        s["unit_id"] = digest("changed")
    if problem == "demo":
        hw.is_demo = True
    if problem == "unknown_backend":
        hw.vendor = "other"
    if problem == "drift":
        x = ae.create(session, s)
        hw.driver_version = "changed"
        with pytest.raises(ValueError):
            ae.advance(session, 1, x["run_id"], 0)
    else:
        with pytest.raises(ValueError):
            ae.create(session, s)


def test_cuda_attention_generation(session):
    s = spec()
    s["graph_document"] = attention()
    s["unit_id"] = sg.extract(attention())["units"][0]["unit_id"]
    session.get(models.Hardware, 1).vendor = "NVIDIA"
    r = ae.create(session, s)
    batch = ae.advance(session, 1, r["run_id"], 0)
    for t in batch:
        ev = json.loads(session.get(models.AlgorithmCandidate, t["candidate_id"]).contract_json)[
            "evolution"
        ]
        assert "__global__ void hf_kernel" in ev["implementation"]["source"]


def test_model_generation_calls_router(session, monkeypatch):
    from app.agent_kernel import runtime

    hw = session.get(models.Hardware, 1)
    hw.vendor = "MetaX"
    hw.capabilities_json = json.dumps(
        {
            "evolution_domains": agent.domains(
                models.Hardware(vendor=agent.CPU_VENDOR),
                dict(dtype="fp32", semantic_family="matmul"),
                "native",
            )
        }
    )
    spec0 = dict(spec(), generator="model", round_size=1)
    x = ae.create(session, spec0)
    monkeypatch.setattr(runtime, "_llm", lambda *a, **k: (None, "offline"))
    with pytest.raises(ValueError, match="unavailable"):
        ae.advance(session, 1, x["run_id"], 0)

    def fake(messages, tools, **kwargs):
        assert kwargs["project_id"] == 1 and "MetaX" in messages[1]["content"]
        return {
            "content": json.dumps(dict(language="test", abi="test", source="void hf_kernel() {}"))
        }, "unit-test"

    monkeypatch.setattr(runtime, "_llm", fake)
    assert len(ae.advance(session, 1, x["run_id"], 0)) == 1


def test_non_dominated_and_baseline():
    def pt(i, *v):
        return dict(
            candidate_id=i,
            values=dict(zip(ae.AXES, v)),
            candidate=dict(
                request_p95_ms=v[0], requests_per_second=1 / v[1], output_quality_score=1 - v[2]
            ),
        )

    pts = [
        pt(1, 0.8, 0.7, 0.0, 0.0),
        pt(2, 0.6, 0.8, 0.01, 0.01),
        pt(3, 0.9, 0.8, 0.0, 0.01),
        pt(4, 1.0, 1.0, 0.0, 0.0),
        pt(5, 1.1, 1.2, 0.02, 0.0),
    ]
    assert [x["candidate_id"] for x in ae.pareto(pts)] == [1, 2]


def test_genuine_onnx_import():
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    tensors = [
        h.make_tensor_value_info(n, onnx.TensorProto.FLOAT, dims)
        for n, dims in [("a", [2, 4]), ("b", [4, 3]), ("z", [2, 3])]
    ]
    model = h.make_model(
        h.make_graph([h.make_node("MatMul", ["a", "b"], ["z"])], "test", tensors[:2], tensors[2:])
    )
    raw = model.SerializeToString()
    doc = sg.onnx_document(raw)
    assert doc["model_artifact_hash"] == hashlib.sha256(raw).hexdigest()
    assert sg.extract(doc)["units"][0]["workload"]["k"] == 4


def test_api_scoped_inspection():
    from app.main import app
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        r = client.post(
            "/api/algorithm-evolution/action", json=dict(action="extract", graph_document=matrix())
        )
        assert r.status_code == 200 and r.json()["units"][0]["workload"]["n"] == 10
        r = client.post(
            "/api/agent/mcp/tools/call",
            json=dict(
                name="hforge_algorithm_evolution",
                project_id=10,
                arguments=dict(action="list", project_id=11),
            ),
        )
        assert r.status_code == 422
        r = client.post(
            "/api/agent/mcp/tools/call",
            json=dict(name="hforge_algorithm_evolution", project_id=10, arguments=dict(action="create")),
        )
        assert r.status_code == 422


def test_raw_timings_must_match(tmp_path):
    raw = json.dumps(dict(baseline_ms=[1] * 5, candidate_ms=[2] * 5)).encode()
    (tmp_path / "raw").write_bytes(raw)
    h = agent.sha(raw)
    r = dict(
        timing_hash=h,
        verified_artifacts=[dict(path="raw", sha256=h)],
        repetitions=5,
        baseline_metrics=ae.timing_metrics([1] * 5),
        candidate_metrics=ae.timing_metrics([2] * 5),
    )
    ae.check_timings(r, tmp_path)
    r["candidate_metrics"]["request_p95_ms"] = 1
    with pytest.raises(ValueError):
        ae.check_timings(r, tmp_path)


def test_noisy_reference_does_not_improve_pareto_rank():
    def point(t, ratio):
        return {
            "values": dict(zip(ae.AXES, (ratio, ratio, 0.0, 0.0))),
            "candidate": dict(request_p95_ms=t, requests_per_second=1000 / t, output_quality_score=0.95),
        }

    fast, slow = point(2, 0.8), point(4, 0.4)
    assert ae.pareto([slow, fast]) == [fast]


def test_release_evidence_and_tamper(tmp_path):
    from scripts.verify_evolution_evidence import verify
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "reports/evolution-v117"
    assert verify(folder)["signed_measurements"] > 0
    corrupt = tmp_path / "corrupt"
    shutil.copytree(folder, corrupt)
    timing = next(corrupt.glob("*/timing.json"))
    timing.write_text("{}")
    with pytest.raises(ValueError):
        verify(corrupt)


def test_hash_binding_and_rollback_status():
    from pathlib import Path
    from app.services.algorithm_evolution import verify_measurement

    folder = Path(__file__).resolve().parents[1] / "reports/evolution-v117"
    exp = json.loads((folder / "experiment.json").read_text())
    assert exp["governance"]["state"] == "ROLLED_BACK" and exp["governance"]["rollback_invalidated"]
    assert any(t["status"] == "failed" and "model quality" in t["reason"] for t in exp["run"]["trials"])
    point = exp["run"]["measurements"][0]
    root = folder / str(point["job_id"])
    contract = json.loads((root / "request.json").read_text())["constraints"][
        "algorithm_validation_contract"
    ]
    r = json.loads((root / "result.json").read_text())
    for field in [
        "observed_unit_id",
        "observed_graph_hash",
        "executed_artifact_hash",
        "compiled_source_hash",
        "timing_hash",
    ]:
        with pytest.raises(ValueError):
            verify_measurement(
                contract, {**r, field: "0" * 64}, aa._artifact_hashes(r), r["algorithm_validation_report"]
            )


def test_schema_revision_on_existing_v116(tmp_path, monkeypatch):
    from app import db_migrations as migrations
    from sqlalchemy import text, inspect

    engine = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    monkeypatch.setattr(migrations, "engine", engine)
    migrations.upgrade()
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE algorithm_knowledge"))
        conn.execute(text("DROP TABLE algorithm_evolution_runs"))
        conn.execute(
            text("DELETE FROM schema_migrations WHERE revision=:r"), dict(r=migrations.EVOLUTION_REVISION)
        )
    with pytest.raises(RuntimeError, match="Evolution"):
        migrations.assert_current()
    for _ in range(2):
        assert migrations.upgrade()["revision"] == migrations.FAILURE_REVISION
    assert {"algorithm_knowledge", "algorithm_evolution_runs"} <= set(inspect(engine).get_table_names())
    assert migrations.assert_current()["schema_version"] == migrations.SCHEMA_VERSION


def test_auto_unit_selects_only_one(session):
    s = spec()
    s["unit_id"] = "auto"
    assert ae.plan(session, s)["unit"]["nodes"] == ["n"]
    s["graph_document"]["nodes"].append(
        dict(id="other", op_type="MatMul", inputs=["x", "w"], outputs=["o2"])
    )
    s["graph_document"]["graph_outputs"].append("o2")
    s["graph_document"]["tensors"]["o2"] = dict(shape=[16, 10], dtype="fp32")
    with pytest.raises(ValueError, match="exactly one"):
        ae.plan(session, s)
