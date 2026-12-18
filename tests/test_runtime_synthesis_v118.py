import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app import db as store, models
from app.adapters import runtime_engines as upstream
from app.adapters.runtime_replay import replay
from app.agent_kernel import implementation
from app.services import algorithm_evolution as ae
from app.services import engine_synthesis as es
from app.services import runtime_trace as traces
from app.services.execution_atoms import digest
from app.services.model_intelligence import get_engine, seed_model_intelligence_catalog
from scripts.verify_evolution_evidence import verify

ROOT = Path(__file__).resolve().parents[1] / "reports/runtime-v118"


def requests():
    return [
        dict(tenant="local", arrival_ms=0, priority=i % 2, prompt=[0, 1, 1, 0, 1, 0], max_new_tokens=2)
        for i in range(4)
    ]


def config():
    return dict(trace=traces.describe(requests()), slo=dict(ttft_ms=1, tpot_ms=1, e2e_ms=2), repetitions=5)


def unit():
    return dict(workload=dict(m=4, k=8, n=2, dtype="fp32", semantic_family="matmul"))


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    store.Base.metadata.create_all(engine)
    with Session(engine) as session:
        seed_model_intelligence_catalog(session)
        yield session
    engine.dispose()


def hardware(key="vllm", **overrides):
    cap = dict(
        backend="ascend",
        version="0.1.2",
        devices=2,
        components=sorted(es.BUILTINS.get(key, es.NATIVE)),
        dtypes=["fp32"],
        families=["matmul"],
        max_context=4096,
        max_batch=8,
    )
    cap.update(overrides)
    return SimpleNamespace(vendor="Ascend", capabilities_json=json.dumps({"runtime_engines": {key: cap}}))


def plan(db, hw, require=(), ops=(), mode="numerical_equivalent", **params):
    graph = dict(nodes=[dict(op_type=k) for k in ops])
    return es.synthesize(db, hw, unit(), graph, {**config(), "require": list(require), **params}, mode)


def test_runtime_profiles_and_guards(db):
    r = get_engine(db, "vllm")["runtime"]
    assert len(r["families"]) == 10 and not r["execution_verified"]
    assert "all_reduce" in r["requires"]["tp"]
    assert (
        ae.action(db, {"action": "runtime_catalog", "engine": "sglang"}, read_only=True)["lowering"]
        == "sglang"
    )
    assert get_engine(db, "deepinfer")["runtime"]["lowering"] == "vendor_contract"
    with pytest.raises(ValueError, match="operator endpoint"):
        ae.action(db, {"action": "create"}, scope=1, read_only=True)


@pytest.mark.parametrize("key", ["sglang", "vllm"])
def test_parallel_compilation(db, key):
    result = plan(db, hardware(key), ["tp", "eager"])
    assert result["choices"] and not result["execution_verified"]
    for r in result["choices"]:
        assert r["tp"] == 2 and "all_reduce" in r["components"]
        assert r["args"]["tp_size" if key == "sglang" else "tensor_parallel_size"] == 2
        assert r["args"]["disable_cuda_graph" if key == "sglang" else "enforce_eager"]
    with pytest.raises(ValueError, match="drift"):
        es.verify_profile(db, {**es.materialize(result, result["choices"][0]), "profile_hash": "bad"})


@pytest.mark.parametrize(
    "cap,required",
    [
        ({"devices": 1}, ["tp"]),
        ({"devices": 2}, ["tp", "pp"]),
        ({"devices": 2}, ["fcfs", "priority"]),
        ({"backend": "nvidia"}, []),
        ({"version": "latest"}, []),
        ({"dtypes": ["bf16"]}, []),
        ({"max_context": 1}, []),
        ({"components": sorted(es.COMMON - {"all_reduce"})}, ["tp"]),
        ({}, ["kv_fp8"]),
        ({}, ["restore"]),
        ({}, ["ep"]),
        ({}, ["eager", "graph_capture"]),
    ],
)
def test_reject_impossible(db, cap, required):
    with pytest.raises(ValueError, match="no feasible runtime"):
        plan(db, hardware(**cap), required)


def test_features_and_native_contract(db):
    with pytest.raises(ValueError, match="unverified model"):
        plan(db, hardware(), ops=["MoE"])
    choice = plan(db, hardware(model_features=["moe"]), ["ep"], ["MoE"])["choices"][0]
    assert "all_to_all" in choice["components"]
    with pytest.raises(ValueError, match="draft_hash"):
        plan(db, hardware("deepinfer"), ["speculative"])
    native = plan(
        db,
        hardware("deepinfer", backend="ascend", draft_hash=digest("draft")),
        ["speculative", "restore", "tiered", "pipeline_prefill"],
    )
    assert {"restore", "retry", "pp", "p2p", "paged"} <= set(native["choices"][0]["components"])
    fp8 = plan(db, hardware(), ["kv_fp8"], mode="approximate_allowed")
    assert fp8["choices"][0]["args"]["kv_cache_dtype"] == "fp8"


def test_overlapping_arrivals_drive_choice(db):
    cpu = SimpleNamespace(vendor=implementation.CPU_VENDOR)
    result = plan(db, cpu)
    assert result["choices"][0]["batch"] == 4
    assert "prefix" in result["choices"][0]["components"]
    items = requests()
    for i, r in enumerate(items):
        r["arrival_ms"] = i * 50
    assert plan(db, cpu, trace=traces.describe(items))["choices"][0]["batch"] == 1


def test_tenant_boundary_retry_and_cache(db):
    items = requests()
    items[0]["tenant"] = "other"
    trace = traces.describe(items)
    assert traces.workload(trace)["prefix_repeats"] == 2
    assert "other" not in json.dumps(trace)
    c = plan(
        db, SimpleNamespace(vendor=implementation.CPU_VENDOR), ["single", "prefix", "priority"], trace=trace
    )["choices"][0]
    calls = []

    def forward(x, candidate):
        calls.append(x)
        if len(calls) == 1:
            raise InterruptedError()
        return x[:, -2:]

    events, stats = replay(items, c, forward, (4, 8, 2), True)
    assert stats["prefix_steps_skipped"] == 10 and stats["retries"] == 1
    assert events[2]["start_ms"] < events[1]["start_ms"]
    assert all(len(e["tokens_ms"]) == 2 for e in events)


@pytest.mark.parametrize(
    "change",
    [
        {"priority": False},
        {"max_new_tokens": 0},
        {"arrival_ms": -1},
        {"prompt": [None]},
        {"tenant": ""},
        {"raw": "private"},
    ],
)
def test_malformed_trace(change):
    items = requests()
    items[0].update(change)
    with pytest.raises(ValueError):
        traces.describe(items)


def events():
    return {
        s: [
            [dict(id=i, start_ms=0, tokens_ms=[1, 2], output_hash=digest([1, 2])) for i in range(4)]
            for _ in range(5)
        ]
        for s in traces.SIDES
    }


def test_measured_throughput_and_slo():
    raw = events()
    result = traces.summarize(raw, config())["candidate"]
    assert result["requests_per_second"] == 2000 and result["tokens_per_second"] == 4000
    assert result["goodput_rps"] == 2000
    raw["candidate"][0][0]["tokens_ms"] = [1.1, 2]
    changed = traces.summarize(raw, config())["candidate"]
    assert changed["slo_hit_rate"] == 0.95 and changed["goodput_rps"] == 1900


@pytest.mark.parametrize(
    "change",
    [
        {"id": 1},
        {"tokens_ms": [1]},
        {"tokens_ms": [1, 1]},
        {"tokens_ms": [1, float("nan")]},
        {"start_ms": 2},
        {"output_hash": digest([1, 3])},
    ],
)
def test_bad_event(change):
    raw = events()
    raw["candidate"][0][0].update(change)
    with pytest.raises(ValueError):
        traces.summarize(raw, config())


def test_offline_integrity():
    report = json.loads((ROOT / "experiment.json").read_bytes())
    assert verify(ROOT)["signed_measurements"] > 0
    assert report["governance"]["rollback_invalidated"]
    assert report["governance"]["transfer"]["pending_revalidation"]
    p = report["run"]["measurements"][0]
    d = ROOT / str(p["job_id"])
    r = json.loads((d / "result.json").read_bytes())
    raw = json.loads((d / "timing.json").read_bytes())
    for k in ("goodput_rps", "ttft_p95_ms", "request_p95_ms", "tpot_p95_ms", "completed"):
        bad = deepcopy(r)
        bad["candidate_metrics"][k] += 1
        with pytest.raises(ValueError, match="summary mismatch"):
            traces.verify(raw, p["runtime"], bad)
    req = json.loads((d / "request.json").read_bytes())
    c = req["constraints"]["algorithm_validation_contract"]
    r["observed_runtime_hash"] = digest("replacement")
    with pytest.raises(ValueError, match="runtime not bound"):
        ae.aa.validate_report(c, digest(c), r)


def test_version_drift_is_blocked_before_import(db, tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    c = plan(db, hardware())["choices"][0]
    monkeypatch.setattr(upstream, "version", lambda name: "0.0.1")
    with pytest.raises(ValueError, match="version"):
        upstream.build_arguments(c, tmp_path)


def test_bound_streaming_driver_rejects_fallback():
    cfg = {**config(), "engine": "deepinfer", "version": "1", "backend": "muxi"}
    contract = dict(
        workload=dict(engine_config_hash=digest("baseline")),
        evolution=dict(runtime=cfg, unit={"unit_id": "node"}, implementation={"source_hash": digest("src")}),
    )

    class Stream:
        source_hash = digest("src")
        unit_id = "node"
        binary_hash = digest("kernel")
        executed_hash = binary_hash
        runtime_hash = digest(cfg)

        async def reset(self):
            self.kernel_calls = 0

        async def stream(self, i, tokens, n, priority, tenant):
            for _ in range(n):
                self.kernel_calls += 1
                yield int(np.argmax(np.bincount(tokens)))

        def close(self):
            self.closed = True

    ref = Stream()
    ref.runtime_hash = digest("baseline")
    handle = Stream()
    plugin = SimpleNamespace(
        engine_key="deepinfer",
        engine_version="1",
        backend="muxi",
        native_arguments=lambda cfg, path: cfg,
        install_kernel=lambda *args: handle,
    )
    asyncio.run(upstream.measure_bound_engine(contract, plugin, None, requests(), ref))
    assert handle.closed
    handle.executed_hash = digest("fallback")
    with pytest.raises(ValueError, match="bypassed"):
        asyncio.run(upstream.measure_bound_engine(contract, plugin, None, requests(), ref))


def test_preparation_and_worker_binding(db, tmp_path):
    from onnx import helper as oh, numpy_helper, TensorProto as T
    from scripts.prepare_runtime import prepare
    from app.services.semantic_graph import onnx_document

    g = oh.make_graph(
        [oh.make_node("MatMul", ["x", "w"], ["y"])],
        "decoder",
        [oh.make_tensor_value_info("x", T.FLOAT, [4, 8])],
        [oh.make_tensor_value_info("y", T.FLOAT, [4, 2])],
        [numpy_helper.from_array(np.ones((8, 2), np.float32), "w")],
    )
    raw = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)]).SerializeToString()
    model = tmp_path / "model.onnx"
    model.write_bytes(raw)
    dataset = tmp_path / "evaluation.json"
    dataset.write_text(json.dumps(dict(x=[[0] * 8] * 32, y=[0] * 32, requests=requests())))
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            dict(
                slo=config()["slo"],
                quality_policy=json.loads((ROOT / "experiment.json").read_text())["policy"],
            )
        )
    )
    h = models.Hardware(
        vendor=implementation.CPU_VENDOR, name="test", device_type="CPU", is_demo=False, status="online"
    )
    db.add(h)
    db.flush()
    project = models.Project(name="test", target_hardware_id=h.id)
    db.add(project)
    db.flush()
    args = SimpleNamespace(
        model=model,
        dataset=dataset,
        project=project.id,
        hardware=h.id,
        policy=policy,
        cpu_inputs=tmp_path / "inputs",
        out=tmp_path / "out",
        unit="auto",
        engine="auto",
        generator="native",
        require=[],
        reference=None,
        engine_config=None,
        probes=None,
        numeric_mode="numerical_equivalent",
        rounds=1,
        round_size=2,
    )
    prepare(args)
    assert json.loads((args.out / "graph.json").read_bytes()) == onnx_document(raw)
    assert len(list((args.cpu_inputs / str(project.id)).iterdir())) == 3
    call = json.loads((args.out / "create.json").read_bytes())
    assert "tenant" not in json.dumps(call)
    preview = ae.action(db, {**call, "action": "synthesize"}, scope=project.id, read_only=True)
    result = ae.action(db, call)
    assert result["plan"]["runtime_space"] == preview
    batch = ae.advance(db, project.id, result["run_id"], 0)
    assert len({x["runtime_hash"] for x in batch}) == 2
    c = json.loads(db.get(models.AlgorithmCandidate, batch[0]["candidate_id"]).contract_json)
    ae.verify_lineage(db, c)
    c["evolution"]["runtime"]["batch"] = 999
    with pytest.raises(ValueError, match="outside approved"):
        ae.verify_lineage(db, c)
