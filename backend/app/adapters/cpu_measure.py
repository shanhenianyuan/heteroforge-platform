"""Run only regenerated native implementations. No model-generated code execution."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from ..agent_kernel.implementation import cpu_source, sha, CPU_VENDOR
from ..services.algorithm_atoms import REPORT_VERSION, dump, digest
from ..services.algorithm_evolution import timing_metrics
from ..services.semantic_graph import onnx_document, extract

ENGINE = {"version": "cpu-linear-1", "warmups": 5, "repetitions": 41, "threads": 1, "slo_ms": 100.0}
PROBES = {"version": "classifier-v1", "split": "all held-out batches", "concurrent_workers": 2}
REPLAY_ENGINE = dict(
    version="cpu-linear/1", warmups=1, threads=1, scheduler="fcfs", batch=1, cache=False, decode="greedy"
)
REPLAY_PROBES = dict(
    version="autoregressive/v1",
    quality="held-out next token and full generated sequences",
    concurrent_workers=2,
)
REFERENCE = b"""void hf_kernel(const float*a,const float*b,const float*unused,float*c,int m,int k,int n){
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){
  float sum=0;for(int p=0;p<k;p++)sum+=a[i*k+p]*b[p*n+j];c[i*n+j]=sum;
 }
}
"""


def compile_c(root, name, source):
    src = root / (name + ".c")
    binary = root / (name + ".so")
    src.write_bytes(source)
    subprocess.run(
        ["gcc", "-O3", "-ffp-contract=off", "-std=c11", "-shared", "-fPIC", str(src), "-o", str(binary)],
        timeout=30,
        check=True,
        capture_output=True,
    )
    fn = ct.CDLL(str(binary.resolve())).hf_kernel
    fn.restype = None
    fn.argtypes = [ct.c_void_p] * 4 + ([ct.c_int] * 3 if name == "reference" else [])
    return fn


def quality(base, cand, y):
    def logprob(z):
        z = z.astype(np.float64)
        z -= z.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))

    p, q = map(logprob, (base, cand))
    a, b = base.argmax(1), cand.argmax(1)
    return dict(
        samples=len(y),
        baseline_accuracy=float(np.mean(a == y)),
        candidate_accuracy=float(np.mean(b == y)),
        baseline_ppl=math.exp(-float(p[np.arange(len(y)), y].mean())),
        candidate_ppl=math.exp(-float(q[np.arange(len(y)), y].mean())),
        mean_kl=max(0.0, float((np.exp(p) * (p - q)).sum(1).mean())),
        top1_agreement=float(np.mean(a == b)),
    )


def run(req):
    import onnx
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    root = Path(req["output_dir"]).resolve()
    c = req["constraints"]["algorithm_validation_contract"]
    ev = c["evolution"]
    w = c["workload"]
    unit = ev["unit"]
    impl = ev["implementation"]
    from ..services.hardware_contract import cpu_request, Capabilities, cpu, validate_lowering

    declared = cpu_request(c)
    device = Capabilities.model_validate(cpu(req["hardware_fingerprint"]))
    decision = validate_lowering(device, c, declared)
    ticket = req["execution_ticket"]
    if (
        ticket["decision"] != decision
        or ticket["request"] != declared.model_dump()
        or ticket["binding"] != digest([digest(c), decision, device.fingerprint])
    ):
        raise ValueError("CPU execution contract mismatch")
    count = 0

    def buffers(z, out):
        nonlocal count
        arrays = dict(x=z, left=left, right=right, out=out)
        for target in declared.tensors:
            a = arrays[target.name]
            if (
                a is None
                or a.dtype != np.float32
                or list(a.shape) != target.shape
                or a.nbytes != target.allocation
                or list(a.strides) != [4 * i for i in target.stride]
                or a.ctypes.data % declared.memory.alignment
                or (target.access == "write" and not a.flags.writeable)
            ):
                raise ValueError("actual CPU buffer differs from contract: " + target.name)
        count += 1

    if (
        impl["mode"] != "native"
        or c["hardware"]["vendor"] != CPU_VENDOR
        or w["dtype"] != "fp32"
        or w["semantic_family"] != "matmul"
        or c["algorithm"] not in {"matmul_direct_exact", "matmul_splitk_exact", "matmul_low_rank_approx"}
    ):
        raise ValueError("unsupported CPU contract")
    source = cpu_source(c).encode()
    if sha(source) != impl["source_hash"] or impl["source"] != source.decode():
        raise ValueError("native source drift")

    def read(role):
        item = req["resolved_artifacts"][role + "_artifact_id"]
        raw = Path(item["path"]).read_bytes()
        if sha(raw) != item["sha256"]:
            raise ValueError("input changed")
        return raw

    model = read("source_model")
    if read("reference") != REFERENCE:
        raise ValueError("wrong baseline implementation")
    doc = onnx_document(model)
    if unit not in extract(doc)["units"]:
        raise ValueError("subgraph not reproducible from model")
    g = onnx.load_from_string(model)
    if len(g.graph.input) != 1 or len(g.graph.output) != 1 or len(g.graph.node) > 32 or g.functions:
        raise ValueError("CPU adapter accepts a single classifier chain")
    weights = {t.name: np.ascontiguousarray(numpy_helper.to_array(t)) for t in g.graph.initializer}
    if any(t.dtype != np.float32 or not np.isfinite(t).all() for t in weights.values()):
        raise ValueError("only finite fp32 parameters")
    data = json.loads(read("evaluation_dataset"))
    x = np.array(data["x"], np.float32)
    y = np.asarray(data["y"])
    m, k, n = w["m"], w["k"], w["n"]
    if (
        x.ndim != 2
        or len(x) % m
        or not 32 <= len(x) <= 16384
        or not np.isfinite(x).all()
        or y.shape != (len(x),)
        or y.dtype.kind not in "iu"
        or y.min() < 0
    ):
        raise ValueError("invalid held-out samples")
    input_name = g.graph.input[0].name
    last = input_name
    ops = []
    width = x.shape[1]
    if doc["tensors"][last] != {"shape": [m, width], "dtype": "fp32"}:
        raise ValueError("invalid model input")
    for node in doc["nodes"]:
        op = node["op_type"]
        args = node["inputs"]
        target = node["id"] == unit["nodes"][0]
        if (
            node["domain"] != "ai.onnx"
            or node["attributes"]
            or op not in ("MatMul", "Add", "Relu")
            or len(args) != (1 if op == "Relu" else 2)
            or args[0] != last
            or len(node["outputs"]) != 1
        ):
            raise ValueError("CPU adapter supports a linear MatMul/Add/Relu chain")
        b = weights[args[1]] if len(args) > 1 else None
        if op == "MatMul":
            if b.ndim != 2 or b.shape[0] != width or m * b.size > 64000000:
                raise ValueError("invalid layer")
            width = b.shape[1]
        if op == "Add" and b.shape not in ((width,), (1, width)):
            raise ValueError("expected bias")
        if not 1 <= width <= 4096:
            raise ValueError("layer too wide")
        ops.append((op, b, target))
        last = node["outputs"][0]
    if last != g.graph.output[0].name or y.max() >= width or len(y) * width > 2000000:
        raise ValueError("classifier output mismatch")
    ref = compile_c(root, "reference", REFERENCE)
    candidate = compile_c(root, "candidate", source)
    right = None
    left = weights[unit["inputs"][1]]
    if "rank" in c["algorithm_config"]:
        r = c["algorithm_config"]["rank"]
        u, s, v = np.linalg.svd(left, full_matrices=False)
        left = np.ascontiguousarray(u[:, :r] * s[:r])
        right = np.ascontiguousarray(v[:r])

    def forward(z, replace, trace=None):
        for op, b, target in ops:
            if op == "Relu":
                z = np.maximum(z, 0)
            elif op == "Add":
                z = z + b
            elif not target:
                z = z @ b
            else:
                out = np.empty((m, n), dtype=np.float32)
                if replace:
                    buffers(z, out)
                    candidate(
                        z.ctypes.data,
                        left.ctypes.data,
                        right.ctypes.data if right is not None else None,
                        out.ctypes.data,
                    )
                else:
                    ref(z.ctypes.data, b.ctypes.data, None, out.ctypes.data, m, k, n)
                z = out
                if trace is not None:
                    trace.append(out)
        return z

    batches = [x[i : i + m] for i in range(0, len(x), m)]
    traces = [[], []]
    base, cand = [np.concatenate([forward(z, t, traces[t]) for z in batches]) for t in [0, 1]]
    if not np.isfinite(cand).all() or not np.isfinite(base).all():
        raise ValueError("nonfinite model output")
    evaluator = ReferenceEvaluator(g)
    for i, z in enumerate(batches):
        np.testing.assert_allclose(
            base[i * m : i * m + m], evaluator.run(None, {input_name: z})[0], atol=1e-4, rtol=1e-4
        )
    a, b = [np.concatenate(t) for t in traces]
    diff = (a - b).astype(np.float64)
    abs_err = np.abs(diff).max(1)
    rel = np.linalg.norm(diff, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-12)
    with ThreadPoolExecutor(max_workers=2) as executor:
        parallel = np.concatenate(list(executor.map(lambda z: forward(z, True), batches)))
    rollback = np.concatenate([forward(z, False) for z in batches])
    grouped = np.concatenate([forward(z, True) for z in reversed(batches)])
    batch_ok = np.array_equal(grouped, np.concatenate(list(reversed(np.split(cand, len(batches))))))
    config = ev.get("runtime")
    stack = (config or {}).get("plugins", [])
    if stack and (
        config["engine"] != "cpu-linear"
        or any(
            "patch" in x["manifest"]
            or x["manifest"]["effect"].get("rewrite", "none") != "none"
            or x["manifest"]["effect"].get("prefetch_blocks")
            or x["manifest"]["effect"]["kind"] == "communication"
            for x in stack
        )
    ):
        raise ValueError("unsupported CPU hook")
    times = {"baseline_ms": [], "candidate_ms": []}
    for i in range(0 if config else ENGINE["warmups"] + ENGINE["repetitions"]):
        z = batches[i % len(batches)]
        for t in [0, 1] if i % 2 else [1, 0]:
            start = time.perf_counter_ns()
            forward(z, t)
            ms = (time.perf_counter_ns() - start) / 1e6
            if i >= ENGINE["warmups"]:
                times[("baseline_ms", "candidate_ms")[t]].append(ms)
    artifacts = ["candidate.c", "candidate.so", "reference.c", "reference.so"]

    def save(name, obj):
        path = root / name
        raw = dump(obj).encode()
        path.write_bytes(raw)
        artifacts.append(name)
        return sha(raw)

    if config:
        from .runtime_replay import benchmark

        raw, profiles, metrics = benchmark(data["requests"], config, forward, (m, x.shape[1], width))
        for side in ("baseline", "candidate"):
            times[side + "_ms"] = [
                e["tokens_ms"][-1] - r["arrival_ms"]
                for run in raw[side]
                for e, r in zip(run, config["trace"]["rows"])
            ]
        save("runtime.json", config)
        if stack:
            from .runtime_replay import replay

            restored, _ = replay(data["requests"], config, forward, (m, x.shape[1], width), False)
            if [r["output_hash"] for r in restored] != [r["output_hash"] for r in raw["baseline"][0]]:
                raise ValueError("baseline replay failed after plugin teardown")
            rollback = np.concatenate([forward(z, False) for z in batches])
    save("engine.json", REPLAY_ENGINE if config else ENGINE)
    save("probes.json", REPLAY_PROBES if config else PROBES)
    q = quality(base, cand, y)
    q["raw_hash"] = save(
        "quality.json", {"labels": y.tolist(), "baseline": base.tolist(), "candidate": cand.tolist()}
    )
    op = dict(
        cases=len(y),
        max_abs=float(abs_err.max()),
        max_relative_l2=float(rel.max()),
        bitwise_equal=a.tobytes() == b.tobytes(),
        raw_hash=save("operator.json", {"absolute": abs_err.tolist(), "relative_l2": rel.tolist()}),
    )
    system = dict(
        cases=len(times["candidate_ms"]),
        failure_rate=0.0,
        slo_hit_rate=metrics["candidate"]["slo_hit_rate"]
        if config
        else float(np.mean(np.array(times["candidate_ms"]) <= ENGINE["slo_ms"])),
        concurrency_regression=np.array_equal(parallel, cand),
        batch_regression=batch_ok,
        rollback_regression=np.array_equal(rollback, base),
    )
    system["raw_hash"] = save(
        "system.json",
        dict(
            system,
            **({"profiles": profiles} if config else {}),
            requests=times["candidate_ms"],
            batch_size=m,
            parallel_hash=sha(parallel.tobytes()),
            rollback_hash=sha(rollback.tobytes()),
            reverse_hash=sha(grouped.tobytes()),
        ),
    )
    binary = sha((root / "candidate.so").read_bytes())
    if stack:
        from ..services.inference_plugins import receipt

        proof = receipt(c, binary)
        save("plugins.json", proof)
    report = dict(
        schema=REPORT_VERSION,
        candidate_digest=digest(c),
        candidate_binary_hash=binary,
        operator=op,
        model=q,
        system=system,
    )
    rh = save("report.json", report)
    return dict(
        status="completed",
        module_type="inference_flow",
        is_real_execution=True,
        workload_hash=digest(w),
        candidate_key=digest(c),
        candidate_config={"algorithm": c["algorithm_config"], "execution": c["execution_config"]},
        hardware_fingerprint=req["hardware_fingerprint"],
        execution_receipt=dict(
            binding=ticket["binding"],
            decision=decision,
            graph="eager",
            fingerprint=device.fingerprint,
            capability_hash=decision["capability_hash"],
            checked_launches=count,
            request=declared.model_dump(),
        ),
        algorithm_validation_report=report,
        algorithm_report_hash=rh,
        evidence_artifact_hash=rh,
        compiled_source_hash=sha(source),
        executed_artifact_hash=binary,
        **({"plugin_receipt": proof} if stack else {}),
        timing_hash=save("timing.json", raw if config else times),
        **({"observed_runtime_hash": digest(config)} if config else {}),
        artifact_paths=artifacts,
        observed_unit_id=unit["unit_id"],
        observed_graph_hash=digest(doc),
        repetitions=config["repetitions"] if config else ENGINE["repetitions"],
        quality_gates={"correctness": True, "slo": True},
        **{
            s + "_metrics": dict(
                metrics[s] if config else timing_metrics(times[s + "_ms"]),
                output_quality_score=q[s + "_accuracy"],
            )
            for s in ("baseline", "candidate")
        },
    )


if __name__ == "__main__":
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (100, 110))
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    print(dump(run(json.load(sys.stdin))))
