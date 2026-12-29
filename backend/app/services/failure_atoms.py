"""Project-local negative evidence. No source code, prompts, exception text or credentials."""

import json, math, re
from collections import defaultdict
from ..models import FailureObservation as Event, Hardware
from .execution_atoms import digest, dump

RULES = {
    "oom": (
        "显存可行性",
        "在同一并发和上下文下测量峰值与可用字节，逐档降低批量或分块，复测边界。",
    ),
    "compile": (
        "编译约束",
        "核对目标架构、SDK、类型、API 和指令集，用相同编译选项最小化复现。",
    ),
    "numerical": (
        "数值语义",
        "对齐参考输出、精度和累加顺序，先复测失败 Shape 与边界值。",
    ),
    "regression": (
        "性能退化",
        "固定设备与请求轨迹做交替测量，复核尾延迟、吞吐和达标率。",
    ),
    "deadlock": (
        "集合通信顺序",
        "比对各 Rank 的集合通信序号、参与组和屏障顺序，在隔离环境复现。",
    ),
    "graph": ("执行图依赖", "核对图键、分配代际和状态布局，失效旧图后重新捕获并复测。"),
    "cold_start": (
        "冷启动依赖",
        "在空进程重建权重、模块和通信器，与同版本热启动对照，排查隐式依赖。",
    ),
}
FIELDS = {
    "oom": {"requested_bytes", "free_bytes", "peak_bytes"},
    "compile": {"api", "instruction", "dtype", "compiler_code"},
    "numerical": {"max_abs_error", "max_rel_error", "atol", "rtol", "nonfinite"},
    "regression": {
        "regression_pct",
        "ratio",
        "baseline_p95_ms",
        "candidate_p95_ms",
        "throughput_ratio",
        "slo_delta",
    },
    "deadlock": {"rank", "sequence", "expected_op", "actual_op", "world"},
    "graph": {"old_graph", "new_graph", "allocation_epoch"},
    "cold_start": {"component", "dependency"},
}


class ExperimentFailure(RuntimeError):
    """Optional device-adapter diagnostic. Use fixed codes, never user text."""

    def __init__(self, kind, **facts):
        if kind not in RULES:
            raise ValueError("unknown failure category")
        self.kind = kind
        self.facts = clean(kind, facts)
        super().__init__(kind)


def clean(kind, values):
    facts = {}
    for k in FIELDS[kind]:
        v = values.get(k)
        if type(v) in (int, float) and -1 <= v <= 1e30 and math.isfinite(v):
            facts[k] = v
        elif k == "nonfinite" and type(v) == bool:
            facts[k] = v
        elif (
            k
            in {
                "api",
                "instruction",
                "dtype",
                "compiler_code",
                "expected_op",
                "actual_op",
                "old_graph",
                "new_graph",
                "component",
                "dependency",
            }
            and isinstance(v, str)
            and re.fullmatch(r"[a-zA-Z0-9_.:+-]{1,80}", v)
            and not v.lower().startswith(("sk-", "bearer", "token"))
        ):
            facts[k] = v
    return facts


def classify(exc, phase):
    if isinstance(exc, ExperimentFailure):
        return exc.kind, exc.facts, "adapter"
    msg = str(exc)[:2048].lower()
    if type(exc).__name__ == "OutOfMemoryError" or re.search(
        r"(cuda|npu|gpu|device|hbm|maca|hip).{0,30}out of memory|cuda_error_out_of_memory|显存不足",
        msg,
    ):
        return "oom", {}, "signature"
    if re.search(
        r"(collective|nccl|hccl|mccl|allreduce).{0,48}deadlock|集合通信死锁", msg
    ):
        return "deadlock", {}, "signature"
    if any(
        x in msg
        for x in (
            "stale compute plan",
            "stale graph",
            "invalid graph executable",
            "graph invalidated",
            "graph capture failed",
        )
    ):
        return "graph", {}, "signature"
    if any(
        x in msg
        for x in (
            "invalid decode logits",
            "numerical mismatch",
            "correctness evidence contains nan",
            "greedy output drift",
            "numerical tolerance exceeded",
            "observed numeric error exceeds declared tolerance",
        )
    ):
        return "numerical", {}, "signature"
    if phase == "compile_kernel" and any(
        x in msg
        for x in (
            "compile failed",
            "compilation failed",
            "unsupported instruction",
            "unknown type",
            "undefined reference",
            "undeclared identifier",
            "compiler error",
        )
    ):
        return "compile", {}, "signature"
    if phase == "load" and not isinstance(exc, TimeoutError):
        return "cold_start", {}, "phase"
    return None


def device(hw):
    return dict(
        id=hw.id,
        vendor=hw.vendor,
        architecture=hw.architecture,
        sdk=hw.sdk_name,
        version=hw.sdk_version,
        driver=hw.driver_version,
        memory_gb=hw.memory_gb,
        capability=digest(hw.capabilities_json),
    )


def lab_context(spec, hw):
    w = spec["search"]["workload"]
    space = spec["runtime_space"]
    return dict(
        origin="hub",
        hardware=device(hw),
        model=w["model_artifact_hash"],
        shape={
            k: v
            for k, v in w.items()
            if k in {"m", "n", "k", "context_tokens", "batch"} and type(v) == int
        },
        workload=digest(w),
        trace=digest(space["trace"]),
        slo=space["slo"],
        unit=digest(spec["unit"]),
    )


def scope_for(context, choice):
    r = choice["recipe"]
    return dict(
        **context,
        option=digest(choice),
        engine=r["engine"],
        engine_version=r.get("version","1"),
        batch=r["batch"],
        tile=choice.get("tile"),
        chunk=r["chunk"],
        parallel=[r[x] for x in ("tp", "pp", "dp")],
    )


def record(db, pid, source, context, signal, evidence, phase):
    if not signal:
        return
    kind, facts, basis = signal
    scope = digest(context)
    payload = dump(
        dict(
            context=context,
            facts=clean(kind, facts) if kind != "pass" else {},
            basis=basis,
            evidence=evidence,
            phase=phase,
        )
    )
    checksum = digest([pid, source, scope, kind, payload])
    if (
        kind == "pass"
        and not db.query(Event.id).filter_by(project_id=pid, scope=scope).first()
    ):
        return
    previous = db.query(Event).filter_by(project_id=pid, source=source).first()
    if previous:
        if previous.checksum != checksum:
            raise ValueError("conflicting experiment receipt")
        return
    db.add(
        Event(
            project_id=pid,
            source=source,
            scope=scope,
            kind=kind,
            payload=payload,
            checksum=checksum,
        )
    )
    db.flush()


def lab_result(db, pid, hid, ticket, spec, choice, report, signal, phase, warm):
    hw = db.get(Hardware, spec["search"]["hardware_id"])
    if not hw or hw.is_demo:
        return
    if report:
        if report.get("rejection") in {"kernel_numerics", "greedy_output_drift"}:
            k = report.get("dense_feedback", {}).get("layers", {}).get("kernel", {})
            signal = (
                "numerical",
                k,
                "probe" if report["rejection"] == "kernel_numerics" else "output",
            )
        elif report.get("metrics"):
            a, b = [report["metrics"][s] for s in ("baseline", "candidate")]
            ratio = b["request_p95_ms"] / max(a["request_p95_ms"], 1e-12)
            rate = b["requests_per_second"] / max(a["requests_per_second"], 1e-12)
            delta = b["slo_hit_rate"] - a["slo_hit_rate"]
            if ratio > 1.05 or rate < 0.95 or delta < 0:
                signal = (
                    "regression",
                    dict(
                        ratio=ratio,
                        baseline_p95_ms=a["request_p95_ms"],
                        candidate_p95_ms=b["request_p95_ms"],
                        throughput_ratio=rate,
                        slo_delta=delta,
                    ),
                    "paired",
                )
            elif report.get("eligible"):
                signal = ("pass", {}, "warm_pass" if warm else "cold_pass")
    if not signal:
        return
    ctx = scope_for(lab_context(spec, hw), choice)
    record(db, pid, f"hub:{hid}:{ticket}", ctx, signal, digest(report or signal), phase)


def hardware_result(db, job, error=None, result=None):
    hw = db.get(Hardware, job.hardware_id)
    if not hw or hw.is_demo:
        return
    signal = classify(error, job.operation) if error else None
    if result and result.get("status") in ("completed", "passed"):
        signal = ("pass", {}, "worker_pass")
        if (
            job.operation == "benchmark_kernel"
            and isinstance(result.get("performance_regression"), dict)
            and result["performance_regression"].get("gate_status")
            in ("failed", "regression")
        ):
            signal = (
                "regression",
                dict(
                    regression_pct=result["performance_regression"].get(
                        "regression_pct"
                    )
                ),
                "worker_gate",
            )
    if not signal:
        return
    try:
        req = json.loads(job.request_json)
    except (ValueError, TypeError):
        return
    if not isinstance(req, dict):
        return
    ctx = dict(
        origin="worker",
        hardware=device(hw),
        operation=job.operation,
        request=job.request_sha256,
    )
    for name in (
        "workload_hash",
        "source_hash",
        "test_manifest_hash",
        "reference_hash",
    ):
        v = req.get(name)
        if isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v):
            ctx[name] = v
    if job.operation == "benchmark_kernel" and result:
        gate = result.get("performance_regression", {})
        if not isinstance(gate, dict) or gate.get("gate_status") not in {
            "passed",
            "failed",
            "regression",
        }:
            return
        ctx["baseline_id"] = gate.get("baseline_id")
    evidence = (
        result["worker_attestation"]["evidence_sha256"]
        if result
        else digest([job.request_sha256, signal])
    )
    record(
        db,
        job.project_id,
        f"job:{job.id}:{job.attempts}",
        ctx,
        signal,
        evidence,
        job.operation,
    )


def library(db, pid, scopes=None, limit=100):
    groups = defaultdict(list)
    q = db.query(Event).filter_by(project_id=pid)
    if scopes is not None:
        q = q.filter(Event.scope.in_(scopes))
    for e in q.order_by(Event.id.desc()).limit(2000):
        if digest([pid, e.source, e.scope, e.kind, e.payload]) != e.checksum:
            continue
        groups[e.scope].append((e, json.loads(e.payload)))
    atoms = []
    for scope, events in groups.items():
        for kind in dict.fromkeys(e.kind for e, _ in events if e.kind in RULES):
            hits = [(e, p) for e, p in events if e.kind == kind]
            latest, p = hits[0]
            passes = [
                e
                for e, v in events
                if e.kind == "pass"
                and (kind != "cold_start" or v["basis"] != "warm_pass")
            ]
            last = max((e.id for e in passes), default=0)
            active = [e for e, _ in hits if e.id > last]
            independent = len({e.source.split(":")[1] for e in active})
            status = (
                "counterexample"
                if not active
                else "repeated"
                if independent >= 2
                else "observed"
            )
            atoms.append(
                dict(
                    atom=digest([scope, kind]),
                    scope=scope,
                    kind=kind,
                    title=RULES[kind][0],
                    advice=RULES[kind][1],
                    status=status,
                    occurrences=len(hits),
                    independent=independent,
                    latest=latest.source,
                    last_pass=passes[0].source if passes else None,
                    created=latest.created_at.isoformat(),
                    **p,
                )
            )
    return sorted(atoms, key=lambda a: a["created"], reverse=True)[:limit]
