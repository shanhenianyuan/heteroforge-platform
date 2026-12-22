"""Constrained Runtime composition on top of engine profiles and registered inventory."""

from itertools import product
import json
import re
from .algorithm_atoms import _obj, _int, _hash
from .execution_atoms import digest
from .runtime_trace import workload, check_slo
from ..agent_kernel.implementation import CPU_VENDOR

REVISION = "runtime/1"
FAMILIES = {
    "请求调度": ["fcfs", "priority", "continuous"],
    "Prefill": ["full", "chunked", "pipeline_prefill"],
    "Decode": ["single", "dynamic_batch", "speculative"],
    "KV 管理": ["paged", "kv_fp8", "tiered", "prefix", "rolling_state"],
    "并行执行": ["tp", "ep", "pp", "dp"],
    "通信": ["all_reduce", "all_to_all", "p2p"],
    "执行图": ["graph_capture", "eager"],
    "硬件后端": ["nvidia", "ascend", "muxi", "mthreads", "native", "cpu"],
    "可观测": ["trace", "profiler", "slo"],
    "容错": ["restore", "retry"],
}
ALL = set(sum(FAMILIES.values(), []))
REQUIRES = {
    "tp": ["all_reduce"],
    "ep": ["all_to_all"],
    "pp": ["p2p"],
    "pipeline_prefill": ["pp"],
    "kv_fp8": ["paged"],
    "tiered": ["paged"],
    "restore": ["retry"],
    "dynamic_batch": ["continuous"],
}
COMMON = set(
    "fcfs continuous full chunked dynamic_batch paged prefix tp all_reduce pp p2p eager graph_capture trace slo".split()
)
CPU = set(
    "fcfs priority continuous full chunked single dynamic_batch rolling_state prefix eager trace slo profiler retry".split()
)
BUILTINS = {
    "cpu-linear": CPU,
    "vllm": COMMON | {"priority", "dp", "ep", "all_to_all", "kv_fp8"},
    "sglang": COMMON,
}
BACKENDS = set(FAMILIES["硬件后端"])
NATIVE = ALL - BACKENDS - {"rolling_state"}


def catalogue(key=None):
    allowed = BUILTINS.get(key, NATIVE)
    return dict(
        revision=REVISION,
        families=FAMILIES,
        requires=REQUIRES,
        lowering=key if key in BUILTINS else "vendor_contract",
        configurable=sorted(allowed),
        execution_verified=False,
    )


def profile_hash(db, key):
    if key == "cpu-linear":
        return digest(catalogue(key))
    from .model_intelligence import get_engine

    profile = get_engine(db, key)
    if not profile or profile["status"] not in {"catalogued", "active"}:
        raise ValueError("unknown or inactive engine profile")
    operators = sorted(profile["operators"], key=lambda op: op["key"])
    return digest([profile["key"], profile["profile"], profile["status"], profile["runtime"], operators])


def verify_profile(db, config):
    if config["revision"] != REVISION or config["profile_hash"] != profile_hash(db, config["engine"]):
        raise ValueError("runtime profile drift; replan")


def engine_args(key, parts, batch, chunk, tp, pp, dp):
    if key == "vllm":
        args = dict(
            max_num_seqs=batch,
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel="ep" in parts,
            enable_chunked_prefill="chunked" in parts,
            enable_prefix_caching="prefix" in parts,
            enforce_eager="eager" in parts,
            scheduling_policy="priority" if "priority" in parts else "fcfs",
        )
        if chunk:
            args["max_num_batched_tokens"] = max(batch, chunk)
        if "kv_fp8" in parts:
            args["kv_cache_dtype"] = "fp8"
        return args
    if key == "sglang":
        return dict(
            max_running_requests=batch,
            tp_size=tp,
            pp_size=pp,
            chunked_prefill_size=chunk or -1,
            schedule_policy="fcfs",
            disable_radix_cache="prefix" not in parts,
            disable_cuda_graph="eager" in parts,
        )
    return dict(batch=batch, chunk=chunk, tp=tp, pp=pp, dp=dp, components=sorted(parts))


def inventory(hw, unit):
    if hw.vendor == CPU_VENDOR:
        return {
            "cpu-linear": dict(
                version="1",
                backend="cpu",
                devices=1,
                components=sorted(CPU),
                max_batch=unit["workload"]["m"],
                max_context=8192,
                dtypes=["fp32"],
                families=["matmul"],
            )
        }
    return json.loads(hw.capabilities_json or "{}").get("runtime_engines", {})


def _validate(key, cap, hw):
    _obj(
        cap,
        ("backend", "devices", "components", "max_batch", "max_context", "version", "dtypes", "families"),
        ("draft_hash", "model_features", "adapter_version", "hooks"),
        "runtime inventory",
    )
    hooks = cap.get("hooks", [])
    if not isinstance(hooks, list) or any(
        not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hooks
    ):
        raise ValueError("invalid hook digests")
    _int(cap["devices"], 1, 4096, "device count")
    _int(cap["max_batch"], 1, 8192, "batch limit")
    _int(cap["max_context"], 1, 2**24, "context limit")
    for field in ("components", "families", "dtypes", "model_features"):
        a = cap.get(field, [])
        if not isinstance(a, list) or any(not isinstance(x, str) for x in a):
            raise ValueError("invalid " + field)
    if not isinstance(cap["version"], str) or not re.fullmatch(r"[0-9][A-Za-z0-9.+_-]{0,79}", cap["version"]):
        raise ValueError("installed version pin required")
    backend = cap["backend"]
    if (
        not isinstance(backend, str)
        or backend not in BACKENDS
        or (key == "cpu-linear") != (hw.vendor == CPU_VENDOR)
        or (backend == "cpu") != (hw.vendor == CPU_VENDOR)
    ):
        raise ValueError("wrong hardware backend")
    vendor = hw.vendor.lower()
    for names, b in [
        (("nvidia",), "nvidia"),
        (("huawei", "ascend", "昇腾", "华为"), "ascend"),
        (("muxi", "metax", "沐曦"), "muxi"),
        (("mthreads", "摩尔线程"), "mthreads"),
    ]:
        if any(n in vendor for n in names) and b != backend:
            raise ValueError("backend conflicts with vendor")
    if not set(cap["components"]) <= ALL - BACKENDS:
        raise ValueError("unknown runtime component")


def synthesize(db, hw, unit, graph, spec, mode, *, batch_limit=8192):
    _obj(spec, ("trace", "slo"), ("engine", "require", "repetitions", "prefer_graph"), "runtime")
    from .inference_search_space import SEED

    stats = workload(spec["trace"])
    check_slo(spec["slo"])
    reps = _int(spec.get("repetitions", 5), 5, 10, "runtime repetitions")
    prefer_graph = spec.get("prefer_graph", False)
    if type(prefer_graph) != bool:
        raise ValueError("invalid graph preference")
    requested = spec.get("require", [])
    if not isinstance(requested, list) or any(not isinstance(x, str) or x not in ALL for x in requested):
        raise ValueError("unknown component")
    required = set(requested)
    for _ in range(3):
        required.update(dep for p in list(required) for dep in REQUIRES.get(p, []))
    ops = {n["op_type"] for n in graph["nodes"]}
    features = {
        feature
        for feature, names in {
            "moe": {"MoE", "FusedMoE", "MixtureOfExperts"},
            "recurrent": {"GRU", "LSTM", "RNN", "GatedDeltaNet"},
            "sparse": {"SparseAttention", "BlockSparseAttention"},
            "multimodal": {"VisionEncoder", "ImageEmbedding", "AudioEncoder"},
        }.items()
        if ops & names
    }
    installed = inventory(hw, unit)
    target = spec.get("engine", "auto")
    if (
        not isinstance(installed, dict)
        or not 1 <= len(installed) <= 16
        or (target != "auto" and target not in installed)
    ):
        raise ValueError("registered runtime engine inventory required")
    from .hardware_contract import discover, runtime_check

    device = discover(hw)
    rejected = set()
    plans = {}
    blocked = {}
    w = unit["workload"]
    for key, cap in sorted(installed.items()):
        if target not in ("auto", key):
            continue
        try:
            _validate(key, cap, hw)
            if device and device.backend != cap["backend"]:
                raise ValueError("device capability backend mismatch")
            ph = profile_hash(db, key)
            if w["semantic_family"] not in cap["families"] or w["dtype"] not in cap["dtypes"]:
                raise ValueError("unregistered operator or dtype")
            if features - set(cap.get("model_features", [])):
                raise ValueError("unverified model features")
            if stats["max_context"] > cap["max_context"]:
                raise ValueError("context budget exceeded")
            if key == "cpu-linear" and (
                stats["span_ms"] > 2000
                or sum(r["prompt_tokens"] + r["output_tokens"] for r in spec["trace"]["rows"]) > 8192
            ):
                raise ValueError("CPU replay budget exceeded")
            allowed = set(cap["components"]) & BUILTINS.get(key, NATIVE)
            allowed.add(cap["backend"])
            if required - allowed:
                raise ValueError("unsupported: " + ",".join(sorted(required - allowed)))
            if "graph_capture" in required and "eager" in required:
                raise ValueError("graph modes conflict")
            if "ep" in required and "moe" not in features:
                raise ValueError("EP requires explicit MoE graph")
            if "kv_fp8" in required and mode != "approximate_allowed":
                raise ValueError("lossy KV requires model quality policy")
            if "speculative" in required:
                _hash(cap.get("draft_hash"), "draft_hash")
            cpu = key == "cpu-linear"
            limit = min(stats["count"], cap["max_batch"], batch_limit)
            batches = list(dict.fromkeys([limit, max(1, limit // 2), 1]))
            schedules = ["priority", "fcfs"] if stats["priorities"] > 1 else ["fcfs", "priority"]
            chunks = (
                [4, 0] if cpu else [*sorted(SEED["prefill"]["chunk_size"], key=lambda n: abs(n - 512)), 0]
            )
            if not cpu:
                batches = list(
                    dict.fromkeys([limit, *[b for b in reversed(SEED["decode"]["batch"]) if b <= limit]])
                )
            if stats["max_prompt"] < chunks[0]:
                chunks.reverse()
            # For sparse arrivals prefer latency over maximum queue depth.
            if stats["count"] > 1 and stats["span_ms"] / (stats["count"] - 1) >= spec["slo"]["ttft_ms"]:
                batches.reverse()
            caches = [True, False] if stats["prefix_repeats"] else [False, True]
            parallel = [
                (1, 1, 1),
                (2, 1, 1),
                (1, 2, 1),
                (1, 1, 2),
                (2, 2, 1),
                (2, 1, 2),
                (1, 2, 2),
                (2, 2, 2),
            ]
            recipes = []
            for (tp, pp, dp), graph_mode, prefix, chunk, sched, batch in product(
                parallel,
                (["graph_capture", "eager"] if prefer_graph else ["eager", "graph_capture"]),
                caches,
                chunks,
                schedules,
                batches,
            ):
                if tp * pp * dp > cap["devices"] or (chunk and chunk >= stats["max_prompt"]):
                    continue
                parts = {
                    sched,
                    graph_mode,
                    cap["backend"],
                    "trace",
                    "slo",
                    "chunked" if chunk else "full",
                    "rolling_state" if cpu else "paged",
                }
                if not cpu or batch > 1:
                    parts.update(["continuous", "dynamic_batch"])
                else:
                    parts.add("single")
                if prefix:
                    parts.add("prefix")
                if tp > 1:
                    parts.update(["tp", "all_reduce"])
                if pp > 1:
                    parts.update(["pp", "p2p"])
                if dp > 1:
                    parts.add("dp")
                if "ep" in required and tp * dp < 2:
                    continue
                if "pipeline_prefill" in required and pp < 2:
                    continue
                if cpu:
                    parts.update(["profiler", "retry"])
                parts.update(
                    required
                    & {
                        "ep",
                        "kv_fp8",
                        "speculative",
                        "tiered",
                        "pipeline_prefill",
                        "restore",
                        "retry",
                        "profiler",
                    }
                )
                if "ep" in parts:
                    parts.add("all_to_all")
                if not required <= parts <= allowed:
                    continue
                issues = runtime_check(device, parts, tp * pp * dp, w["dtype"])
                if issues:
                    rejected.update(key + "/" + s for s in issues)
                    continue
                recipes.append(
                    dict(
                        engine=key,
                        backend=cap["backend"],
                        version=cap["version"],
                        profile_hash=ph,
                        inventory_hash=digest(cap),
                        components=sorted(parts),
                        batch=batch,
                        chunk=chunk,
                        tp=tp,
                        pp=pp,
                        dp=dp,
                        args=engine_args(key, parts, batch, chunk, tp, pp, dp),
                        draft_hash=cap.get("draft_hash") if "speculative" in parts else None,
                    )
                )
            if not recipes:
                raise ValueError(
                    "no legal combination within component and device limits " + ",".join(sorted(rejected))
                )
            # Preserve exploration across parallel layouts before increasing local density.
            groups = {}
            for r in recipes:
                groups.setdefault((r["tp"], r["pp"], r["dp"], "eager" in r["components"]), []).append(r)
            plans[key] = [
                g[i] for i in range(max(map(len, groups.values()))) for g in groups.values() if i < len(g)
            ]
        except ValueError as exc:
            blocked[key] = str(exc)
    if not plans:
        raise ValueError("no feasible runtime: " + str(blocked))
    choices = [group[i] for i in range(32) for group in plans.values() if i < len(group)][:32]
    return dict(
        revision=REVISION,
        workload=stats,
        features=sorted(features),
        trace=spec["trace"],
        slo=spec["slo"],
        repetitions=reps,
        choices=choices,
        blocked=blocked,
        hardware_filter={
            "excluded": sorted(rejected),
            "capability_hash": digest(device.model_dump()) if device else None,
            "requires_probe": device is None,
        },
        execution_verified=False,
    )


def materialize(space, recipe):
    return {
        **recipe,
        **({"plugins": space["plugins"]} if "plugins" in space else {}),
        **{k: space[k] for k in ("revision", "trace", "slo", "repetitions")},
    }
