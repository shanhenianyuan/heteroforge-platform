"""Local diagnostics only. No experimental result grants deployment authority."""

from statistics import median
from .kernel_rsi_metrics import abba

LAYERS = ("kernel", "operators", "model", "engine", "service")


def empty():
    return dict(
        version="dense/1",
        promotion_authorized=False,
        layers={k: {} for k in LAYERS},
        next_action="collect",
    )


def worker(prior, stages):
    from .kernel_rsi import diagnosis

    d = empty()
    k = d["layers"]["kernel"]
    if "run_kernel" in prior:
        r = prior["run_kernel"]
        k.update(
            {
                name: r[name]
                for name in (
                    "max_abs_error",
                    "max_rel_error",
                    "tested_cases",
                    "executed_artifact_hash",
                )
            }
        )
    if "capture_profile" in prior:
        profile = prior["capture_profile"]
        k["profile"] = diagnosis(profile)
        if "dense_v1" in profile["profile_summary"]:
            try:
                pairs, reference = device_pairs(profile)
                for layer, metrics in pairs.items():
                    d["layers"][layer].update(metrics)
                d["baseline_hash"] = reference
            except (ValueError, KeyError, TypeError, OverflowError):
                d["pair_error"] = "invalid_device_pairs"
    if "benchmark_kernel" in prior:
        k["p95_us"] = prior["benchmark_kernel"]["metrics"]["p95_us"]
    failed = next((x for x in stages if x["status"] != "passed"), None)
    d["next_action"] = (
        "review_signed_kernel"
        if not failed
        else "collect_" + failed["operation"]
        if failed.get("reason") == "missing job ID"
        else "inspect_" + failed["operation"]
    )
    d["directions"] = k.get("profile", {}).get("hypothesis_directions", [])
    return d


def pair(a, b):
    return dict(
        baseline=a, candidate=b, change_pct=round((b / a - 1) * 100, 3) if a else None
    )


def local(lab):
    """Active immutable CPU slot. Timings are independent of service repetitions."""
    import numpy as np
    from time import perf_counter_ns

    lab.guard()
    d = empty()
    layers = d["layers"]
    k = layers["kernel"]
    d["source"] = "resident_cpu"
    d["next_action"] = "repair_numerics"
    args = (lab.pool.ctypes.data, lab.weights.ctypes.data, None, lab.out.ctypes.data)

    def ref():
        lab.ref(*args, *lab.shape)

    def cand():
        lab.graph[1](*args)

    def combined(fn):
        fn()
        np.add(lab.out, lab.bias, out=lab.out)

    def clock(fn):
        t = perf_counter_ns()
        fn()
        return max(1, perf_counter_ns() - t) / 1000

    rng = np.random.default_rng(32)
    k.update(
        max_abs_error=0.0,
        max_rel_error=0.0,
        cases=0,
        atol=1e-5,
        rtol=1e-4,
        passed=False,
    )
    for case in range(3):
        lab.pool.fill(0)
        if case == 1:
            lab.pool[:, :: lab.shape[2]] = 1
        if case == 2:
            lab.pool[:] = rng.uniform(-1, 1, lab.pool.shape)
        lab.out.fill(np.nan)
        ref()
        a = lab.out.astype(float)
        lab.out.fill(np.nan)
        cand()
        b = lab.out.astype(float)
        k["cases"] += 1
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            k["nonfinite"] = True
            return d
        err = np.abs(a - b)
        k["max_abs_error"] = max(k["max_abs_error"], float(err.max()))
        k["max_rel_error"] = max(
            k["max_rel_error"], float((err / np.maximum(np.abs(a), 1e-8)).max())
        )
        if not np.all(err <= k["atol"] + k["rtol"] * np.abs(a)):
            return d
    k["passed"] = True
    for layer, f, g in (
        (k, ref, cand),
        (layers["operators"], lambda: combined(ref), lambda: combined(cand)),
    ):
        blocks = [[clock(fn) for fn in (f, g, g, f)] for _ in range(5)]
        layer["abba"] = abba(blocks)
        layer["median_us"] = pair(
            median(t[i] for t in blocks for i in (0, 3)),
            median(t[i] for t in blocks for i in (1, 2)),
        )
    layers["operators"].update(
        chain="matmul+bias",
        intermediate_read_bytes=lab.out.nbytes,
        intermediate_write_bytes=lab.out.nbytes,
        fused=False,
    )
    layers["model"].update(
        linear_layer_us=layers["operators"]["median_us"],
        resident_tensor_bytes=sum(
            x.nbytes for x in (lab.weights, lab.bias, lab.pool, lab.out)
        ),
    )
    d["next_action"] = "profile_engine"
    return d


def finish(d, measured):
    a, b = measured["baseline"], measured["candidate"]
    layers = d["layers"]
    for name in (
        "ttft_p95_ms",
        "tpot_p95_ms",
        "request_p95_ms",
        "goodput_rps",
        "slo_hit_rate",
        "requests_per_second",
    ):
        layers["service"][name] = pair(a[name], b[name])
    layers["engine"]["queue_p95_ms"] = pair(a["queue_p95_ms"], b["queue_p95_ms"])
    if b["goodput_rps"] < a["goodput_rps"]:
        d["next_action"] = "recover_goodput"
    elif (
        b["request_p95_ms"] < a["request_p95_ms"]
        and b["slo_hit_rate"] >= a["slo_hit_rate"]
    ):
        d["next_action"] = "verify_cold"
    elif b["queue_p95_ms"] > a["queue_p95_ms"]:
        d["next_action"] = "revise_batch"
    elif b["ttft_p95_ms"] > a["ttft_p95_ms"]:
        d["next_action"] = "revise_prefill"
    else:
        d["next_action"] = "revise_kernel"


def device_pairs(profile):
    """Optional signed aggregate pairs, all derived from the same profile export."""
    schema = {
        "kernel": ("useful_bytes", "transferred_bytes", "kernel_us"),
        "operators": (
            "chain_us",
            "intermediate_read_bytes",
            "intermediate_write_bytes",
        ),
        "model": ("layer_us", "state_bytes", "communication_wait_us"),
        "engine": (
            "scheduled_slots",
            "available_slots",
            "cache_hits",
            "cache_lookups",
            "execution_gap_us",
        ),
    }
    payload = profile["profile_summary"]["dense_v1"]
    if (
        payload["workload_hash"] != profile["workload_hash"]
        or payload["candidate_hash"] != profile["executed_artifact_hash"]
    ):
        raise ValueError("profile binding")
    reference = payload["baseline_hash"]
    if (
        not isinstance(reference, str)
        or len(reference) != 64
        or any(c not in "0123456789abcdef" for c in reference)
    ):
        raise ValueError("baseline identity")
    out = {}
    for layer, fields in schema.items():
        if layer not in payload:
            continue
        frames = payload[layer]
        values = {}
        for field in fields:
            if field not in frames:
                continue
            ab = frames[field]
            if (
                not isinstance(ab, list)
                or len(ab) != 2
                or any(
                    type(x) not in (int, float)
                    or not 0 <= x <= 10**18
                    or (not field.endswith("_us") and type(x) != int)
                    for x in ab
                )
            ):
                raise ValueError("invalid metric pair")
            values[field] = pair(*ab)
        for num, den, name in (
            ("useful_bytes", "transferred_bytes", "memory_efficiency"),
            ("scheduled_slots", "available_slots", "schedule_efficiency"),
            ("cache_hits", "cache_lookups", "cache_hit_rate"),
        ):
            if num in values and den in values:
                if any(x > y for x, y in zip(frames[num], frames[den])):
                    raise ValueError("invalid ratio")
                if min(frames[den]) > 0:
                    values[name] = pair(
                        *(x / y for x, y in zip(frames[num], frames[den]))
                    )
        if (
            layer == "operators"
            and payload.get("fusion") is True
            and "chain_us" in values
        ):
            a, b = frames["chain_us"]
            if min(a, b) <= 0:
                raise ValueError("invalid latency")
            values["fusion_speedup"] = a / b
        out[layer] = values
    return out, reference
