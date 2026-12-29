"""Production observations are hypotheses. Only the existing cold Worker and TEC confer trust."""

import math
from collections import defaultdict

from prometheus_client.parser import text_string_to_metric_families

from .algorithm_atoms import _int, _number
from .execution_atoms import digest
from .runtime_trace import check_slo, describe, summarize

DEFAULT_METRICS = {
    "ttft_ms": "time_to_first_token_seconds",
    "tpot_ms": "inter_token_latency_seconds",
    "e2e_ms": "e2e_request_latency_seconds",
}


def diagnose(metrics, slo):
    check_slo(slo)
    ratios = {key: _number(metrics[key], 0, 1e12, key) / slo[key] for key in slo}
    worst = max(ratios, key=ratios.get)
    return {
        "ratios": ratios,
        "metric": worst,
        "trigger": max(ratios.values()) > 1,
        "hypothesis": {"ttft_ms": "prefill", "tpot_ms": "decode", "e2e_ms": "scheduler"}[worst],
        "intervention_required": False,
        "production_authorized": False,
    }


def probe(engine, model, before, after, slo, interval_s, minimum=32, metrics=None, labels=None):
    """Difference cumulative histogram buckets per exact label set, then aggregate."""
    if engine not in ("sglang", "vllm") or not isinstance(model, str) or not model.strip():
        raise ValueError("model and engine required")
    _number(interval_s, 1, 3600, "sampling interval")
    _int(minimum, 8, 1000000, "minimum observations")
    filters = {} if labels is None else labels
    if not isinstance(filters, dict) or any(
        not isinstance(k, str) or not isinstance(v, str) or k in {"le", "model_name"}
        for k, v in filters.items()
    ):
        raise ValueError("invalid series filters")
    names = (
        metrics
        if metrics is not None
        else {key: engine + ":" + value + "_bucket" for key, value in DEFAULT_METRICS.items()}
    )
    if (
        set(names) != set(DEFAULT_METRICS)
        or len(set(names.values())) != 3
        or any(not v.endswith("_bucket") for v in names.values())
    ):
        raise ValueError("expected three distinct histogram mappings")

    def read(raw):
        if not isinstance(raw, str) or len(raw.encode()) > 4 * 1024**2:
            raise ValueError("invalid metrics snapshot")
        values = {}
        for family in text_string_to_metric_families(raw):
            for s in family.samples:
                if s.name not in names.values() or s.labels.get("model_name") != model:
                    continue
                if any(s.labels.get(k) != v for k, v in filters.items()):
                    continue
                labels = dict(s.labels)
                bound = float(labels.pop("le"))
                key = (s.name, tuple(sorted(labels.items())), bound)
                if (
                    math.isnan(bound)
                    or (math.isfinite(bound) and bound > 1e9)
                    or bound < 0
                    or key in values
                    or not math.isfinite(s.value)
                    or s.value < 0
                    or not float(s.value).is_integer()
                ):
                    raise ValueError("invalid histogram")
                values[key] = int(s.value)
        return values

    a, b = read(before), read(after)
    if a.keys() != b.keys():
        raise ValueError("metrics series changed; resample")
    observed = {}
    counts = {}
    lower = {}
    for field, name in names.items():
        series = defaultdict(dict)
        for k, v in b.items():
            if k[0] == name:
                series[k[1]][k[2]] = v - a[k]
        total = defaultdict(int)
        for series_labels, buckets in series.items():
            for snapshot in (a, b):
                values = [snapshot[(name, series_labels, le)] for le in sorted(buckets)]
                if values != sorted(values):
                    raise ValueError("nonmonotonic cumulative histogram")
            prev = 0
            if math.inf not in buckets or (total and total.keys() != buckets.keys()):
                raise ValueError("bucket boundaries changed")
            for le, x in sorted(buckets.items()):
                if x < prev:
                    raise ValueError("counter reset or broken histogram")
                prev = x
                total[le] += x
        count = counts[field] = total[math.inf]
        if count < minimum:
            raise ValueError("insufficient samples for " + name)
        high = next(le for le, n in sorted(total.items()) if n >= count * 0.95)
        if not math.isfinite(high):
            raise ValueError("unbounded p95; refine buckets")
        observed[field] = high * 1000
        lower[field] = 1000 * max((x for x in total if x < high), default=0)
    return dict(
        engine=engine,
        model=model,
        p95_upper_ms=observed,
        p95_lower_ms=lower,
        samples=counts,
        interval_s=interval_s,
        window=digest([before, after]),
        filters=filters,
        **diagnose(lower, slo),
    )


def decide(history, options, diagnosis, trace):
    """First target the dominant symptom. Then alternate exploration and single-axis refinement."""
    if not diagnosis["trigger"]:
        return None
    seen = {h["id"] for h in history}
    failed_tiles={h["choice"].get("tile") for h in history if h.get("rejection")=="kernel_numerics"}
    left = [x for x in options if digest(x) not in seen and
        not (x["recipe"].get("engine")=="cpu-linear" and x.get("tile") in failed_tiles)]
    last=history[-1] if history else {}
    action=last.get("dense_feedback",{}).get("next_action")
    axis={"revise_batch":"batch","recover_goodput":"batch","revise_prefill":"chunk","revise_kernel":"tile"}.get(action)
    if axis and not last.get("eligible"):
        def value(opt):
            return opt["tile"] if axis=="tile" else opt["recipe"][axis]
        changed=[opt for opt in left if value(opt)!=value(last["choice"])]
        left=changed or left
    if not left:
        return None
    wins = [h for h in history if h.get("eligible")]
    best = min(wins, key=lambda h: h["ratio"])["choice"] if wins else None
    repeats = len({x["prefix"] for x in trace["rows"]}) < len(trace["rows"])

    def rank(opt):
        r = opt["recipe"]
        cost = (
            int(("prefix" in r["components"]) != repeats),
            int(bool(r["chunk"]) != (diagnosis["hypothesis"] == "prefill")),
            abs(r["batch"]-diagnosis["workload"]["batch"]) if "workload" in diagnosis else 0,
            -r["batch"],
        )
        if best and len(history) % 2:
            return (
                sum(opt["recipe"][k] != best["recipe"][k] for k in ("batch", "chunk", "components"))
                + int(opt["tile"] != best["tile"]),
                cost,
            )
        return (sum(h["choice"]["recipe"]["batch"] == r["batch"] for h in history), cost)

    return min(left, key=rank)


METRIC = {"ttft_ms": "ttft_p95_ms", "tpot_ms": "tpot_p95_ms", "e2e_ms": "request_p95_ms"}


def sweep(lab, requests, slo, options, signal=None, rounds=6, reps=5):
    """lab.run(None) is an isolated baseline replay. Each trial must restore it on exit."""
    trace = describe(requests)
    check_slo(slo)
    _int(rounds, 2, 32, "rounds")
    _int(reps, 5, 10, "repetitions")
    cfg = {"trace": trace, "slo": slo, "repetitions": reps}
    initial = [lab.run(None) for _ in range(reps)]
    base = summarize({"baseline": initial, "candidate": initial}, cfg)["baseline"]
    diagnosis = signal or diagnose({k: base[v] for k, v in METRIC.items()}, slo)
    metric = METRIC[diagnosis["metric"]]
    history = []
    for i in range(rounds):
        choice = decide(history, options, diagnosis, trace)
        if not choice:
            break
        row = measure_trial(lab, choice, cfg, initial, metric)
        history.append(row)
    wins = [h for h in history if h["eligible"]]
    winner = min(wins, key=lambda h: h["ratio"]) if wins else None
    return {
        "trace_hash": digest(trace),
        "slo": slo,
        "baseline": base,
        "signal": diagnosis,
        "trials": history,
        "best": winner["id"] if winner else None,
        "requires_cold_validation": True,
        "production_authorized": False,
    }


def freeze(db, spec, report):
    """Re-resolve against target inventory. Bind the complete recipe, not just a batch cap."""
    from ..models import Hardware
    from . import algorithm_evolution as ae
    from . import inference_plugins as ip

    if "plugins" in spec:
        raise ValueError("compose on a clean target spec")
    plan = ae.plan(db, spec)
    space = plan["runtime_space"]
    if digest(space["trace"]) != report["trace_hash"]:
        raise ValueError("workload drift")
    win = next((h for h in report["trials"] if h["id"] == report["best"] and h["eligible"]), None)
    if not win or digest(win["choice"]) != win["id"]:
        raise ValueError("no eligible trial")
    r = win["choice"]["recipe"]
    if r not in space["choices"]:
        raise ValueError("recipe or inventory changed")
    hw = db.get(Hardware, spec["hardware_id"])
    pid = spec["project_id"]
    w = plan["search"]["workload"]
    unit = plan["unit"]
    parts = r["components"]
    effects = []
    tile = win["choice"]["tile"]
    if tile is not None:
        effects.extend(
            [
                {"kind": "algorithm", "algorithms": ["matmul_direct_exact"]},
                {"kind": "kernel", "tiles": [tile], "backend": "native"},
            ]
        )
    if "prefix" in parts:
        effects.append({"kind": "memory", "components": ["prefix"]})
    effects.append(
        {
            "kind": "scheduler",
            "policy": "priority" if "priority" in parts else "fcfs",
            "prefill": "chunked" if r["chunk"] else "full",
            "decode": "single" if "single" in parts else "dynamic_batch",
            "max_batch": r["batch"],
            "recipe_hash": digest(r),
            "experiment_hash": digest(report),
        }
    )
    deps = []
    for e in effects:
        m = {
            "api": "heteroforge.inference/v1",
            "name": "lab." + digest([report, spec])[:32] + "." + e["kind"],
            "version": "1.0.0",
            "effect": e,
            "depends": deps,
            "conflicts": [],
            "rollback": "restore_baseline",
            "scope": {
                "atoms": [unit["model_atom"]],
                "models": [w["model_artifact_hash"]],
                "dtypes": [w["dtype"]],
                "vendors": [hw.vendor],
                "devices": [hw.name],
                "engine": r["engine"],
                "versions": "==" + r["version"],
            },
            "tests": {"max_abs": 0.001, "max_kl": 0.00001, "max_accuracy_drop": 0, "min_samples": 320},
            "baseline": {
                "reference": w["baseline_implementation_hash"],
                "engine_config": w["engine_config_hash"],
                "metric": METRIC[report["signal"]["metric"]],
                "min_speedup": 1 / 0.95,
            },
        }
        deps = [ip.register(db, pid, m)["digest"]]
    return {
        **spec,
        "plugins": deps,
        "lab_report": report,
        "experiment": "cold-" + digest(report),
        "round_size": 1,
        "max_rounds": 1,
    }

def measure_trial(lab, choice, cfg, initial, metric):
    """Shared hot trial. Always restore and check baseline before publishing results."""
    reps = cfg["repetitions"]
    row = {"id": digest(choice), "choice": choice, "eligible": False}
    raw = {"baseline": [], "candidate": []}
    # The adapter owns the critical section across update, drain, measurement and restore.
    from . import dense_feedback as dense
    def hashes(events):
        return [x["output_hash"] for x in events]
    expected=hashes(initial[0])
    with lab.trial(choice) as change:
        row["change"]=change
        local=callable(getattr(type(lab),"dense_probe",None))
        d=row["dense_feedback"]=lab.dense_probe() if local else dense.empty()
        if local and not d["layers"]["kernel"]["passed"]:
            row["rejection"]="kernel_numerics"
        else:
            if local:
                stats=d["layers"]["engine"]
                warm=lab.run(choice,stats=stats)
            else:
                warm=lab.run(choice)
            if hashes(warm)!=expected:
                row["rejection"]="greedy_output_drift"
            else:
                for j in range(reps):
                    for side in ("baseline","candidate") if j%2 else ("candidate","baseline"):
                        events=lab.run(choice if side=="candidate" else None)
                        raw[side].append(events)
                        if side=="candidate" and hashes(events)!=expected:
                            row["rejection"]="greedy_output_drift"
                            break
                    if "rejection" in row:break
        d["candidate_replays"]=len(raw["candidate"])
        d["skipped_repetitions"]=reps-len(raw["candidate"])
    restored = lab.run(None)

    if hashes(restored) != hashes(initial[0]) or any(
        hashes(r) != hashes(initial[0]) for r in raw["baseline"]
    ):
        raise ValueError("baseline changed, quarantine experiment")
    if "rejection" in row:
        if row["rejection"]=="greedy_output_drift":
            d["next_action"]="repair_output"
    else:
        measured = summarize(raw, cfg)
        dense.finish(d,measured)
        a, b = measured["baseline"], measured["candidate"]
        ratio = b[metric] / max(a[metric], 1e-12)
        row.update(
            metrics=measured,
            ratio=ratio,
            timing_hash=digest(raw),
            eligible=ratio <= 0.95
            and b["slo_hit_rate"] >= a["slo_hit_rate"]
            and b["requests_per_second"] >= a["requests_per_second"],
        )
        if row["eligible"]:
            d["next_action"]="verify_cold"
        elif d["next_action"]=="verify_cold":
            d["next_action"]="revise_batch"
    return row
