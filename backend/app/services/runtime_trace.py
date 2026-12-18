"""Private token traces stay on the Worker. Plans contain only bounded metadata."""

import math
from .algorithm_atoms import _obj, _int, _hash, _number
from .execution_atoms import digest

SIDES = ("baseline", "candidate")
LIMIT = 512


def describe(requests):
    if not isinstance(requests, list) or not 1 <= len(requests) <= LIMIT:
        raise ValueError("need 1..512 requests")
    rows = []
    for i, r in enumerate(requests):
        _obj(r, ("arrival_ms", "priority", "tenant", "prompt", "max_new_tokens"), name="request")
        p = r["prompt"]
        if (
            not isinstance(p, list)
            or not 1 <= len(p) <= 131072
            or any(type(t) != int or not 0 <= t < 2**24 for t in p)
        ):
            raise ValueError("tokenized prompt required")
        if not isinstance(r["tenant"], str) or not 1 <= len(r["tenant"]) <= 128:
            raise ValueError("tenant required")
        rows.append(
            dict(
                id=i,
                arrival_ms=r["arrival_ms"],
                priority=r["priority"],
                prompt_tokens=len(p),
                output_tokens=r["max_new_tokens"],
                prefix=digest([r["tenant"], p[:16]]),
            )
        )
    return validate_trace(dict(requests_hash=digest(requests), rows=rows))


def validate_trace(trace):
    _obj(trace, ("requests_hash", "rows"), name="trace")
    _hash(trace["requests_hash"], "requests_hash")
    rows = trace["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= LIMIT:
        raise ValueError("invalid trace size")
    last = 0
    for i, r in enumerate(rows):
        _obj(
            r, ("id", "arrival_ms", "priority", "prompt_tokens", "output_tokens", "prefix"), name="trace row"
        )
        _int(r["id"], i, i, "request ordinal")
        last = _number(r["arrival_ms"], last, 60000 if i else 0, "ordered arrival")
        _int(r["priority"], 0, 255, "priority")
        _int(r["prompt_tokens"], 1, 131072, "prompt length")
        _int(r["output_tokens"], 1, 4096, "decode length")
        _hash(r["prefix"], "tenant prefix")
    if sum(r["output_tokens"] for r in rows) > 32768:
        raise ValueError("replay token budget exceeded")
    return trace


def workload(trace):
    rows = validate_trace(trace)["rows"]
    return dict(
        count=len(rows),
        span_ms=rows[-1]["arrival_ms"],
        max_context=max(r["prompt_tokens"] + r["output_tokens"] for r in rows),
        max_prompt=max(r["prompt_tokens"] for r in rows),
        priorities=len({r["priority"] for r in rows}),
        prefix_repeats=len(rows) - len({r["prefix"] for r in rows}),
        output_tokens=sum(r["output_tokens"] for r in rows),
    )


def check_slo(slo):
    keys = ("ttft_ms", "tpot_ms", "e2e_ms")
    _obj(slo, keys, name="runtime SLO")
    for k in keys:
        _number(slo[k], 1e-6, 3600000, k)
    return slo


def summarize(raw, config):
    """Recompute pooled percentiles and count / total wall time, including idle gaps."""
    import numpy as np

    rows = config["trace"]["rows"]
    slo = config["slo"]
    _obj(raw, SIDES, name="paired trace")
    out = {}
    sequences = {}
    for side in SIDES:
        if not isinstance(raw[side], list) or len(raw[side]) != config["repetitions"]:
            raise ValueError("unpaired repetitions")
        lat = []
        first = []
        per = []
        intervals = []
        queue = []
        hits = 0
        total = 0
        tokens = 0
        for run in raw[side]:
            if not isinstance(run, list) or len(run) != len(rows):
                raise ValueError("incomplete replay")
            finish = 0
            for r, e in zip(rows, run):
                _obj(e, ("id", "start_ms", "tokens_ms", "output_hash"), name="event")
                _int(e["id"], r["id"], r["id"], "request identity")
                arrival = r["arrival_ms"]
                start = _number(e["start_ms"], arrival, 3600000, "start time")
                stamps = e["tokens_ms"]
                if not isinstance(stamps, list) or len(stamps) != r["output_tokens"]:
                    raise ValueError("missing generated token")
                previous = start
                for stamp in stamps:
                    if _number(stamp, previous, 3600000, "token timestamp") <= previous:
                        raise ValueError("non-increasing token timestamps")
                    previous = stamp
                h = _hash(e["output_hash"], "output hash")
                if sequences.setdefault(r["id"], h) != h:
                    raise ValueError("greedy response changed")
                ttft = stamps[0] - arrival
                e2e = stamps[-1] - arrival
                tpot = (stamps[-1] - stamps[0]) / max(1, len(stamps) - 1)
                queue.append(start - arrival)
                first.append(ttft)
                lat.append(e2e)
                if len(stamps) > 1:
                    per.append(tpot)
                    intervals.extend(b - a for a, b in zip(stamps, stamps[1:]))
                hits += int(ttft <= slo["ttft_ms"] and e2e <= slo["e2e_ms"] and tpot <= slo["tpot_ms"])
                tokens += len(stamps)
                finish = max(finish, stamps[-1])
            total += finish / 1000

        def p95(values):
            return float(np.percentile(values, 95)) if values else 0.0

        out[side] = dict(
            request_p95_ms=p95(lat),
            queue_p95_ms=p95(queue),
            ttft_p95_ms=p95(first),
            tpot_p95_ms=p95(per),
            itl_p95_ms=p95(intervals),
            requests_per_second=len(lat) / total,
            tokens_per_second=tokens / total,
            slo_hit_rate=hits / len(lat),
            goodput_rps=hits / total,
            completed=len(lat),
            decode_intervals=len(intervals),
            wall_seconds=total,
        )
    return out


def verify(raw, config, result):
    if config["repetitions"] != result["repetitions"]:
        raise ValueError("runtime round count mismatch")
    measured = summarize(raw, config)
    for side, v in measured.items():
        x = result[side + "_metrics"]
        if set(x) != set(v) | {"output_quality_score"} or any(
            type(x[k]) not in (float, int) or not math.isclose(x[k], n, rel_tol=1e-9) for k, n in v.items()
        ):
            raise ValueError("runtime summary mismatch")
    system = result["algorithm_validation_report"]["system"]
    v = measured["candidate"]
    if (
        system["cases"] != v["completed"]
        or system["slo_hit_rate"] != v["slo_hit_rate"]
        or system["failure_rate"] != 0
    ):
        raise ValueError("runtime SLO mismatch")
