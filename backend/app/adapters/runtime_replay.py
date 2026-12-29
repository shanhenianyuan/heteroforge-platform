"""Batched greedy autoregressive reference with explicit bounded rolling state."""

import time
import numpy as np
from ..services.execution_atoms import digest
from ..services.runtime_trace import describe, summarize, SIDES
from ..services.engine_synthesis import CPU, REVISION


def replay(
    requests,
    config,
    forward,
    shape,
    candidate,
    clock=time.perf_counter_ns,
    *,
    workspace=None,
    collector=None,
    program=None,
    stats=None,
):
    m, k, vocab = shape
    if (
        k % vocab
        or not 1 <= k // vocab <= 256
        or any(max(r["prompt"]) >= vocab for r in requests)
    ):
        raise ValueError("runtime requires context × vocab one-hot inputs")
    width = k // vocab
    parts = set(config["components"]) if candidate else {"fcfs", "single"}
    batch = config["batch"] if candidate else 1
    chunk = config["chunk"] if candidate else 0
    if program:
        batch, chunk = program.batch, program.chunk
    retry = program.retry if program else "retry" in parts
    if not 1 <= batch <= m or parts - CPU - {"cpu"}:
        raise ValueError("unsupported CPU recipe")
    rows = [
        dict(id=i, r=r, pos=0, state=(), output=[], stamps=[])
        for i, r in enumerate(requests)
    ]
    pending = []
    live = []
    cache = {}
    cursor = 0
    finished = 0
    lookups=hits=active=forward_ns=0
    calls = 0
    skipped = 0
    retries = 0
    epoch = clock()

    def now():
        return (clock() - epoch) / 1e6

    while finished < len(rows):
        instant = now()
        while cursor < len(rows) and rows[cursor]["r"]["arrival_ms"] <= instant:
            pending.append(rows[cursor])
            cursor += 1
        if not (pending or live):
            time.sleep(max(0, rows[cursor]["r"]["arrival_ms"] - now()) / 1000)
            continue
        if program:
            program.order(pending)
        elif "priority" in parts:
            pending.sort(key=lambda a: a["r"]["priority"])
        while pending and len(live) < batch:
            a = pending.pop(0)
            a["start"] = now()
            r = a["r"]
            p = r["prompt"]
            size = (
                program.prefix(p)
                if program
                else (min(16, len(p) - 1) if "prefix" in parts else 0)
            )
            if size:
                lookups+=1
                key = (r["tenant"], tuple(p[:size]))
                a["cache_key"] = key
                if key in cache:
                    hits+=1
                    a["state"] = cache[key]
                    a["pos"] = size
                    skipped += size
            live.append(a)
        # Each turn consumes at most a prefill chunk or one decode step per row.
        todo = list(live)
        for _ in range(
            chunk or max(1, max(len(a["r"]["prompt"]) - a["pos"] for a in todo))
        ):
            if workspace is None:
                z = np.zeros((m, k), np.float32)
            else:
                if (
                    workspace.shape != (m, k)
                    or workspace.dtype != np.float32
                    or not workspace.flags.c_contiguous
                ):
                    raise ValueError("incompatible replay workspace")
                z = workspace
                z.fill(0)
            if collector:
                prefill = sum(a["pos"] < len(a["r"]["prompt"]) for a in todo)
                collector.emit(
                    dict(
                        kind="step",
                        batch=len(todo),
                        prefill=prefill,
                        decode=len(todo) - prefill,
                    )
                )
            for i, a in enumerate(todo):
                p = a["r"]["prompt"]
                if a["pos"] < len(p):
                    token = p[a["pos"]]
                    a["pos"] += 1
                else:
                    token = a["output"][-1]
                state = a["state"] = (a["state"] + (token,))[-width:]
                if "cache_key" in a and a["pos"] == len(a["cache_key"][1]):
                    cache[a["cache_key"]] = state
                for offset, t in enumerate(state, width - len(state)):
                    z[i, offset * vocab + t] = 1.0
            if collector or stats is not None:
                started = time.perf_counter_ns()
            try:
                logits = forward(z, candidate)
            except InterruptedError:
                if not retry:
                    raise
                retries += 1
                logits = forward(z, candidate)
            if collector:
                collector.emit(
                    dict(
                        kind="kernel",
                        name="candidate_forward" if candidate else "reference_forward",
                        dtype="fp32",
                        shape=[m, k, vocab],
                        us=(time.perf_counter_ns() - started) / 1000,
                    )
                )
            if stats is not None:
                active+=len(todo)
                forward_ns+=time.perf_counter_ns()-started
            calls += 1
            if not np.isfinite(logits).all():
                raise ValueError("invalid decode logits")
            next_turn = []
            for i, a in enumerate(todo):
                r = a["r"]
                if a["pos"] < len(r["prompt"]):
                    next_turn.append(a)
                    continue
                a["output"].append(
                    program.decode(logits[i]) if program else int(logits[i].argmax())
                )
                a["stamps"].append(now())
                if len(a["output"]) == r["max_new_tokens"]:
                    if collector:
                        ts = a["stamps"]
                        collector.emit(
                            dict(
                                kind="request",
                                ttft_ms=ts[0] - r["arrival_ms"],
                                e2e_ms=ts[-1] - r["arrival_ms"],
                                tpot_ms=(ts[-1] - ts[0]) / (len(ts) - 1)
                                if len(ts) > 1
                                else None,
                            )
                        )
                    live.remove(a)
                    finished += 1
            todo = next_turn
            if not todo:
                break
    if stats is not None:
        stats.update(forward_calls=calls,batch_fill=active/(calls*batch),prefix_hits=hits,
            prefix_lookups=lookups,prefix_hit_rate=hits/lookups if lookups else None,
            skipped_tokens=skipped,non_forward_ms=max(0,now()-forward_ns/1e6))
    return [
        dict(
            id=a["id"],
            start_ms=a["start"],
            tokens_ms=a["stamps"],
            output_hash=digest(a["output"]),
        )
        for a in rows
    ], dict(forward_calls=calls, prefix_steps_skipped=skipped, retries=retries)


def benchmark(requests, config, forward, shape):
    if (
        config["revision"] != REVISION
        or config["engine"] != "cpu-linear"
        or config["version"] != "1"
        or config["backend"] != "cpu"
        or describe(requests) != config["trace"]
    ):
        raise ValueError("unbound CPU runtime or workload")
    raw = {s: [] for s in SIDES}
    profiles = {s: [] for s in SIDES}
    for i in range(config["repetitions"] + 1):
        for side in SIDES if i % 2 else reversed(SIDES):
            events, profile = replay(
                requests, config, forward, shape, side == "candidate"
            )
            if i:
                raw[side].append(events)
                profiles[side].append(profile)
    return raw, profiles, summarize(raw, config)
