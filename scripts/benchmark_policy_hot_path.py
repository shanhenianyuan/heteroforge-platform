#!/usr/bin/env python3
"""Concurrent micro-benchmark for the in-memory policy decision path.

This intentionally performs no database, HTTP, model, or learner operations. It measures
only the cost of reading a pre-built snapshot and selecting an experiment variant.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.agent_kernel.policy_learning import choose_for_snapshot  # noqa: E402


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def run_case(label: str, snapshot: dict, iterations: int, workers: int) -> dict:
    def decide(i: int) -> tuple[float, str]:
        run_id = i + 1
        started = time.perf_counter_ns()
        variant, _ = choose_for_snapshot(snapshot, "complex", run_id)
        elapsed_us = (time.perf_counter_ns() - started) / 1000.0
        return elapsed_us, variant

    wall_start = time.perf_counter()
    latencies: list[float] = []
    counts = {"baseline": 0, "candidate": 0}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for latency, variant in pool.map(decide, range(iterations), chunksize=256):
            latencies.append(latency)
            counts[variant] += 1
    wall = max(1e-9, time.perf_counter() - wall_start)
    return {
        "case": label,
        "iterations": iterations,
        "workers": workers,
        "throughput_decisions_per_second": round(iterations / wall, 1),
        "latency_us": {
            "p50": round(percentile(latencies, 50), 3),
            "p95": round(percentile(latencies, 95), 3),
            "p99": round(percentile(latencies, 99), 3),
            "mean": round(statistics.fmean(latencies), 3),
        },
        "variant_counts": counts,
        "candidate_exposure_pct": round(100 * counts["candidate"] / max(1, iterations), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=50000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    iterations = max(1000, min(1_000_000, args.iterations))
    workers = max(1, min(64, args.workers))

    aa = {
        "id": 901,
        "candidate_pct": 20,
        "stats": {"complex": {
            "baseline": {"n": 100, "sum": 80.0, "sum_sq": 66.0},
            "candidate": {"n": 100, "sum": 80.0, "sum_sq": 66.0},
        }},
    }
    ab = {
        "id": 902,
        "candidate_pct": 20,
        "stats": {"complex": {
            "baseline": {"n": 100, "sum": 70.0, "sum_sq": 52.0},
            "candidate": {"n": 100, "sum": 92.0, "sum_sq": 85.0},
        }},
    }
    report = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "cpu_count": __import__("os").cpu_count()},
        "note": "microbenchmark only; no DB/model/network/Agent Run work is included",
        "results": [
            run_case("A/A equal reward", aa, iterations, workers),
            run_case("A/B candidate higher reward", ab, iterations, workers),
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
