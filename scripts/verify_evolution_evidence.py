"""Offline verification of the bundled CPU experiment. Does not execute candidate files."""

import argparse
import json
from pathlib import Path
from app.services.hardware_jobs import verify_worker_attestation, canonical_hash
from app.services.algorithm_evolution import check_timings, pareto
from app.services.algorithm_atoms import validate_report
from app.agent_kernel.implementation import sha
from app.services.execution_atoms import digest


def check(condition):
    if not condition:
        raise ValueError("evidence mismatch")


def verify(folder):
    public = (folder / "worker.pub").read_text().strip()
    report = json.loads((folder / "experiment.json").read_text())
    points = report["run"]["measurements"]
    check(bool(points))
    check(pareto(points) == report["run"]["frontier"])
    for point in points:
        base = folder / str(point["job_id"])
        result = json.loads((base / "result.json").read_text())
        req = json.loads((base / "request.json").read_text())
        sig = result["worker_attestation"]
        check(verify_worker_attestation(sig, public, evidence=result))
        check(sig["job_id"] == point["job_id"] and sig["operation"] == "optimize_inference")
        check(sig["request_sha256"] == canonical_hash(req) == result["job_input_sha256"])
        check(sig["evidence_sha256"] == point["evidence"])
        contract = req["constraints"]["algorithm_validation_contract"]
        check(
            digest(contract) == point["candidate_digest"] == req["constraints"]["algorithm_candidate_digest"]
        )
        check(
            validate_report(contract, point["candidate_digest"], result)
            == result["validated_algorithm_evidence"]
        )
        check(result["algorithm_validation_report"]["model"] == point["quality"])
        check(
            result["baseline_metrics"] == point["baseline"]
            and result["candidate_metrics"] == point["candidate"]
        )
        b, c = point["baseline"], point["candidate"]
        check(
            point["values"]
            == dict(
                latency_ratio=c["request_p95_ms"] / b["request_p95_ms"],
                inverse_throughput_ratio=b["requests_per_second"] / c["requests_per_second"],
                accuracy_loss=b["output_quality_score"] - c["output_quality_score"],
                mean_kl=point["quality"]["mean_kl"],
            )
        )
        for filename in (
            "candidate.c",
            "timing.json",
            "report.json",
            "operator.json",
            "quality.json",
            "system.json",
            "engine.json",
            "probes.json",
        ):
            expected = next(
                item["sha256"] for item in result["verified_artifacts"] if item["path"] == filename
            )
            check(sha((base / filename).read_bytes()) == expected)
        cfg = contract["evolution"].get("runtime")
        if cfg:
            if "plugins" in cfg:
                from app.services.inference_plugins import validate

                validate(
                    contract,
                    result,
                    result["algorithm_validation_report"],
                    {sha((base / "plugins.json").read_bytes())},
                )
            check(digest(cfg) == sha((base / "runtime.json").read_bytes()) == result["observed_runtime_hash"])
            check(point["runtime"] == cfg and point["timing_hash"] == result["timing_hash"])
        check_timings(result, base, cfg)
        from app.adapters.cpu_measure import quality
        import numpy as np

        raw = json.loads((base / "quality.json").read_text())
        measured = quality(
            np.asarray(raw["baseline"]), np.asarray(raw["candidate"]), np.asarray(raw["labels"])
        )
        for k, value in measured.items():
            check(np.isclose(value, point["quality"][k], atol=1e-12, rtol=1e-10))
    if "lab" in report or "lab_report" in report["run"]:
        from app.services.runtime_trace import summarize, validate_trace
        from app.adapters.live_experiment import evaluate_shadow

        hot = report["lab"]
        check(hot == report["run"]["lab_report"])
        best = min((h for h in hot["trials"] if h["eligible"]), key=lambda h: h["ratio"])
        check(hot["best"] == best["id"] == digest(best["choice"]))
        check(best["change"]["kernel"] == point["source_hash"])
        check(digest(cfg["trace"]) == hot["trace_hash"])
        check(
            any(
                e["manifest"]["effect"].get("experiment_hash") == digest(hot)
                and e["manifest"]["effect"].get("recipe_hash") == digest(best["choice"]["recipe"])
                for e in cfg["plugins"]
            )
        )
        governance = report["governance"]
        ticket = governance["shadow"]
        raw = governance["shadow_raw"]
        trace = validate_trace(governance["shadow_trace"])
        check(trace != cfg["trace"] and governance["canary_rollback"])
        result = summarize(raw, dict(trace=trace, slo=cfg["slo"], repetitions=5))
        check(
            ticket["passed"]
            and ticket
            == evaluate_shadow(
                dict(contract=contract, key=ticket["key"], fence=ticket["fence"]), result, digest(raw)
            )
        )
    return {"signed_measurements": len(points), "frontier": len(report["run"]["frontier"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    print(json.dumps(verify(p.parse_args().folder)))
