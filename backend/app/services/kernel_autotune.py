"""Bounded, correctness-first hardware autotuning for vendor plugins."""
from __future__ import annotations
import itertools, math
from typing import Any
from ..adapters.contracts import (validate_correctness_evidence, validate_kernel_benchmark_evidence,
    validate_fingerprint, EvidenceContractError)

ALLOWED_PARAMS={"block_size","num_warps","num_stages","tile_m","tile_n","tile_k","split_k","vector_width","pipeline_stages","threads_per_block"}

def expand_search_space(search_space: dict[str, list[Any]], max_candidates: int=24) -> list[dict[str, Any]]:
    if not isinstance(search_space, dict) or not search_space: raise ValueError("search_space must be a non-empty object")
    if set(search_space)-ALLOWED_PARAMS: raise ValueError("search_space contains unsupported tuning parameter")
    max_candidates = max(1, min(24, max_candidates))
    keys=sorted(search_space)
    values=[]
    for key in keys:
        options=search_space[key]
        if not isinstance(options,list) or not options or len(options)>6: raise ValueError(f"{key} must contain 1-6 candidate values")
        clean=[]
        for value in options:
            if isinstance(value,bool) or not isinstance(value,int) or value<1 or value>65536:
                raise ValueError(f"{key} values must be positive bounded integers")
            if value not in clean: clean.append(value)
        values.append(clean)
    count=math.prod(len(x) for x in values)
    if count>max_candidates: raise ValueError(f"search space expands to {count} candidates; maximum is {max_candidates}")
    return [dict(zip(keys, combination)) for combination in itertools.product(*values)]

def run_bounded_autotune(adapter, request: dict[str, Any]) -> dict[str, Any]:
    """Try a bounded candidate set. A candidate is benchmarkable only after correctness passes."""
    candidates=expand_search_space(request.get("search_space") or {}, int(request.get("max_candidates",24)))
    required=("kernel_key","source_hash","workload_hash","reference_hash","test_manifest_hash")
    missing=[key for key in required if not request.get(key)]
    if missing: raise ValueError("autotune request missing: "+", ".join(missing))
    attempts=[]; viable=[]; reference_fingerprint=None; observed_fingerprint=None
    for index, config in enumerate(candidates):
        candidate_request={**request,"candidate_config":config,"candidate_index":index,"purpose":"autotune_correctness_gate"}
        try:
            correctness=adapter.run_kernel(candidate_request)
            if isinstance(correctness, dict) and correctness.get("hardware_fingerprint"):
                try:
                    observed_fingerprint = validate_fingerprint(correctness.get("hardware_fingerprint"))
                except EvidenceContractError:
                    pass
            validate_correctness_evidence(correctness)
            if correctness.get("source_hash")!=request["source_hash"] or correctness.get("reference_hash")!=request["reference_hash"] or correctness.get("test_manifest_hash")!=request["test_manifest_hash"]:
                raise EvidenceContractError("correctness evidence does not match requested source/reference/test manifest")
            candidate_fingerprint = validate_fingerprint(correctness.get("hardware_fingerprint"))
            if reference_fingerprint is None:
                reference_fingerprint = candidate_fingerprint
            elif candidate_fingerprint != reference_fingerprint:
                raise EvidenceContractError("autotune correctness candidates ran on different hardware/software fingerprints")
            benchmark=adapter.benchmark_kernel({**candidate_request,"purpose":"autotune_clean_benchmark","warmup_runs":max(1,min(20,int(request.get("warmup_runs",5))))})
            validate_kernel_benchmark_evidence(benchmark)
            if benchmark.get("source_hash")!=request["source_hash"] or benchmark.get("workload_hash")!=request["workload_hash"]:
                raise EvidenceContractError("benchmark evidence source/workload hash mismatch")
            if benchmark.get("executed_artifact_hash") != correctness.get("executed_artifact_hash"):
                raise EvidenceContractError("correctness and clean benchmark did not execute the same candidate binary")
            if validate_fingerprint(benchmark.get("hardware_fingerprint")) != candidate_fingerprint:
                raise EvidenceContractError("autotune correctness and clean benchmark used different hardware/software fingerprints")
            expected_kernel = str(request["kernel_key"])
            if str(benchmark.get("kernel_key")) != expected_kernel:
                raise EvidenceContractError("autotune benchmark kernel_key mismatch")
            metrics=benchmark["metrics"]
            viable.append({"config":config,"correctness":correctness,"benchmark":benchmark,
                "p50_us":float(metrics["p50_us"]),"p95_us":float(metrics["p95_us"])})
            attempts.append({"index":index,"config":config,"status":"passed","p50_us":float(metrics["p50_us"]),
                "p95_us":float(metrics["p95_us"]),"max_abs_error":correctness["max_abs_error"],
                "max_rel_error":correctness["max_rel_error"]})
        except Exception as exc:
            attempts.append({"index":index,"config":config,"status":"rejected","reason":f"{type(exc).__name__}: {exc}"[:800]})
    if not viable:
        return {"status":"no_valid_candidate","is_real_execution":True,"is_real_measurement":False,
                "hardware_fingerprint":observed_fingerprint,
                "source_hash":request["source_hash"],"workload_hash":request["workload_hash"],
                "kernel_key":request["kernel_key"],"candidate_count":len(candidates),
                "valid_candidate_count":0,"attempts":attempts,"best":None,
                "search_policy":"bounded_cartesian_correctness_first; no candidate passed both correctness and clean benchmark gates"}
    viable.sort(key=lambda item:(item["p50_us"],item["p95_us"]))
    best=viable[0]; benchmark=best["benchmark"]
    return {"status":"completed","is_real_execution":True,"is_real_measurement":True,
        "hardware_fingerprint":validate_fingerprint(benchmark["hardware_fingerprint"]),
        "raw_artifact_hash":benchmark["raw_artifact_hash"],"workload_hash":benchmark["workload_hash"],
        "executed_artifact_hash":benchmark["executed_artifact_hash"],
        "artifact_paths":benchmark.get("artifact_paths", []),
        "source_hash":request["source_hash"],"repetitions":benchmark["repetitions"],
        "metrics":benchmark["metrics"],"kernel_key":request["kernel_key"],
        "candidate_count":len(candidates),"valid_candidate_count":len(viable),
        "best":{"config":best["config"],"p50_us":best["p50_us"],"p95_us":best["p95_us"],
                "correctness":best["correctness"]},"attempts":attempts,
        "search_policy":"bounded_cartesian_correctness_first; not a global optimum guarantee"}
