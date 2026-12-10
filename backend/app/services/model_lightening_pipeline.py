"""Evidence-gated hardware-aware model lightening orchestration.

Quantization, pruning and distillation are treated as one candidate pipeline. A
candidate is accepted only after baseline-vs-candidate quality and performance
comparisons on the same target hardware fingerprint and evaluation workload.
"""
from __future__ import annotations
from typing import Any
import math, os
from ..adapters.contracts import (validate_benchmark_evidence, validate_quality_gate,
    validate_artifact_hash, validate_fingerprint, EvidenceContractError)

METHOD_CAPABILITY = {"quantization": "quantization", "pruning": "pruning", "distillation": "distillation_training"}
METHOD_CALL = {"quantization": "quantize_model", "pruning": "prune_model", "distillation": "distill_model"}

def _validate_request(request: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    methods = request.get("methods")
    if not isinstance(methods, list) or not methods or any(x not in METHOD_CAPABILITY for x in methods):
        raise ValueError("methods must be a non-empty list of quantization/pruning/distillation")
    if len(set(methods)) != len(methods): raise ValueError("lightening methods must be unique")
    for key in ("source_model_hash", "evaluation_manifest_hash", "workload_hash"):
        validate_artifact_hash(request.get(key), key)
    if not request.get("source_model_artifact_id"):
        raise ValueError("source_model_artifact_id is required for real lightening execution")
    target = validate_fingerprint(request.get("target_hardware_fingerprint"))
    constraints = request.get("quality_constraints")
    if not isinstance(constraints, dict) or not constraints:
        raise ValueError("quality_constraints must define each metric's direction and max_regression")
    for name, rule in constraints.items():
        if not isinstance(rule, dict) or rule.get("direction") not in {"higher", "lower"}:
            raise ValueError(f"quality_constraints.{name}.direction must be higher or lower")
        tolerance = rule.get("max_regression")
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 <= float(tolerance) <= 0.25:
            raise ValueError(f"quality_constraints.{name}.max_regression must be between 0 and 0.25")
    return methods, target

def _require_same_hardware(expected: dict[str, str], actual: dict[str, str], label: str):
    if validate_fingerprint(actual) != expected:
        raise EvidenceContractError(f"{label} hardware/software fingerprint differs from requested target")

def _quality_compare(baseline: dict[str, Any], candidate: dict[str, Any], constraints: dict[str, Any]) -> dict[str, Any]:
    base = baseline.get("quality_metrics") or {}; cand = candidate.get("quality_metrics") or {}
    comparisons = {}; passed = True
    for name, rule in constraints.items():
        if name not in base or name not in cand:
            raise EvidenceContractError(f"quality metric {name} missing from baseline or candidate evaluation")
        b=float(base[name]); c=float(cand[name]); tolerance=float(rule["max_regression"])
        allowed = b * (1-tolerance) if rule["direction"] == "higher" else b * (1+tolerance)
        metric_passed = c >= allowed if rule["direction"] == "higher" else c <= allowed
        comparisons[name] = {"baseline":b,"candidate":c,"direction":rule["direction"],
            "max_regression":tolerance,"passed":metric_passed}
        passed = passed and metric_passed
    return {"passed":passed,"metrics":comparisons}

def _latency_metric(benchmark: dict[str, Any], key: str) -> float:
    metrics=benchmark.get("metrics") or {}
    value=metrics.get(key)
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(float(value)) or float(value)<=0:
        raise EvidenceContractError(f"benchmark metrics.{key} must be a finite positive number")
    return float(value)

def execute_lightening(adapter, request: dict[str, Any]) -> dict[str, Any]:
    try:
        methods, target = _validate_request(request)
    except (ValueError, EvidenceContractError) as exc:
        return {"status":"rejected","reason":str(exc),"is_real_execution":False}
    manifest = adapter.manifest(); capabilities = manifest.get("capabilities", {})
    enabled = os.getenv("HETEROFORGE_ENABLE_VENDOR_EXECUTION", "false").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return {"status":"plan_only","reason":"vendor execution disabled; no model artifact was modified",
                "is_real_execution":False,"adapter":manifest,"methods":methods}
    if not manifest.get("isolated_execution", False):
        return {"status":"blocked","reason":"adapter_does_not_attest_isolated_execution","is_real_execution":False,"adapter":manifest}
    missing=[method for method in methods if not capabilities.get(METHOD_CAPABILITY[method],False)]
    if missing:
        return {"status":"capability_unavailable","missing_methods":missing,"is_real_execution":False,"adapter":manifest}
    # Establish the target baseline on the exact model, dataset and hardware before changing weights.
    baseline_quality=adapter.evaluate_lightened_model({**request,"model_artifact_id":request["source_model_artifact_id"],
        "model_artifact_hash":request["source_model_hash"], "source_model_hash":request["source_model_hash"],
        "evaluation_manifest_hash":request["evaluation_manifest_hash"],"evaluation_target":"baseline"})
    validate_quality_gate(baseline_quality)
    if baseline_quality.get("evaluation_manifest_hash") != request["evaluation_manifest_hash"]:
        raise EvidenceContractError("baseline quality report does not bind the requested evaluation manifest")
    if baseline_quality.get("model_artifact_hash") != request["source_model_hash"]:
        raise EvidenceContractError("baseline quality report does not bind the source model artifact hash")
    _require_same_hardware(target, baseline_quality.get("hardware_fingerprint"), "baseline quality")
    baseline_benchmark=adapter.benchmark_model({**request,"model_artifact_id":request["source_model_artifact_id"],
        "model_artifact_hash":request["source_model_hash"], "evaluation_target":"baseline","clean_benchmark":True})
    validate_benchmark_evidence(baseline_benchmark)
    _require_same_hardware(target, baseline_benchmark.get("hardware_fingerprint"), "baseline benchmark")
    if baseline_benchmark.get("workload_hash") != request["workload_hash"]:
        raise EvidenceContractError("baseline benchmark workload_hash mismatch")
    if baseline_benchmark.get("model_artifact_hash") != request["source_model_hash"]:
        raise EvidenceContractError("baseline benchmark does not bind the source model artifact hash")
    latency_key=str(request.get("performance_metric") or "latency_p95_ms")
    baseline_latency=_latency_metric(baseline_benchmark,latency_key)
    artifacts=[]; current={**request,"input_artifact_id":request["source_model_artifact_id"],
        "input_artifact_hash":request["source_model_hash"]}
    for method in methods:
        call=getattr(adapter,METHOD_CALL[method],None)
        if not callable(call): return {"status":"adapter_contract_error","method":method,"is_real_execution":True,"artifacts":artifacts}
        cfg=request.get("method_configs",{}).get(method,{})
        if not isinstance(cfg,dict): return {"status":"rejected","reason":f"method_configs.{method} must be an object","is_real_execution":False}
        result=call({**current,"method":method,"method_config":cfg,"previous_artifacts":artifacts})
        if not isinstance(result,dict) or result.get("status")!="completed" or not result.get("artifact_id"):
            return {"status":"method_failed_or_unverifiable","method":method,"result":result,"artifacts":artifacts,"is_real_execution":True}
        if result.get("is_real_execution") is not True:
            raise EvidenceContractError(f"{method} result is not attested as a real isolated execution")
        _require_same_hardware(target, result.get("hardware_fingerprint"), f"{method} transformation")
        validate_artifact_hash(result.get("artifact_hash"))
        if result.get("input_artifact_hash") != current["input_artifact_hash"]:
            raise EvidenceContractError(f"{method} result does not bind the exact input artifact hash")
        artifact={"method":method,"artifact_id":result["artifact_id"],"artifact_hash":result["artifact_hash"],
            "input_artifact_hash":current["input_artifact_hash"],"metadata":result.get("metadata",{})}
        artifacts.append(artifact); current["input_artifact_id"]=result["artifact_id"]
        current["input_artifact_hash"]=result["artifact_hash"]
    candidate_model_hash = current["input_artifact_hash"]
    evaluation=adapter.evaluate_lightened_model({**current,"artifacts":artifacts,"model_artifact_hash":candidate_model_hash,
        "evaluation_target":"candidate","evaluation_manifest_hash":request["evaluation_manifest_hash"]})
    validate_quality_gate(evaluation)
    if evaluation.get("evaluation_manifest_hash") != request["evaluation_manifest_hash"]:
        raise EvidenceContractError("candidate quality report does not bind the requested evaluation manifest")
    if evaluation.get("model_artifact_hash") != candidate_model_hash:
        raise EvidenceContractError("candidate quality report does not bind the transformed model artifact hash")
    _require_same_hardware(target,evaluation.get("hardware_fingerprint"),"candidate quality")
    quality=_quality_compare(baseline_quality,evaluation,request["quality_constraints"])
    if not quality["passed"]:
        return {"status":"quality_regression","is_real_execution":True,"artifacts":artifacts,
            "baseline_quality":baseline_quality,"candidate_quality":evaluation,"quality_comparison":quality}
    benchmark=adapter.benchmark_model({**current,"artifacts":artifacts,"model_artifact_hash":candidate_model_hash,
        "evaluation_target":"candidate","clean_benchmark":True})
    validate_benchmark_evidence(benchmark); _require_same_hardware(target,benchmark.get("hardware_fingerprint"),"candidate benchmark")
    if benchmark.get("workload_hash") != request["workload_hash"]:
        raise EvidenceContractError("candidate benchmark workload_hash mismatch")
    if benchmark.get("model_artifact_hash") != candidate_model_hash:
        raise EvidenceContractError("candidate benchmark does not bind the transformed model artifact hash")
    candidate_latency=_latency_metric(benchmark,latency_key)
    max_regression=float(request.get("max_latency_regression_pct",0.0))
    if not 0 <= max_regression <= 20: raise ValueError("max_latency_regression_pct must be 0-20")
    latency_regression=(candidate_latency-baseline_latency)/baseline_latency*100
    if latency_regression > max_regression:
        return {"status":"performance_regression","is_real_execution":True,"artifacts":artifacts,
            "baseline_benchmark":baseline_benchmark,"candidate_benchmark":benchmark,
            "latency_comparison":{"metric":latency_key,"baseline":baseline_latency,"candidate":candidate_latency,
                "regression_pct":round(latency_regression,3),"max_regression_pct":max_regression}}
    exported=adapter.export_lightened_model({**current,"artifacts":artifacts,"evaluation":evaluation,"benchmark":benchmark,
        "source_model_hash":request["source_model_hash"],"evaluation_manifest_hash":request["evaluation_manifest_hash"]})
    if not isinstance(exported,dict) or exported.get("status")!="completed":
        return {"status":"export_failed","artifacts":artifacts,"evaluation":evaluation,"benchmark":benchmark,"export":exported,"is_real_execution":True}
    if exported.get("is_real_execution") is not True:
        raise EvidenceContractError("model export is not attested as a real isolated execution")
    _require_same_hardware(target, exported.get("hardware_fingerprint"), "model export")
    if exported.get("input_artifact_hash") != candidate_model_hash:
        raise EvidenceContractError("exported model does not bind the final transformed model hash")
    validate_artifact_hash(exported.get("artifact_hash"))
    export_paths = exported.get("artifact_paths")
    if not isinstance(export_paths, list) or not any(isinstance(x, dict) and str(x.get("sha256", "")).lower() == str(exported["artifact_hash"]).lower() for x in export_paths):
        raise EvidenceContractError("model export must provide an artifact_path whose SHA256 matches the exported model")
    return {"status":"completed","is_real_execution":True,"methods":methods,"artifacts":artifacts,
        "artifact_paths":export_paths,
        "artifact_id":exported["artifact_id"],"artifact_hash":exported["artifact_hash"],
        "baseline_quality":baseline_quality,"evaluation":evaluation,"quality_comparison":quality,
        "baseline_benchmark":baseline_benchmark,"benchmark":benchmark,
        "latency_comparison":{"metric":latency_key,"baseline":baseline_latency,"candidate":candidate_latency,
            "regression_pct":round(latency_regression,3),"max_regression_pct":max_regression},
        "export":exported,"hardware_fingerprint":benchmark["hardware_fingerprint"],
        "acceptance":"same-device baseline comparison; quality constraints and real benchmark passed"}
