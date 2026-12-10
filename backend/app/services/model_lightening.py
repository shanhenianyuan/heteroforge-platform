from __future__ import annotations
from typing import Any
from ..agent_kernel.vendor_knowledge import normalize_vendor

# Capability catalogs describe public tooling, not proof of support on an installed SKU.
VENDOR_BACKENDS = {
    "nvidia": {
        "backend": "NVIDIA Model Optimizer (ModelOpt)",
        "quantization": ["PTQ", "QAT", "AWQ", "SmoothQuant", "NVFP4", "FP8", "INT8", "INT4", "SVDQuant", "Double Quantization"],
        "pruning": ["structured_pruning", "sparsity", "2:4_sparse", "attention_head_pruning", "MLP_pruning", "depth_pruning"],
        "distillation": ["logits_distillation", "feature_distillation", "quantization_aware_distillation"],
        "deployment": ["TensorRT-LLM", "TensorRT", "vLLM", "SGLang"],
        "evidence": "official_nvidia_model_optimizer_repository_and_docs",
        "source_urls": ["https://github.com/NVIDIA/Model-Optimizer", "https://github.com/NVIDIA/Model-Optimizer/blob/main/docs/source/getting_started/1_overview.rst"],
        "maturity": "public_tooling_documented_version_and_model_dependent",
    },
    "ascend": {
        "backend": "Ascend msModelSlim / vLLM Ascend ModelSlim integration",
        "quantization": ["W8A8", "W8A16", "W4A8", "MXFP8", "MXFP4", "per-channel", "per-token", "mixed_precision", "sensitive_layer_analysis"],
        "pruning": ["requires_version_and_model_specific_validation"],
        "distillation": ["framework_training_backend_required"],
        "deployment": ["MindIE", "vLLM Ascend"],
        "evidence": "official_ascend_msmodelslim_repository_and_vllm_ascend_quantization_guide",
        "source_urls": ["https://github.com/Ascend/msmodelslim", "https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/quantization.html"],
        "maturity": "quantization_documented_release_and_model_dependent",
    },
    "muxi": {
        "backend": "MXMACA-compatible compression adapter (not yet supplied)",
        "quantization": ["generic_PyTorch_or_ONNX_methods_requires_backend_validation"],
        "pruning": ["generic_structured_or_unstructured_requires_backend_validation"],
        "distillation": ["framework_training_backend_requires_validation"],
        "deployment": ["MXMACA-compatible inference runtime after export validation"],
        "evidence": "public_developer_portal_documents_runtime_toolchain_and_profilers_but_dedicated_end_to_end_compression_backend_not_confirmed",
        "source_urls": ["https://developer.metax-tech.com/doc", "https://developer.metax-tech.com/doc?category_ids=61"],
        "maturity": "adapter_required_no_end_to_end_official_backend_claimed",
    },
}

def build_lightening_plan(inputs: dict[str, Any], vendor: str | None, hardware: dict | None, project: dict | None) -> dict:
    key = normalize_vendor(vendor or (hardware or {}).get("vendor")) or "unknown"
    profile = VENDOR_BACKENDS.get(key, {"backend":"not_selected", "quantization":["generic_methods_require_backend_validation"],
        "pruning":["requires_backend_validation"], "distillation":["requires_training_backend"],
        "deployment":["probe_required"], "evidence":"no_vendor_evidence", "source_urls":[],
        "maturity":"unknown"})
    methods = inputs.get("methods") or ["quantization", "pruning", "distillation"]
    methods = [x for x in methods if x in {"quantization", "pruning", "distillation"}] or ["quantization"]
    quality = inputs.get("quality_constraints") or {"min_task_accuracy":0.98, "max_perplexity_regression":0.03}
    target = inputs.get("optimization_target") or ["latency", "throughput", "memory", "energy"]
    return {
        "execution_mode":"plan_only", "is_real_execution":False, "plan_type":"hardware_aware_model_lightening",
        "project":project, "target_hardware":hardware, "vendor":key, "backend_profile":profile, "selected_methods":methods,
        "objective":{"maximize":["SLO_goodput", "throughput"], "minimize":["p50_latency", "p99_latency", "peak_memory", "energy_per_token", "model_storage"],
            "quality_constraints":quality, "optimization_target":target,
            "selection":"Pareto frontier first; weighted utility only among quality-feasible candidates"},
        "method_space":{
            "quantization":{"algorithms":profile["quantization"], "search_dimensions":["weight_bit_width", "activation_bit_width", "group_size", "calibration_samples", "mixed_precision_policy", "sensitive_layer_exclusion"]},
            "pruning":{"algorithms":profile["pruning"], "search_dimensions":["target_sparsity", "structured_granularity", "layerwise_sensitivity", "hardware_sparse_kernel_support"]},
            "distillation":{"algorithms":profile["distillation"], "search_dimensions":["student_depth", "student_width", "teacher_temperature", "logits_kl_weight", "feature_loss_weight", "data_mix", "training_budget"]}},
        "pipeline":[
            {"step":"baseline", "output":"fp16_bf16_model_quality_and_target_device_performance_baseline", "gate":"freeze model hash, data mix, environment fingerprint, task quality and clean latency measurements"},
            {"step":"hardware_probe", "output":"target_hardware_and_runtime_capability_manifest", "gate":"verify SKU, driver, firmware, SDK, compiler, runtime, dtype kernels and inference engine version"},
            {"step":"sensitivity", "output":"layer_channel_operator_sensitivity_report", "gate":"identify sensitive layers and unsupported precision/sparsity paths"},
            {"step":"candidate_search", "output":"quant_prune_distill_candidate_frontier", "gate":"run only methods supported by the selected backend and exact software fingerprint"},
            {"step":"quality_validation", "output":"task_accuracy_perplexity_and_regression_report", "gate":"reject any candidate violating the declared quality floor"},
            {"step":"deployment_validation", "output":"target_runtime_compatibility_report", "gate":"load exported artifact on target inference engine; verify numerical parity and graph/operator coverage"},
            {"step":"performance_validation", "output":"clean_benchmark_and_profiler_evidence", "gate":"measure TTFT/TPOT/P50/P95/P99, goodput, peak memory, energy and stability; separate profiler from clean timing"},
            {"step":"pareto_selection", "output":"versioned_lightened_model_candidate", "gate":"select non-dominated quality/performance/cost candidates and retain rollback to teacher/baseline"}],
        "required_artifacts":["source_model_manifest", "target_hardware_fingerprint", "calibration_or_distillation_data_manifest", "algorithm_config_and_seed", "optimized_model_hash", "quality_report", "runtime_load_report", "profiler_artifact", "clean_benchmark_report", "rollback_manifest"],
        "support_caveats":[
            "公开工具链中明确列出的能力只表示文档/版本声明，不代表当前目标 SKU、模型结构和精度配置已验证。",
            "NVIDIA Model Optimizer 公开支持量化、剪枝、蒸馏等组合优化；仍须按 GPU 架构、ModelOpt 版本及下游 Runtime 验证可用配置。",
            "昇腾 msModelSlim 当前公开资料清晰支持多类模型量化/压缩；本计划不把未明确的通用剪枝/蒸馏能力自动视为已支持。",
            "沐曦公开开发者门户列出 MXMACA、mcTriton、mcApex、mcProfiler、mcTracer 等工具链能力；当前未据此推断其具备与 ModelOpt/msModelSlim 同等完整的官方模型压缩套件。",
            "剪枝必须验证目标硬件是否存在对应结构稀疏 Kernel，否则参数更少不一定推理更快。",
            "蒸馏需要真实 Teacher/Student、训练语料、训练算力和评测执行器，不是一次权重格式转换。"],
        "backend_execution":"not_connected_until_vendor_backend_and_isolated_worker_are_installed"
    }

# Objective directions are deliberately explicit; lower latency/memory/energy/size is better.
METRIC_DIRECTIONS = {
    "slo_goodput": "max",
    "throughput_tokens_per_sec": "max",
    "ttft_p99_ms": "min",
    "tpot_p99_ms": "min",
    "peak_memory_gb": "min",
    "energy_per_token_j": "min",
    "model_size_gb": "min",
}


def select_pareto_candidates(
    candidates: list[dict[str, Any]],
    *,
    quality_constraints: dict[str, Any] | None = None,
    objective_metrics: list[str] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Select only quality-feasible, device-measured candidates and compute a Pareto frontier.

    This function never fabricates missing measurements. Each candidate must carry an
    explicit real-measurement flag, a hardware/software fingerprint, quality metrics,
    and every requested optimization metric. Synthetic/demo observations are rejected.
    """
    import math

    quality = quality_constraints or {"min_task_accuracy": 0.98, "max_perplexity_regression": 0.03}
    metrics = objective_metrics or ["slo_goodput", "throughput_tokens_per_sec", "ttft_p99_ms", "tpot_p99_ms", "peak_memory_gb"]
    metrics = list(dict.fromkeys(x for x in metrics if x in METRIC_DIRECTIONS))
    if not metrics:
        return {"status": "invalid_objectives", "frontier": [], "rejected": [], "dominated": [], "message": "No supported objective metrics were supplied."}

    eligible: list[tuple[dict[str, Any], dict[str, float]]] = []
    rejected: list[dict[str, str]] = []
    for index, candidate in enumerate(candidates or []):
        candidate_id = str(candidate.get("candidate_id") or candidate.get("id") or f"candidate_{index + 1}")
        if candidate.get("is_real_measurement") is not True:
            rejected.append({"candidate_id": candidate_id, "reason": "real_device_measurement_required"})
            continue
        fingerprint = candidate.get("hardware_fingerprint")
        if not isinstance(fingerprint, (dict, str)) or not fingerprint:
            rejected.append({"candidate_id": candidate_id, "reason": "hardware_software_fingerprint_required"})
            continue
        measured = candidate.get("metrics") if isinstance(candidate.get("metrics"), dict) else candidate
        try:
            accuracy = float(measured["task_accuracy"])
            perplexity_regression = float(measured["perplexity_regression"])
        except (KeyError, TypeError, ValueError):
            rejected.append({"candidate_id": candidate_id, "reason": "quality_metrics_missing"})
            continue
        if not math.isfinite(accuracy) or not math.isfinite(perplexity_regression):
            rejected.append({"candidate_id": candidate_id, "reason": "quality_metrics_non_finite"})
            continue
        if not 0.0 <= accuracy <= 1.0 or perplexity_regression < 0.0:
            rejected.append({"candidate_id": candidate_id, "reason": "quality_metrics_out_of_range"})
            continue
        if accuracy < float(quality.get("min_task_accuracy", 0.0)):
            rejected.append({"candidate_id": candidate_id, "reason": "task_accuracy_below_quality_floor"})
            continue
        if perplexity_regression > float(quality.get("max_perplexity_regression", float("inf"))):
            rejected.append({"candidate_id": candidate_id, "reason": "perplexity_regression_exceeds_limit"})
            continue
        values: dict[str, float] = {}
        invalid = None
        for metric in metrics:
            try:
                number = float(measured[metric])
            except (KeyError, TypeError, ValueError):
                invalid = f"missing_objective_metric:{metric}"
                break
            if not math.isfinite(number):
                invalid = f"non_finite_objective_metric:{metric}"
                break
            if number < 0.0:
                invalid = f"negative_objective_metric:{metric}"
                break
            values[metric] = number
        if invalid:
            rejected.append({"candidate_id": candidate_id, "reason": invalid})
            continue
        eligible.append((candidate, values))

    def dominates(left: dict[str, float], right: dict[str, float]) -> bool:
        no_worse = True
        strictly_better = False
        for metric in metrics:
            if METRIC_DIRECTIONS[metric] == "max":
                no_worse &= left[metric] >= right[metric]
                strictly_better |= left[metric] > right[metric]
            else:
                no_worse &= left[metric] <= right[metric]
                strictly_better |= left[metric] < right[metric]
        return bool(no_worse and strictly_better)

    frontier = []
    dominated = []
    for idx, (candidate, values) in enumerate(eligible):
        if any(dominates(other_values, values) for j, (_, other_values) in enumerate(eligible) if j != idx):
            dominated.append(str(candidate.get("candidate_id") or candidate.get("id") or f"candidate_{idx + 1}"))
        else:
            frontier.append({"candidate_id": str(candidate.get("candidate_id") or candidate.get("id") or f"candidate_{idx + 1}"),
                             "metrics": values, "hardware_fingerprint": candidate.get("hardware_fingerprint")})

    # A weighted utility ranks only the already non-dominated set; it never overrides quality gates.
    weight_values = {metric: max(0.0, float((weights or {}).get(metric, 1.0))) for metric in metrics}
    total_weight = sum(weight_values.values()) or 1.0
    ranges = {metric: (min(x["metrics"][metric] for x in frontier), max(x["metrics"][metric] for x in frontier)) for metric in metrics} if frontier else {}
    for item in frontier:
        utility = 0.0
        for metric in metrics:
            low, high = ranges[metric]
            normalized = 1.0 if high == low else (item["metrics"][metric] - low) / (high - low)
            if METRIC_DIRECTIONS[metric] == "min":
                normalized = 1.0 - normalized
            utility += normalized * weight_values[metric]
        item["weighted_utility"] = round(utility / total_weight, 6)
    frontier.sort(key=lambda x: (-x["weighted_utility"], x["candidate_id"]))
    return {
        "status": "frontier_ready" if frontier else "no_eligible_candidates",
        "objective_metrics": metrics,
        "quality_constraints": quality,
        "frontier": frontier,
        "preferred_candidate": frontier[0]["candidate_id"] if frontier else None,
        "dominated": dominated,
        "rejected": rejected,
        "eligible_count": len(eligible),
        "message": "仅在通过质量约束、带设备指纹的真实实测候选中计算 Pareto 前沿。" if frontier else "尚无同时满足实测证据和质量门禁的候选。",
    }
