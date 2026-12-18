"""Capability-driven composition plans for the four core AI model-factory pipelines."""
from __future__ import annotations

from typing import Any

from .capability_matcher import match_capabilities

PIPELINES: dict[str, dict[str, Any]] = {
    "training_optimization": {
        "name": "模型训练优化管道", "description": "数据准备、训练执行、训练观测、评测与训练策略优化",
        "stages": [
            ("data", "data_production", "prepare_training_data", ["dataset_validation"]),
            ("train", "training", "execute_training", ["training_run"]),
            ("observe", "monitoring", "observe_training", ["metrics", "logs"]),
            ("evaluate", "evaluation", "evaluate_training_result", ["quality_metrics"]),
            ("optimize", "optimization_strategy", "optimize_training_strategy", ["experiment_comparison"]),
        ]},
    "inference_optimization": {
        "name": "模型推理优化管道", "description": "模型与引擎分析、Kernel/编译、Profiler、基准评测和部署参数优化",
        "stages": [
            ("analyze", "model_design", "analyze_inference_model", ["model_profile"]),
            ("kernel", "kernel_generation", "generate_or_select_kernel", ["kernel_source"]),
            ("compile", "compilation", "compile_inference_artifacts", ["compile_log", "binary_artifact"]),
            ("profile", "profiler_attribution", "attribute_inference_bottlenecks", ["profiler_trace"]),
            ("benchmark", "evaluation", "benchmark_inference", ["latency", "throughput"]),
            ("optimize", "optimization_strategy", "optimize_serving_parameters", ["benchmark_comparison"]),
        ]},
    "model_lightening": {
        "name": "模型轻量化管道", "description": "压缩方案设计、量化/剪枝/蒸馏执行、精度评测和性能验证",
        "stages": [
            ("analyze", "model_design", "analyze_compression_targets", ["model_profile"]),
            ("data", "data_production", "prepare_calibration_or_distillation_data", ["dataset_validation"]),
            ("compress", "optimization_strategy", "execute_quantization_pruning_or_distillation", ["compression_artifact"]),
            ("compile", "compilation", "compile_compressed_model", ["compile_log"]),
            ("evaluate", "evaluation", "evaluate_quality_and_performance", ["quality_metrics", "latency"]),
        ]},
    "heterogeneous_migration": {
        "name": "模型异构卡迁移管道", "description": "目标硬件画像、框架适配、算子迁移、编译执行、Profiler归因和正确性/性能验证",
        "stages": [
            ("fingerprint", "compute_management", "fingerprint_target_hardware", ["hardware_probe"]),
            ("framework", "framework_management", "resolve_framework_compatibility", ["framework_probe"]),
            ("design", "model_design", "analyze_model_operator_compatibility", ["model_profile"]),
            ("kernel", "kernel_generation", "adapt_or_generate_kernels", ["kernel_source"]),
            ("compile", "compilation", "compile_for_target_device", ["compile_log", "binary_artifact"]),
            ("profile", "profiler_attribution", "attribute_target_device_bottlenecks", ["profiler_trace"]),
            ("validate", "testing", "validate_numerical_correctness_and_performance", ["correctness_report", "benchmark"]),
        ]},
}


def compose_pipeline(pipeline_id: str, catalog: list[dict[str, Any]], request: dict[str, Any], *, db=None, project_scope=None) -> dict[str, Any]:
    template = PIPELINES.get(pipeline_id)
    if template is None:
        raise ValueError(f"unsupported pipeline: {pipeline_id}")
    nodes = []
    unresolved = []
    for index, (stage_id, domain, action, evidence_types) in enumerate(template["stages"]):
        stage_request = {**request, "domain": domain, "task_type": request.get("task_type") or pipeline_id,
                         "required_evidence": evidence_types}
        match = match_capabilities(catalog, stage_request, limit=5)
        selected = match["candidates"][0] if match["candidates"] else None
        # A stage remains explicit when no external implementation matches. This lets
        # the native Agent Kernel route it to an internal service instead of silently
        # omitting a required engineering step.
        node = {"id": stage_id, "stage": action, "domain": domain,
                "depends_on": [nodes[-1]["id"]] if nodes else [],
                "implementation": "plugin" if selected else "native_or_unresolved",
                "selected_capability": selected,
                "alternatives": match["candidates"][1:],
                "required_evidence": evidence_types,
                "executable": bool(selected and selected.get("executable")),
                "status": "matched" if selected else "unresolved"}
        nodes.append(node)
        if not selected:
            unresolved.append({"stage": stage_id, "domain": domain, "required_action": action,
                               "reason": "no compatible registered capability; native implementation must be bound"})
    atom_plan = None
    if pipeline_id in {"inference_optimization", "heterogeneous_migration"}:
        if "graph_document" in request and db is not None:
            from ..services.execution_atoms import plan as plan_execution_atoms
            atom_plan = plan_execution_atoms(db, {k: request[k] for k in ("graph_document", "model_config", "model_id", "project_id", "hardware_id") if k in request}, project_scope=project_scope)
        else:
            atom_plan = {"status": "requires_explicit_graph", "execution_authorized": False,
                         "next_step": "export_model_graph_and_call_plan_execution_atoms"}
        for node in nodes:
            if node["id"] == "kernel":
                node["execution_atom_input"] = {"source": "execution_atom_plan", "status": atom_plan["status"],
                    "required_validation": ["abi", "target_compile", "numerical_probes", "model_regression"]}
    return {"api_version": "heteroforge.io/v1", "pipeline_id": pipeline_id,
            **({"execution_atom_plan": atom_plan} if atom_plan is not None else {}),
            "name": template["name"], "description": template["description"],
            "request_context": {k: request.get(k) for k in ("task_type", "hardware", "framework", "model") if request.get(k) is not None},
            "nodes": nodes, "unresolved_stages": unresolved,
            "composition_status": "ready_for_execution" if not unresolved and all(n["executable"] for n in nodes) else "needs_capability_binding",
            "execution_note": "This is a capability composition plan, not evidence that hardware work has run. Dispatch requires a bound native service or loaded plugin implementation."}
