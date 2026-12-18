"""Domain-specific planning and evidence gates for the Model Factory optimization core."""
from __future__ import annotations
import hashlib, json, math
from typing import Any
from ..models import ModelFactoryOptimizationJob, ModelFactoryOptimizationTrial, Project, Hardware

MODULES: dict[str, dict[str, Any]] = {
    "operator": {
        "title": "算子与 Kernel 优化",
        "purpose": "将热点算子映射到目标硬件，围绕计算、访存、布局和融合进行可验证优化。",
        "dimensions": ["operator_decomposition", "fusion", "tiling", "memory_layout", "vectorization", "precision", "occupancy"],
        "metrics": ["kernel_p50_us", "kernel_p95_us", "effective_bandwidth_gbps", "occupancy_pct", "register_pressure"],
        "workflow": ["Profiler/模型图热点定位", "算子语义与数值契约提取", "硬件库/DSL/自定义 Kernel 路线选择", "候选配置生成", "编译与工件哈希登记", "真实设备正确性门禁", "Profiler 归因", "清洁 Benchmark", "Pareto 候选与回归门禁"],
        "strategies": ["先复用厂商高性能库", "融合仅在减少 launch/中间访存且不恶化寄存器压力时接受", "按形状簇调优 tile/layout", "保留参考实现与精度容限"],
        "required_evidence": ["source_hash", "executed_artifact_hash", "test_manifest_hash", "workload_hash", "hardware_fingerprint", "raw_profile_artifact", "clean_benchmark_artifact"],
        "operation": "optimize_operator",
    },
    "communication_context": {
        "title": "通信与上下文内容管理优化",
        "purpose": "联合优化通信拓扑、Collective、KV/Prefix Cache、上下文分段与跨实例状态传输。",
        "dimensions": ["collective_selection", "topology_mapping", "kv_cache_reuse", "prefix_cache", "kv_transfer", "context_partition", "compression_offload", "prefill_decode_disaggregation"],
        "metrics": ["collective_p95_ms", "transfer_p95_ms", "effective_bandwidth_gbps", "kv_cache_hit_rate", "kv_bytes_per_token", "context_recompute_tokens", "semantic_similarity"],
        "workflow": ["识别通信/上下文热点", "采集拓扑、网络与 KV 状态", "分析 TP/PP/EP 通信模式", "评估 Prefix/KV Cache 命中与容量", "评估 KV 传输/Offload/压缩策略", "生成通信与内容布局候选", "真实设备与网络测量", "跨请求/多轮负载验证", "质量与尾延迟回归"],
        "strategies": ["按拓扑选择 Collective 算法和并行布局", "共享前缀任务优先评估 Prefix Cache", "P/D 分离只在 TTFT 与 ITL 目标冲突时评估", "KV 传输必须核算额外网络开销", "上下文压缩必须检查语义保真"],
        "required_evidence": ["topology_fingerprint", "network_fingerprint", "workload_hash", "kv_event_trace_hash", "quality_report_hash", "transfer_benchmark_hash"],
        "operation": "optimize_communication",
    },
    "inference_flow": {
        "title": "推理流程与服务链优化",
        "purpose": "联合优化 Prefill/Decode、动态批处理、Speculative Decoding、缓存、路由和服务 SLO。",
        "dimensions": ["prefill_chunking", "decode_batching", "continuous_batching", "speculative_decoding", "prefix_cache", "kv_capacity", "p_d_disaggregation", "model_parallelism", "request_routing"],
        "metrics": ["ttft_p50_ms", "ttft_p95_ms", "itl_p50_ms", "itl_p95_ms", "tokens_per_second", "request_throughput", "gpu_memory_peak_gb", "slo_hit_rate", "output_quality_score"],
        "workflow": ["建立真实请求分布", "拆解 TTFT/ITL/吞吐与尾延迟", "建立 Prefill/Decode 基线", "候选批处理/缓存/并行配置", "按负载曲线进行压力测试", "评估 P/D 分离和 KV 迁移", "质量/输出一致性门禁", "多负载 SLO 回归", "灰度与回滚计划"],
        "strategies": ["短请求优先降低调度开销", "长上下文评估 Chunked Prefill", "Prefill 与 Decode 分别优化目标延迟", "区分吞吐优化和尾延迟优化", "不以单一平均延迟替代 P95/P99"],
        "required_evidence": ["request_distribution_hash", "engine_config_hash", "model_artifact_hash", "quality_report_hash", "load_test_artifact_hash", "hardware_fingerprint"],
        "operation": "optimize_inference",
    },
    "task_scheduling": {
        "title": "算力任务调度与资源编排优化",
        "purpose": "联合优化 GPU/NPU 放置、QoS、准入、抢占、拓扑感知、碎片治理和多租户公平性。",
        "dimensions": ["admission_control", "priority", "gang_scheduling", "topology_aware_placement", "preemption", "gpu_partitioning", "fragmentation", "fairness", "deadline_slo"],
        "metrics": ["queue_wait_p95_s", "gpu_utilization_pct", "memory_fragmentation_pct", "deadline_hit_rate", "tenant_fairness_index", "preemption_recovery_s", "job_throughput"],
        "workflow": ["构建作业画像与资源约束", "采集设备拓扑与集群占用", "评估准入和队列公平性", "生成放置/分区/抢占策略候选", "离线回放真实作业轨迹", "影子调度对照", "小比例灰度", "SLO/公平性/碎片回归", "回滚预案"],
        "strategies": ["长任务与交互任务分层队列", "gang 任务按最小可运行资源集合准入", "按拓扑和显存碎片共同放置", "抢占必须计入 Checkpoint/恢复成本", "公平性与利用率不能单独优化"],
        "required_evidence": ["cluster_snapshot_hash", "job_trace_dataset_hash", "scheduler_config_hash", "fairness_report_hash", "slo_report_hash"],
        "operation": "optimize_scheduling",
    },
}


# Platform-owned metric semantics. A plugin supplies measurements, but it cannot
# choose the direction of improvement or self-report a promotion score.
OBJECTIVE_METRICS: dict[str, dict[str, tuple[str, str]]] = {
    "operator": {
        "latency": ("kernel_p50_us", "lower"),
        "throughput": ("effective_bandwidth_gbps", "higher"),
        "memory": ("register_pressure", "lower"),
    },
    "communication_context": {
        "latency": ("collective_p95_ms", "lower"),
        "throughput": ("effective_bandwidth_gbps", "higher"),
        "memory": ("kv_bytes_per_token", "lower"),
        "quality": ("semantic_similarity", "higher"),
    },
    "inference_flow": {
        "latency": ("ttft_p95_ms", "lower"),
        "throughput": ("tokens_per_second", "higher"),
        "memory": ("gpu_memory_peak_gb", "lower"),
        "quality": ("output_quality_score", "higher"),
        "slo": ("slo_hit_rate", "higher"),
    },
    "task_scheduling": {
        "latency": ("queue_wait_p95_s", "lower"),
        "throughput": ("job_throughput", "higher"),
        "memory": ("memory_fragmentation_pct", "lower"),
        "fairness": ("tenant_fairness_index", "higher"),
        "slo": ("deadline_hit_rate", "higher"),
    },
}


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def build_plan(module_type: str, workload: dict, constraints: dict, objective: str, hardware: Hardware | None) -> dict:
    if module_type not in MODULES:
        raise ValueError("module_type must be operator, communication_context, inference_flow or task_scheduling")
    if objective not in OBJECTIVE_METRICS.get(module_type, {}):
        supported = ", ".join(sorted(OBJECTIVE_METRICS.get(module_type, {})))
        raise ValueError(f"objective '{objective}' is not supported for {module_type}; supported: {supported}")
    if not isinstance(workload, dict) or not workload:
        raise ValueError("workload must be a non-empty object")
    if not isinstance(constraints, dict):
        raise ValueError("constraints must be an object")
    spec = MODULES[module_type]
    vendor = hardware.vendor if hardware else "unbound"
    sku = hardware.name if hardware else "unbound"
    return {
        "version": "model-factory-plan-1.0",
        "module_type": module_type,
        "module_title": spec["title"],
        "hardware_target": {"hardware_id": hardware.id if hardware else None, "vendor": vendor, "device_sku": sku,
                            "sdk": hardware.sdk_name if hardware else None, "sdk_version": hardware.sdk_version if hardware else None,
                            "driver_version": hardware.driver_version if hardware else None},
        "objective": objective,
        "workload_hash": canonical_hash(workload),
        "constraints_hash": canonical_hash(constraints),
        "workflow": spec["workflow"],
        "optimization_dimensions": spec["dimensions"],
        **({"search_space": {"action_endpoint":"/api/inference/search-space/action", "agent_tool":"inference_search_space", "status":"research_only"}, "evolution_endpoint":"/api/algorithm-evolution/action","algorithm_search":{"catalog_endpoint":"/api/model-intelligence/algorithms","search_endpoint":"/api/model-intelligence/algorithms/search","prepare_endpoint":"/api/model-intelligence/algorithms/prepare","agent_tool":"algorithm_atoms","status":"requires_signed_model_quality_for_approximation"}} if module_type=="inference_flow" else {}),
        "candidate_strategies": spec["strategies"],
        "metrics": spec["metrics"],
        "supported_objectives": {k: {"metric": v[0], "direction": v[1]} for k, v in OBJECTIVE_METRICS[module_type].items()},
        "required_evidence": spec["required_evidence"],
        "execution_contract": {"operation": spec["operation"], "is_real_execution_required": True,
            "approval_required": True, "simulator_evidence_accepted_for_promotion": False,
            "plugin_capability_required": spec["operation"], "plan_only_until_trusted_hardware_worker": True},
        "acceptance_gates": ["same_workload_and_target_fingerprint", "numerical_or_quality_correctness", "at_least_5_clean_repetitions_for_performance_metrics",
                             "no_regression_against_approved_baseline", "all_evidence_artifacts_hash_verified", "human_or_ci_promotion"],
        "rollback": "retain approved baseline; do not promote a candidate with missing evidence or failed correctness/SLO gates",
    }


def create_job(db, *, project_id: int, hardware_id: int | None, module_type: str, title: str, objective: str,
               workload: dict, constraints: dict, created_by_run_id: int | None = None) -> ModelFactoryOptimizationJob:
    project = db.get(Project, project_id)
    if not project: raise ValueError("project not found")
    hardware = db.get(Hardware, hardware_id) if hardware_id else None
    if hardware_id and not hardware: raise ValueError("hardware not found")
    if objective not in OBJECTIVE_METRICS.get(module_type, {}):
        supported = ", ".join(sorted(OBJECTIVE_METRICS.get(module_type, {})))
        raise ValueError(f"objective '{objective}' is not supported for {module_type}; supported: {supported}")
    plan = build_plan(module_type, workload, constraints, objective, hardware)
    row=ModelFactoryOptimizationJob(project_id=project_id,hardware_id=hardware_id,created_by_run_id=created_by_run_id,
        module_type=module_type,title=title[:240],objective=objective,status="proposed",
        workload_json=json.dumps(workload,ensure_ascii=False),constraints_json=json.dumps(constraints,ensure_ascii=False),
        plan_json=json.dumps(plan,ensure_ascii=False),result_json=json.dumps({"execution":"not_started","is_real_execution":False},ensure_ascii=False))
    db.add(row);db.flush();return row


def validate_trial_result(job: ModelFactoryOptimizationJob, result: dict) -> dict:
    """Require real Worker attestation and comparable metrics before a trial is trusted.

    The hardware worker separately verifies that evidence_artifact_hash resolves to a
    concrete file under its job output root. This validator checks semantic binding.
    """
    if not isinstance(result,dict) or result.get("status")!="completed" or result.get("is_real_execution") is not True:
        raise ValueError("Model Factory optimization must complete on a real isolated hardware worker")
    plan=json.loads(job.plan_json or "{}")
    if result.get("module_type") != job.module_type:
        raise ValueError("optimization result module_type mismatch")
    if result.get("job_input_sha256") != result.get("request_sha256"):
        raise ValueError("optimization result must bind the exact queued request digest")
    if result.get("workload_hash") != plan.get("workload_hash"):
        raise ValueError("optimization result workload_hash mismatch")
    fingerprint=result.get("hardware_fingerprint")
    if not isinstance(fingerprint,dict) or not fingerprint.get("vendor") or not fingerprint.get("device_sku"):
        raise ValueError("optimization result hardware fingerprint is incomplete")
    if job.hardware_id is None:
        raise ValueError("optimization campaign must be bound to a target hardware device")
    objective=str(job.objective or "latency").lower()
    objective_spec=OBJECTIVE_METRICS.get(job.module_type, {}).get(objective)
    if not objective_spec:
        raise ValueError(f"unsupported objective '{objective}' for {job.module_type}")
    metric_key, direction = objective_spec
    baseline=result.get("baseline_metrics"); candidate=result.get("candidate_metrics")
    if not isinstance(baseline,dict) or not isinstance(candidate,dict) or not baseline or not candidate:
        raise ValueError("baseline_metrics and candidate_metrics are required")
    for key in set(baseline)&set(candidate):
        for name,value in (("baseline",baseline[key]),("candidate",candidate[key])):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name}_metrics.{key} must be a finite number")
    if metric_key not in baseline or metric_key not in candidate:
        raise ValueError(f"objective metric {metric_key} is missing from baseline/candidate metrics")
    base_value=float(baseline[metric_key]); candidate_value=float(candidate[metric_key])
    delta=(base_value-candidate_value) if direction == "lower" else (candidate_value-base_value)
    constraints=json.loads(job.constraints_json or "{}")
    if {"algorithm_validation_contract","algorithm_candidate_digest"} & set(constraints):
        from .algorithm_atoms import validate_report
        contract=constraints.get("algorithm_validation_contract")
        if not isinstance(contract,dict): raise ValueError("algorithm candidate contract required")
        gate=validate_report(contract,constraints.get("algorithm_candidate_digest"),result)
        if result.get("validated_algorithm_evidence")!=gate:
            raise ValueError("algorithm-specific Worker validation required")
    tolerance=float(constraints.get("objective_regression_tolerance_pct", 0.0))
    if not math.isfinite(tolerance) or tolerance < 0 or tolerance > 25:
        raise ValueError("objective_regression_tolerance_pct must be between 0 and 25")
    improvement_pct=(delta/abs(base_value)*100.0) if abs(base_value) > 1e-12 else None
    allowed_regression=(abs(base_value)*tolerance/100.0) if abs(base_value) > 1e-12 else 0.0
    # Multi-objective experiments compare each axis to their paired baseline
    # in the frontier. A slower but higher-quality observation must stay visible.
    joint = bool(constraints.get("algorithm_validation_contract",{}).get("evolution"))
    if not joint and delta < -allowed_regression:
        raise ValueError(f"candidate regresses objective metric {metric_key}: baseline={base_value}, candidate={candidate_value}, direction={direction}")
    if int(result.get("repetitions",0)) < 5:
        raise ValueError("optimization evidence requires at least five clean repetitions")
    evidence_hash=str(result.get("evidence_artifact_hash") or "").lower()
    if len(evidence_hash)!=64 or any(c not in "0123456789abcdef" for c in evidence_hash):
        raise ValueError("evidence_artifact_hash must be a hexadecimal SHA256")
    if not result.get("candidate_key"):
        raise ValueError("candidate_key is required for an auditable optimization trial")
    gates=result.get("quality_gates")
    if not isinstance(gates,dict) or gates.get("correctness") is not True or gates.get("slo") is not True:
        raise ValueError("correctness and SLO quality gates must both pass")
    return {"module_type":job.module_type,"objective":objective,"objective_metric":metric_key,
            "objective_direction":direction,"objective_baseline":base_value,"objective_candidate":candidate_value,
            "objective_improvement_absolute":delta,"objective_improvement_pct":improvement_pct,
            "baseline_metrics":baseline,"candidate_metrics":candidate,"repetitions":int(result["repetitions"]),
            "hardware_fingerprint":fingerprint,"evidence_artifact_hash":evidence_hash,"quality_gates":gates}
