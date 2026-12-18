"""Durable DB-backed workflow runner.

The worker completes planning and orchestration steps only. Device work is delegated
through explicit hardware adapters; absent capabilities never produce synthetic metrics.
"""
from __future__ import annotations
from datetime import datetime, timezone, timedelta
import json
import os
import time
from sqlalchemy import update
from sqlalchemy.orm import Session
from ..models import Task, Experiment, Kernel, Project, Hardware
from ..db import SessionLocal
from ..services.adaptation_planner import build_adaptation_plan

STAGES = {
    "adapt": ["读取模型画像与兼容性证据", "构建问题优先级和适配路径", "生成可审核的适配计划", "检查发布验证门禁"],
    "profile": ["检查目标硬件 Profiler Adapter", "准备采集配置", "等待厂商 Trace 导入或在线采集插件", "生成采集清单"],
    "benchmark": ["解析模型与请求分布", "构建基准测试矩阵", "检查硬件执行能力", "生成可复现测试计划"],
    "inference_tune": ["解析请求分布画像", "生成工作负载相关参数空间", "检查目标引擎与硬件约束", "生成候选部署策略"],
    "quantize": ["解析量化算法与目标格式", "检查硬件和算子支持声明", "生成校准与质量门禁计划", "生成量化实验定义"],
    "distill": ["分析 Teacher 模型画像", "检查 Student 架构约束", "生成蒸馏数据与损失计划", "生成训练和评测定义"],
    "lighten": ["冻结模型质量与目标硬件性能基线", "分析层/通道/算子敏感性", "联合生成量化、剪枝和蒸馏候选", "执行质量门禁与目标 Runtime 兼容性检查", "生成硬件实测与 Pareto 验收计划"],
    "kernel": ["冻结算子语义契约与参考实现", "解析目标厂商 DSL/Compiler/Runtime 版本", "生成可审阅的候选代码与 Diff", "隔离编译和数值正确性验证", "Profiler 归因与 clean benchmark", "回归、资产登记与版本化交付"],
    "code_validate": ["解析受审批的验证配置", "检查 disposable workspace 与固定容器镜像", "在无网络隔离容器内执行验证", "保存日志、退出码与验证证据"],
}


def _now():
    return datetime.now(timezone.utc)


def _append_log(task: Task, level: str, message: str):
    logs = json.loads(task.logs_json or "[]")
    logs.append({"time": _now().isoformat(), "level": level, "message": message})
    task.logs_json = json.dumps(logs[-500:], ensure_ascii=False)


def claim_next_task() -> int | None:
    """Atomically claim one queued task. Safe for multiple worker processes."""
    db: Session = SessionLocal()
    try:
        task = db.query(Task.id).filter(Task.status == "queued").order_by(Task.created_at.asc(), Task.id.asc()).first()
        if not task:
            return None
        task_id = task[0]
        result = db.execute(
            update(Task).where(Task.id == task_id, Task.status == "queued").values(
                status="running", stage="Worker claimed task", started_at=_now(), progress=1
            )
        )
        db.commit()
        return task_id if result.rowcount == 1 else None
    finally:
        db.close()


def run_task(task_id: int, *, simulate_delay: bool = True):
    db: Session = SessionLocal()
    try:
        task = db.get(Task, task_id)
        if not task or task.status != "running":
            return
        _append_log(task, "info", "任务由独立 Worker 接管；当前执行边界为计划生成，不会在 API/Worker 中执行用户上传代码。")
        db.commit()

        stages = STAGES.get(task.task_type, ["初始化任务", "生成任务说明"])
        for idx, stage in enumerate(stages, 1):
            db.refresh(task)
            if task.status == "cancelled":
                return
            task.stage = stage
            task.progress = min(90, int(idx / len(stages) * 85) + 5)
            _append_log(task, "info", stage)
            db.commit()
            if simulate_delay:
                time.sleep(float(os.getenv("HETEROFORGE_WORKER_STEP_DELAY", "0.15")))

        db.refresh(task)
        if task.status == "cancelled":
            return
        inputs = json.loads(task.input_json or "{}")
        result = build_result(task.task_type, task, inputs, db)
        if isinstance(inputs.get("_agentic_plan"), dict):
            result["agentic_workflow"] = inputs["_agentic_plan"]
        logs = json.loads(task.logs_json or "[]")
        logs.append({"time": _now().isoformat(), "level": "success", "message": "工作流处理完成。请检查 execution_mode 与 is_real_measurement 字段；本任务未产生真实 GPU 测量。"})
        # Conditional finalization prevents a concurrent cancellation from being overwritten.
        finalized = db.execute(
            update(Task).where(Task.id == task.id, Task.status == "running").values(
                result_json=json.dumps(result, ensure_ascii=False), status="completed",
                stage="Plan generated" if result.get("execution_mode") == "plan_only" else "Completed",
                progress=100, finished_at=_now(), logs_json=json.dumps(logs[-500:], ensure_ascii=False)
            )
        )
        if finalized.rowcount != 1:
            db.rollback()
            return
        if task.task_type in {"benchmark", "inference_tune", "quantize", "distill", "lighten", "kernel", "profile", "adapt"}:
            db.add(Experiment(
                project_id=task.project_id, task_id=task.id, category=task.task_type,
                name=task.title, config_json=json.dumps(inputs, ensure_ascii=False),
                metrics_json=json.dumps(result, ensure_ascii=False)
            ))
        db.commit()
    except Exception as exc:
        db.rollback()
        task = db.get(Task, task_id)
        if task and task.status == "running":
            task.status = "failed"
            task.error = f"{type(exc).__name__}: {exc}"
            task.finished_at = _now()
            _append_log(task, "error", task.error)
            db.commit()
    finally:
        db.close()


def _common(task: Task, project: Project | None, hardware: Hardware | None):
    return {
        "execution_mode": "plan_only",
        "is_real_measurement": False,
        "is_real_execution": False,
        "project": project.name if project else None,
        "target_hardware": {"id": hardware.id, "vendor": hardware.vendor, "name": hardware.name, "is_demo": hardware.is_demo} if hardware else None,
        "limitations": [
            "本结果是结构化工作流计划，不代表已在 GPU 上执行。",
            "需要安装并启用对应厂商版本化 Adapter/Worker，才能进行真实编译、推理、Profiler 采集或训练。",
        ],
    }


def _recommend_inference(inputs: dict, hardware: Hardware | None):
    profile = inputs.get("workload_profile") or {}
    kind = str(profile.get("type", "Chat")).lower()
    prompt = int(profile.get("input_tokens_p95", 2048) or 2048)
    output = int(profile.get("output_tokens_p95", 256) or 256)
    concurrency = int(profile.get("concurrency", 8) or 8)
    if kind in {"rag", "long context", "long_context"} or prompt >= 8192:
        strategy = ["优先验证 Chunked Prefill 与长上下文 Attention Kernel", "重点监控 Prefill 时延、KV Cache 占用和 Prefix Cache 命中率", "以输入长度分桶进行 Batch 与 KV Block 搜索"]
        focus = "prefill_and_kv_capacity"
    elif kind in {"agent", "code", "reasoning"} or output >= 1024:
        strategy = ["优先优化 Decode 阶段 TPOT 和有效吞吐", "评估 Prefix Cache、多轮会话 KV 复用和连续批处理", "按输出长度分布压测长尾请求与 P99"]
        focus = "decode_and_session_reuse"
    elif kind in {"batch", "offline"}:
        strategy = ["以离线吞吐和单位 Token 成本为目标", "搜索较大 Batch 与可接受的排队时延", "记录显存峰值、能耗和吞吐稳定性"]
        focus = "offline_goodput"
    else:
        strategy = ["以 TTFT、TPOT 和并发稳定性联合优化", "搜索 Max Num Seqs 与 Max Batched Tokens", "验证 Prefix Cache 和 KV Cache 数据类型"]
        focus = "interactive_latency"
    engines = ["vLLM", "SGLang", "厂商原生推理引擎"]
    return {
        "workload_profile": {"type": profile.get("type", "Chat"), "input_tokens_p95": prompt, "output_tokens_p95": output, "concurrency": concurrency},
        "optimization_focus": focus,
        "engine_candidates": engines,
        "search_dimensions": {
            "tensor_parallel_size": [inputs.get("tensor_parallel_size", 1)],
            "max_num_seqs": sorted(set([max(1, concurrency), max(1, concurrency * 2), max(1, concurrency * 4)])),
            "max_num_batched_tokens": sorted(set([max(1024, min(8192, prompt)), max(4096, min(16384, prompt * 2)), max(8192, min(32768, prompt * 4))])),
            "enable_prefix_caching": [True, False],
            "chunked_prefill": [True, False] if prompt >= 4096 else [False, True],
            "kv_cache_dtype": ["auto", "fp16", "bf16"],
        },
        "strategy": strategy,
        "search_algorithm": "Optuna TPE / Bayesian Optimization + ASHA (adapter-backed measurements required)",
        "objective": "maximize SLO-goodput subject to TTFT/TPOT/P99, quality and memory constraints",
        "hardware_support_status": "unknown_until_adapter_probe" if hardware and hardware.is_demo else "must_validate_engine_backend",
        "required_measurements": ["TTFT p50/p95/p99", "TPOT p50/p95/p99", "request goodput", "output tokens/s", "peak memory", "quality gate"],
    }


def _queue_hardware_execution(db: Session, task: Task, project: Project | None, hardware: Hardware | None,
                              inputs: dict, operation: str, request: dict):
    """Create an explicitly requested device job; never execute vendor SDK code here."""
    if inputs.get("execute_on_hardware") is not True:
        return None
    if not project or not hardware:
        return {"status": "rejected", "reason": "project_and_target_hardware_required",
                "is_real_execution": False}
    from .hardware_jobs import enqueue_hardware_job
    try:
        job = enqueue_hardware_job(db, project_id=project.id, hardware_id=hardware.id,
                                   operation=operation, request=request, task_id=task.id)
        return {"job_id": job.id, "status": "queued", "operation": operation,
                "worker_pool": "dedicated_hardware_worker", "is_real_execution": False,
                "note": "已提交独立 Hardware Worker；完成前不计作实测结果。"}
    except (ValueError, TypeError) as exc:
        return {"status": "rejected", "reason": str(exc), "is_real_execution": False}


def build_result(task_type: str, task: Task, inputs: dict, db: Session):
    project = db.get(Project, task.project_id) if task.project_id else None
    hardware = db.get(Hardware, task.hardware_id) if task.hardware_id else None
    common = _common(task, project, hardware)

    if task_type == "code_validate":
        if not project:
            return {**common, "status": "rejected", "reason": "project_required", "is_real_execution": False}
        from .sandbox_executor import run_validation
        profile = inputs.get("profile", "python_ast")
        validation = run_validation(project, profile)
        return {**common, "status": validation.get("status", "unknown"), "validation": validation,
                "is_real_execution": bool(validation.get("is_real_execution")),
                "acceptance": "passed" if validation.get("status") == "passed" else "not_passed_or_not_executed"}

    if task_type == "adapt":
        findings = []
        if project:
            from ..main_helpers import finding_dicts_for_project
            findings = finding_dicts_for_project(db, project.id)
        plan = build_adaptation_plan(
            {"id": project.id, "name": project.name, "model_name": project.model_name, "source_hash": project.source_hash} if project else {},
            {"vendor": hardware.vendor, "name": hardware.name, "capabilities": json.loads(hardware.capabilities_json or "{}")} if hardware else None,
            findings,
            json.loads(project.source_manifest_json or "{}") if project else {},
            json.loads(project.model_profile_json or "{}") if project else {},
        )
        if project and "graph_document" in inputs:
            from .execution_atoms import plan as execution_plan
            plan["execution_atom_plan"] = execution_plan(db, {
                "project_id": project.id, "hardware_id": hardware.id if hardware else project.target_hardware_id,
                "model_id": project.model_name, "model_config": inputs.get("model_config", {}),
                "graph_document": inputs["graph_document"],
            }, project_scope=project.id)
        return {**common, **plan}

    if task_type == "profile":
        adapter_state = "adapter_scaffold" if hardware and hardware.is_demo else "adapter_probe_required"
        job = _queue_hardware_execution(db, task, project, hardware, inputs, "capture_profile", {
            "profile_config": inputs.get("profile_config", {}), "model_name": inputs.get("model_name"),
            "kernel_id": inputs.get("kernel_id"), "capture_seconds": inputs.get("capture_seconds", 30),
        })
        return {**common, "status": "awaiting_profiler_capture_or_import", "adapter_state": adapter_state,
                "hardware_execution": job, "supported_ingest": ["CSV", "JSON"],
                "metrics_to_collect": ["kernel_latency", "compute_utilization", "memory_bandwidth", "occupancy", "launch_overhead", "communication_latency"],
                "next_step": "使用厂商 Profiler 导出文件并在性能分析中心导入，或部署实现 capture_profile 的硬件插件。"}

    if task_type == "benchmark":
        workload = inputs.get("workload_profile") or inputs.get("workload") or {"type": "Chat", "input_tokens_p95": 2048, "output_tokens_p95": 256, "concurrency": 8}
        job = _queue_hardware_execution(db, task, project, hardware, inputs, "benchmark_model", {
            "model_name": inputs.get("model_name", project.model_name if project else None),
            "model_path": inputs.get("model_path"), "engine": inputs.get("engine", "vllm"),
            "workload_profile": workload, "benchmark_config": inputs.get("benchmark_config", {}),
        })
        return {**common, "status": "benchmark_plan_ready", "hardware_execution": job,
                "workload_profile": workload, "matrix": {"input_length_buckets": [512, 2048, 8192, 32768], "output_length_buckets": [128, 512, 1024], "concurrency": [1, 4, 8, 16, 32], "warmup_requests": 20, "measurement_repetitions": 5}, "metrics_schema": ["TTFT", "TPOT", "P50/P95/P99", "goodput", "output_tokens_per_second", "peak_memory", "energy_per_token"], "measurements": None, "status_note": "尚未完成可信硬件 Worker 任务前，measurement 保持 null。"}

    if task_type == "inference_tune":
        result = {**common, "status": "search_plan_ready", "recommended_search": _recommend_inference(inputs, hardware), "measured_trials": [], "measurement_status": "not_run"}
        if project and "graph_document" in inputs:
            from .execution_atoms import plan as execution_plan
            result["execution_atom_plan"] = execution_plan(db, {
                "project_id": project.id, "hardware_id": hardware.id if hardware else project.target_hardware_id,
                "model_id": project.model_name, "model_config": inputs.get("model_config", {}),
                "graph_document": inputs["graph_document"],
            }, project_scope=project.id)
        return result

    if task_type == "quantize":
        method = inputs.get("method", "AWQ")
        dtype = inputs.get("dtype", "INT4")
        capabilities = json.loads(hardware.capabilities_json or "{}") if hardware else {}
        declared_dtypes = capabilities.get("dtypes")
        dtype_status = "declared_supported" if isinstance(declared_dtypes, list) and dtype in declared_dtypes else "unknown_requires_vendor_validation"
        job = _queue_hardware_execution(db, task, project, hardware, inputs, "quantize_model", {
            "method": method, "dtype": dtype, "model_name": inputs.get("model_name", project.model_name if project else None),
            "model_path": inputs.get("model_path"), "calibration_dataset": inputs.get("calibration_dataset"),
            "calibration_samples": int(inputs.get("calibration_samples", 256)), "configuration": inputs.get("configuration", {}),
        })
        return {**common, "status": "quantization_plan_ready", "hardware_execution": job,
                "method": method, "target_dtype": dtype, "target_dtype_status": dtype_status, "calibration_samples": int(inputs.get("calibration_samples", 256)), "pipeline": ["准备校准语料并进行数据质量检查", "执行算法后端量化与权重转换", "验证目标 GPU 对应反量化/量化 Kernel", "运行困惑度和任务评测", "运行目标工作负载推理性能测试"], "quality_gate": {"status": "not_evaluated", "required_metrics": ["perplexity", "task_accuracy", "format_support", "latency", "memory"]}, "backend_execution": "queued" if job and job.get("status") == "queued" else "not_connected"}

    if task_type == "lighten":
        from .model_lightening import build_lightening_plan
        vendor=hardware.vendor if hardware else inputs.get("vendor")
        project_data={"id":project.id,"name":project.name,"model_name":project.model_name,"source_hash":project.source_hash} if project else None
        hardware_data={"id":hardware.id,"vendor":hardware.vendor,"name":hardware.name,"architecture":hardware.architecture,"sdk_name":hardware.sdk_name,"sdk_version":hardware.sdk_version,"driver_version":hardware.driver_version,"is_demo":hardware.is_demo,"capabilities":json.loads(hardware.capabilities_json or "{}")} if hardware else None
        plan=build_lightening_plan(inputs,vendor,hardware_data,project_data)
        plan["candidate_configuration"]={"quantization":inputs.get("quantization",{}),"pruning":inputs.get("pruning",{}),"distillation":inputs.get("distillation",{})}
        plan["calibration_dataset"]={"samples":int(inputs.get("calibration_samples",256)),"source":inputs.get("calibration_dataset","not_selected"),"data_governance":"required_before_execution"}
        # Never accept client-supplied candidate metrics as device evidence. Trusted
        # adapter workers call the internal Pareto selector after collecting artifacts.
        from ..adapters.registry import get_adapter
        adapter_manifest=get_adapter(str(vendor or "unknown")).manifest()
        plan["execution_adapter"]={"vendor":adapter_manifest.get("vendor"),"adapter_version":adapter_manifest.get("adapter_version"),
            "configured":adapter_manifest.get("configured",False),"capabilities":adapter_manifest.get("capabilities",{})}
        plan["candidate_selection"]={"status":"awaiting_trusted_adapter_measurements","frontier":[],"preferred_candidate":None,
            "message":"候选指标只允许由受信任的硬件 Adapter/Worker 产生；客户端提交的自报数据不会进入 Pareto 决策。"}
        job = _queue_hardware_execution(db, task, project, hardware, inputs, "lighten_model", {
            "methods": plan.get("selected_methods", []), "project_id": task.project_id,
            "hardware_id": task.hardware_id, "model_name": project.model_name if project else inputs.get("model_name"),
            "model_path": inputs.get("model_path"), "configuration": plan["candidate_configuration"],
            "calibration_dataset": inputs.get("calibration_dataset"),
            "quality_constraints": plan.get("quality_constraints", {}),
        })
        plan["hardware_execution"] = job
        plan["candidate_selection"] = {"status":"awaiting_trusted_adapter_measurements", "frontier":[], "preferred_candidate":None,
            "message":"只有专用 Hardware Worker 返回真实设备证据后才允许进入 Pareto 选择。"}
        return {**common,**plan}

    if task_type == "distill":
        layers = int(inputs.get("layers", 24))
        hidden = int(inputs.get("hidden_size", 2048))
        heads = int(inputs.get("attention_heads", 16))
        errors = []
        if not 2 <= layers <= 256: errors.append("layers 必须在 2 到 256 之间")
        if not 128 <= hidden <= 32768: errors.append("hidden_size 必须在 128 到 32768 之间")
        if heads < 1 or hidden % heads != 0: errors.append("hidden_size 必须能被 attention_heads 整除")
        job = None
        if not errors:
            job = _queue_hardware_execution(db, task, project, hardware, inputs, "distill_model", {
                "teacher": inputs.get("teacher", project.model_name if project else None),
                "student_candidate": {"layers": layers, "hidden_size": hidden, "attention_heads": heads},
                "dataset": inputs.get("dataset"), "training_config": inputs.get("training_config", {}),
            })
        return {**common, "status": "distillation_plan_ready" if not errors else "invalid_student_candidate", "hardware_execution": job,
                "teacher": inputs.get("teacher", project.model_name if project else "Teacher model"), "student_candidate": {"layers": layers, "hidden_size": hidden, "attention_heads": heads, "head_dim": hidden // heads if heads else None, "architecture_validation": "passed_basic_constraints" if not errors else "failed", "validation_errors": errors}, "loss_plan": [{"name": "causal_lm", "purpose": "学生模型基础语言建模"}, {"name": "logits_kl", "purpose": "匹配教师模型输出分布"}, {"name": "hidden_alignment", "purpose": "可选中间层特征对齐，需处理层映射和维度投影"}, {"name": "task_loss", "purpose": "保留目标业务任务能力"}], "training_pipeline": ["数据去重与安全过滤", "Teacher 生成 logits/响应或中间层目标", "Student 训练与 checkpoint", "定期验证损失、梯度、吞吐和显存", "质量评测和目标硬件推理评测"], "training_execution": "queued" if job and job.get("status") == "queued" else "not_connected"}

    if task_type == "kernel":
        supplied_source = str(inputs.get("source_code", ""))
        source_code = supplied_source or "// Candidate record only. No kernel source was generated or compiled.\n// Connect a Kernel Agent and target vendor compiler Worker to produce a validated implementation."
        kernel = Kernel(
            name=inputs.get("name", "Generated operator candidate"), operator=inputs.get("operator", "custom_op"),
            vendor=inputs.get("vendor", "Portable"), hardware=inputs.get("hardware", hardware.name if hardware else "Target GPU"),
            language=inputs.get("language", "TileLang"), dtype=inputs.get("dtype", "FP16"), source_code=source_code,
            shape_profile=inputs.get("shape_profile", "unverified"), correctness="unverified"
        )
        db.add(kernel); db.flush()
        job = None
        if supplied_source:
            job = _queue_hardware_execution(db, task, project, hardware, inputs, "compile_kernel", {
                "kernel_id": kernel.id, "source_code": supplied_source, "source_hash": __import__("hashlib").sha256(supplied_source.encode()).hexdigest(),
                "language": kernel.language, "dtype": kernel.dtype, "shape_profile": kernel.shape_profile,
                "compiler_config": inputs.get("compiler_config", {}),
            })
        return {**common, "kernel_id": kernel.id, "kernel_name": kernel.name, "hardware_execution": job,
                "asset_status": "candidate_unverified", "source_provided_by_user": bool(supplied_source), "code_generated": False, "compile_status": "queued" if job and job.get("status") == "queued" else "not_run", "correctness": "not_verified", "next_step": "只有专用 Hardware Worker 完成可信编译与数值回归后，Kernel 才能晋升。"}

    return {**common, "status": "plan_ready"}


def requeue_stale_tasks(stale_seconds: int = 1800) -> int:
    """Requeue tasks left running by a dead worker after a conservative lease timeout."""
    db: Session = SessionLocal()
    try:
        cutoff = _now() - timedelta(seconds=max(60, stale_seconds))
        stale = db.query(Task).filter(Task.status == "running", Task.started_at < cutoff).all()
        for task in stale:
            task.status = "queued"
            task.stage = "Requeued after stale worker lease"
            task.progress = min(task.progress, 90)
            task.started_at = None
            _append_log(task, "warning", "检测到超过租约时限的运行任务，已重新放回队列。请确认外部执行器未残留运行进程。")
        db.commit()
        return len(stale)
    finally:
        db.close()
