from __future__ import annotations
from typing import Any
from .vendor_knowledge import get_vendor_profile, normalize_vendor

TASK_STEPS: dict[str, list[dict[str, Any]]] = {
    "adapt": [
        {"id":"freeze_baseline","name":"冻结 NVIDIA 基准与模型版本","owner":"model_analyst","gate":"记录源码 commit/hash、config、依赖锁、框架/CUDA/驱动版本、代表性请求分布；基准结果可复现。","artifact":"baseline_manifest"},
        {"id":"fingerprint_target","name":"采集目标硬件与软件栈指纹","owner":"hardware_analyst","gate":"记录 SKU、设备拓扑、固件/驱动、编译器、Runtime、框架、算子库和通信库的精确版本；未知项显式标记。","artifact":"target_fingerprint"},
        {"id":"vendor_research","name":"检索目标厂商支持矩阵与迁移约束","owner":"compatibility_analyst","gate":"每项支持结论必须映射到版本化公开文档、Adapter 探测或真实测试；证据缺失不得标记为已支持。","artifact":"vendor_evidence_matrix"},
        {"id":"static_diff","name":"模型源码与算子兼容性静态诊断","owner":"model_analyst","gate":"识别 CUDA API、自定义扩展、算子/Shape/Dtype/Layout、图捕获、通信及依赖差异；分类 confirmed/risk/unknown。","artifact":"compatibility_findings"},
        {"id":"implementation_route","name":"选择算子迁移实现路径","owner":"kernel_engineer","gate":"优先目标原生算子库，其次验证过的 DSL/框架后端，最后自研原生 Kernel；每项替换必须有回退方案。","artifact":"operator_mapping"},
        {"id":"patch_plan","name":"生成最小化代码变更计划","owner":"kernel_engineer","gate":"列出文件/符号/代码块、依赖变化、代码 Diff、测试用例和回滚点；未经审批不修改共享仓库。","artifact":"reviewable_patch_plan"},
        {"id":"compile_gate","name":"隔离环境编译与构建验证","owner":"hardware_analyst","gate":"目标版本专用镜像、非特权隔离、资源配额、编译日志和二进制指纹全部留档。","artifact":"build_report"},
        {"id":"operator_parity","name":"算子级数值正确性回归","owner":"validation_agent","gate":"覆盖 Shape/Dtype/Layout/边界条件/多随机种子；与高精度或原生参考实现比较并满足误差阈值。","artifact":"operator_correctness_report"},
        {"id":"model_parity","name":"模型级精度与行为回归","owner":"model_analyst","gate":"目标任务集、生成行为、长上下文、并发和异常路径满足质量门槛；不能以编译成功替代模型级验证。","artifact":"model_parity_report"},
        {"id":"perf_gate","name":"目标设备性能分析与回归","owner":"performance_analyst","gate":"固定软件/硬件指纹、热身、重复测量和同步边界；采集 TTFT/TPOT/P99、吞吐、显存、功耗，Profile 结果与干净计时分开。","artifact":"performance_report"},
        {"id":"release_review","name":"安全审查、产物签名与发布评审","owner":"security_reviewer","gate":"源码/二进制/SBOM/测试/Profiler/硬件指纹可追溯，质量门禁通过，回滚路径明确。","artifact":"release_candidate"}
    ],
    "kernel": [
        {"id":"semantic_contract","name":"恢复算子语义契约","owner":"model_analyst","gate":"明确公式、Shape、Stride、Dtype、Layout、Mask、广播、舍入、随机性和容差；建立可信参考实现。","artifact":"operator_contract"},
        {"id":"target_fingerprint","name":"锁定目标设备与软件栈指纹","owner":"hardware_analyst","gate":"核验设备 SKU、驱动、SDK、Runtime、编译器、框架和算子库版本；探测结果与文档声明分开记录。","artifact":"target_fingerprint"},
        {"id":"library_reuse","name":"优先复用厂商库与已验证资产","owner":"kernel_engineer","gate":"检索原生库、CUTLASS/Triton/Ascend C/MXMACA 等目标版本支持路径；先复用，不为追求自研而重复造轮子。","artifact":"reuse_candidate_matrix"},
        {"id":"bottleneck","name":"基于真实 Trace/Profiler 归因","owner":"performance_analyst","gate":"区分系统调用、Runtime、Kernel、访存和通信层瓶颈；每个假设绑定原始指标和环境指纹。","artifact":"bottleneck_hypotheses"},
        {"id":"implementation_select","name":"选择实现路线与候选搜索空间","owner":"kernel_engineer","gate":"比较厂商原生库、DSL、模板和自定义 Kernel；给出数值风险、编译风险和预期收益，不以模型猜测代替探测。","artifact":"implementation_spec"},
        {"id":"codegen","name":"生成候选代码与可审阅 Diff","owner":"kernel_engineer","gate":"在 disposable workspace 生成最小可审阅修改；记录上下文、模型端点、Skill 版本和源码/候选 hash。","artifact":"kernel_candidate_source"},
        {"id":"compile","name":"隔离编译与产物登记","owner":"hardware_analyst","gate":"仅在版本固定的厂商 Worker 编译；保存完整日志、编译器参数、源代码 hash 和产物 hash。","artifact":"compiled_kernel_candidate"},
        {"id":"correctness","name":"参考实现对照与数值正确性门禁","owner":"validation_agent","gate":"多 Shape、随机种子、边界值、NaN/Inf、精度和容差验证；未通过者不得进入性能比较。","artifact":"correctness_report"},
        {"id":"profile","name":"候选 Kernel 性能归因","owner":"performance_analyst","gate":"采用目标厂商 Profile 工具，记录原始文件和采集开销；Profiler 数据只用于归因，不当作 clean benchmark。","artifact":"kernel_profile"},
        {"id":"benchmark","name":"独立 clean benchmark","owner":"performance_analyst","gate":"去除 Profile 插桩后，至少多次重复测量；绑定设备指纹、Workload hash、原始数据和统计方法。","artifact":"kernel_benchmark"},
        {"id":"pareto","name":"多目标 Pareto 筛选","owner":"performance_analyst","gate":"以正确性为硬约束，比较延迟、吞吐、能耗、内存和稳定性；保留非支配候选。","artifact":"kernel_pareto_frontier"},
        {"id":"regression","name":"集成回归与回滚验证","owner":"security_reviewer","gate":"验证模型级回归、构建复现、依赖兼容和回滚路径；不允许候选破坏原始 NVIDIA 基准或既有硬件后端。","artifact":"kernel_release_validation"},
        {"id":"promotion","name":"Kernel 资产晋升与经验沉淀","owner":"security_reviewer","gate":"登记可复现源码、硬件指纹、工具版本、正确性和实测性能证据；候选默认需人工晋升。","artifact":"versioned_kernel_asset"}
    ],
    "profile": [
        {"id":"scope","name":"定义采集范围与观测问题","owner":"performance_analyst","gate":"明确要回答系统时序、Runtime 调用、Kernel 指标、内存还是通信问题。","artifact":"profiling_scope"},
        {"id":"fingerprint","name":"记录硬件与工具版本","owner":"hardware_analyst","gate":"Profiler/驱动/SDK/Runtime 版本与设备 SKU 匹配；记录采集配置和开销。","artifact":"profiler_fingerprint"},
        {"id":"capture","name":"采集系统 Trace 与 Kernel Metrics","owner":"performance_analyst","gate":"按厂商工具能力选择采集项；Profile 采集与 clean benchmark 分离。","artifact":"raw_profile_artifacts"},
        {"id":"normalize","name":"归一化指标并做质量检查","owner":"performance_analyst","gate":"保留原始单位、采样区间、设备与软件指纹；不猜测缺失单位和指标语义。","artifact":"normalized_profile"},
        {"id":"diagnose","name":"生成证据化瓶颈结论","owner":"performance_analyst","gate":"区分测量事实、推断假设和未知项；每个优化建议指向指标证据。","artifact":"bottleneck_report"}
    ],
    "benchmark": [
        {"id":"workload","name":"定义代表性请求分布","owner":"inference_optimizer","gate":"明确输入/输出长度分位数、并发、到达过程、prefix reuse、SLO 与请求类别。","artifact":"workload_manifest"},
        {"id":"environment","name":"锁定推理引擎和硬件环境","owner":"hardware_analyst","gate":"固定引擎/框架/SDK/驱动/拓扑和模型版本，确认目标引擎可用。","artifact":"benchmark_fingerprint"},
        {"id":"matrix","name":"构建分层基准矩阵","owner":"performance_analyst","gate":"包含 warmup、重复测量、不同输入输出长度/并发和冷/热缓存；控制变量。","artifact":"benchmark_matrix"},
        {"id":"run","name":"目标设备基准执行","owner":"performance_analyst","gate":"真实 Adapter/Worker 执行并关联任务、设备指纹及原始日志；不接受模拟数据作为实测。","artifact":"benchmark_raw_results"},
        {"id":"report","name":"统计置信区间与 SLO Goodput","owner":"performance_analyst","gate":"报告 P50/P95/P99、TTFT、TPOT、吞吐、Goodput、显存和能耗；保存测量方法。","artifact":"benchmark_report"}
    ],
    "inference_tune": [
        {"id":"profile","name":"构建请求分布和服务 SLO","owner":"inference_optimizer","gate":"输入/输出 Token 分位数、并发/到达率、prefix 命中率、请求 mix、TTFT/TPOT/P99 门槛齐备。","artifact":"serving_workload_profile"},
        {"id":"engine_matrix","name":"检查目标引擎与后端能力","owner":"hardware_analyst","gate":"对引擎版本、目标后端、算子覆盖、KV Cache dtype、通信和多卡策略逐项验证。","artifact":"engine_capability_matrix"},
        {"id":"search_space","name":"生成约束搜索空间","owner":"inference_optimizer","gate":"覆盖 TP/PP、batch token、max seqs、chunked prefill、prefix cache、KV dtype、调度器和 Prefill/Decode 拆分。","artifact":"search_space"},
        {"id":"measure","name":"执行多目标参数搜索","owner":"performance_analyst","gate":"每个 Trial 关联真实硬件指标；先满足质量/SLO约束，再比较 Goodput、成本和能耗。","artifact":"measured_trials"},
        {"id":"select","name":"选择部署配置并做稳定性回归","owner":"inference_optimizer","gate":"候选在目标流量分布和故障/突发场景下稳定，保留当前配置及回滚版本。","artifact":"deployment_candidate"}
    ],
    "quantize": [
        {"id":"quality_floor","name":"定义质量底线与目标精度格式","owner":"model_evolution","gate":"明确任务质量阈值、校准数据来源、目标精度格式及硬件 Kernel 支持证据。","artifact":"quantization_contract"},
        {"id":"backend","name":"验证量化后端和算子覆盖","owner":"hardware_analyst","gate":"目标 Runtime 有匹配格式的量化/反量化算子；未验证格式不得假设可用。","artifact":"quantization_backend_matrix"},
        {"id":"calibration","name":"准备校准集和基线评测","owner":"model_evolution","gate":"去重、代表性和数据权限通过审查；保存 FP16/BF16 基线质量。","artifact":"calibration_manifest"},
        {"id":"convert","name":"量化转换与数值检查","owner":"model_evolution","gate":"记录算法、配置、权重产物 hash；完成层级误差和模型级质量回归。","artifact":"quantized_model_candidate"},
        {"id":"target_eval","name":"目标设备性能与质量联合验收","owner":"performance_analyst","gate":"目标硬件实测延迟/吞吐/显存并达到质量底线；否则回滚或换策略。","artifact":"quantization_evaluation"}
    ],
    "distill": [
        {"id":"teacher","name":"冻结教师模型与行为基线","owner":"model_analyst","gate":"教师模型版本、输出协议、数据授权和评估集已固定。","artifact":"teacher_manifest"},
        {"id":"student","name":"设计学生结构与资源预算","owner":"model_evolution","gate":"参数量、层数、隐藏维度、KV Cache 和目标硬件算子映射约束合理。","artifact":"student_spec"},
        {"id":"data","name":"构建蒸馏数据与采样策略","owner":"model_evolution","gate":"覆盖代表性任务与长尾样本；去重、脱敏、质量过滤和数据溯源齐备。","artifact":"distillation_dataset_manifest"},
        {"id":"train","name":"训练、Checkpoint 与早停","owner":"model_evolution","gate":"训练状态可恢复；跟踪 loss、梯度、吞吐、显存和验证质量；明确训练执行器。","artifact":"student_checkpoints"},
        {"id":"evaluate","name":"质量与目标硬件部署评估","owner":"performance_analyst","gate":"在质量门槛下比较大小、延迟、吞吐、内存和成本；未实测不得宣称部署收益。","artifact":"distillation_report"}
    ],
    "lighten": [
        {"id":"freeze_baseline","name":"冻结原始模型质量与性能基线","owner":"model_analyst","gate":"记录原始权重 hash、Tokenizer、数据集、任务指标、推理环境和目标请求分布。","artifact":"teacher_baseline_manifest"},
        {"id":"hardware_fingerprint","name":"获取目标硬件与部署栈指纹","owner":"hardware_analyst","gate":"验证 SKU、驱动、SDK、Runtime、推理框架、dtype 与量化/稀疏 Kernel 能力。","artifact":"target_capability_manifest"},
        {"id":"sensitivity","name":"执行层/通道/算子敏感性分析","owner":"model_evolution","gate":"识别精度敏感层、离群通道、算子热点与不支持的精度/稀疏路径。","artifact":"sensitivity_report"},
        {"id":"candidate_search","name":"联合搜索量化、剪枝与蒸馏候选","owner":"model_evolution","gate":"只使用目标硬件后端明确支持的候选策略；候选配置、随机种子和数据版本可追溯。","artifact":"lightening_candidate_frontier"},
        {"id":"quality_gate","name":"模型质量与行为回归门禁","owner":"validation_agent","gate":"困惑度、任务准确率、生成行为、长上下文和长尾切片达到质量底线，否则淘汰。","artifact":"quality_regression_report"},
        {"id":"runtime_export","name":"导出并验证目标推理 Runtime","owner":"hardware_analyst","gate":"检查权重格式、图/算子覆盖、加载、并发和数值误差；不能以导出成功替代运行验证。","artifact":"runtime_compatibility_report"},
        {"id":"performance_gate","name":"目标硬件性能与成本联合评估","owner":"performance_analyst","gate":"以 clean benchmark 采集 TTFT/TPOT/P99、Goodput、显存、能耗，并与 Profiler 分析区分。","artifact":"target_device_benchmark"},
        {"id":"pareto_select","name":"Pareto 候选筛选、发布与回滚","owner":"security_reviewer","gate":"只晋升满足质量门槛的非支配候选；保留教师模型、原始模型和版本化回滚资产。","artifact":"versioned_lightened_model"}
    ]
}

VENDOR_PROFILING = {
    "nvidia": {"system": "Nsight Systems", "kernel": "Nsight Compute", "route": "system_trace_then_kernel_metrics", "note": "Nsight Compute 可能因硬件计数器采集和 replay 产生额外开销；性能定论使用独立的 clean benchmark。"},
    "muxi": {"system": "mcTracer", "kernel": "mcProfiler", "route": "runtime_trace_then_roofline_resource_metrics", "note": "以目标 MXC SKU 和已安装 MXMACA 版本的工具文档为准；记录采集端/目标端及工具版本。"},
    "ascend": {"system": "CANN Profiling / msProf", "kernel": "msProf + operator debug/analysis tools", "route": "timeline_and_operator_analysis", "note": "依 CANN release、产品型号和具体问题选择性能、精度、内存或算子工具；不要混淆工具版本。"},
}


def build_engineering_plan(task_type: str, vendor: str | None = None, project: dict | None = None, hardware: dict | None = None) -> dict[str, Any]:
    if task_type not in TASK_STEPS:
        raise ValueError(f"unsupported task_type: {task_type}")
    vendor_key = normalize_vendor(vendor or ((hardware or {}).get("vendor")))
    profile = get_vendor_profile(vendor_key) if vendor_key else None
    steps = [dict(step, status="not_started", depends_on=[]) for step in TASK_STEPS[task_type]]
    dependency_map = {}
    if task_type == "kernel":
        dependency_map = {
            "semantic_contract": [], "target_fingerprint": [],
            "library_reuse": ["semantic_contract", "target_fingerprint"],
            "bottleneck": ["semantic_contract", "target_fingerprint"],
            "implementation_select": ["library_reuse", "bottleneck"],
            "codegen": ["implementation_select"], "compile": ["codegen"],
            "correctness": ["compile"], "profile": ["correctness"],
            "benchmark": ["correctness", "profile"], "pareto": ["benchmark"],
            "regression": ["pareto"], "promotion": ["regression"],
        }
    elif task_type == "lighten":
        dependency_map = {
            "freeze_baseline": [], "hardware_fingerprint": [],
            "sensitivity": ["freeze_baseline", "hardware_fingerprint"],
            "candidate_search": ["sensitivity"], "quality_gate": ["candidate_search"],
            "runtime_export": ["quality_gate"], "performance_gate": ["runtime_export"],
            "pareto_select": ["quality_gate", "performance_gate"],
        }
    if dependency_map:
        for step in steps:
            step["depends_on"] = dependency_map.get(step["id"], [])
    else:
        for i in range(1, len(steps)):
            steps[i]["depends_on"] = [steps[i-1]["id"]]
    return {
        "plan_version": "1.1",
        "dag_semantics": "explicit_dependencies_with_parallel_ready_steps",
        "task_type": task_type,
        "vendor": vendor_key or "unknown",
        "vendor_name": profile["display_name"] if profile else (vendor or "待确定目标厂商"),
        "project": {"id": (project or {}).get("id"), "name": (project or {}).get("name"), "model": (project or {}).get("model_name")},
        "hardware": {"id": (hardware or {}).get("id"), "name": (hardware or {}).get("name"), "is_demo": (hardware or {}).get("is_demo")},
        "execution_semantics": "plan_only_until_approved_and_dispatched_to_a_version_pinned_isolated_worker",
        "step_count": len(steps),
        "steps": steps,
        "execution_contract": {"source_and_artifact_hashes_required": True, "hardware_fingerprint_required_for_device_results": True, "correctness_before_performance": True, "human_approval_for_mutation_and_device_execution": True},
        "vendor_toolchain": VENDOR_PROFILING.get(vendor_key, {"system":"需要探测", "kernel":"需要探测", "route":"do_not_assume", "note":"未识别到目标厂商；需要先采集硬件和 SDK 指纹。"}),
        "source_evidence": [{"name": x["name"], "maturity": x["maturity"], "source_urls": x["source_urls"]} for x in (profile["software_stack"] if profile else [])],
        "global_acceptance_gates": ["源码和模型基线可复现", "版本化硬件/软件指纹齐全", "算子级数值正确性通过", "模型级任务质量通过", "目标设备 clean benchmark 通过", "所有产物可溯源且有回滚方案"],
        "critical_unknowns": ["精确设备 SKU 与 SDK/驱动/编译器版本", "目标版本算子与 dtype/shape 支持矩阵", "隔离 GPU Worker 和对应厂商 Adapter 是否已安装"],
        "do_not_claim": ["未执行的编译/Kernel/模型推理", "未采集的 Profiler 数据", "未实测的延迟/吞吐/能耗", "未经模型质量评测的量化/蒸馏收益"],
    }
