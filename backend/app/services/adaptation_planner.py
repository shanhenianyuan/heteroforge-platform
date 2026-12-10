"""Structured adaptation planning from static evidence and declared target capabilities."""
from __future__ import annotations
from collections import Counter
from typing import Any

VENDOR_HINTS = {
    "Ascend": {
        "runtime": "CANN / torch_npu / AscendC",
        "profiler": "msProf / MindStudio Insight",
        "kernel_path": ["验证 torch_npu / CANN 原生算子覆盖", "评估 AscendC 或已验证多后端 DSL", "对热点 Shape 建立算子回归矩阵"],
    },
    "沐曦": {
        "runtime": "MXMACA / torch_maca（按实际 SDK 版本确认）",
        "profiler": "使用当前 MXMACA SDK 版本提供的性能工具链",
        "kernel_path": ["优先匹配 MXMACA 原生算子库", "确认编译器与 Runtime API 版本", "使用厂商工具采集 Kernel 及模型级性能证据"],
    },
    "摩尔线程": {
        "runtime": "MUSA / torch_musa",
        "profiler": "Moore Perf 系列工具（按 SDK 版本确认）",
        "kernel_path": ["优先匹配 MUSA 原生算子", "核对 MUSA 编译器和 Runtime 支持范围", "针对典型 Shape 建立 Kernel 性能矩阵"],
    },
}

FINDING_ACTIONS = {
    "CUDA_DEVICE_API": ("框架设备抽象", "检查设备判断、流/事件/同步调用是否可由目标框架后端提供。", "目标设备最小张量操作与同步测试"),
    "CUDA_EXTENSION": ("自定义扩展迁移", "定位 C++/CUDA 扩展入口，评估原生算子库、可移植 DSL 或厂商 Kernel 三种路径。", "编译成功、边界 Shape 和数值一致性测试"),
    "NVIDIA_LIBRARY": ("厂商库替换", "确认原 NVIDIA 库调用的数学语义、布局和精度，再选择目标厂商等价算子。", "单算子数值误差与性能对比"),
    "CUDA_KERNEL_LAUNCH": ("Runtime 与 Kernel 迁移", "拆分内存分配、数据复制、同步与 Kernel Launch 语义，不应只做 API 字符串替换。", "内存生命周期、异步执行及多流测试"),
    "TRITON_KERNEL": ("DSL 后端核验", "验证 Triton 版本、后端和语言特性覆盖；不满足时考虑 TileLang 或厂商原生语言。", "目标编译器编译和实际设备执行"),
    "NCCL_DEPENDENCY": ("分布式通信适配", "映射到目标通信库，检查集合通信语义、拓扑和多卡进程组初始化。", "单机多卡 AllReduce / AllGather / AllToAll 测试"),
    "CUDA_DTYPE_ASSUMPTION": ("数值精度适配", "确认格式编码、累加精度、缩放、舍入和硬件/SDK 支持情况。", "精度边界测试与目标硬件算子验证"),
    "CUSTOM_OP_DEPENDENCY": ("第三方算子依赖", "检查对应包是否有目标设备构建，必要时替换为厂商或自研算子。", "动态加载、算子覆盖和端到端回归"),
    "PYTHON_SYNTAX": ("源码质量修复", "先修复语法问题，再进入迁移和执行验证。", "静态检查通过"),
    "SCAN_ERROR": ("人工复核", "扫描器无法读取或分析该文件，需检查编码、格式和文件大小。", "确认源码清单完整"),
}


def build_adaptation_plan(project: dict[str, Any], hardware: dict[str, Any] | None, findings: list[dict[str, Any]], manifest: dict[str, Any] | None = None, model_profile: dict[str, Any] | None = None) -> dict[str, Any]:
    vendor = (hardware or {}).get("vendor", "Unknown")
    hints = VENDOR_HINTS.get(vendor, {
        "runtime": "目标厂商 Runtime（需绑定明确 SDK 版本）",
        "profiler": "目标厂商 Profiler（先导入导出文件，后启用在线采集）",
        "kernel_path": ["查询目标设备原生算子能力", "评估可移植 DSL 与厂商原生 Kernel", "对热点 Shape 完成设备实测"],
    })
    counts = Counter(item.get("code", "UNKNOWN") for item in findings)
    priorities = []
    rank = {"high": 0, "medium": 1, "low": 2}
    for item in sorted(findings, key=lambda f: (rank.get(f.get("severity"), 3), f.get("file_path", ""), f.get("line_number") or 0)):
        category, action, gate = FINDING_ACTIONS.get(item.get("code"), ("人工分析", item.get("recommendation", "复核此问题。"), "补充验证证据"))
        priorities.append({
            "finding_id": item.get("id"), "code": item.get("code"), "priority": "P0" if item.get("severity") == "high" else "P1" if item.get("severity") == "medium" else "P2",
            "workstream": category, "location": {"file": item.get("file_path"), "line": item.get("line_number")},
            "evidence": item.get("evidence", {}), "root_cause": item.get("detail"), "action": action, "validation_gate": gate,
        })
    phases = [
        {"id": "inventory", "name": "环境与模型清点", "status": "ready", "deliverable": "模型画像、源码清单、硬件软件栈指纹"},
        {"id": "compat", "name": "兼容性问题处理", "status": "blocked" if findings else "ready", "deliverable": "逐项问题关闭记录和代码 Diff"},
        {"id": "operator", "name": "算子映射与 Kernel 适配", "status": "planned", "deliverable": "算子覆盖矩阵和目标硬件 Kernel"},
        {"id": "correctness", "name": "正确性与精度验证", "status": "planned", "deliverable": "算子级和模型级数值验证报告"},
        {"id": "performance", "name": "Profiler 与性能优化", "status": "planned", "deliverable": "原始 Trace、性能瓶颈与优化对比"},
        {"id": "serving", "name": "推理部署优化", "status": "planned", "deliverable": "工作负载相关部署配置与实测基线"},
    ]
    return {
        "plan_version": "1.0",
        "planning_mode": "evidence_based_static_plan",
        "execution_mode": "plan_only",
        "is_real_measurement": False,
        "project": {"id": project.get("id"), "name": project.get("name"), "model_name": project.get("model_name")},
        "target": {"vendor": vendor, "hardware": (hardware or {}).get("name"), "runtime_hint": hints["runtime"], "profiler_hint": hints["profiler"], "adapter_manifest": (hardware or {}).get("capabilities", {})},
        "source_summary": {"file_count": (manifest or {}).get("file_count"), "python_file_count": (manifest or {}).get("python_file_count"), "native_source_file_count": (manifest or {}).get("native_source_file_count"), "digest": project.get("source_hash")},
        "model_profile": model_profile or {"status": "not_available"},
        "finding_summary": {"total": len(findings), "by_code": dict(counts), "high": sum(1 for f in findings if f.get("severity") == "high"), "medium": sum(1 for f in findings if f.get("severity") == "medium"), "low": sum(1 for f in findings if f.get("severity") == "low")},
        "priority_backlog": priorities,
        "recommended_kernel_path": hints["kernel_path"],
        "phases": phases,
        "release_gates": ["目标环境指纹固定", "关键算子覆盖率和回退路径明确", "算子级数值验证通过", "模型级能力评测通过", "Profiler 性能结果可复现", "SLO 约束下推理压测通过", "部署包和许可证清单完成"],
        "limitations": ["当前计划依据源码静态证据生成，不代表已完成兼容性验证。", "硬件能力未知项必须通过对应厂商 SDK 和实机探测确认。", "计划不会修改源码、编译 Kernel 或运行模型。"],
    }
