"""Evidence-aware, Agent-callable model and FlagTree backend capability profiles.

This module intentionally separates *documented compiler/backend support* from
SKU-specific device facts that require a live device probe. Unknown values remain
None; the registry never fabricates device specifications or benchmark numbers.
"""
from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
from typing import Any
import re

PROFILE_SCHEMA_VERSION = "1.0"
FLAGTREE_SOURCE = "https://github.com/FlagOpen/FlagTree"

# The backend identifiers below are taken from FlagTree's published multi-backend
# support matrix. CPU is one backend with two documented target architectures.
# TileIR is deliberately a compiler target variant, not a separate chip vendor.
_FLAGTREE_BACKENDS = [
    ("nvidia", "NVIDIA", "GPU", "main", "3.6.x", ["CUDA", "Triton", "TileLang", "TileIR"]),
    ("amd", "AMD", "GPU", "main", "3.6.x", ["ROCm", "Triton"]),
    ("enflame", "燧原 Enflame", "GPU", "main", "3.6.x", ["Triton"]),
    ("iluvatar", "天数智芯 Iluvatar", "GPU", "main", "3.6.x", ["Triton"]),
    ("hcu", "海光 HYGON", "GPU", "main", "3.6.x", ["Triton"]),
    ("mthreads", "摩尔线程 Moore Threads", "GPU", "main", "3.6.x", ["MUSA", "Triton"]),
    ("damoacademy", "达摩院 DAMO Academy", "GPU", "main", "3.6.x", ["Triton"]),
    ("ascend", "华为昇腾 Ascend", "NPU", "triton_v3.5.x", "3.5.x", ["CANN", "AscendC", "Triton"]),
    ("rpu", "辉羲 Huixi", "Accelerator", "main", "3.6.x", ["Triton"]),
    ("metax", "沐曦 MetaX", "GPU", "main", "3.6.x", ["MXMACA", "Triton"]),
    ("sunrise", "曦望 Sunrise", "Accelerator", "main", "3.6.x", ["Triton"]),
    ("xpu", "KLX", "Accelerator", "main", "3.6.x", ["Triton"]),
    ("ppu", "平头哥 T-Head", "Accelerator", "main", "3.6.x", ["Triton"]),
    ("spacemit", "进迭时空 SpacemiT", "CPU/Accelerator", "main", "3.6.x", ["Triton"]),
    ("tsingmicro", "清微 Tsingmicro", "Accelerator", "triton_v3.7.x", "3.7.x", ["Triton"]),
    ("evas", "奕行 EVAS", "Accelerator", "main", "3.6.x", ["Triton"]),
    ("intellifusion", "云天励飞 Intellifusion", "Accelerator", "triton_v3.8.x", "3.8.x", ["Triton"]),
    ("aipu", "ARM AIPU", "NPU", "triton_v3.3.x", "3.3.x", ["Triton"]),
    ("cpu", "CPU", "CPU", "triton_v3.3.x", "3.3.x", ["Triton"]),
    ("cambricon", "寒武纪 Cambricon", "MLU", "triton_v3.2.x", "3.2.x", ["Neuware", "Triton"]),
]

# TLE extension checkmarks transcribed from the published FlagTree table.
# None means the documentation table does not state support either way.
_TLE = {
    "nvidia": {"version": "3.6", "lite": True, "struct": True, "raw": True, "common_ir": True},
    "amd": {"version": "3.6", "lite": True, "struct": True, "raw": None, "common_ir": True},
    "enflame": {"version": "3.6", "lite": True, "struct": True, "raw": True, "common_ir": True},
    "iluvatar": {"version": "3.6", "lite": True, "struct": True, "raw": True, "common_ir": True},
    "hcu": {"version": "3.6", "lite": True, "struct": True, "raw": True, "common_ir": True},
    "mthreads": {"version": "3.6", "lite": True, "struct": True, "raw": None, "common_ir": True},
    "metax": {"version": "3.6", "lite": True, "struct": True, "raw": None, "common_ir": True},
    "sunrise": {"version": "3.6", "lite": True, "struct": True, "raw": None, "common_ir": None},
    "xpu": {"version": "3.6", "lite": None, "struct": True, "raw": True, "common_ir": None},
    "ppu": {"version": "3.6", "lite": True, "struct": True, "raw": True, "common_ir": None},
    "spacemit": {"version": "3.6", "lite": True, "struct": None, "raw": None, "common_ir": None},
    "tsingmicro": {"version": "3.7", "lite": True, "struct": True, "raw": None, "common_ir": None},
    "ascend": {"version": "3.5", "lite": None, "struct": True, "raw": True, "common_ir": True},
}


def _dimension_record(value: Any = None, *, evidence: str = "requires_device_probe", source: str | None = None) -> dict[str, Any]:
    return {"value": value, "evidence_status": evidence, "source": source}


def _hardware_profile(row: tuple) -> dict[str, Any]:
    backend_id, name, kind, branch, triton_version, toolchains = row
    tle = _TLE.get(backend_id, {"version": None, "lite": None, "struct": None, "raw": None, "common_ir": None})
    documented = {"status": "documented_backend", "source": FLAGTREE_SOURCE, "branch": branch,
                  "triton_version": triton_version}
    adapter_map = {
        "nvidia": ["NVIDIA"], "metax": ["MetaX", "沐曦"], "ascend": ["Ascend", "Huawei Ascend", "昇腾"],
        "mthreads": ["Moore Threads", "摩尔线程"], "cambricon": ["寒武纪"], "hcu": ["海光"],
    }
    return {
        "id": backend_id, "name": name, "kind": kind, "profile_type": "hardware_backend",
        "support": documented,
        "aliases": adapter_map.get(backend_id, []),
        "target_variants": ["arm64", "x86_64"] if backend_id == "cpu" else [],
        "toolchains": toolchains,
        "hardware": {
            "compute": {"matrix_units": _dimension_record(), "simt_or_vector_units": _dimension_record(),
                         "special_function_units": _dimension_record(), "supported_numeric_formats": _dimension_record()},
            "memory": {"hbm_or_device_memory": _dimension_record(), "cache_hierarchy": _dimension_record(),
                       "shared_or_sram": _dimension_record(), "register_file": _dimension_record(),
                       "measured_bandwidth_gbps": _dimension_record()},
            "parallelism": {"execution_group": _dimension_record(), "warp_wavefront_or_subgroup": _dimension_record(),
                            "block_grid_model": _dimension_record(), "max_threads_per_block": _dimension_record()},
            "instructions": {"matrix_instructions": _dimension_record(), "memory_instructions": _dimension_record(),
                             "synchronization_instructions": _dimension_record(), "native_assembly": _dimension_record()},
            "communication": {"peer_to_peer": _dimension_record(), "collectives": _dimension_record(),
                              "fabric": _dimension_record(), "multi_node": _dimension_record()},
            "compiler": {"flagtree_branch": _dimension_record(branch, evidence="documented", source=FLAGTREE_SOURCE),
                         "triton_version": _dimension_record(triton_version, evidence="documented", source=FLAGTREE_SOURCE),
                         "toolchains": _dimension_record(toolchains, evidence="documented", source=FLAGTREE_SOURCE),
                         "tle_extensions": {k: _dimension_record(v, evidence="documented" if v is not None else "not_listed",
                                                                     source=FLAGTREE_SOURCE)
                                            for k, v in {"version": tle["version"], "lite": tle["lite"], "struct": tle["struct"],
                                                         "raw": tle["raw"], "common_ir": tle["common_ir"]}.items()},
                         "optimization_passes": _dimension_record()},
            "profiling": {"profiler": _dimension_record(), "hardware_counters": _dimension_record(),
                          "trace_support": _dimension_record()},
            "performance": {"operator_shape_benchmarks": _dimension_record(), "roofline": _dimension_record(),
                            "kernel_latency_distribution": _dimension_record(), "benchmark_count": _dimension_record(0, evidence="no_measurements")},
        },
        "runtime_adapter": {"registered_aliases": adapter_map.get(backend_id, []),
                            "runtime_ready": False, "probe_status": "not_probed",
                            "execution_status": "not_connected",
                            "note": "FlagTree 编译后端记录不等于 HeteroForge 本机已安装 SDK、驱动或可执行设备。"},
        "profile_completeness": {"documented_compiler_support": True, "sku_level_device_facts": "requires_device_probe",
                                 "performance_evidence": "no_measurements"},
    }


HARDWARE_PROFILES = {row[0]: _hardware_profile(row) for row in _FLAGTREE_BACKENDS}
HARDWARE_PROFILES["tileir"] = {
    "id": "tileir", "name": "NVIDIA TileIR", "kind": "compiler_target", "profile_type": "compiler_variant",
    "parent_backend": "nvidia", "support": {"status": "documented_compiler_variant", "source": FLAGTREE_SOURCE,
                                               "note": "TileIR 属于 NVIDIA 编译目标路径，不代表独立硬件型号。"},
    "hardware": None, "runtime_adapter": {"runtime_ready": False, "probe_status": "not_applicable"},
}

# Curated reference set; benchmark/spec fields are intentionally not asserted.
MODEL_PROFILES = {
    "deepseek-v2": {"id":"deepseek-v2","name":"DeepSeek-V2","publisher":"DeepSeek","family":"DeepSeek-V2",
        "architecture":"MoE + MLA","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"see official model card"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/deepseek-ai/DeepSeek-V2","profile_status":"publisher_model_card",
        "architecture_notes":["使用 Multi-head Latent Attention (MLA) 与 DeepSeekMoE；尺寸与部署参数应按具体仓库 revision 读取。"]},
    "deepseek-v3": {"id":"deepseek-v3","name":"DeepSeek-V3","publisher":"DeepSeek","family":"DeepSeek-V3",
        "architecture":"MoE + MLA + MTP","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"MIT"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/deepseek-ai/DeepSeek-V3","profile_status":"publisher_model_card",
        "architecture_notes":["MLA、DeepSeekMoE 与 MTP；实际配置以模型仓库 revision 为准。"]},
    "deepseek-v3.2": {"id":"deepseek-v3.2","name":"DeepSeek-V3.2","publisher":"DeepSeek","family":"DeepSeek-V3",
        "architecture":"MoE + MLA + DSA","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"MIT"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/deepseek-ai/DeepSeek-V3.2","profile_status":"publisher_model_card",
        "architecture_notes":["在 MLA 路线上增加 DeepSeek Sparse Attention (DSA) 与 Lightning Indexer。"]},
    "deepseek-v4-pro": {"id":"deepseek-v4-pro","name":"DeepSeek-V4 Pro","publisher":"DeepSeek","family":"DeepSeek-V4",
        "architecture":"MoE + CSA + HCA + mHC","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"MIT"},"serving":["vLLM","SGLang","DeepInfer (model-scoped; verify release)"],
        "source":"https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro","profile_status":"publisher_model_card",
        "architecture_notes":["V4 使用 CSA 与 HCA 混合注意力路线，不应将 MLA 画像套用到 V4。"]},
    "deepseek-v4-flash": {"id":"deepseek-v4-flash","name":"DeepSeek-V4 Flash","publisher":"DeepSeek","family":"DeepSeek-V4",
        "architecture":"MoE + CSA + HCA + mHC","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"MIT"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash","profile_status":"publisher_model_card",
        "architecture_notes":["模型具体层配置、压缩倍率与精度应由当前权重 config 读取。"]},
    "deepseek-v4.1-flash": {"id":"deepseek-v4.1-flash","name":"DeepSeek-V4.1-Flash","publisher":"DeepSeek","family":"DeepSeek-V4",
        "architecture":"CED + CSA2 + mHC","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"MIT"},"serving":["DeepInfer (model-scoped)","vLLM (verify exact release)","SGLang (verify exact release)"],
        "source":"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash","profile_status":"publisher_model_card",
        "architecture_notes":["官方术语为 CED (Causal Encoder–Decoder)；CSA2 的层间模式以官方仓库为准。"]},
    "kimi-k2-base": {"id":"kimi-k2-base","name":"Kimi K2 Base","publisher":"Moonshot AI","family":"Kimi-K2",
        "architecture":"MoE + MLA","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"review official model card"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/moonshotai/Kimi-K2-Base","profile_status":"publisher_model_card",
        "architecture_notes":["模型家族采用 MLA 与 MoE；尺寸和细节以指定 revision 为准。"]},
    "qwen3-235b-a22b-instruct-2507": {"id":"qwen3-235b-a22b-instruct-2507","name":"Qwen3-235B-A22B-Instruct-2507","publisher":"Alibaba Qwen","family":"Qwen3",
        "architecture":"MoE + GQA","parameters":{"total":"235B","active":"22B"},"context_tokens":262144,"modalities":["text"],
        "weights":{"status":"public","license":"Apache-2.0"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507","profile_status":"publisher_model_card",
        "architecture_notes":["参数规模与官方模型卡一致；实际 KV head、专家与上下文配置必须读取仓库 config。"]},
    "llama4-scout": {"id":"llama4-scout","name":"Llama 4 Scout","publisher":"Meta","family":"Llama 4",
        "architecture":"Multimodal MoE","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text","image"],
        "weights":{"status":"public","license":"Llama 4 Community License"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct","profile_status":"publisher_model_card",
        "architecture_notes":["多模态 MoE；配置与许可证按仓库 revision 审核。"]},
    "llama4-maverick": {"id":"llama4-maverick","name":"Llama 4 Maverick","publisher":"Meta","family":"Llama 4",
        "architecture":"Multimodal MoE","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text","image"],
        "weights":{"status":"public","license":"Llama 4 Community License"},"serving":["vLLM","SGLang"],
        "source":"https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct","profile_status":"publisher_model_card",
        "architecture_notes":["多模态 MoE；配置与许可证按仓库 revision 审核。"]},
    "minimax-m2.1": {"id":"minimax-m2.1","name":"MiniMax-M2.1","publisher":"MiniMax","family":"MiniMax-M2",
        "architecture":"MoE (metadata only)","parameters":{"total":None,"active":None},"context_tokens":None,"modalities":["text"],
        "weights":{"status":"public","license":"review official model card"},"serving":["vLLM (verify release)","SGLang (verify release)"],
        "source":"https://huggingface.co/MiniMaxAI/MiniMax-M2.1","profile_status":"repository_metadata",
        "architecture_notes":["只记录仓库存在性与公开权重状态；未核验的子单元不关联。"]},
    "deepseek-v4.1-flash-1017": {"id":"deepseek-v4.1-flash-1017","name":"DeepSeek-V4.1-Flash-1017","publisher":"DeepSeek","family":"DeepSeek-V4.1",
        "architecture":"MoE + CED + CSA2 + mHC","parameters":{"total":"763B","active":None},"context_tokens":1000000,"modalities":["text","image"],
        "weights":{"status":"public","license":"MIT"},"serving":["DeepInfer (model-scoped; verify exact release)","vLLM (verify exact release)","SGLang (verify exact release)"],
        "source":"https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017","profile_status":"publisher_model_card",
        "architecture_notes":["1017 为独立模型仓库 revision/发布条目；与早期 V4.1-Flash 画像并存，不覆盖旧版本。官方架构说明为 CED/CSA2/mHC。"]},
    "qwen3.8-flash-next": {"id":"qwen3.8-flash-next","name":"Qwen3.8-Flash-Next","publisher":"Alibaba Qwen","family":"Qwen3.8",
        "architecture":"Gated DeltaNet + Qwen Sparse Attention + MoE + gated residual + N-gram embedding + MTP",
        "parameters":{"total":"125B main + 51B N-gram embedding + 4B MTP","active":"6B"},"context_tokens":262144,"modalities":["text","image"],
        "weights":{"status":"public","license":"qwen-community-1.0"},"serving":["vLLM (model/release specific)","SGLang (model/release specific)"],
        "source":"https://huggingface.co/Qwen/Qwen3.8-Flash-Next","profile_status":"publisher_model_card",
        "architecture_notes":["模型卡披露 262,144 原生上下文并可扩展至 1,000,000；主模型 125B、6B 激活，另有 51B N-gram embedding 与 4B MTP。"]},
    "qwen4-35b-a3b": {"id":"qwen4-35b-a3b","name":"Qwen4-35B-A3B","publisher":"Alibaba Qwen","family":"Qwen4",
        "architecture":"Hybrid linear/sparse attention + N-gram embedding + MoE",
        "parameters":{"total":"35B main + ~20B N-gram/PLE + 2B MTP","active":"~3B (model card); ~3.8B (Qwen launch post)"},"context_tokens":1048576,"modalities":["text","image","video"],
        "weights":{"status":"public","license":"Apache-2.0"},"serving":["vLLM (day-zero support; pin exact release)","SGLang (documented model support; pin exact release)"],
        "source":"https://huggingface.co/Qwen/Qwen4-35B-A3B","profile_status":"publisher_model_card",
        "parameter_source_variance":{"active_parameters":[{"value":"about 3B","source":"https://huggingface.co/Qwen/Qwen4-35B-A3B"},{"value":"about 3.8B","source":"https://huggingface.co/blog/qwen4"}],"ngram_parameters":[{"value":"about 20B","source":"https://huggingface.co/Qwen/Qwen4-35B-A3B"},{"value":"about 20.5B","source":"https://huggingface.co/blog/qwen4"}]},
        "architecture_notes":["模型卡披露 35B 主模型、约 3B 激活、约 20B N-gram embedding 和 2B MTP；Qwen 发布文章给出约 3.8B 激活和约 20.5B PLE 的更精确口径。层布局包含 Gated DeltaNet、Qwen Sparse Attention、MoE 与四分支 Gated Residual。"]},
    "kimi-k3.1-pro": {"id":"kimi-k3.1-pro","name":"Kimi K3.1-Pro","publisher":"Moonshot AI","family":"Kimi-K3.1",
        "architecture":"MoE + Kimi Delta Attention (69 layers) + Gated DSA (24 layers)",
        "parameters":{"total":"2.8T","active":"104B"},"context_tokens":1000000,"modalities":["text","image"],
        "weights":{"status":"public","license":"kimi-k3.1-pro custom license"},"serving":["vLLM (documented model path; pin release)","SGLang (current model support; pin exact release)"],
        "source":"https://huggingface.co/moonshotai/Kimi-K3.1-Pro","profile_status":"publisher_model_card",
        "architecture_notes":["模型卡披露 93 层、896 experts、每 token 选择 16 experts；KDA/Gated DSA 层分配属于模型专用结构，不能泛化为所有 Kimi 模型。"]},
    "minimax-m3.1-flash": {"id":"minimax-m3.1-flash","name":"MiniMax-M3.1-Flash","publisher":"MiniMax","family":"MiniMax-M3.1",
        "architecture":"MoE + MiniMax Sparse Attention + DSpark draft head + QAT","parameters":{"total":"428B","active":"23B"},"context_tokens":1000000,"modalities":["text","image","video"],
        "weights":{"status":"public","license":"minimax-community"},"serving":["vLLM (official model recipe; pin release)","SGLang (official model recipe; pin release)"],
        "source":"https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash","profile_status":"publisher_model_card",
        "architecture_notes":["模型卡披露 MSA 与 DSpark draft head；模型特定候选生成协议仍需由引擎适配器验证。"]},
    "amazon-ergo": {"id":"amazon-ergo","name":"Amazon Ergo","publisher":"Amazon FMR","family":"Amazon FMR Ergo",
        "architecture":"MoE + GQA + sliding-window/global attention + gated residual + DSpark","parameters":{"total":"1.1T","active":"55B"},"context_tokens":1000000,"modalities":["text"],
        "weights":{"status":"public","license":"Amazon Ergo Open-Weights License"},"serving":["vLLM (dedicated day-one recipe image; pin exact image/tag)"],
        "source":"https://huggingface.co/Amazon-FMR/Ergo","profile_status":"publisher_model_card",
        "architecture_notes":["官方资料披露 64 层、256 路由专家（每 token 激活 8 个）+ 1 个共享专家；注意力使用 GQA，四分之三层为 512-token 滑动窗口，第四层为全局注意力；残差流采用 gated residual。另有独立发布的 Ergo-DSpark draft。vLLM 专用 recipe 明确区分 nightly 专用镜像与正式 release；本地运行和硬件适配仍需实际验证。"],
        "implementation_reference":"https://recipes.vllm.ai/Amazon-FMR/Ergo"},
}



def _matches(text: str, query: str) -> bool:
    return query.casefold() in text.casefold()


def list_hardware_profiles(query: str = "", kind: str = "", include_compiler_variants: bool = True) -> dict[str, Any]:
    rows = list(HARDWARE_PROFILES.values())
    if not include_compiler_variants:
        rows = [x for x in rows if x.get("profile_type") != "compiler_variant"]
    if query:
        rows = [x for x in rows if _matches(" ".join([x.get("id", ""), x.get("name", ""), *x.get("aliases", []), *x.get("toolchains", [])]), query)]
    if kind:
        rows = [x for x in rows if x.get("kind", "").casefold() == kind.casefold()]
    return {"schema_version": PROFILE_SCHEMA_VERSION, "source": FLAGTREE_SOURCE, "count": len(rows),
            "hardware_backend_count": sum(x.get("profile_type") == "hardware_backend" for x in rows),
            "compiler_variant_count": sum(x.get("profile_type") == "compiler_variant" for x in rows),
            "profiles": deepcopy(rows),
            "semantics": "记录 FlagTree 文档中的编译后端覆盖；不等于本机已安装驱动、可用设备或性能达标。"}


def get_hardware_profile(backend_id: str) -> dict[str, Any] | None:
    row = HARDWARE_PROFILES.get(str(backend_id or "").strip().lower())
    return deepcopy(row) if row else None


def list_model_profiles(query: str = "", weights_status: str = "") -> dict[str, Any]:
    rows = list(MODEL_PROFILES.values())
    if query:
        rows = [x for x in rows if _matches(" ".join([x.get("id", ""), x.get("name", ""), x.get("publisher", ""), x.get("family", "")]), query)]
    if weights_status:
        rows = [x for x in rows if x.get("weights", {}).get("status") == weights_status]
    return {"schema_version": PROFILE_SCHEMA_VERSION, "count": len(rows), "profiles": deepcopy(rows),
            "semantics": "这是模型发现/索引画像；选定具体仓库 revision 后仍须重新读取 config、tokenizer、权重清单并验证许可证。"}


def get_model_profile(model_id: str) -> dict[str, Any] | None:
    row = MODEL_PROFILES.get(str(model_id or "").strip().lower())
    return deepcopy(row) if row else None


def build_unified_model_ir(model_config: dict[str, Any], graph_document: dict[str, Any] | None = None,
                           model_id: str | None = None) -> dict[str, Any]:
    """Build a versioned model IR; config-only input never fabricates operator nodes."""
    if not isinstance(model_config, dict):
        raise ValueError("model_config must be a JSON object")
    nodes = []
    edges = []
    control_flow = []
    status = "metadata_only"
    if graph_document is not None:
        if not isinstance(graph_document, dict):
            raise ValueError("graph_document must be a JSON object")
        raw_nodes = graph_document.get("nodes")
        if not isinstance(raw_nodes, list) or len(raw_nodes) > 10000:
            raise ValueError("graph_document.nodes must be an array with at most 10000 nodes")
        id_map: dict[str, dict] = {}
        incoming: dict[str, set[str]] = defaultdict(set)
        outgoing: dict[str, set[str]] = defaultdict(set)
        valid_dtypes = {"fp64", "fp32", "tf32", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2", "int64", "int32", "int16", "int8", "uint8", "int4", "bool", "unknown"}
        for i, raw in enumerate(raw_nodes):
            if not isinstance(raw, dict):
                raise ValueError(f"nodes[{i}] must be an object")
            node_id = str(raw.get("id") or "").strip()
            op_type = str(raw.get("op_type") or "").strip()
            if not node_id or not op_type:
                raise ValueError(f"nodes[{i}] requires non-empty id and op_type")
            if node_id in id_map:
                raise ValueError(f"duplicate node id: {node_id}")
            dtype = str(raw.get("dtype") or "unknown").lower()
            if dtype not in valid_dtypes:
                raise ValueError(f"unsupported dtype for {node_id}: {dtype}")
            inputs = raw.get("inputs", [])
            outputs = raw.get("outputs", [])
            if not isinstance(inputs, list) or not isinstance(outputs, list):
                raise ValueError(f"nodes[{i}].inputs and outputs must be arrays")
            node = {"id": node_id, "op_type": op_type, "domain": raw.get("domain", "ai.onnx"),
                    "inputs": inputs, "outputs": outputs, "attributes": raw.get("attributes", {}),
                    "opset_version": raw.get("opset_version"),
                    "shape": raw.get("shape"), "dtype": dtype,
                    "precision_constraints": raw.get("precision_constraints", {}),
                    "dynamic": bool(raw.get("dynamic", False)), "source_location": raw.get("source_location")}
            id_map[node_id] = node
        # Edges may be declared explicitly or inferred from node-ID input references.
        for edge in graph_document.get("edges", []) or []:
            if not isinstance(edge, dict) or str(edge.get("source")) not in id_map or str(edge.get("target")) not in id_map:
                raise ValueError("graph edge must reference existing source and target node IDs")
            s, t = str(edge["source"]), str(edge["target"])
            outgoing[s].add(t); incoming[t].add(s)
            edges.append({"source": s, "target": t, "tensor": edge.get("tensor")})
        for node in id_map.values():
            for source in node["inputs"]:
                if isinstance(source, str) and source in id_map and not any(e["source"] == source and e["target"] == node["id"] for e in edges):
                    outgoing[source].add(node["id"]); incoming[node["id"]].add(source)
                    edges.append({"source": source, "target": node["id"], "tensor": None})
        # Topological sort ensures graph dependencies are acyclic.
        ready = deque(sorted(k for k in id_map if not incoming[k]))
        indegree = {k: len(incoming[k]) for k in id_map}
        order = []
        while ready:
            current = ready.popleft(); order.append(current)
            for target in sorted(outgoing[current]):
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
        if len(order) != len(id_map):
            raise ValueError("graph contains a dependency cycle")
        nodes = [id_map[k] for k in order]
        control_flow = graph_document.get("control_flow", []) or []
        if not isinstance(control_flow, list):
            raise ValueError("control_flow must be an array")
        for item in control_flow:
            if not isinstance(item, dict) or item.get("kind") not in {"branch", "loop", "conditional", "early_exit"}:
                raise ValueError("control_flow items require kind: branch, loop, conditional or early_exit")
        status = "graph_validated"
    selected = ("model_type", "architectures", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "max_position_embeddings", "torch_dtype", "quantization_config", "rope_scaling",
                "num_experts", "n_routed_experts", "num_local_experts", "n_shared_experts", "moe_intermediate_size")
    architecture = {k: model_config[k] for k in selected if k in model_config}
    from .state_ir import describe
    declared=model_config.get("state_manifest")
    if graph_document is not None and "state_manifest" in graph_document:
        if declared is not None and graph_document["state_manifest"]!=declared:
            raise ValueError("conflicting state manifests")
        declared=graph_document["state_manifest"]
    states=describe(declared,{n["id"] for n in nodes},architecture.get("num_hidden_layers"))
    return {"state_ir":states,"ir_version": "heteroforge.model-ir/v1", "model": {"id": model_id, "name": model_config.get("_name_or_path") or model_config.get("name"),
            "architecture": architecture}, "graph_status": status, "nodes": nodes, "edges": edges,
            "tensor_semantics": {"shape_convention": "symbolic_dimensions_allowed", "dtype_vocab": "ONNX/PyTorch-aligned; unknown is explicit",
                                 "dynamic_shapes": any(n.get("dynamic") for n in nodes)},
            "precision_constraints": {"default_dtype": model_config.get("torch_dtype"), "per_node": [
                {"node_id": n["id"], **n.get("precision_constraints", {})} for n in nodes if n.get("precision_constraints")]},
            "dependencies": {"topological_order": [n["id"] for n in nodes], "edge_count": len(edges)},
            "control_flow": control_flow,
            "operator_semantics": [{"node_id": n["id"], "domain": n["domain"], "op_type": n["op_type"], "attributes": n["attributes"]} for n in nodes],
            "limitations": ["仅显式提供 graph_document 时才生成算子节点；仅 config.json 时返回 metadata_only，不臆造计算图。",
                            "实际运行时 Shape、条件分支覆盖与精度约束需要 ONNX/FX/torch.export/框架 Graph Export 或受控运行采集。"]}


def inspect_model_artifact_manifest(model_config: dict[str, Any], *, repository_id: str | None = None,
                                     revision: str | None = None, tokenizer_config: dict[str, Any] | None = None,
                                     weight_manifest: list[dict[str, Any]] | None = None,
                                     license_id: str | None = None) -> dict[str, Any]:
    """Inspect caller-supplied model artifacts without loading or executing model weights.

    This is the dynamic counterpart to the curated model directory: callers can send
    the exact config/tokenizer/weight manifest they are evaluating and receive a
    provenance-tagged profile. A declared hash is never described as re-hashed or
    content-attested because this service receives metadata, not the actual bytes.
    """
    if not isinstance(model_config, dict):
        raise ValueError("model_config must be a JSON object")
    if tokenizer_config is not None and not isinstance(tokenizer_config, dict):
        raise ValueError("tokenizer_config must be a JSON object")
    if weight_manifest is not None and (not isinstance(weight_manifest, list) or len(weight_manifest) > 100000):
        raise ValueError("weight_manifest must be an array with at most 100000 entries")
    for name, value in (("repository_id", repository_id), ("revision", revision), ("license_id", license_id)):
        if value is not None and (not isinstance(value, str) or len(value) > 300):
            raise ValueError(f"{name} must be a string no longer than 300 characters")

    text_config = model_config.get("text_config") if isinstance(model_config.get("text_config"), dict) else model_config
    architecture = build_unified_model_ir(model_config).get("model", {}).get("architecture", {})
    if text_config is not model_config:
        nested_arch = build_unified_model_ir(text_config).get("model", {}).get("architecture", {})
        architecture = {**architecture, **nested_arch}
    context_candidates = [text_config.get(k) for k in
        ("max_position_embeddings", "max_sequence_length", "seq_length", "max_context_length")]
    context_tokens = next((int(v) for v in context_candidates if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0), None)
    modalities = ["text"]
    if any(k in model_config for k in ("vision_config", "visual", "image_token_id")):
        modalities.append("image")
    if any(k in model_config for k in ("audio_config", "audio_token_id", "speech_config")):
        modalities.append("audio")
    if any(k in model_config for k in ("video_config", "video_token_id")):
        modalities.append("video")

    total_params = next((model_config.get(k) for k in ("num_parameters", "total_parameters")
                         if isinstance(model_config.get(k), int) and not isinstance(model_config.get(k), bool)), None)
    active_params = next((model_config.get(k) for k in ("num_active_parameters", "active_parameters")
                          if isinstance(model_config.get(k), int) and not isinstance(model_config.get(k), bool)), None)
    manifest_rows = []
    total_bytes = 0
    hashes_declared = 0
    for index, entry in enumerate(weight_manifest or []):
        if not isinstance(entry, dict):
            raise ValueError(f"weight_manifest[{index}] must be an object")
        filename = str(entry.get("path") or entry.get("filename") or "").strip()
        if not filename or len(filename) > 1000 or "\x00" in filename or filename.startswith(("/", "\\")) or ".." in filename.replace("\\", "/").split("/"):
            raise ValueError(f"weight_manifest[{index}] requires a safe relative filename")
        size = entry.get("size_bytes")
        if size is not None and (not isinstance(size, int) or isinstance(size, bool) or size < 0):
            raise ValueError(f"weight_manifest[{index}].size_bytes must be a non-negative integer")
        digest = entry.get("sha256")
        if digest is not None and (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest, re.I)):
            raise ValueError(f"weight_manifest[{index}].sha256 must be a SHA256 digest")
        if size is not None:
            total_bytes += size
        if digest:
            hashes_declared += 1
        manifest_rows.append({"path": filename, "size_bytes": size, "sha256_declared": bool(digest), "declared_sha256": digest})

    tokenizer = tokenizer_config or {}
    weights_status = "local_manifest_declared" if manifest_rows else "not_established"
    model_name = model_config.get("_name_or_path") or model_config.get("name") or repository_id or model_config.get("model_type")
    license_value = license_id or model_config.get("license")
    return {
        "profile_schema_version": PROFILE_SCHEMA_VERSION,
        "profile_status": "inspected_user_supplied_artifacts",
        "id": repository_id or str(model_config.get("model_type") or "user-supplied-model"),
        "name": model_name,
        "repository_id": repository_id,
        "revision": revision,
        "architecture": architecture,
        "parameters": {"total": total_params, "active": active_params},
        "context_tokens": context_tokens,
        "modalities": modalities,
        "weights": {"status": weights_status, "license": license_value,
                    "manifest_file_count": len(manifest_rows), "declared_total_bytes": total_bytes,
                    "files": manifest_rows, "sha256_declared_count": hashes_declared,
                    "integrity_status": "hashes_declared_not_rehashed" if hashes_declared else "not_provided",
                    "availability_status": "manifest_declared" if manifest_rows else "not_established"},
        "model": {"repository_id": repository_id, "revision": revision,
                  "model_type": model_config.get("model_type"),
                  "architectures": model_config.get("architectures"),
                  "architecture": architecture,
                  "parameter_count": {"total": total_params, "active": active_params,
                                       "evidence_status": "explicit_config_value" if total_params is not None or active_params is not None else "not_in_config"},
                  "context_tokens": context_tokens, "modalities": modalities,
                  "torch_dtype": model_config.get("torch_dtype"),
                  "quantization_config": model_config.get("quantization_config"),
                  "tokenizer": {k: tokenizer[k] for k in ("tokenizer_class", "model_max_length", "add_bos_token", "add_eos_token", "padding_side") if k in tokenizer},
                  "license": license_value,
                  "source_evidence": "caller_supplied_config_and_manifests"},
        "limitations": ["未加载或执行模型权重。", "仓库 ID / revision / License 由调用方提供，未在此服务中向 Hub 进行远程核验。",
                        "SHA256 仅记录调用方声明，未读取文件字节重新计算。", "参数量和上下文只采纳显式配置字段，不根据模型名称推断。"]}


def model_hardware_compatibility(model: dict[str, Any], hardware: dict[str, Any]) -> dict[str, Any]:
    weights = (model.get("weights") or {}).get("status")
    runtime = hardware.get("runtime_adapter") or {}
    compiler = ((hardware.get("hardware") or {}).get("compiler") or {})
    tle = compiler.get("tle_extensions") or {}
    documented = hardware.get("profile_type") == "hardware_backend"
    weight_status_supported = weights in {"public", "local_manifest_declared"}
    return {"model_id": model.get("id"), "hardware_backend_id": hardware.get("id"),
            "weights_status": weights,
            "compatibility": "candidate_path_exists" if documented and weight_status_supported else "insufficient_evidence",
            "evidence_level": "compiler_backend_documented" if documented else "compiler_variant_only",
            "local_weights_available": weights == "public",
            "local_weight_manifest_declared": weights == "local_manifest_declared",
            "device_ready": bool(runtime.get("runtime_ready")), "probe_status": runtime.get("probe_status", "not_probed"),
            "tle_features": {k: (v.get("value") if isinstance(v, dict) else None) for k, v in tle.items()},
            "requires": ["下载并锁定模型 revision；解析真实 config/graph", "目标设备驱动/Runtime/Compiler/SKD 指纹探测",
                         "按模型图与硬件指令能力生成候选 Kernel", "真实编译、执行、数值正确性与 Profiler 证据"],
            "warning": "后端列入 FlagTree 只说明有编译后端路径，不表示指定 SKU 已可运行该模型或性能达标。"}


def recommend_kernel_level(operator: str, shape: dict[str, Any] | str, dtype: str,
                           hardware: dict[str, Any], history: list[dict[str, Any]] | None = None,
                           force_level: str | None = None) -> dict[str, Any]:
    op = str(operator or "").strip()
    if not op:
        raise ValueError("operator is required")
    if force_level and force_level not in {"L1", "L2", "L3"}:
        raise ValueError("force_level must be L1, L2 or L3")
    history = history or []
    hw = hardware.get("hardware") or {}
    tle = ((hw.get("compiler") or {}).get("tle_extensions") or {})
    feature_values = {k: (v.get("value") if isinstance(v, dict) else None) for k, v in tle.items()}
    backend_id = hardware.get("id")
    complex_ops = {"flashattention", "flash_attention", "groupedgemm", "grouped_gemm", "pagedattention", "paged_attention",
                   "allreduce", "all_reduce", "moe_dispatch", "fused_attention", "quantgemm", "quant_gemm"}
    is_complex = re.sub(r"[^a-z0-9_]", "", op.lower()) in complex_ops or any(x in op.lower() for x in ("attention", "gemm", "allreduce", "dispatch"))
    l2_documented = any(feature_values.get(k) is True for k in ("lite", "struct", "common_ir"))
    probe = (hardware.get("runtime_adapter") or {}).get("probe_status") == "passed"
    native_toolchain = bool((hardware.get("runtime_adapter") or {}).get("native_kernel_toolchain_verified"))
    reason = []
    level = "L2" if is_complex and l2_documented else "L1"
    reason.append("复杂算子或融合算子优先评估硬件感知 DSL；简单/通用算子优先可移植 DSL。" if is_complex else "通用算子优先选择可移植 DSL，以降低跨后端适配成本。")
    if not l2_documented:
        reason.append("当前 FlagTree TLE 能力表没有证明该后端具备相应扩展；L2 编译能力需通过对应后端编译器实测确认。")
    if history:
        valid = [x for x in history if x.get("is_real_measurement") is True and x.get("correctness_passed") is True]
        if valid and any(float(x.get("speedup_vs_baseline") or 1.0) < 1.0 for x in valid):
            reason.append("历史真实证据显示候选未达到基线，建议将 Tile/访存/流水参数搜索纳入 L2 优化；历史数据未证明 native kernel 更优。")
            if l2_documented:
                level = "L2"
    l3_allowed = probe and native_toolchain
    if force_level == "L3" and not l3_allowed:
        raise ValueError("L3 native kernel requires a passed device probe and a verified native compiler/toolchain")
    if force_level:
        level = force_level
    elif l3_allowed and is_complex and any(x.get("is_real_measurement") is True and x.get("correctness_passed") is True and x.get("speedup_vs_baseline", 1) < 1 for x in history):
        # This branch is intentionally conservative: history can justify investigating L3, not declaring it faster.
        reason.append("L3 仅作为待验证候选，不代表优于 L1/L2；需同机同指纹对照。")
    return {"operator": op, "shape": shape, "dtype": dtype, "hardware_backend_id": backend_id,
            "recommended_level": level, "level_name": {"L1": "通用 DSL", "L2": "硬件感知 DSL", "L3": "原生 Kernel"}[level],
            "candidate_levels": ["L1", "L2"] + (["L3"] if l3_allowed else []),
            "l3_allowed": l3_allowed, "confidence": "low_to_medium" if not probe else "medium",
            "decision_trace": reason,
            "validation_gates": ["compile", "real_device_execution", "numerical_correctness", "profiler_attribution", "autotune", "performance_regression"],
            "evidence_requirements": {"l1": ["portable DSL compiler evidence", "numerical correctness"],
                "l2": ["backend DSL/compiler version", "tile and pipeline config", "numerical correctness", "profiler attribution"],
                "l3": ["device probe", "native compiler version", "native instruction evidence", "same-device benchmark vs L1/L2"]},
            "warning": "等级是代码生成策略，不是适配成功结论；性能提升只能由同一设备指纹、同一 workload 的真实测量证明。"}


def evaluate_validation_state(evidence: dict[str, Any]) -> dict[str, Any]:
    """Translate supplied evidence flags into a strict adaptation/optimization gate."""
    if not isinstance(evidence, dict):
        raise ValueError("evidence must be an object")
    real_compile = evidence.get("compile_real") is True
    real_exec = evidence.get("execution_real") is True
    correct = evidence.get("correctness_passed") is True
    profiled = evidence.get("profiler_attribution") is True
    tuned = evidence.get("autotune_completed") is True
    regression = evidence.get("regression_passed") is True
    if evidence.get("is_simulated") is True:
        return {"state": "simulation_only", "adaptation_accepted": False, "optimization_accepted": False,
                "next_gate": "real_hardware_compile", "message": "模拟结果不能构成真实硬件适配或性能证据。"}
    gates = [
        (real_compile, "compile_success", "real_hardware_execution", "编译已完成，但编译成功不等于适配成功。"),
        (real_exec, "device_executed", "numerical_correctness", "已在真实设备执行，但尚未证明数值正确。"),
        (correct, "numerically_correct", "profiler_attribution", "数值正确仅表示功能适配，尚未证明性能得到优化。"),
        (profiled, "profiled", "autotune", "已完成性能归因，仍需参数搜索和候选比较。"),
        (tuned, "autotuned", "regression_check", "已完成自动参数搜索，仍需基线回归检查。"),
        (regression, "regression_passed", "promote", "真实执行、正确性、性能归因、参数搜索和回归门槛均通过。"),
    ]
    last = {"state": "candidate", "next_gate": "real_hardware_compile", "message": "尚无可接受的真实硬件编译证据。"}
    for ok, state, nxt, message in gates:
        if not ok:
            break
        last = {"state": state, "next_gate": nxt, "message": message}
    accepted = last["state"] == "regression_passed"
    return {**last, "adaptation_accepted": bool(correct and real_compile and real_exec),
            "optimization_accepted": accepted,
            "required_evidence": ["真实硬件及软件栈完整指纹", "编译产物与源码 SHA256", "真实设备执行记录",
                                  "全量测试用例正确性与误差容差", "Profiler 原始数据及归因摘要",
                                  "至少五次有效重复的同 workload 候选基准", "相对已批准基线的性能回归结果"],
            "strict_rule": "compile_success != adaptation_success; correctness_passed != optimization_success"}


def resolve_backend_id(vendor: str) -> str | None:
    """Resolve inventory vendor labels to FlagTree backend IDs without guessing unknowns."""
    key = str(vendor or "").strip().casefold()
    aliases = {
        "nvidia": "nvidia", "amd": "amd", "enflame": "enflame", "燧原": "enflame",
        "iluvatar": "iluvatar", "天数智芯": "iluvatar", "hygon": "hcu", "海光": "hcu",
        "mthreads": "mthreads", "moore threads": "mthreads", "摩尔线程": "mthreads",
        "damo academy": "damoacademy", "达摩院": "damoacademy", "ascend": "ascend", "昇腾": "ascend", "huawei ascend": "ascend",
        "huixi": "rpu", "辉羲": "rpu", "metax": "metax", "沐曦": "metax", "mxmaca": "metax",
        "sunrise": "sunrise", "曦望": "sunrise", "klx": "xpu", "xpu": "xpu",
        "平头哥": "ppu", "t-head": "ppu", "spacemit": "spacemit", "进迭时空": "spacemit",
        "tsingmicro": "tsingmicro", "清微": "tsingmicro", "evas": "evas", "奕行": "evas",
        "intellifusion": "intellifusion", "云天励飞": "intellifusion", "aipu": "aipu",
        "arm aipu": "aipu", "cpu": "cpu", "arm64": "cpu", "x86_64": "cpu",
        "cambricon": "cambricon", "寒武纪": "cambricon",
    }
    return aliases.get(key)


def build_kernel_validation_plan(*, project_id: int, hardware_id: int, backend_id: str,
                                 kernel_key: str, source_hash: str, reference_hash: str,
                                 test_manifest_hash: str, workload_hash: str,
                                 search_space: dict[str, list[Any]] | None = None) -> dict[str, Any]:
    """Create a dependency-ordered, non-dispatching plan for the existing Hardware Worker queue."""
    required = {"source_hash": source_hash, "reference_hash": reference_hash,
                "test_manifest_hash": test_manifest_hash, "workload_hash": workload_hash}
    import re as _re
    for name, value in required.items():
        if not isinstance(value, str) or not _re.fullmatch(r"[0-9a-f]{64}", value, _re.I):
            raise ValueError(f"{name} must be a SHA256 digest")
    if int(project_id) <= 0 or int(hardware_id) <= 0:
        raise ValueError("project_id and hardware_id must be positive inventory identifiers")
    if not str(kernel_key or "").strip():
        raise ValueError("kernel_key is required")
    hardware = get_hardware_profile(backend_id)
    if not hardware or hardware.get("profile_type") != "hardware_backend":
        raise ValueError("backend_id must be a FlagTree hardware backend, not a compiler variant")
    if search_space is not None:
        from .kernel_autotune import expand_search_space
        expand_search_space(search_space)
    steps = [
        {"stage": "compile", "operation": "compile_kernel", "requires": ["source_hash", "backend_id", "compiler_and_sdk_fingerprint"],
         "produces": ["compiled_artifact_id", "compiled_artifact_hash", "compiler_log_hash"], "acceptance": "compile evidence contract passes"},
        {"stage": "execute_and_correctness", "operation": "run_kernel", "requires": ["compiled_artifact_id", "reference_hash", "test_manifest_hash"],
         "produces": ["executed_artifact_hash", "correctness_report_hash", "tested_cases", "passed_cases", "numeric_error_metrics"],
         "acceptance": "real execution; all manifest cases pass; explicit atol/rtol; NaN/Inf count zero"},
        {"stage": "profile", "operation": "capture_profile", "requires": ["compiled_artifact_id", "workload_hash", "kernel_key"],
         "produces": ["profiler_raw_artifact_hash", "profile_summary", "kernel attribution"],
         "acceptance": "real device profiler evidence is workload/source/binary bound"},
        {"stage": "autotune", "operation": "autotune_kernel", "requires": ["source_hash", "reference_hash", "test_manifest_hash", "workload_hash", "kernel_key", "search_space"],
         "produces": ["best_config", "same_binary_correctness_and_benchmark", "at_least_five_repetitions"],
         "acceptance": "each candidate passes correctness before benchmark; same device fingerprint and candidate binary"},
        {"stage": "regression", "operation": "benchmark_kernel", "requires": ["approved_baseline_or_candidate_baseline_review", "workload_hash", "kernel_key"],
         "produces": ["p50_us", "p95_us", "repetitions", "baseline_comparison"],
         "acceptance": "at least five real repetitions; matching fingerprint/kernel/workload; baseline gate passes"},
    ]
    return {"plan_version": "heteroforge.kernel-validation/v1", "project_id": int(project_id),
            "hardware_id": int(hardware_id), "backend_id": backend_id, "kernel_key": kernel_key,
            "hashes": required, "steps": steps, "dispatch_policy": "plan_only; each operation must be explicitly submitted to POST /api/hardware/jobs",
            "execution_readiness": "not_established_by_profile",
            "blockers": ["计划生成不代表设备在线或 Worker 已连接。", "Hardware Worker 必须完成真实 probe_device；设备必须为非演示记录且状态 online。",
                         "必须具备受信任 Adapter、隔离执行、有效 Ed25519 Worker Attestation 与所有证据合同。"],
            "autotune_policy": "bounded_cartesian_correctness_first", "minimum_benchmark_repetitions": 5,
            "promotion_policy": "首次测量只创建 candidate baseline；approved baseline 需要单独人工/CI 晋级。"}


def merge_attested_device_probe(profile: dict[str, Any], inventory: dict[str, Any],
                                probe_result: dict[str, Any] | None, *, attested: bool,
                                adapter_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Enrich the documented backend profile only from a verified Worker device probe."""
    enriched = deepcopy(profile)
    enriched["inventory"] = inventory
    manifest = adapter_manifest or {}
    enriched["runtime_adapter"] = {**(enriched.get("runtime_adapter") or {}),
        "adapter_manifest": manifest, "inventory_status": inventory.get("status"),
        "probe_status": "not_probed", "runtime_ready": False,
        "native_kernel_toolchain_verified": False}
    if not isinstance(probe_result, dict) or not attested or probe_result.get("status") != "completed" or probe_result.get("is_real_execution") is not True:
        enriched["runtime_adapter"]["note"] = "尚无有效 Worker Attestation 的真实设备探测证据；API 容器探测和库存登记不作为实机证明。"
        return enriched
    fingerprint = probe_result.get("hardware_fingerprint") or {}
    enriched["runtime_adapter"].update({"probe_status": "passed", "runtime_ready": True,
        "hardware_fingerprint": fingerprint, "probe_job_attested": True,
        "note": "设备探测由专用 Hardware Worker 完成且 Ed25519 Attestation 已验证。"})
    caps = manifest.get("capabilities") or {}
    compiler_version = str(fingerprint.get("compiler_version") or "").strip().lower()
    enriched["runtime_adapter"]["native_kernel_toolchain_verified"] = bool(
        manifest.get("configured") is True and caps.get("native_kernel_compile") is True
        and compiler_version not in {"", "unknown", "not_applicable", "n/a"})
    hardware_caps = probe_result.get("device_capabilities") or {}
    devices = probe_result.get("devices") if isinstance(probe_result.get("devices"), list) else []
    selected = devices[0] if devices and isinstance(devices[0], dict) else {}
    # Only copy explicitly named, unit-bearing probe values. No model-based inference.
    groups = {
        "compute": {"matrix_units": "matrix_units", "simt_or_vector_units": "simt_or_vector_units",
                    "special_function_units": "special_function_units", "supported_numeric_formats": "supported_numeric_formats"},
        "memory": {"hbm_or_device_memory": "memory_capacity", "cache_hierarchy": "cache_hierarchy",
                   "shared_or_sram": "shared_memory", "register_file": "register_file",
                   "measured_bandwidth_gbps": "measured_bandwidth_gbps"},
        "parallelism": {"execution_group": "execution_group", "warp_wavefront_or_subgroup": "warp_wavefront_or_subgroup",
                        "block_grid_model": "block_grid_model", "max_threads_per_block": "max_threads_per_block"},
        "instructions": {"matrix_instructions": "matrix_instructions", "memory_instructions": "memory_instructions",
                         "synchronization_instructions": "synchronization_instructions", "native_assembly": "native_assembly"},
        "communication": {"peer_to_peer": "peer_to_peer", "collectives": "collectives", "fabric": "fabric", "multi_node": "multi_node"},
        "profiling": {"profiler": "profiler", "hardware_counters": "hardware_counters", "trace_support": "trace_support"},
        "performance": {"operator_shape_benchmarks": "operator_shape_benchmarks", "roofline": "roofline",
                         "kernel_latency_distribution": "kernel_latency_distribution"},
    }
    for group, fields in groups.items():
        for field, source_key in fields.items():
            value = hardware_caps.get(source_key, selected.get(source_key))
            if value is not None:
                enriched["hardware"][group][field] = _dimension_record(value, evidence="device_probe_attested", source="hardware_worker_probe")
    enriched["hardware"]["performance"]["benchmark_count"] = _dimension_record(0, evidence="no_benchmarks_yet")
    enriched["profile_completeness"]["sku_level_device_facts"] = "partially_enriched_from_attested_probe"
    return enriched


def enrich_hardware_profile_from_inventory(db, hardware_record) -> dict[str, Any] | None:
    """Resolve current device-probe evidence for a persisted Hardware inventory row."""
    if hardware_record is None:
        return None
    from ..models import HardwareExecutionJob
    from ..adapters.registry import get_adapter
    profile = get_hardware_profile(resolve_backend_id(getattr(hardware_record, "vendor", "")) or "")
    if profile is None:
        return None
    adapter = get_adapter(hardware_record.vendor)
    job = (db.query(HardwareExecutionJob)
           .filter(HardwareExecutionJob.hardware_id == hardware_record.id,
                   HardwareExecutionJob.operation == "probe_device", HardwareExecutionJob.status == "completed")
           .order_by(HardwareExecutionJob.created_at.desc()).first())
    result = None
    attested = False
    if job:
        import json
        try:
            result = json.loads(job.result_json or "{}")
        except (TypeError, ValueError):
            result = None
        if isinstance(result, dict):
            from .hardware_jobs import verify_worker_attestation
            attested = verify_worker_attestation(result.get("worker_attestation", {}), evidence=result)
    inventory = {"id": hardware_record.id, "vendor": hardware_record.vendor, "name": hardware_record.name,
                 "architecture": hardware_record.architecture, "device_type": hardware_record.device_type,
                 "sdk_name": hardware_record.sdk_name, "sdk_version": hardware_record.sdk_version,
                 "driver_version": hardware_record.driver_version, "memory_gb": hardware_record.memory_gb,
                 "status": hardware_record.status, "is_demo": hardware_record.is_demo}
    return merge_attested_device_probe(profile, inventory, result, attested=attested,
                                       adapter_manifest=adapter.manifest())
