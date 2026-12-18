"""Research metadata and search axes; not device support or measured evidence."""
PAPER = "https://arxiv.org/html/2612.18616v1"
TREECODE_ATOM = {
    "key": "treecode_attention",
    "name": "Treecode Attention (Multipole Far-Field Attention)",
    "category": "attention_approximation",
    "aliases": ["treecode attention", "birch-tc", "multipole far-field attention"],
    "summary": "面向长上下文自回归 Decode，以数据分布为单位构建 KV 摘要，按当前 Query 动态选择精确、二阶或零阶路径，降低历史 KV 读取量；不直接压缩常驻原始 KV。",
    "mechanism": "对 post-RoPE K 进行度量聚类；P2M 构建均值、低秩协方差特征向量/特征值与 K-V 交叉协方差；EVT-MAC 在 GQA 组内联合选择 P2P、P2、P0；与 sink/recent/孤立叶精确路径统一稳定 Softmax。",
    "inputs": ["post-RoPE Q [G,d]", "causal post-RoPE K [N,d]", "V [N,d]", "explicit leaf partition or calibrated clustering"],
    "outputs": ["attention output [G,d]", "tier routing", "numerical error vs full attention"],
    "state_contract": {"raw_kv": "retain original K/V, query-independent leaf partition and CSR mapping",
        "leaf_state": ["n", "mu", "vbar", "U", "lambda", "W"],
        "tier0": "sink + recent + eligible isolated microleaves; no duplicate tokens",
        "online_update": "paper describes batched dirty-leaf flush; reference is stateless, no engine state mutation",
        "invalidations": ["model/layer/KV-head change", "RoPE config or position change", "KV update/eviction/rollback", "precision or partition change"]},
    "constraints": [
        "近似算法不是 BitExact 或通用等价 Attention 替换；未通过目标层、模型和系统精度预算时使用精确路径。",
        "EVT-MAC 的 UCB 是高斯/低秩启发式，不是任意数据分布上的严格误差上界。",
        "GPU 逐叶路由 O(G × M × d × r)，固定容量下 M 随 N 增长；不可承诺严格次线性复杂度。",
        "原始 KV 仍保留；读取比例不等于显存压缩比例。短上下文、聚类退化、建树开销可能抵消收益。",
        "仅考虑单个 decode query token、同一 KV head 的 GQA，已应用 RoPE 的因果前缀；不自动支持 MLA、CSA、训练、任意 mask 或 speculative 多 token。",
        "未核验上游仓库代码及许可；本平台 CPU 参考是按论文数学独立实现，不是论文 GPU 内核。"
    ],
    "tuning_knobs": ["rank", "leaf_capacity", "sink_tokens", "recent_tokens", "tau0", "beta", "gamma",
                     "variance_cap", "ucb_cap", "microleaf_sweep_fraction", "cluster_radius", "radius_scale (GPU proposal)", "flush_interval (GPU proposal)"],
    "model_lineage": [],
    "evaluated_models": ["Qwen2.5-7B with YaRN", "Llama-3.1-8B"],
    "sources": [PAPER],
    "verification": "research_preprint_cpu_reference",
    "numeric_semantics": "approximate_requires_explicit_budget",
    "integration_contract": {"role": "optional_decode_strategy_not_native_model_structure", "reference_version": "heteroforge.treecode-reference/v1",
        "reference_endpoint": "/api/model-intelligence/treecode-attention/reference",
        "agent_tool": "hforge_treecode_reference", "search_object": "treecode_attention", "execution_authorized": False,
        "requires_engine_adapter": True, "requires_target_validation": True},
    "correctness_profile": {"status": "cpu_reference_available_not_target_validated",
        "checks": ["partition conservation", "causal prefix", "GQA union", "stable normalization", "per-head max absolute and relative L2", "needle retrieval", "logits/KL/top1 and task accuracy", "batch/concurrency/rollback", "cross-device and version regressions"]},
    "performance_profile": {"status":"not_measured", "metrics": {}, "workload_dimensions":["context_length","GQA group size","leaf population","rank","dtype","batch","decode length","hardware bandwidth","build/flush cost"]},
    "research_evidence": {
        "paper_id": "arXiv:2612.18616v1", "authors": ["Berenger Bramas", "Clement Flint"],
        "evidence_scope": "论文作者报告，非平台实测；不可作为部署许可",
        "observations": [
            {"workload":"RTX 5090 / 256k / B=1 attention", "exact_us":355.5, "treecode_us":48.2, "speedup":7.37},
            {"workload":"H100 / 256k / B=1 attention", "exact_us":174.1, "treecode_us":90.2, "speedup":1.93},
            {"workload":"Qwen2.5-7B + YaRN / RTX 5090 / 128k / B=1 decode", "exact_ms_per_token":26.1, "treecode_ms_per_token":18.0, "kv_read_fraction":0.194},
            {"workload":"Llama-3.1-8B / H100 / 128k", "kv_read_fraction":0.086, "kl":0.0031, "token_drop_kl":0.0435, "top1_agreement":0.99}
        ],
        "caveats":["H100 完整模型端到端加速未给出可比精确基线时间。", "短上下文和构建开销可能导致整体减速。", "论文模型实验不代表模型原生采用 Treecode。"],
        "upstream_repository": "https://gitlab.inria.fr/bramas/treecode-attention",
        "upstream_code_status": "not_verified_or_vendored",
        "local_gpu_measurement": False,
    },
}

# Only actual parameters of the bounded reference are included. GPU builder and
# runtime-only knobs remain proposed profile axes until an adapter exists.
TREECODE_SEARCH = {
    "rank": [2, 4, 8], "leaf_capacity": [16, 32, 64],
    "sink_tokens": [0, 16, 64], "recent_tokens": [16, 64, 256, 1024],
    "tau0": [.005, .01, .02, .05], "beta": [1.5, 2.2, 3.0],
    "gamma": [.125, .25, .5], "variance_cap": [.5, 1.5, 3.0],
    "ucb_cap": [6., 9., 12.], "microleaf_sweep_fraction": [0., .04],
}

# Shared MCP and native Agent schema. Server validation is stricter than this
# transport description and independently enforces resource limits.
_MATRIX = {"type":"array","minItems":1,"maxItems":1024,
           "items":{"type":"array","minItems":1,"maxItems":128,"items":{"type":"number"}}}
TREECODE_INPUT_SCHEMA = {
    "type":"object", "required":["q","k","v"], "additionalProperties":False,
    "properties":{
        "q": {**_MATRIX, "maxItems":32, "description":"Post-RoPE query group for one KV head"},
        "k": _MATRIX, "v": _MATRIX,
        "leaves":{"type":"array","maxItems":1024,"items":{"type":"array","minItems":1,"maxItems":64,"items":{"type":"integer","minimum":0}}},
        "prefill_queries":{"type":"array","minItems":1,"maxItems":32,"items":{**_MATRIX,"maxItems":16}},
        "parameters":{"type":"object","additionalProperties":False, "properties":{
            **{k:{"type":"integer"} for k in ("rank","leaf_capacity","sink_tokens","recent_tokens")},
            **{k:{"type":"number"} for k in ("tau0","beta","gamma","variance_cap","ucb_cap","microleaf_sweep_fraction","cluster_radius")}}},
        "quality_budget":{"type":"object","required":["max_abs","max_relative_l2"],"additionalProperties":False,
                          "properties":{"max_abs":{"type":"number","minimum":0},"max_relative_l2":{"type":"number","minimum":0}}},
    },
}


# Support future research extensions inside the implemented reference contract,
# rather than requiring all values to be enumerated in TREECODE_SEARCH.
TREECODE_BOUNDS = {
    "rank": (int,1,8), "leaf_capacity": (int,1,64),
    "sink_tokens": (int,0,1024), "recent_tokens": (int,1,1024),
    "tau0": (float,1e-8,1), "beta": (float,0,10), "gamma": (float,1e-6,1),
    "variance_cap": (float,0,20), "ucb_cap": (float,0,30),
    "microleaf_sweep_fraction": (float,0,.1),
}

def validate_treecode_search_domain(domain):
    for key, choices in domain.items():
        if key not in TREECODE_BOUNDS:
            raise ValueError(f"unsupported Treecode reference search parameter: {key}")
        kind, low, high = TREECODE_BOUNDS[key]
        for value in choices:
            if (type(value) not in ((int,) if kind is int else (int,float))
                    or not low <= value <= high):
                raise ValueError(f"Treecode parameter outside reference contract: {key}")
    return domain
