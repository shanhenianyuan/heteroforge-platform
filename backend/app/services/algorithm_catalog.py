"""Versioned mathematical algorithms, distinct from model semantics and execution.

Definitions are first-party reviewed release assets. Algorithm keys are never
registered as ONNX/ATen equivalence selectors. Mathematical equivalence is
not a claim of identical floating-point evaluation or device support.
"""
from copy import deepcopy
from .treecode_catalog import TREECODE_SEARCH, PAPER

CATALOG_VERSION = "heteroforge.algorithm-atoms/v1"
EXACT = "mathematically_equivalent"
APPROX = "approximate_replacement"
ATTENTION = ["attention_semantics", "gqa"]
EXEC_COMMON = ["exec_tile", "exec_vectorize", "exec_fusion", "exec_pipeline"]
EXEC_AXES = {
    "tile": [16, 32, 64, 128], "vector_width": [1, 2, 4, 8],
    "fusion": ["none", "local"], "pipeline_stages": [1, 2, 3],
    "backend": ["native", "triton", "tilelang", "flagtree"],
}

def _row(key, title, semantic, atoms, equivalence, method, params, steps, patterns, limits, source=None):
    return {"key": key, "name": title, "revision": "1.0.0",
            "semantic_family": semantic, "model_atoms": atoms, "numeric_semantics": equivalence,
            "method": method, "algorithm_axes": params, "algorithm_steps": steps,
            "execution_atoms": patterns + EXEC_COMMON,
            "execution_axes": EXEC_AXES, "applicability": limits,
            "reference": "bounded_cpu_float64", "production_kernel": "not_verified",
            "provenance": {"type":"research_preprint" if source else "platform_mathematical_reference",
                           **({"source": source} if source else {})}}

_ROWS = [
    _row("attention_dense_exact", "Dense softmax Attention", "attention_decode", ATTENTION, EXACT,
         "完整因果前缀 QKᵀ，稳定 Softmax 后乘 V；不改变 token 贡献。",
         {}, ["scaled_qk", "stable_softmax", "weighted_value"], ["attention","dense_matmul","softmax"],
         ["same causal prefix, scale and KV head", "single-token GQA decode"]),
    _row("attention_online_exact", "Online softmax Attention", "attention_decode", ATTENTION, EXACT,
         "分块更新全局最大值、归一化质量和值累积；保持全体 token 贡献，浮点归约顺序不同。",
         {"block_size":[16,32,64,128,256]}, ["block_qk","rescale_running_max","merge_mass_and_value"],
         ["attention","reduction","softmax"], ["single-token GQA decode", "no pruning"]),
    _row("attention_window_exact", "Native window Attention", "windowed_attention_decode",
         ["sliding_window_attention"], EXACT, "只计算模型原生窗口 mask 允许的 token；对该 mask 等价，绝非 full Attention 等价替换。",
         {}, ["native_window_slice","scaled_qk","stable_softmax","weighted_value"], ["attention","cache_access","softmax"],
         ["native window mask declared in workload", "single-token decode"]),
    _row("attention_topk_approx", "Top-k logit sparsification", "attention_decode", ATTENTION, APPROX,
         "对完整 logit 选 top-k 后重新归一化；本参考仍计算全部分数，不宣称减少真实读量。",
         {"top_k":[8,16,32,64,128,256]}, ["scaled_qk","topk","gather_v","renormalize"],
         ["topk","gather","sparse_attention","softmax"], ["k < context tokens", "model quality required"]),
    _row("attention_low_rank_approx", "Low-rank Key approximation", "attention_decode", ATTENTION, APPROX,
         "用截断 SVD 近似历史 Key 后计算 logit，再与原始 V 归一化合并；低秩损失须独立验证。",
         {"rank":[2,4,8,16,32,64]}, ["key_svd","project_query","approximate_qk","stable_softmax","weighted_value"],
         ["projection","dense_matmul","attention","softmax"], ["rank < min(tokens,head_dim)", "model quality required"]),
    _row("attention_treecode_approx", "Treecode multipole Attention", "attention_decode",
         ATTENTION+["treecode_attention"], APPROX,
         "P2M 低秩矩、EVT-MAC GQA 联合路由、P0/P2/P2P 统一归一化；保留原始 KV。",
         TREECODE_SEARCH, ["partition","p2m","evt_mac","p2p_or_m2p","merge"],
         ["treecode_kv_partition","treecode_p2m","treecode_evt_mac","treecode_m2p","treecode_tier_merge"],
         ["single-token causal post-RoPE GQA", "retain raw KV", "model quality and online state regression required"], PAPER),
    _row("matmul_direct_exact", "Direct matrix multiplication", "matmul", ["matmul_semantics"], EXACT,
         "A×B；保持每个乘积项与加和语义。", {}, ["multiply_accumulate"], ["dense_matmul"],
         ["2D floating matrices"]),
    _row("matmul_splitk_exact", "Split-K mathematical reduction", "matmul", ["matmul_semantics"], EXACT,
         "将缩并维 K 分片，累加完整局部矩阵积；数学等价但浮点顺序可变。",
         {"splits":[2,4,8,16]}, ["partial_matmul","sum_partials"], ["dense_matmul","reduction","exec_split_k"],
         ["splits <= K", "no terms omitted"]),
    _row("matmul_low_rank_approx", "Low-rank weight factorization", "matmul", ["matmul_semantics"], APPROX,
         "对 B 做截断 SVD，用两个较小矩阵乘积近似 A×B；不能仅以因子重构误差判定模型质量。",
         {"rank":[2,4,8,16,32,64]}, ["weight_svd","factor_matmul","factor_matmul"],
         ["dense_matmul","projection"], ["rank < min(K,N)", "model quality required"]),
]

for key, label, semantics, steps in [
    ("depth_fixed", "Fixed recurrent unroll", EXACT, ["state_handoff","shared_cell","publish"]),
    ("depth_adaptive", "Adaptive depth against full unroll", APPROX, ["state_handoff","shared_cell","halt_or_continue","freeze"]),
]:
    _ROWS.append({
        **_row(key,label,"depth_recurrence",["recurrent_depth_block"],semantics,
               "以指定的全深度递推为基准；动态退出、ACT 加权或路由预算需独立验证。",
               {},steps,[],["independent positions in CPU reference","no implicit KV sharing"]),
        "execution_atoms":["exec_depth_loop"] + (["exec_halt_mask"] if semantics==APPROX else []),
        "execution_axes":{}, "reference":"bounded_depth_fp32", "search_scope":"reference_only"
    })

def builtin_algorithms():
    return deepcopy(_ROWS)

# Structural atoms contain no mathematical optimization policy.
STRUCTURAL_ATOMS = [
    {"key":"attention_semantics","name":"Attention (semantic structure)","category":"attention_semantics",
     "aliases":["scaled dot product attention semantics"],"summary":"表达查询、键、值和 mask 约束下的归一化加权聚合；不指定算法或 Kernel。",
     "mechanism":"模型定义 Q/K/V 张量语义、缩放和 mask；算法层选择精确或经验证的近似方法。",
     "inputs":["Q","K","V","mask"],"outputs":["attention_output"],"state_contract":{"semantic":"scaled dot-product attention; model-specific positions and masks"},
     "constraints":["必须验证 mask、RoPE、布局与共享 head；不可将全注意力自动改成窗口注意力"],"tuning_knobs":[],
     "model_lineage":[],"sources":["https://onnx.ai/onnx/operators/onnx__Attention.html"],"verification":"platform_semantic_definition"},
    {"key":"matmul_semantics","name":"Matrix multiplication (semantic structure)","category":"linear_semantics",
     "aliases":["matrix multiplication semantics"],"summary":"表达矩阵缩并 A×B，不指定硬件 Tile 或近似方式。",
     "mechanism":"C[i,j]=sum_k A[i,k]B[k,j]；该结构不限于某一模型或后端。",
     "inputs":["A","B"],"outputs":["C"],"state_contract":{"semantic":"rank-2 matrix product"},
     "constraints":["保持缩并维和布局；近似因子须单独验证"],"tuning_knobs":[],
     "model_lineage":[],"sources":["https://onnx.ai/onnx/operators/onnx__MatMul.html"],"verification":"platform_semantic_definition"},
]

# Explicit existing IR family hints. Not aliasing algorithm keys to equivalent
# selectors, and not converting an arbitrary IR into a complete decode contract.
PATTERN_OPTIONS = {
    "attention": ["attention_dense_exact","attention_online_exact","attention_topk_approx",
                  "attention_low_rank_approx","attention_treecode_approx"],
    "dense_matmul": ["matmul_direct_exact","matmul_splitk_exact","matmul_low_rank_approx"],
}
