"""Versioned execution-pattern vocabulary, independent of model family and backend.

Selectors denote a *family of possible implementations*, not interchangeable
operator semantics. Domain, operation, attributes and tensor contract are retained
by the planner. Custom framework ops always require explicit review.
"""
CATALOG_VERSION = "heteroforge.execution-atoms/v1"

# key, name, class, exact ONNX operator selectors, implementation directions,
# tuning axes, correctness checks, exact legacy Kernel.operator labels.
_ROWS = [
    ("exec_depth_loop","Depth state handoff","state",[],["ping-pong state", "fixed-depth unroll"],["depth","state_dtype"],["state isolation","parameter group identity","depth order"],[]),
    ("exec_halt_mask","Halting and active-set management","selection",[],["freeze mask","stable gather/scatter"],["layout","exit consensus"],["no resurrection","mass conservation","rank agreement"],[]),
    ("exec_tile", "Hardware tiling", "schedule", [], ["block / warp / core tiling"], ["tile"], ["coverage", "boundary predicates", "local memory"], []),
    ("exec_vectorize", "Vectorized memory access", "schedule", [], ["aligned vector memory transactions"], ["vector_width"], ["alignment", "tails", "address bounds"], []),
    ("exec_fusion", "Operator fusion", "schedule", [], ["local producer-consumer fusion"], ["fusion"], ["dependencies", "mask", "rounding and materialization"], []),
    ("exec_pipeline", "Execution pipeline", "schedule", [], ["prefetch and staged compute"], ["pipeline_stages"], ["buffer lifetime", "synchronization", "race freedom"], []),
    ("exec_split_k", "Parallel partial accumulation", "schedule", [], ["partition and parallel accumulation"], ["splits"], ["term conservation", "partial reduction and order"], []),
    ("treecode_kv_partition", "Metric KV partition", "state", [],
     ["query-weighted bounded-radius clustering", "CSR packing and microleaf sweep"], ["leaf_capacity", "cluster_radius"], ["partition conservation", "causal boundaries", "raw KV availability"], []),
    ("treecode_p2m", "Spectral P2M moments", "compute", [],
     ["centered SVD reference", "matrix-free subspace iteration candidate"], ["rank", "accumulator"], ["sign-invariant projection", "rank and covariance", "singleton leaves"], []),
    ("treecode_evt_mac", "EVT-MAC GQA routing", "selection", [],
     ["log-domain mass threshold", "GQA group union"], ["tau0", "beta", "gamma", "ucb_cap"], ["mutually exclusive tiers", "needle probes", "group union"], []),
    ("treecode_m2p", "Far-field virtual leaf evaluation", "compute", [],
     ["centroid P0", "rank-r Gaussian P2"], ["rank", "variance_cap"], ["exact differential error", "outlier and rank residual"], []),
    ("treecode_tier_merge", "Exact and virtual leaf softmax merge", "compute", [],
     ["exact P2P", "stable weighted merge", "split-K candidate"], ["split_k", "accumulator"], ["mass conservation", "all-exact baseline", "softmax stability"], []),
    ("dense_matmul", "Dense Matmul", "compute", ["MatMul", "Gemm"],
     ["tiled matmul", "vendor BLAS"], ["tile_m", "tile_n", "tile_k", "split_k"], ["broadcast", "transpose", "accumulation"], ["MatMul", "Gemm", "GEMM"]),
    ("grouped_matmul", "Grouped Matmul", "compute", [], ["grouped/segmented GEMM", "expert-local GEMM"], ["group_tile", "expert_batch"], ["group boundaries", "empty groups", "accumulation"], ["GroupedGEMM", "GroupedMatmul"]),
    ("attention", "Attention core", "compute", ["Attention"], ["tiled attention", "online softmax"], ["query_tile", "key_tile", "fusion"], ["mask", "causality", "scale", "GQA sharing", "cache positions"], ["Attention", "FlashAttention"]),
    ("sparse_attention", "Indexed sparse attention", "compute", [], ["indexed tiled attention", "block sparse"], ["block_size", "tile", "prefetch"], ["index validity", "mask", "empty selections", "reduction order"], ["SparseAttention"]),
    ("cache_access", "Paged / indexed cache access", "state", [], ["paged gather", "scatter update"], ["block_size", "prefetch", "layout"], ["slot mapping", "position", "aliasing", "race freedom"], ["PagedAttention", "KVCache"]),
    ("projection", "Linear / latent projection", "compute", [], ["matmul projection", "fused projection"], ["tile", "fusion"], ["projection shape", "accumulation", "bias"], []),
    ("topk", "Top-k selection", "selection", ["TopK"], ["partial sort", "hierarchical selection"], ["tile", "merge_width"], ["ties", "index ordering", "k bounds", "NaN"], ["TopK"]),
    ("gather", "Indexed read", "memory", ["Gather", "GatherElements", "GatherND"], ["coalesced gather", "segmented gather"], ["tile", "vector_width"], ["axis", "negative indices", "out of bounds"], ["Gather", "GatherElements", "GatherND"]),
    ("scatter", "Indexed write", "memory", ["ScatterElements", "ScatterND"], ["scatter", "segmented reduction"], ["tile", "vector_width"], ["duplicate indices", "reduction", "race freedom"], ["ScatterElements", "ScatterND"]),
    ("reduction", "Tensor reduction", "compute", ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"], ["tree reduction", "warp/block reduction"], ["axis_tile", "accumulator"], ["axes", "empty tensor", "reduction order", "NaN"], ["ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd"]),
    ("softmax", "Normalized exponential", "compute", ["Softmax", "LogSoftmax"], ["stable online reduction", "fused softmax"], ["tile", "accumulator"], ["axis", "overflow", "masked rows"], ["Softmax", "LogSoftmax"]),
    ("rmsnorm", "RMS normalization", "compute", ["RMSNormalization"], ["fused RMS reduction", "vector normalization"], ["tile", "vector_width"], ["epsilon", "axis", "accumulation"], ["RMSNorm", "RMSNormalization"]),
    ("layernorm", "Layer normalization", "compute", ["LayerNormalization"], ["Welford reduction", "fused normalization"], ["tile", "accumulator"], ["epsilon", "axis", "affine orientation"], ["LayerNorm", "LayerNormalization"]),
    ("elementwise", "Pointwise arithmetic", "compute", ["Add", "Sub", "Mul", "Div", "Exp", "Sqrt", "Sigmoid", "Relu", "Tanh", "Where"], ["vector pointwise", "elementwise fusion"], ["vector_width", "fusion"], ["broadcast", "NaN", "overflow", "rounding"], ["Add", "Sub", "Mul", "Div", "Exp", "Sqrt", "Sigmoid", "Relu", "Tanh", "Where"]),
    ("layout", "Tensor layout transform", "memory", ["Transpose", "Reshape", "Slice", "Concat", "Split", "Expand"], ["strided view", "materialized layout conversion"], ["tile", "vector_width"], ["strides", "axis order", "aliasing", "element count"], ["Transpose", "Reshape", "Slice", "Concat", "Split", "Expand"]),
    ("quantization", "Quantize / dequantize", "compute", ["QuantizeLinear", "DequantizeLinear"], ["vector conversion", "fused dequantization"], ["group_size", "vector_width"], ["scale", "zero point", "axis", "rounding", "saturation"], ["QuantizeLinear", "DequantizeLinear"]),
    ("expert_dispatch", "Expert token dispatch", "communication", [], ["token permutation", "all-to-all"], ["expert_placement", "chunk_size", "overlap"], ["token conservation", "inverse permutation", "collective order"], ["MoEDispatch"]),
    ("collective", "Collective communication", "communication", [], ["all-reduce", "all-gather", "all-to-all"], ["chunk_size", "algorithm", "overlap"], ["rank topology", "ordering", "reduction semantics"], ["AllReduce", "AllGather", "AllToAll"]),
    ("residual_mix", "Residual stream mixing", "compute", [], ["batched matrix mix", "pointwise gated fusion"], ["stream_tile", "fusion"], ["stream identity", "projection constraints", "accumulation"], ["ResidualMix"]),
    ("state_scan", "Recurrent state scan", "state", [], ["parallel scan", "chunked recurrence"], ["chunk_size", "state_layout"], ["initial state", "sequence boundaries", "recurrence semantics"], []),
    ("speculative_verify", "Draft candidate verification", "state", [], ["batched verification", "state rollback"], ["draft_length", "batch"], ["acceptance law", "RNG", "cache rollback"], []),
]

MODEL_ASSOCIATIONS = {
    "recurrent_depth_block": ["exec_depth_loop","exec_halt_mask"],
    "treecode_attention": ["treecode_kv_partition", "treecode_p2m", "treecode_evt_mac", "treecode_m2p", "treecode_tier_merge"],
    "mla": ["projection", "dense_matmul", "attention", "cache_access"],
    "csa": ["projection", "topk", "gather", "sparse_attention", "cache_access"],
    "csa2": ["projection", "topk", "gather", "sparse_attention", "cache_access"],
    "hca": ["projection", "attention", "cache_access"],
    "dsa": ["topk", "gather", "sparse_attention"],
    "lightning_indexer": ["dense_matmul", "topk"],
    "hierarchical_sparse_indexer": ["topk", "gather"],
    "mhc": ["dense_matmul", "reduction", "residual_mix"],
    "single_pass_mhc": ["dense_matmul", "residual_mix"],
    "ced": ["projection", "cache_access", "attention"],
    "deepseek_moe": ["topk", "expert_dispatch", "grouped_matmul", "scatter", "collective"],
    "moe_routing": ["topk", "expert_dispatch", "grouped_matmul", "scatter", "collective"],
    "gqa": ["attention", "cache_access"],
    "sliding_window_attention": ["attention", "cache_access"],
    "engram_memory": ["gather", "residual_mix"],
    "ngram_embedding": ["gather"],
    "mtp": ["projection", "speculative_verify"],
    "dspark_speculative_decoding": ["speculative_verify"],
    "gated_residual": ["elementwise", "residual_mix"],
    "gated_delta_net": ["state_scan", "dense_matmul"],
    "kimi_delta_attention": ["state_scan", "dense_matmul"],
    "gated_dsa": ["topk", "gather", "sparse_attention"],
    "qwen_sparse_attention": ["topk", "gather", "sparse_attention"],
    "minimax_sparse_attention": ["topk", "gather", "sparse_attention"],
}

# Explicit FX/torch.export ATen overload selectors in the normalized IR domain.
# These are classifications only: schemas, attributes and framework build still
# have to be pinned and reviewed by the caller before Kernel ABI reuse.
_ATEN = {
    "dense_matmul": ["mm.default", "bmm.default", "matmul.default", "addmm.default", "linear.default"],
    "attention": ["scaled_dot_product_attention.default"],
    "topk": ["topk.default"],
    "gather": ["gather.default", "index_select.default", "embedding.default"],
    "scatter": ["scatter.src", "scatter_add.default"],
    "softmax": ["_softmax.default", "_log_softmax.default", "softmax.int"],
    "reduction": ["sum.dim_IntList", "mean.dim", "amax.default", "amin.default"],
    "rmsnorm": ["rms_norm.default"],
    "layernorm": ["native_layer_norm.default", "layer_norm.default"],
    "elementwise": ["add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor", "relu.default", "sigmoid.default", "silu.default"],
    "layout": ["transpose.int", "permute.default", "view.default", "reshape.default", "cat.default", "slice.Tensor"],
}

def builtin_definitions():
    return [{
        **({"numeric_semantics": "research_approximation_workflow",
            "binding_policy": "conceptual_only_no_exact_selector",
            "reference_version": "heteroforge.treecode-reference/v1"} if key.startswith("treecode_") else {}),
        **({"binding_policy":"conceptual_only_no_exact_selector",
            "numeric_semantics":"implementation_pattern_not_algorithm"} if key.startswith("exec_") else {}),
        "key": key, "name": name, "category": category,
        "selectors": ([{"domain": "ai.onnx", "op_type": op} for op in ops] +
                      [{"domain": "aten", "op_type": op} for op in _ATEN.get(key, [])]),
        "implementation_patterns": patterns, "tuning_axes": knobs,
        "correctness_checks": checks, "kernel_operator_labels": labels,
        "provenance": {"kind": "platform_curated_execution_taxonomy", "revision": CATALOG_VERSION},
        "model_atoms": sorted(a for a, keys in MODEL_ASSOCIATIONS.items() if key in keys),
        "status": "active",
    } for key, name, category, ops, patterns, knobs, checks, labels in _ROWS]
