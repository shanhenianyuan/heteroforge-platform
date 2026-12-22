"""Evidence-backed model atom, inference engine and knowledge graph registry.

The catalogue stores upstream architecture/engine facts separately from local
installation and benchmark evidence. Model intake is metadata-only: it never
executes remote code or downloads/opens weight tensors.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
import urllib.error
import urllib.parse
import urllib.request
from urllib.parse import urlparse
from typing import Any

from sqlalchemy import or_
from sqlalchemy.orm import Session

from ..models import (
    ModelAtomProfile, InferenceEngineProfile, InferenceOperatorProfile,
    EngineOperatorBinding, ModelIntelligenceSnapshot, ModelKnowledgeRelation,
)

# Upstream evidence links are recorded on each entity to preserve provenance.
SRC = {
    "deepseek_v2": "https://huggingface.co/deepseek-ai/DeepSeek-V2",
    "deepseek_v3": "https://huggingface.co/deepseek-ai/DeepSeek-V3",
    "deepseek_v32": "https://huggingface.co/deepseek-ai/DeepSeek-V3.2",
    "deepseek_v4": "https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro",
    "deepseek_v41": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash",
    "mhc": "https://proceedings.mlr.press/v267/liu25by.html",
    "qwen3": "https://huggingface.co/Qwen/Qwen3-235B-A22B-Instruct-2507",
    "qwen4_repo": "https://github.com/QwenLM/qwen4",
    "qwen38": "https://huggingface.co/Qwen/Qwen3.8-Flash-Next",
    "qwen4": "https://huggingface.co/Qwen/Qwen4-35B-A3B",
    "kimi_k31": "https://huggingface.co/moonshotai/Kimi-K3.1-Pro",
    "minimax_m31": "https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash",
    "deepseek_v41_1017": "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "ergo": "https://huggingface.co/Amazon-FMR/Ergo",
    "ergo_recipe": "https://recipes.vllm.ai/Amazon-FMR/Ergo",
    "kimi": "https://huggingface.co/moonshotai/Kimi-K2-Base",
    "vllm": "https://github.com/vllm-project/vllm",
    "vllm_docs": "https://docs.vllm.ai/en/latest/",
    "sglang": "https://github.com/sgl-project/sglang",
    "sglang_docs": "https://docs.sglang.ai/",
    "trtllm": "https://github.com/NVIDIA/TensorRT-LLM",
    "trtllm_docs": "https://nvidia.github.io/TensorRT-LLM/",
    "deepinfer": "https://github.com/deepseek-ai/DeepInfer",
    "flashmla": "https://github.com/deepseek-ai/FlashMLA",
    "lmdeploy": "https://github.com/InternLM/lmdeploy",
    "lmdeploy_docs": "https://lmdeploy.readthedocs.io/en/latest/",
    "llama_cpp": "https://github.com/ggml-org/llama.cpp",
    "mlc_llm": "https://github.com/mlc-ai/mlc-llm",
    "tgi": "https://github.com/huggingface/text-generation-inference",
    "tgi_docs": "https://huggingface.co/docs/text-generation-inference/index",
}

from .recurrent_depth import ATOM as DEPTH_ATOM
from .treecode_catalog import TREECODE_ATOM
from .algorithm_catalog import STRUCTURAL_ATOMS

ATOM_SEEDS: list[dict[str, Any]] = [
    DEPTH_ATOM,
    TREECODE_ATOM,
    *STRUCTURAL_ATOMS,
    {"key":"mla","name":"Multi-head Latent Attention (MLA)","category":"attention_kv",
     "aliases":["multi-head latent attention","latent attention","multi-head latent attention"],
     "summary":"通过联合低秩 KV 潜变量压缩键值表示，并将 RoPE 位置编码路径解耦，减少长上下文 KV Cache 常驻量。",
     "mechanism":"将历史 token 的 K/V 投影到低维 latent 表示；查询侧结合解耦的位置编码分量进行注意力计算。实现细节需按具体模型 config 与权重 revision 确认。",
     "inputs":["hidden_states","position_ids","latent_kv_cache"],"outputs":["attention_output"],
     "state_contract":{"cache":"latent KV + positional component","sequence_growth":"per-token latent state; exact dimensions are model-config dependent"},
     "constraints":["必须匹配 q_lora_rank、kv_lora_rank、qk_rope_head_dim、qk_nope_head_dim、v_head_dim 等配置","不可将 MLA 标记为 DeepSeek-V4 的主注意力结构"],
     "tuning_knobs":["kv_lora_rank","q_lora_rank","qk_rope_head_dim","qk_nope_head_dim","v_head_dim","page/block size"],
     "model_lineage":["deepseek-v2","deepseek-v3","deepseek-v3.2","kimi-k2-base"],"sources":[SRC["deepseek_v2"],SRC["deepseek_v3"]],"verification":"publisher_model_card"},
    {"key":"dsa","name":"DeepSeek Sparse Attention (DSA)","category":"attention_sparse",
     "aliases":["deepseek sparse attention","sparse attention with lightning indexer"],
     "summary":"使用 Lightning Indexer 对历史 token 相关性打分并选择稀疏 token 集合，降低长上下文注意力计算量。",
     "mechanism":"Indexer 生成 token 重要性分数，通过 top-k 选择构造稀疏注意力访问集合；具体索引张量格式和算子布局取决于实现版本。",
     "inputs":["query_features","historical_key_features","kv_cache"],"outputs":["topk_indices","attention_output"],
     "state_contract":{"cache":"模型主 KV cache + indexer 侧索引/特征状态（implementation-specific）"},
     "constraints":["需要同时验证索引选择质量与 attention 数值正确性","top-k、索引器精度和稀疏 gather 性能均需 workload 实测"],
     "tuning_knobs":["top_k","indexer_precision","indexer_tile_size","sparse_block_size"],
     "model_lineage":["deepseek-v3.2"],"sources":[SRC["deepseek_v32"]],"verification":"publisher_model_card"},
    {"key":"lightning_indexer","name":"Lightning Indexer","category":"attention_indexer",
     "aliases":["lightning indexer","token indexer","sparse attention indexer"],
     "summary":"为稀疏注意力生成 token 相关性分数和候选索引的专用索引模块。",
     "mechanism":"从 query 与历史 key/indexer 表示计算相关性，再输出用于后续稀疏读取的 top-k token 索引；其 kernel 与主 attention kernel 可独立优化。",
     "inputs":["query","historical_indexer_keys"],"outputs":["scores_or_topk_indices"],
     "state_contract":{"cache":"indexer key/features; exact persistence is implementation-specific"},
     "constraints":["索引器输出必须与 KV cache slot/block 映射一致","需考虑索引开销、top-k gather 和 cache locality"],
     "tuning_knobs":["top_k","score_dtype","tile_size","prefetch_depth"],
     "model_lineage":["deepseek-v3.2","deepseek-v4-pro","deepseek-v4-flash"],"sources":[SRC["deepseek_v32"],SRC["deepseek_v4"]],"verification":"publisher_model_card"},
    {"key":"csa","name":"Compressed Sparse Attention (CSA)","category":"attention_kv",
     "aliases":["compressed sparse attention"],
     "summary":"DeepSeek-V4 的稀疏长程注意力单元，将压缩 KV 表示与索引器选择的稀疏读取结合。",
     "mechanism":"局部窗口 attention 与 CSA 长程路径协同；压缩历史 KV 后使用 Lightning Indexer 选择相关 token。压缩倍率、overlap 和精度按模型版本配置读取。",
     "inputs":["query","compressed_kv_cache","indexer_topk"],"outputs":["attention_output"],
     "state_contract":{"cache":"compressed sparse KV; model-specific compression and overlap config"},
     "constraints":["不可脱离 V4 配置硬编码压缩倍率","必须同时验证压缩误差、索引召回和 attention 输出误差"],
     "tuning_knobs":["compression_ratio","overlap","top_k","block_size","cache_dtype"],
     "model_lineage":["deepseek-v4-pro","deepseek-v4-flash"],"sources":[SRC["deepseek_v4"]],"verification":"publisher_architecture_documentation"},
    {"key":"hca","name":"Heavily Compressed Attention (HCA)","category":"attention_kv",
     "aliases":["heavily compressed attention"],
     "summary":"DeepSeek-V4 的高压缩长程注意力单元，在高度压缩的 KV 表示上执行 dense attention。",
     "mechanism":"将历史 KV 映射到更紧凑的表示后进行密集注意力计算，与 CSA 的稀疏检索路径互补。具体压缩方式和层分配应由实际配置解析。",
     "inputs":["query","heavily_compressed_kv"],"outputs":["attention_output"],
     "state_contract":{"cache":"heavily compressed KV representation; model config is authoritative"},
     "constraints":["不可把 HCA 当作 CSA 的别名","应针对不同层的压缩误差与质量影响单独评估"],
     "tuning_knobs":["compression_ratio","compression_stride","cache_dtype","attention_tile"],
     "model_lineage":["deepseek-v4-pro","deepseek-v4-flash"],"sources":[SRC["deepseek_v4"]],"verification":"publisher_architecture_documentation"},
    {"key":"mhc","name":"Manifold-Constrained Hyper-Connections (mHC)","category":"residual_information_flow",
     "aliases":["manifold constrained hyper connections","manifold-constrained hyper-connections","mhc"],
     "summary":"通过流形约束的超连接组织层间残差信息流，保持近似恒等映射性质；不是 KV Cache 压缩算法。",
     "mechanism":"对扩展残差连接矩阵施加流形约束和投影，使多路径残差信息流在优化时保持稳定的恒等映射结构。",
     "inputs":["parallel_residual_streams","projection_parameters"],"outputs":["mixed_residual_streams"],
     "state_contract":{"cache":"not a KV cache mechanism","residual":"multi-stream residual paths with constrained mixing"},
     "constraints":["归类为 residual/information-flow architecture","实现需遵从论文中流形投影与数值稳定约束"],
     "tuning_knobs":["stream_count","mixing_parameterization","projection_precision"],
     "model_lineage":["deepseek-v4-pro","deepseek-v4-flash","deepseek-v4.1-flash"],"sources":[SRC["mhc"],SRC["deepseek_v4"]],"verification":"paper_and_publisher_metadata"},
    {"key":"csa2","name":"Compressed Sparse Attention 2 (CSA2)","category":"attention_kv",
     "aliases":["csa 2","compressed sparse attention v2"],
     "summary":"DeepSeek-V4.1-Flash 使用的 CSA2 路径，包含 Full、Reindex、Reuse 等跨层索引/KV 复用模式。",
     "mechanism":"复用压缩 KV 与索引器状态，按层选择完整计算、重建索引或复用索引等执行模式；必须依据官方实现和模型 config 判断具体模式。",
     "inputs":["query","compressed_kv","shared_indexer_state"],"outputs":["attention_output","updated_indexer_state"],
     "state_contract":{"cache":"cross-layer reusable compressed KV/indexer state"},
     "constraints":["与 CSA 分别建模，不假定所有 CSA 参数兼容 CSA2","Full/Reindex/Reuse 的层间依赖必须保序"],
     "tuning_knobs":["layer_mode","reuse_interval","top_k","cache_dtype","indexer_precision"],
     "model_lineage":["deepseek-v4.1-flash"],"sources":[SRC["deepseek_v41"]],"verification":"publisher_model_card"},
    {"key":"ced","name":"Causal Encoder–Decoder (CED)","category":"model_topology",
     "aliases":["causal encoder decoder","causal encoder-decoder"],
     "summary":"DeepSeek-V4.1-Flash 的 Encoder–Decoder 架构；Encoder 的最终隐状态用于构造 Decoder 的全局 KV。",
     "mechanism":"模型由因果 Encoder 与 Decoder 组成，Decoder 全局 KV 从 Encoder 最终 hidden states 投影得到；具体分层、投影和缓存布局由模型实现定义。",
     "inputs":["input_tokens","encoder_hidden_states"],"outputs":["decoder_logits","global_kv"],
     "state_contract":{"cache":"decoder global KV derived from final encoder hidden states"},
     "constraints":["官方术语为 CED，不将用户误写的 ECD 作为 canonical atom","Encoder/Decoder 边界与 KV 投影不可当作普通单栈 decoder-only 模型处理"],
     "tuning_knobs":["encoder_layer_count","decoder_layer_count","global_kv_projection","cache_dtype"],
     "model_lineage":["deepseek-v4.1-flash"],"sources":[SRC["deepseek_v41"]],"verification":"publisher_model_card"},
    {"key":"deepseek_moe","name":"DeepSeekMoE Routing","category":"moe_routing",
     "aliases":["deepseek moe","fine-grained expert routing","shared expert routing"],
     "summary":"细粒度专家路由与共享专家协同的 MoE 结构。",
     "mechanism":"Router 为 token 选择 routed experts，并可结合 shared experts；容量、路由和负载均衡细节取决于模型家族及 revision。",
     "inputs":["token_hidden_states","router_weights"],"outputs":["expert_outputs"],
     "state_contract":{"cache":"expert weights and routing metadata; no KV cache implication"},
     "constraints":["不可将 DeepSeekMoE 细节外推至所有 MoE 模型","EP 通信和 expert GEMM 必须作为独立算子评估"],
     "tuning_knobs":["experts_per_token","expert_parallel_size","capacity_factor","dispatch_layout"],
     "model_lineage":["deepseek-v2","deepseek-v3","deepseek-v3.2","deepseek-v4-pro","deepseek-v4-flash","deepseek-v4.1-flash"],
     "sources":[SRC["deepseek_v2"],SRC["deepseek_v3"],SRC["deepseek_v4"]],"verification":"publisher_model_card"},
    {"key":"moe_routing","name":"Mixture-of-Experts Routing", "category":"moe_routing",
     "aliases":["moe","mixture of experts","expert routing"],
     "summary":"通用稀疏专家路由模块；仅表达 MoE 通用机制，不外推特定厂商模型实现。",
     "mechanism":"Router 选择一个或多个专家子网络并执行稀疏专家计算。",
     "inputs":["token_hidden_states"],"outputs":["expert_outputs"],"state_contract":{"cache":"expert weights"},
     "constraints":["路由策略、专家数量和共享专家信息必须来自具体模型配置或官方卡片"],
     "tuning_knobs":["top_k","expert_parallel_size","dispatch_backend"],
     "model_lineage":["qwen3-235b-a22b-instruct-2507","llama4-scout","llama4-maverick"],
     "sources":[SRC["qwen3"]],"verification":"publisher_model_card"},
    {"key":"mtp","name":"Multi-Token Prediction (MTP)","category":"decoding_auxiliary",
     "aliases":["multi token prediction","mtp head"],
     "summary":"在主预测之外训练/使用辅助未来 token 预测头，可作为推测解码候选生成机制。",
     "mechanism":"利用额外预测模块产生未来 token 候选，再由目标模型验证；具体 draft/verify 协议由推理引擎支持情况决定。",
     "inputs":["hidden_states","previous_tokens"],"outputs":["draft_token_candidates"],
     "state_contract":{"cache":"shares or extends model-specific hidden/KV state; runtime implementation dependent"},
     "constraints":["训练目标存在不等于部署引擎已支持对应 MTP runtime","必须验证 accepted-token rate 与端到端吞吐"],
     "tuning_knobs":["prediction_depth","draft_tokens","verification_batch"],
     "model_lineage":["deepseek-v3","deepseek-v4-pro","deepseek-v4-flash"],"sources":[SRC["deepseek_v3"],SRC["deepseek_v4"]],"verification":"publisher_model_card"},
    {"key":"sliding_window_attention","name":"Sliding-Window Attention", "category":"attention_pattern",
     "aliases":["swa","sliding window attention"],
     "summary":"限定局部窗口范围的注意力计算，用于控制局部路径的计算与状态范围。",
     "mechanism":"每个 query 只访问预定义局部窗口内的历史 token；窗口大小及层分布由具体模型 config 决定。",
     "inputs":["query","windowed_kv"],"outputs":["attention_output"],
     "state_contract":{"cache":"window-bounded KV state for local path"},
     "constraints":["不能将窗口注意力等同于全局长程注意力","窗口裁剪与位置编码偏移需严格验证"],
     "tuning_knobs":["window_size","block_size","cache_dtype"],
     "model_lineage":["deepseek-v4-pro","deepseek-v4-flash","deepseek-v4.1-flash"],"sources":[SRC["deepseek_v4"],SRC["deepseek_v41"]],"verification":"publisher_architecture_documentation"},
    {"key":"gqa","name":"Grouped-Query Attention (GQA)","category":"attention_kv",
     "aliases":["grouped query attention","multi-query grouped attention"],
     "summary":"多个 Query head 共享较少数量的 Key/Value head，以降低 KV Cache 和带宽开销。",
     "mechanism":"query heads 分组映射至 key/value heads；分组数从 num_attention_heads 与 num_key_value_heads 等字段解析。",
     "inputs":["query_heads","key_value_heads"],"outputs":["attention_output"],
     "state_contract":{"cache":"num_key_value_heads controls KV head count"},
     "constraints":["要求 head 数量整除关系和模型配置一致"],"tuning_knobs":["num_key_value_heads","page_size","cache_dtype"],
     "model_lineage":["qwen3-235b-a22b-instruct-2507"],"sources":[SRC["qwen3"]],"verification":"publisher_model_card"},
    {"key":"engram_memory","name":"Engram Memory", "category":"external_memory",
     "aliases":["engram","engram memory"],
     "summary":"DeepSeek-V4.1-Flash 的条件式稀疏记忆单元，通过 token/上下文相关寻址从学习到的 key-value 记忆中读取信息；它不是 KV Cache。",
     "mechanism":"将一部分可由 token 组合定位的知识存入参数化/外部化的稀疏 key-value memory，并在需要时执行检索与融合。当前资料足以确认其条件式记忆定位，但具体 hash/n-gram 编码、collision 处理、存储布局和更新策略仍需以官方实现为准。",
     "inputs":["token_context","memory_address_features"],"outputs":["retrieved_memory_features"],
     "state_contract":{"cache":"separate learned sparse memory; not autoregressive KV cache","lookup":"conditional token/context-addressed lookup; exact address function implementation-specific"},
     "constraints":["不得与 attention KV cache 混为一谈","必须分别评估 lookup latency、命中/冲突行为、memory bandwidth 和输出质量","具体寻址与融合方式等待 pinned upstream implementation 验证"],
     "tuning_knobs":["memory_table_layout","lookup_batching","memory_precision","prefetch_policy"],
     "model_lineage":["deepseek-v4.1-flash"],"sources":[SRC["deepseek_v41"]],"verification":"publisher_model_card_mechanism_partial_implementation_pending"},
    {"key":"hierarchical_sparse_indexer","name":"Hierarchical Sparse Indexer","category":"attention_indexer",
     "aliases":["hierarchical indexer","hierarchical sparse indexing"],
     "summary":"DeepSeek-V4.1-Flash 的分层稀疏索引组件，用于组织长上下文候选位置筛选；层级与索引结构以 pinned model revision 为准。",
     "mechanism":"对历史 token/块构建分层候选索引，逐级缩小候选集合，再交由 CSA2 的稀疏 attention 路径读取；具体层级结构和打分函数需由官方实现确认。",
     "inputs":["query_features","historical_index_metadata"],"outputs":["hierarchical_candidate_indices"],
     "state_contract":{"cache":"index metadata aligned to the model's KV/cache block mapping"},
     "constraints":["索引结果必须与 KV slot/block 生命周期一致","必须联合测试召回率、索引开销和稀疏 gather latency"],
     "tuning_knobs":["index_fanout","candidate_budget","index_precision","prefetch_depth"],
     "model_lineage":["deepseek-v4.1-flash"],"sources":[SRC["deepseek_v41"]],"verification":"publisher_model_card_component_semantics_partially_documented"},
    {"key":"swa_bounded_replay","name":"SWA Bounded Replay","category":"attention_pattern",
     "aliases":["bounded replay","sliding window bounded replay"],
     "summary":"DeepSeek-V4.1-Flash 长上下文局部路径相关的有界 replay 机制；与通用 Sliding-Window Attention 区分记录。",
     "mechanism":"在有界局部窗口/replay 范围内重新组织或回放必要的状态，以控制局部路径的 KV 与计算开销；精确 replay 边界、触发条件和跨层状态协议需依据官方实现。",
     "inputs":["query_position","bounded_history_state"],"outputs":["local_attention_state"],
     "state_contract":{"cache":"bounded replay state; exact eviction/replay contract implementation-specific"},
     "constraints":["不能简单等同于通用 SWA kernel","需校验边界 token、位置编码、回放一致性和 cache eviction"],
     "tuning_knobs":["replay_window","replay_stride","cache_block_size","replay_schedule"],
     "model_lineage":["deepseek-v4.1-flash"],"sources":[SRC["deepseek_v41"]],"verification":"publisher_model_card_mechanism_partial_implementation_pending"},
    {"key":"dspark_speculative_decoding","name":"DSpark Speculative Decoding","category":"decoding_auxiliary",
     "aliases":["dspark","dspark speculative verification"],
     "summary":"DeepSeek-V4.1-Flash 与 MiniMax-M3.1-Flash 使用的模型专用推测生成/验证组件；与通用 MTP 原子和引擎 speculative decoding runtime 分层建模。",
     "mechanism":"作为模型侧候选生成/验证能力与推理引擎侧 speculative decoding 调度协同；draft 结构、token proposal 协议和 acceptance 细节必须绑定确切模型及 DeepInfer revision。",
     "inputs":["model_hidden_state","draft_context"],"outputs":["draft_candidates","verification_state"],
     "state_contract":{"cache":"model-specific speculative state; runtime integration required"},
     "constraints":["模型具备该组件不代表任意引擎已支持","必须评估 accepted-token rate、验证开销和端到端延迟"],
     "tuning_knobs":["draft_depth","candidate_budget","verification_batch_size"],
     "model_lineage":["deepseek-v4.1-flash","deepseek-v4.1-flash-1017","minimax-m3.1-flash","amazon-ergo"],"sources":[SRC["deepseek_v41"],SRC["deepseek_v41_1017"],SRC["minimax_m31"],SRC["ergo_recipe"],SRC["deepinfer"]],"verification":"publisher_model_card_model_specific_runtime_pending"},
    {"key":"single_pass_mhc","name":"Single-pass mHC", "category":"residual_information_flow",
     "aliases":["single pass mhc","one-pass mhc"],
     "summary":"DeepSeek-V4.1-Flash 相关的单次路径 mHC 变体；继承 mHC 残差信息流概念，但不能与通用 mHC 实现视为完全相同。",
     "mechanism":"对多路残差信息流执行模型指定的单次受约束混合路径；矩阵参数化、归一化和训练/推理计算边界需从固定模型实现抽取。",
     "inputs":["parallel_residual_streams","single_pass_mixing_parameters"],"outputs":["mixed_residual_streams"],
     "state_contract":{"cache":"not a KV cache mechanism"},
     "constraints":["独立保留模型变体，不将单次实现泛化成全部 mHC","数值稳定性与混合矩阵约束需按模型 revision 验证"],
     "tuning_knobs":["stream_count","mixing_precision","fusion_strategy"],
     "model_lineage":["deepseek-v4.1-flash"],"sources":[SRC["deepseek_v41"],SRC["mhc"]],"verification":"publisher_model_card_and_related_paper_implementation_pending"},
    {"key":"gated_delta_net","name":"Gated DeltaNet (GDN)","category":"attention_linear",
     "aliases":["gated deltanet","gdn","gated delta rule"],
     "summary":"通过门控 Delta Rule 更新压缩状态的线性注意力单元，用于混合线性/稀疏注意力架构。",
     "mechanism":"以递归状态更新替代完整历史 KV 的逐 token 读取；状态矩阵、头维度、chunk 处理与门控参数必须从模型 config 和实现 revision 解析。",
     "inputs":["query","key","value","gate","recurrent_state"],"outputs":["attention_output","updated_recurrent_state"],
     "state_contract":{"cache":"recurrent matrix state; not a conventional full KV cache"},
     "constraints":["不能与 MLA/DSA 混为一类 KV 压缩算法","并行 chunk scan 与逐 token recurrence 必须进行数值等价验证"],
     "tuning_knobs":["state_dtype","chunk_size","head_dim","gate_fusion","scan_strategy"],
     "model_lineage":["qwen3.8-flash-next","qwen4-35b-a3b"],"sources":[SRC["qwen38"],SRC["qwen4_repo"],SRC["qwen4"]],"verification":"publisher_model_card_and_architecture_docs"},
    {"key":"qwen_sparse_attention","name":"Qwen Sparse Attention (QSA)","category":"attention_sparse",
     "aliases":["qsa","qwen sparse attention"],
     "summary":"Qwen 新一代模型采用的稀疏注意力路径，与 DeepSeek DSA 和 MiniMax MSA 分别建模。",
     "mechanism":"按 Qwen 模型配置组织稀疏上下文访问；精确的索引、局部窗口、压缩状态和 block layout 需要读取对应 revision 的实现。",
     "inputs":["query","key_or_sparse_index_state","value"],"outputs":["attention_output"],
     "state_contract":{"cache":"model-specific sparse attention state; exact KV/index layout must be read from pinned config"},
     "constraints":["QSA 不等于 DeepSeek DSA 或 MiniMax MSA","仅在来源模型或配置明确证明时建立谱系关系"],
     "tuning_knobs":["sparse_block_size","local_window","index_top_k","cache_layout","prefetch_depth"],
     "model_lineage":["qwen3.8-flash-next","qwen4-35b-a3b"],"sources":[SRC["qwen38"],SRC["qwen4_repo"],SRC["qwen4"]],"verification":"publisher_architecture_docs_config_confirmation_required"},
    {"key":"gated_residual","name":"Gated Residual Streams","category":"residual_information_flow",
     "aliases":["gated residual","gated residual streams","four-branch gated residual"],
     "summary":"多分支残差信息流通过动态门控进行融合的模型结构单元。",
     "mechanism":"并行残差分支经门控参数进行动态混合；分支数、bottleneck rank、归一化与门控张量形状需绑定实际模型版本。",
     "inputs":["residual_branches","gate_parameters"],"outputs":["mixed_residual_stream"],
     "state_contract":{"cache":"not a KV cache mechanism","residual":"multi-branch residual states with dynamic gate"},
     "constraints":["不要与 DeepSeek mHC 视为同一原子","必须按模型配置校验分支数、低秩参数和混合精度"],
     "tuning_knobs":["branch_count","bottleneck_rank","gate_precision","fusion_order"],
     "model_lineage":["qwen3.8-flash-next","qwen4-35b-a3b","amazon-ergo"],"sources":[SRC["qwen38"],SRC["qwen4_repo"],SRC["qwen4"],SRC["ergo_recipe"]],"verification":"publisher_model_card_and_architecture_docs"},
    {"key":"ngram_embedding","name":"N-gram Embedding / PLE", "category":"embedding_memory",
     "aliases":["ngram embedding","n-gram embedding","ple"],
     "summary":"通过 N-gram/位置相关嵌入表为 token 表征补充局部序列模式信息；不是 KV Cache。",
     "mechanism":"从 token 邻域或位置相关索引访问独立 embedding table，并将取回的表示融合进模型隐状态；host offload、异步预取和表切分需以实际实现为准。",
     "inputs":["token_ids","ngram_indices","embedding_table"],"outputs":["ngram_embeddings"],
     "state_contract":{"cache":"embedding table and optional host-side lookup/prefetch state","kv_cache":"not a KV cache mechanism"},
     "constraints":["与注意力 KV 压缩区分","embedding 表规模、索引语义与 offload 行为以固定模型仓库为准"],
     "tuning_knobs":["ngram_order","table_sharding","lookup_batch_size","host_offload","prefetch_depth"],
     "model_lineage":["qwen3.8-flash-next","qwen4-35b-a3b"],"sources":[SRC["qwen38"],SRC["qwen4_repo"],SRC["qwen4"]],"verification":"publisher_model_card_and_architecture_docs"},
    {"key":"kimi_delta_attention","name":"Kimi Delta Attention (KDA)","category":"attention_linear",
     "aliases":["kda","kimi delta attention"],
     "summary":"Kimi K3.1-Pro 模型卡披露的线性注意力组件，与 Gated DeltaNet 和 MLA 分开建模。",
     "mechanism":"Delta-rule 类状态更新的模型专用注意力路径；具体递归状态、门控、chunk 与 kernel 语义须以固定模型实现为准。",
     "inputs":["query","key","value","delta_state"],"outputs":["attention_output","updated_delta_state"],
     "state_contract":{"cache":"recurrent delta attention state; exact representation implementation-specific"},
     "constraints":["KDA 仅建立在模型卡明确声明的 Kimi K3.1-Pro 谱系上","不要根据名称推断与 GDN 完全相同"],
     "tuning_knobs":["state_dtype","chunk_size","head_dim","recurrent_fusion"],
     "model_lineage":["kimi-k3.1-pro"],"sources":[SRC["kimi_k31"]],"verification":"publisher_model_card"},
    {"key":"gated_dsa","name":"Gated DSA","category":"attention_sparse",
     "aliases":["gated dsa","gated dynamic sparse attention"],
     "summary":"Kimi K3.1-Pro 模型卡披露的门控稀疏注意力组件，与 DeepSeek DSA 分开建模。",
     "mechanism":"模型专用门控稀疏 token 选择和注意力读取路径；门控信号、稀疏索引、top-k 与 cache 对齐机制需要从相应实现中确认。",
     "inputs":["query","key_or_index_state","gate_state","kv_cache"],"outputs":["attention_output","sparse_indices"],
     "state_contract":{"cache":"model-specific sparse KV/index state"},
     "constraints":["Gated DSA 不是 DeepSeek Sparse Attention 的别名","模型卡层面证据不代表推理引擎已经实现此算子"],
     "tuning_knobs":["sparse_budget","gate_precision","block_size","index_prefetch"],
     "model_lineage":["kimi-k3.1-pro"],"sources":[SRC["kimi_k31"]],"verification":"publisher_model_card_implementation_pending"},
    {"key":"minimax_sparse_attention","name":"MiniMax Sparse Attention (MSA)","category":"attention_sparse",
     "aliases":["msa","minimax sparse attention"],
     "summary":"MiniMax-M3.1-Flash 模型卡披露的稀疏注意力结构，和 QSA/DSA/Gated DSA 分别建档。",
     "mechanism":"通过模型专用稀疏注意力路径控制长上下文访问范围；索引结构、局部/全局 token 策略和 cache block 协议需要根据官方代码 revision 细化。",
     "inputs":["query","sparse_attention_state","kv_cache"],"outputs":["attention_output"],
     "state_contract":{"cache":"model-specific sparse KV state; exact structure config-dependent"},
     "constraints":["不能将 MSA 直接映射到 DeepSeek DSA 的实现","需要检查目标推理引擎是否支持 M3.1-Flash 的实际模型代码"],
     "tuning_knobs":["sparse_window","sparse_budget","block_size","cache_dtype"],
     "model_lineage":["minimax-m3.1-flash"],"sources":[SRC["minimax_m31"]],"verification":"publisher_model_card_implementation_pending"}
]

OPERATOR_SEEDS: list[dict[str, Any]] = [
    {"key":"paged_kv_cache","name":"Paged KV Cache / PagedAttention","category":"kv_cache","summary":"按 block 管理 KV Cache，支持分页分配与复用。","sources":[SRC["vllm_docs"]]},
    {"key":"compressed_dense_attention","name":"Compressed Dense Attention","category":"attention_kernel","summary":"在压缩后的 KV 表示上执行密集注意力；具体布局和压缩语义以模型专用实现为准。","sources":[SRC["deepseek_v4"]]},
    {"key":"encoder_decoder_runtime","name":"Encoder–Decoder Runtime Path","category":"model_topology_runtime","summary":"调度 Encoder 输出向 Decoder 全局 KV 投影及后续生成路径。","sources":[SRC["deepseek_v41"]]},
    {"key":"residual_stream_mix","name":"Residual Stream Mixing","category":"residual_compute","summary":"执行多路残差信息流的受约束混合；具体流形参数化需依据对应实现。","sources":[SRC["mhc"]]},
    {"key":"engram_memory_lookup","name":"Engram Memory Lookup","category":"external_memory_runtime","summary":"从模型专用稀疏记忆结构中执行条件式读取；寻址/哈希/融合必须按模型实现 revision 实测。","sources":[SRC["deepseek_v41"]]},
    {"key":"dspark_candidate_verify","name":"DSpark Candidate Verification","category":"decoding","summary":"对 DSpark 模型侧候选 token 执行目标路径验证；具体 proposal/acceptance 协议绑定模型和引擎 revision。","sources":[SRC["deepseek_v41"],SRC["deepinfer"]]},
    {"key":"mla_attention","name":"MLA Attention Kernel","category":"attention_kernel","summary":"面向 MLA latent KV 的注意力 kernel 实现。","sources":[SRC["flashmla"],SRC["trtllm_docs"]]},
    {"key":"sparse_attention","name":"Sparse Attention Kernel","category":"attention_kernel","summary":"执行索引驱动的稀疏 token 访问与 attention。","sources":[SRC["deepinfer"],SRC["trtllm_docs"]]},
    {"key":"radix_prefix_cache","name":"Radix Prefix Cache","category":"prefix_cache","summary":"基于 RadixAttention 的前缀匹配和 KV 复用。","sources":[SRC["sglang_docs"]]},
    {"key":"hierarchical_kv_cache","name":"Hierarchical KV Cache (HiCache)","category":"kv_cache_tiering","summary":"GPU/主机/外部存储层级化管理 KV Cache。","sources":[SRC["sglang_docs"]]},
    {"key":"kv_cache_quantization","name":"KV Cache Quantization","category":"kv_cache","summary":"对 KV Cache 使用低精度数据类型以降低容量与带宽需求；量化策略与模型/引擎支持相关。","sources":[SRC["vllm_docs"],SRC["trtllm_docs"]]},
    {"key":"kv_cache_transfer","name":"KV Cache Transfer Connector","category":"kv_cache_transfer","summary":"在 Prefill/Decode 或存储层之间传输 KV 状态。","sources":[SRC["sglang_docs"]]},
    {"key":"moe_gemm","name":"MoE Expert GEMM","category":"moe_compute","summary":"对路由专家执行 grouped/batched GEMM。","sources":[SRC["deepinfer"]]},
    {"key":"moe_dispatch","name":"MoE Token Dispatch / Combine","category":"moe_communication","summary":"专家并行 token dispatch 与 combine 通信。","sources":[SRC["deepinfer"]]},
    {"key":"speculative_decoding","name":"Speculative Decoding Runtime","category":"decoding","summary":"草稿 token 生成与目标模型验证的解码执行路径。","sources":[SRC["vllm_docs"],SRC["sglang_docs"]]},
    {"key":"continuous_batching","name":"Continuous Batching Scheduler","category":"scheduler","summary":"动态组织请求迭代批处理和资源复用。","sources":[SRC["vllm_docs"],SRC["sglang_docs"]]},
    {"key":"disaggregated_prefill","name":"Disaggregated Prefill/Decode","category":"serving_topology","summary":"分离 Prefill 与 Decode 资源池并传递 KV Cache。","sources":[SRC["vllm_docs"],SRC["sglang_docs"],SRC["trtllm_docs"]]},
    {"key":"automatic_prefix_caching","name":"Automatic Prefix Caching","category":"prefix_cache","summary":"复用共享 prompt 前缀的 KV 状态。","sources":[SRC["vllm_docs"]]},
    {"key":"attention_backend","name":"Pluggable Attention Backend","category":"attention_kernel","summary":"可插拔 attention backend 抽象与后端选择。","sources":[SRC["vllm_docs"],SRC["sglang_docs"]]},
    {"key":"dynamic_split_fuse","name":"Dynamic Split & Fuse Scheduler","category":"scheduler","summary":"将请求/算子执行动态拆分与融合，以改善服务吞吐和资源利用；具体调度粒度需按引擎版本确认。","sources":[SRC["lmdeploy_docs"]]},
    {"key":"tensor_parallel","name":"Tensor Parallel Runtime","category":"distributed_runtime","summary":"将模型张量计算划分到多个加速器并执行集合通信。","sources":[SRC["lmdeploy_docs"],SRC["vllm_docs"]]},
    {"key":"gguf_quantization","name":"GGUF Model Quantization / Dequantization","category":"weight_quantization","summary":"读取 GGUF 模型权重格式并执行对应量化权重推理路径；具体量化类型依模型文件和后端 kernel 而定。","sources":[SRC["llama_cpp"]]},
    {"key":"cpu_gpu_hybrid_inference","name":"CPU/GPU Hybrid Inference Offload","category":"heterogeneous_execution","summary":"按层或张量/算子执行路径在 CPU 与 GPU 间分配工作；必须结合模型、显存和后端支持配置。","sources":[SRC["llama_cpp"]]},
    {"key":"model_compilation","name":"Model Compilation / Lowering Pipeline","category":"compiler_runtime","summary":"将模型图降级/编译到目标设备运行时；支持范围依具体模型、编译目标和版本。","sources":[SRC["mlc_llm"]]},
    {"key":"gated_delta_net_kernel","name":"Gated DeltaNet / Linear Attention Kernel","category":"linear_attention_kernel","summary":"执行 Gated DeltaNet 的递归/分块状态更新路径；精度与 chunk 语义由模型实现绑定。","sources":[SRC["qwen38"]]},
    {"key":"qwen_sparse_attention_kernel","name":"Qwen Sparse Attention Kernel","category":"sparse_attention_kernel","summary":"Qwen sparse attention 的专用索引/访问和 attention 计算路径；需按模型 revision 选择实现。","sources":[SRC["qwen38"],SRC["qwen4_repo"]]},
    {"key":"gated_residual_mix","name":"Gated Residual Mixing","category":"residual_compute","summary":"对多分支残差信息流应用动态门控和模型定义的融合顺序。","sources":[SRC["qwen38"]]},
    {"key":"ngram_embedding_lookup","name":"N-gram Embedding Lookup","category":"embedding_runtime","summary":"执行模型专用 N-gram embedding 查询、表分片和可选 host offload/prefetch。","sources":[SRC["qwen38"]]},
    {"key":"kimi_delta_attention_kernel","name":"Kimi Delta Attention Kernel","category":"linear_attention_kernel","summary":"Kimi K3.1-Pro delta attention 的状态更新算子概念；本地引擎支持待验证。","sources":[SRC["kimi_k31"]]},
    {"key":"gated_dsa_attention_kernel","name":"Gated DSA Attention Kernel","category":"sparse_attention_kernel","summary":"执行 Kimi 模型专用门控稀疏注意力的候选筛选和读取；本地实现待验证。","sources":[SRC["kimi_k31"]]},
    {"key":"minimax_sparse_attention_kernel","name":"MiniMax Sparse Attention Kernel","category":"sparse_attention_kernel","summary":"MiniMax MSA 专用稀疏注意力执行路径；本地实现待验证。","sources":[SRC["minimax_m31"]]}
]

ENGINE_SEEDS: list[dict[str, Any]] = [
    {"key":"vllm","name":"vLLM","repo":SRC["vllm"],"docs":SRC["vllm_docs"],"license":"Apache-2.0","kind":"general_llm_serving",
     "features":["PagedAttention","continuous batching","prefix caching","disaggregated prefill/decode","multiple attention backends","speculative decoding"],
     "hardware_documentation":["NVIDIA GPU","AMD GPU","Intel XPU","CPU"],"models":["broad open-weight model serving; support is release/model/quantization specific"],
     "install_status":"not_probed","benchmark_status":"no_local_measurements","caveat":"Upstream feature documentation is not proof that this deployment has compatible drivers, kernels or model support."},
    {"key":"sglang","name":"SGLang","repo":SRC["sglang"],"docs":SRC["sglang_docs"],"license":"Apache-2.0","kind":"general_llm_serving",
     "features":["RadixAttention","HiCache","continuous batching","disaggregated prefill/decode","pluggable attention backends","speculative decoding"],
     "hardware_documentation":["NVIDIA GPU","AMD GPU","Ascend","Intel XPU","CPU"],"models":["broad open-weight model serving; support varies by release and backend"],
     "install_status":"not_probed","benchmark_status":"no_local_measurements","caveat":"Device SKU, driver/runtime/compiler compatibility and kernel availability must be probed separately."},
    {"key":"tensorrt_llm","name":"TensorRT-LLM","repo":SRC["trtllm"],"docs":SRC["trtllm_docs"],"license":"Apache-2.0","kind":"vendor_optimized_llm_runtime",
     "features":["Paged KV cache","attention backend selection","MLA support paths","KV cache quantization","disaggregated serving","sparse attention paths"],
     "hardware_documentation":["NVIDIA GPU"],"models":["model and GPU architecture support depends on TensorRT-LLM release matrix"],
     "install_status":"not_probed","benchmark_status":"no_local_measurements","caveat":"NVIDIA software stack; no claim of cross-vendor support."},
    {"key":"deepinfer","name":"DeepInfer","repo":SRC["deepinfer"],"docs":SRC["deepinfer"],"license":"upstream repository license","kind":"model_specific_optimized_inference_stack",
     "features":["DeepSeek-V4.1-Flash specialized optimized kernels","attention parallelism","MoE expert parallelism/load balancing","speculative verification paths"],
     "hardware_documentation":["NVIDIA GPU","Huawei Ascend (component-level support; release constraints apply)"],"models":["DeepSeek-V4.1-Flash (model-scoped; verify the exact repository revision)"],
     "install_status":"not_probed","benchmark_status":"no_local_measurements","caveat":"Treat as model-specific inference stack, not a universal runtime; operator/library support must be checked per pinned revision."},
    {"key":"lmdeploy","name":"LMDeploy","repo":SRC["lmdeploy"],"docs":SRC["lmdeploy_docs"],"license":"Apache-2.0","kind":"general_llm_serving_and_deployment",
     "features":["persistent/continuous batching","blocked KV cache","dynamic split and fuse","tensor parallelism","CUDA optimized kernels","weight and KV quantization"],
     "hardware_documentation":["NVIDIA GPU","Huawei Ascend (specific Atlas SKU and execution-mode constraints)","MetaX MACA (model/backend matrix applies)","Cambricon MLU (release/model scope applies)"],
     "models":["broad model deployment toolkit; exact model/backend support must be checked against the current platform matrix"],
     "install_status":"not_probed","benchmark_status":"no_local_measurements","caveat":"The project documents multiple vendor backends, but support differs by exact device SKU, model and eager/graph mode; no universal vendor claim."},
    {"key":"llama_cpp","name":"llama.cpp","repo":SRC["llama_cpp"],"docs":SRC["llama_cpp"],"license":"MIT","kind":"portable_cpp_inference_runtime",
     "features":["GGUF model loading","weight quantization formats","CPU inference","CUDA/HIP/MUSA/CANN/Vulkan and other optional backends","CPU/GPU split execution"],
     "hardware_documentation":["x86/ARM CPU","NVIDIA CUDA","AMD HIP","Moore Threads MUSA","Huawei Ascend CANN"],
     "models":["GGUF-converted model families; architecture and quantization compatibility depend on build/backend"],
     "install_status":"not_probed","benchmark_status":"no_local_measurements","caveat":"Optional backends are build-time/configuration-specific; the upstream backend list is not proof that a particular FlagTree device build is available."},
    {"key":"mlc_llm","name":"MLC LLM","repo":SRC["mlc_llm"],"docs":SRC["mlc_llm"],"license":"Apache-2.0","kind":"machine_learning_compiler_based_inference",
     "features":["machine-learning compiler based model deployment","TVM Unity compilation path","cross-platform GPU/CPU deployment","model-specific compiled runtime"],
     "hardware_documentation":["NVIDIA GPU","AMD GPU","CPU/ARM targets"],
     "models":["supported architectures and model families are release- and target-specific"],
     "install_status":"not_probed","benchmark_status":"no_local_measurements","caveat":"Compilation support and production serving maturity vary across target platforms; local toolchain probing is required."},
    {"key":"tgi","name":"Text Generation Inference (TGI)","repo":SRC["tgi"],"docs":SRC["tgi_docs"],"license":"Apache-2.0","kind":"legacy_general_llm_serving",
     "features":["continuous batching","PagedAttention/KV management","tensor parallelism","quantization and optimized serving paths"],
     "hardware_documentation":["NVIDIA GPU","AMD GPU (release/configuration-specific)"],
     "models":["historically broad Hugging Face model support; exact compatibility depends on archived/current release"],
     "lifecycle_status":"maintenance_mode","install_status":"not_probed","benchmark_status":"no_local_measurements",
     "caveat":"Upstream documentation declares maintenance mode and recommends newer serving alternatives for new deployments; retained for existing-system migration and comparison, not preferred for greenfield adoption."},
]

MODEL_ENGINE_BINDINGS: list[tuple[str, str, str, str]] = [
    ("qwen3.8-flash-next", "vllm", "documented_model_recipe", SRC["qwen38"]),
    ("qwen3.8-flash-next", "sglang", "documented_model_recipe", SRC["qwen38"]),
    ("qwen4-35b-a3b", "vllm", "documented_model_recipe", SRC["qwen4"]),
    ("qwen4-35b-a3b", "sglang", "documented_model_recipe", SRC["qwen4"]),
    ("kimi-k3.1-pro", "vllm", "documented_model_recipe", SRC["kimi_k31"]),
    ("kimi-k3.1-pro", "sglang", "documented_model_recipe", SRC["kimi_k31"]),
    ("minimax-m3.1-flash", "vllm", "documented_model_recipe", SRC["minimax_m31"]),
    ("minimax-m3.1-flash", "sglang", "documented_model_recipe", SRC["minimax_m31"]),
    ("amazon-ergo", "vllm", "documented_day_one_integration", SRC["ergo_recipe"]),
]

ENGINE_BINDINGS: dict[str, list[tuple[str,str,str]]] = {
    "vllm":[("paged_kv_cache","documented_feature","https://docs.vllm.ai/en/latest/design/paged_attention/"),("mla_attention","documented_feature",SRC["vllm_docs"]),("kv_cache_quantization","documented_feature",SRC["vllm_docs"]),("speculative_decoding","documented_feature",SRC["vllm_docs"]),("continuous_batching","documented_feature",SRC["vllm_docs"]),("disaggregated_prefill","documented_feature",SRC["vllm_docs"]),("automatic_prefix_caching","documented_feature",SRC["vllm_docs"]),("attention_backend","documented_feature",SRC["vllm_docs"])],
    "sglang":[("mla_attention","documented_backend_or_model_path",SRC["sglang_docs"]),("radix_prefix_cache","documented_feature",SRC["sglang_docs"]),("hierarchical_kv_cache","documented_feature",SRC["sglang_docs"]),("kv_cache_transfer","documented_feature",SRC["sglang_docs"]),("speculative_decoding","documented_feature",SRC["sglang_docs"]),("continuous_batching","documented_feature",SRC["sglang_docs"]),("disaggregated_prefill","documented_feature",SRC["sglang_docs"]),("attention_backend","documented_feature",SRC["sglang_docs"])],
    "tensorrt_llm":[("paged_kv_cache","documented_feature",SRC["trtllm_docs"]),("mla_attention","documented_feature",SRC["trtllm_docs"]),("sparse_attention","documented_feature",SRC["trtllm_docs"]),("kv_cache_quantization","documented_feature",SRC["trtllm_docs"]),("speculative_decoding","documented_feature",SRC["trtllm_docs"]),("disaggregated_prefill","documented_feature",SRC["trtllm_docs"]),("attention_backend","documented_feature",SRC["trtllm_docs"])],
    "deepinfer":[("mla_attention","upstream_kernel_library_reference",SRC["deepinfer"]),("sparse_attention","upstream_kernel_library_reference",SRC["deepinfer"]),("moe_gemm","upstream_kernel_library_reference",SRC["deepinfer"]),("moe_dispatch","upstream_kernel_library_reference",SRC["deepinfer"]),("speculative_decoding","model_scoped_feature",SRC["deepinfer"]),("attention_backend","upstream_kernel_library_reference",SRC["deepinfer"]),("encoder_decoder_runtime","model_scoped_feature",SRC["deepinfer"]),("residual_stream_mix","model_scoped_feature",SRC["deepinfer"])],
    "lmdeploy":[("paged_kv_cache","documented_feature",SRC["lmdeploy_docs"]),("kv_cache_quantization","documented_feature",SRC["lmdeploy_docs"]),("continuous_batching","documented_feature",SRC["lmdeploy_docs"]),("dynamic_split_fuse","documented_feature",SRC["lmdeploy_docs"]),("tensor_parallel","documented_feature",SRC["lmdeploy_docs"]),("attention_backend","documented_backend_family",SRC["lmdeploy_docs"])],
    "llama_cpp":[("gguf_quantization","documented_format_and_runtime_path",SRC["llama_cpp"]),("cpu_gpu_hybrid_inference","documented_execution_path",SRC["llama_cpp"]),("attention_backend","optional_backend_path",SRC["llama_cpp"])],
    "mlc_llm":[("model_compilation","documented_compilation_path",SRC["mlc_llm"]),("attention_backend","target_specific_runtime_path",SRC["mlc_llm"])],
    "tgi":[("paged_kv_cache","documented_historical_feature_maintenance_mode",SRC["tgi_docs"]),("continuous_batching","documented_historical_feature_maintenance_mode",SRC["tgi_docs"]),("tensor_parallel","documented_historical_feature_maintenance_mode",SRC["tgi_docs"])],
}

MODEL_ATOMS: dict[str, list[str]] = {
    "deepseek-v2":["mla","deepseek_moe"],
    "deepseek-v3":["mla","deepseek_moe","mtp"],
    "deepseek-v3.2":["mla","deepseek_moe","dsa","lightning_indexer","mtp"],
    "deepseek-v4-pro":["csa","hca","mhc","deepseek_moe","lightning_indexer","sliding_window_attention"],
    "deepseek-v4-flash":["csa","hca","mhc","deepseek_moe","lightning_indexer","sliding_window_attention"],
    "deepseek-v4.1-flash":["csa2","ced","mhc","single_pass_mhc","engram_memory","hierarchical_sparse_indexer","swa_bounded_replay","dspark_speculative_decoding","deepseek_moe","sliding_window_attention"],
    "deepseek-v4.1-flash-1017":["csa2","ced","mhc","single_pass_mhc","engram_memory","hierarchical_sparse_indexer","swa_bounded_replay","dspark_speculative_decoding","deepseek_moe","sliding_window_attention"],
    "kimi-k2-base":["mla","moe_routing"],
    "kimi-k3.1-pro":["kimi_delta_attention","gated_dsa","moe_routing"],
    "qwen3-235b-a22b-instruct-2507":["gqa","moe_routing"],
    "qwen3.8-flash-next":["gated_delta_net","qwen_sparse_attention","gated_residual","ngram_embedding","mtp","moe_routing"],
    "qwen4-35b-a3b":["gated_delta_net","qwen_sparse_attention","gated_residual","ngram_embedding","mtp","moe_routing"],
    "minimax-m3.1-flash":["minimax_sparse_attention","dspark_speculative_decoding","moe_routing"],
    "amazon-ergo":["moe_routing","gqa","sliding_window_attention","gated_residual","dspark_speculative_decoding"],
    "llama4-scout":["moe_routing"], "llama4-maverick":["moe_routing"],
}

MODEL_CATALOG: list[dict[str, Any]] = [
    {"id":"deepseek-v2","name":"DeepSeek-V2","publisher":"DeepSeek","architecture":"MoE + MLA","weights":"public","license":"model card license","source":SRC["deepseek_v2"]},
    {"id":"deepseek-v3","name":"DeepSeek-V3","publisher":"DeepSeek","architecture":"MoE + MLA + MTP","weights":"public","license":"MIT","source":SRC["deepseek_v3"]},
    {"id":"deepseek-v3.2","name":"DeepSeek-V3.2","publisher":"DeepSeek","architecture":"MoE + MLA + DSA","weights":"public","license":"MIT","source":SRC["deepseek_v32"]},
    {"id":"deepseek-v4-pro","name":"DeepSeek-V4 Pro","publisher":"DeepSeek","architecture":"MoE + CSA + HCA + mHC","weights":"public","license":"MIT","source":SRC["deepseek_v4"]},
    {"id":"deepseek-v4-flash","name":"DeepSeek-V4 Flash","publisher":"DeepSeek","architecture":"MoE + CSA + HCA + mHC","weights":"public","license":"MIT","source":"https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash"},
    {"id":"deepseek-v4.1-flash","name":"DeepSeek-V4.1-Flash","publisher":"DeepSeek","architecture":"CED + CSA2 + mHC","weights":"public","license":"MIT","source":SRC["deepseek_v41"]},
    {"id":"deepseek-v4.1-flash-1017","name":"DeepSeek-V4.1-Flash-1017","publisher":"DeepSeek","architecture":"CED + CSA2 + mHC","weights":"public","license":"MIT","source":SRC["deepseek_v41_1017"]},
    {"id":"kimi-k2-base","name":"Kimi K2 Base","publisher":"Moonshot AI","architecture":"MoE + MLA","weights":"public","license":"review official model card","source":SRC["kimi"]},
    {"id":"kimi-k3.1-pro","name":"Kimi K3.1-Pro","publisher":"Moonshot AI","architecture":"MoE + KDA + Gated DSA","weights":"public","license":"kimi-k3.1-pro custom license","source":SRC["kimi_k31"]},
    {"id":"qwen3-235b-a22b-instruct-2507","name":"Qwen3-235B-A22B-Instruct-2507","publisher":"Qwen","architecture":"MoE + GQA","weights":"public","license":"Apache-2.0","source":SRC["qwen3"]},
    {"id":"qwen3.8-flash-next","name":"Qwen3.8-Flash-Next","publisher":"Qwen","architecture":"Gated DeltaNet + QSA + Gated Residual + N-gram/PLE + MoE + MTP","weights":"public","license":"qwen-community-1.0","source":SRC["qwen38"]},
    {"id":"qwen4-35b-a3b","name":"Qwen4-35B-A3B","publisher":"Qwen","architecture":"Gated DeltaNet + QSA + Gated Residual + N-gram/PLE + MoE + MTP","weights":"public","license":"Apache-2.0","source":SRC["qwen4"]},
    {"id":"llama4-scout","name":"Llama 4 Scout","publisher":"Meta","architecture":"multimodal MoE","weights":"public","license":"Llama 4 Community License","source":"https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct"},
    {"id":"llama4-maverick","name":"Llama 4 Maverick","publisher":"Meta","architecture":"multimodal MoE","weights":"public","license":"Llama 4 Community License","source":"https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct"},
    {"id":"minimax-m2.1","name":"MiniMax-M2.1","publisher":"MiniMax","architecture":"MoE (official config is authoritative)","weights":"public","license":"modified MIT; review model card","source":"https://huggingface.co/MiniMaxAI/MiniMax-M2.1"},
    {"id":"minimax-m3.1-flash","name":"MiniMax-M3.1-Flash","publisher":"MiniMax","architecture":"MoE + MiniMax Sparse Attention + DSpark draft head","weights":"public","license":"MiniMax community license","source":SRC["minimax_m31"]},
    {"id":"amazon-ergo","name":"Amazon Ergo","publisher":"Amazon FMR","architecture":"MoE + GQA + sliding-window/global attention + gated residual + DSpark","weights":"public","license":"Amazon Ergo Open-Weights License","source":SRC["ergo"]},
]


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _normal(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", value).casefold())


def _fingerprint(category: str, name: str, mechanism: str) -> str:
    # Fingerprint uses canonical concept fields, not model-specific aliases.
    canonical = _dump({"category": category, "name": _normal(name), "mechanism": _normal(mechanism)})
    return hashlib.sha256(canonical.encode()).hexdigest()


def _add_relation(db: Session, source_type: str, source_key: str, relation: str,
                  target_type: str, target_key: str, evidence: dict[str, Any], confidence: float = 1.0) -> None:
    existing = db.query(ModelKnowledgeRelation).filter_by(source_type=source_type, source_key=source_key,
        relation=relation, target_type=target_type, target_key=target_key).first()
    if existing:
        # Evidence can be enriched but existing identity/edge is never duplicated.
        old = json.loads(existing.evidence_json or "{}")
        merged = {**old, **evidence}
        existing.evidence_json = _dump(merged)
        existing.confidence = max(existing.confidence or 0, confidence)
        return
    db.add(ModelKnowledgeRelation(source_type=source_type, source_key=source_key, relation=relation,
        target_type=target_type, target_key=target_key, evidence_json=_dump(evidence), confidence=confidence))


def seed_model_intelligence_catalog(db: Session) -> dict[str, int]:
    """Idempotently seed verified metadata only; installation/performance remain unprobed."""
    counts = {"atoms":0,"engines":0,"operators":0,"bindings":0,"relations":0}
    for atom in ATOM_SEEDS:
        fp = _fingerprint(atom["category"], atom["name"], atom["mechanism"])
        row = db.query(ModelAtomProfile).filter(or_(ModelAtomProfile.atom_key == atom["key"], ModelAtomProfile.fingerprint == fp)).first()
        payload = {k:v for k,v in atom.items() if k not in {"key","name","category","aliases","sources","verification"}}
        payload.setdefault("profile_schema_version", "1.0")
        payload.setdefault("integration_contract", {
            "model_graph_inputs": payload.get("inputs", []),
            "model_graph_outputs": payload.get("outputs", []),
            "state_contract": payload.get("state_contract", {}),
            "integration_points": ["model_graph", "inference_runtime", "kernel_operator"],
        })
        payload.setdefault("correctness_profile", {
            "status": "not_locally_validated",
            "checks": ["reference_output_comparison", "shape_and_dtype_contract", "numerical_error_budget", "boundary_and_sequence_cases"],
        })
        payload.setdefault("performance_profile", {
            "status": "not_measured",
            "metrics": {},
            "workload_dimensions": ["batch_size", "prompt_length", "decode_length", "dtype", "cache_capacity", "concurrency"],
        })
        payload.setdefault("agent_guidance", {
            "decision_inputs": ["model_config", "tensor_shapes", "dtype", "precision_constraints", "hardware_profile", "engine_operator_map"],
            "tuning_knobs": payload.get("tuning_knobs", []),
            "constraints": payload.get("constraints", []),
            "must_not_assume": ["local_kernel_exists", "hardware_support_is_verified", "performance_gain_is_measured"],
        })
        if not row:
            row = ModelAtomProfile(atom_key=atom["key"], canonical_name=atom["name"], category=atom["category"], fingerprint=fp,
                profile_json=_dump(payload), aliases_json=_dump(atom["aliases"]), source_refs_json=_dump(atom["sources"]),
                verification_status=atom["verification"], status="active")
            db.add(row); counts["atoms"] += 1
        else:
            # Preserve curated fields while monotonically enriching source and model-lineage evidence.
            row.source_refs_json = _dump(sorted(set(json.loads(row.source_refs_json or "[]") + atom["sources"])))
            existing_profile = json.loads(row.profile_json or "{}")
            seeded_lineage = payload.get("model_lineage", [])
            if seeded_lineage:
                existing_profile["model_lineage"] = sorted(set(existing_profile.get("model_lineage", []) + seeded_lineage))
                row.profile_json = _dump(existing_profile)
    for engine in ENGINE_SEEDS:
        row = db.query(InferenceEngineProfile).filter_by(engine_key=engine["key"]).first()
        payload = {k:v for k,v in engine.items() if k not in {"key","name","repo","docs","license"}}
        payload.setdefault("profile_schema_version", "1.0")
        payload.setdefault("release_policy", "No release tag is pinned in this catalogue; pin a specific upstream commit/version before deployment.")
        payload.setdefault("parallelism_dimensions", ["tensor_parallel", "pipeline_or_stage_parallel_when_supported", "expert_parallel_when_supported"])
        payload.setdefault("integration_contract", {
            "operator_support_source": "upstream_documentation_or_repository",
            "hardware_support_source": "upstream_documentation_only",
            "local_installation": "not_probed",
            "local_performance": "no_local_measurements",
        })
        if not row:
            db.add(InferenceEngineProfile(engine_key=engine["key"], name=engine["name"], repository_url=engine["repo"],
                documentation_url=engine["docs"], license_id=engine["license"], profile_json=_dump(payload),
                source_refs_json=_dump([engine["repo"],engine["docs"]]), status="catalogued")); counts["engines"] += 1
    for op in OPERATOR_SEEDS:
        row = db.query(InferenceOperatorProfile).filter_by(operator_key=op["key"]).first()
        if not row:
            db.add(InferenceOperatorProfile(operator_key=op["key"], canonical_name=op["name"], category=op["category"],
                profile_json=_dump({"summary":op["summary"],"performance_evidence":"none","installation_status":"not_probed"}),
                source_refs_json=_dump(op["sources"]), status="catalogued")); counts["operators"] += 1
    db.flush()
    for engine_key, bindings in ENGINE_BINDINGS.items():
        for op_key, state, source in bindings:
            row = db.query(EngineOperatorBinding).filter_by(engine_key=engine_key, operator_key=op_key).first()
            if not row:
                db.add(EngineOperatorBinding(engine_key=engine_key, operator_key=op_key, support_status=state,
                    constraints_json=_dump({"version_scope":"upstream documentation; exact release must be pinned"}),
                    evidence_json=_dump({"source":source,"local_runtime_verified":False}))); counts["bindings"] += 1
    for url in DEPTH_ATOM["sources"]:
        _add_relation(db,"atom",DEPTH_ATOM["key"],"described_in","research_paper",
                      "arxiv:"+url.split("/")[-1],{"source":url,"scope":"architecture_research"})
    _add_relation(db, "atom", "treecode_attention", "described_in", "research_paper",
                  "arxiv:2612.18616v1", {"source": TREECODE_ATOM["sources"][0],
                  "evidence_scope": "preprint_not_runtime_support"})
    _add_relation(db, "atom", "attention_semantics", "semantic_definition", "semantic_contract", "scaled_dot_product_attention",
                  {"source":"platform_structural_definition"})
    _add_relation(db, "atom", "matmul_semantics", "semantic_definition", "semantic_contract", "matrix_multiplication",
                  {"source":"platform_structural_definition"})
    # Model -> atom, atom -> implementing operator and engine -> operator edges.
    for model_id, atoms in MODEL_ATOMS.items():
        for atom_key in atoms:
            _add_relation(db,"model",model_id,"uses_atom","atom",atom_key,{"source":"curated_publisher_architecture","verified_model_profile":True})
    for model_id, engine_key, evidence_kind, source in MODEL_ENGINE_BINDINGS:
        _add_relation(db,"model",model_id,"documented_serving_path","engine",engine_key,
                      {"support_status":evidence_kind,"source":source,"local_model_load_verified":False,
                       "exact_release_must_be_pinned":True},0.85)
    atom_ops = {"mla":["mla_attention"],"dsa":["sparse_attention"],"csa":["sparse_attention"],"hca":["compressed_dense_attention"],"csa2":["sparse_attention"],
                "lightning_indexer":["sparse_attention"],"hierarchical_sparse_indexer":["sparse_attention"],"swa_bounded_replay":["attention_backend"],
                "ced":["encoder_decoder_runtime"],"mhc":["residual_stream_mix"],"single_pass_mhc":["residual_stream_mix"],
                "engram_memory":["engram_memory_lookup"],"dspark_speculative_decoding":["dspark_candidate_verify","speculative_decoding"],
                "deepseek_moe":["moe_gemm","moe_dispatch"],"moe_routing":["moe_gemm","moe_dispatch"],
                "mtp":["speculative_decoding"],"sliding_window_attention":["attention_backend"],"gqa":["attention_backend"],
                "gated_delta_net":["gated_delta_net_kernel"],"qwen_sparse_attention":["qwen_sparse_attention_kernel"],
                "gated_residual":["gated_residual_mix"],"ngram_embedding":["ngram_embedding_lookup"],
                "kimi_delta_attention":["kimi_delta_attention_kernel"],"gated_dsa":["gated_dsa_attention_kernel"],
                "minimax_sparse_attention":["minimax_sparse_attention_kernel"]}
    for atom_key, ops in atom_ops.items():
        for op_key in ops:
            _add_relation(db,"atom",atom_key,"implemented_by","operator",op_key,{"relationship":"concept_to_runtime_operator_mapping","requires_runtime_validation":True},0.75)
    for engine_key, bindings in ENGINE_BINDINGS.items():
        for op_key, support, source in bindings:
            _add_relation(db,"engine",engine_key,"implements","operator",op_key,{"support_status":support,"source":source,"local_runtime_verified":False},0.9)
    # Documentation-level engine/hardware relations, not SKU-level compatibility assertions.
    hw_edges = {"vllm":["nvidia","amd","cpu"],"sglang":["nvidia","amd","ascend","cpu"],
                "tensorrt_llm":["nvidia"],"deepinfer":["nvidia","ascend"],
                "lmdeploy":["nvidia","ascend","metax","cambricon"],
                "llama_cpp":["nvidia","amd","mthreads","ascend","cpu"],
                "mlc_llm":["nvidia","amd","cpu"],"tgi":["nvidia","amd"]}
    for engine_key, backends in hw_edges.items():
        for backend in backends:
            _add_relation(db,"engine",engine_key,"documented_hardware_path","hardware_backend",backend,
                {"scope":"upstream platform documentation; no local device proof","local_runtime_verified":False},0.6)
    db.flush()
    counts["relations"] = db.query(ModelKnowledgeRelation).count()
    db.commit()
    return counts


def atom_to_dict(row: ModelAtomProfile) -> dict[str, Any]:
    return {"key":row.atom_key,"name":row.canonical_name,"category":row.category,"profile":json.loads(row.profile_json or "{}"),
            "aliases":json.loads(row.aliases_json or "[]"),"sources":json.loads(row.source_refs_json or "[]"),
            "verification_status":row.verification_status,"status":row.status}


def engine_to_dict(row: InferenceEngineProfile) -> dict[str, Any]:
    return {"key":row.engine_key,"name":row.name,"repository_url":row.repository_url,"documentation_url":row.documentation_url,
            "license":row.license_id,"profile":json.loads(row.profile_json or "{}"),"sources":json.loads(row.source_refs_json or "[]"),"status":row.status}


def operator_to_dict(row: InferenceOperatorProfile) -> dict[str, Any]:
    return {"key":row.operator_key,"name":row.canonical_name,"category":row.category,"profile":json.loads(row.profile_json or "{}"),
            "sources":json.loads(row.source_refs_json or "[]"),"status":row.status}


def overview(db: Session) -> dict[str, Any]:
    return {"atoms":db.query(ModelAtomProfile).filter_by(status="active").count(),
            "engines":db.query(InferenceEngineProfile).count(),"operators":db.query(InferenceOperatorProfile).count(),
            "relations":db.query(ModelKnowledgeRelation).count(),"model_snapshots":db.query(ModelIntelligenceSnapshot).count(),
            "pending_atoms":db.query(ModelAtomProfile).filter(ModelAtomProfile.verification_status=="pending_review",
                ModelAtomProfile.status.in_(("active","candidate"))).count(),
            "evidence_policy":"publisher documentation and local runtime evidence are stored separately; no local install/benchmark is asserted"}


def review_model_atom_candidate(db: Session, atom_key: str, decision: str,
                                canonical_key: str = "", canonical_name: str = "", category: str = "",
                                profile: dict[str, Any] | None = None, aliases: list[str] | None = None) -> dict[str, Any]:
    """Human review gate for newly discovered architecture candidates."""
    row = db.query(ModelAtomProfile).filter_by(atom_key=atom_key, status="candidate").first()
    if not row:
        raise ValueError("The atom key is not an active review candidate")
    decision = str(decision or "").casefold()
    if decision == "reject":
        row.status = "rejected"
        row.verification_status = "human_rejected"
        db.commit()
        return {"decision":"rejected", "key":atom_key, "status":row.status}
    if decision != "approve":
        raise ValueError("decision must be approve or reject")
    canonical_key = str(canonical_key or "").strip().casefold()
    canonical_name = str(canonical_name or "").strip()
    category = str(category or "").strip().casefold()
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,119}", canonical_key):
        raise ValueError("canonical_key must be a lowercase snake_case identifier")
    if not canonical_name or len(canonical_name) > 180:
        raise ValueError("canonical_name is required and must be <= 180 characters")
    if not category or category == "candidate_layer" or len(category) > 60:
        raise ValueError("A non-candidate category is required")
    if not isinstance(profile, dict) or not isinstance(profile.get("summary"), str) or not isinstance(profile.get("mechanism"), str):
        raise ValueError("Approved atom profile must provide summary and mechanism strings")
    if len(_dump(profile).encode("utf-8")) > 128 * 1024:
        raise ValueError("Curated atom profile exceeds 128 KiB")
    proposed_aliases = [str(x).strip()[:180] for x in (aliases or []) if str(x).strip()]
    proposed_aliases = sorted(set(proposed_aliases + [canonical_name]))
    fingerprint = _fingerprint(category, canonical_name, profile["mechanism"])
    existing = db.query(ModelAtomProfile).filter(or_(ModelAtomProfile.atom_key == canonical_key,
        ModelAtomProfile.fingerprint == fingerprint)).first()
    old_key = row.atom_key
    if existing and existing.id != row.id:
        # Never create a second row for a semantic duplicate. Keep the candidate
        # as an audit record and redirect every graph proposal to the canonical atom.
        if existing.status != "active":
            raise ValueError("The canonical atom key/fingerprint is already reserved by a non-active record")
        for edge in db.query(ModelKnowledgeRelation).filter_by(target_type="atom", target_key=old_key).all():
            edge.target_key = existing.atom_key
            if edge.relation == "proposes_atom": edge.relation = "contains_atom"
        row.status = "merged"
        row.verification_status = "merged_duplicate"
        db.commit()
        return {"decision":"merged_duplicate", "key":old_key, "canonical_key":existing.atom_key, "status":row.status}
    # Alias-level duplicate guard within the same category prevents near-identical
    # names from silently entering as separate canonical atoms.
    proposed_norms = {_normal(canonical_key), _normal(canonical_name), *(_normal(x) for x in proposed_aliases)}
    for known_row in db.query(ModelAtomProfile).filter_by(status="active", category=category).all():
        known_norms = {_normal(known_row.atom_key), _normal(known_row.canonical_name)}
        known_norms.update(_normal(x) for x in json.loads(known_row.aliases_json or "[]"))
        if proposed_norms.intersection(known_norms):
            for edge in db.query(ModelKnowledgeRelation).filter_by(target_type="atom", target_key=old_key).all():
                edge.target_key = known_row.atom_key
                if edge.relation == "proposes_atom": edge.relation = "contains_atom"
            row.status = "merged"
            row.verification_status = "merged_duplicate"
            db.commit()
            return {"decision":"merged_duplicate", "key":old_key, "canonical_key":known_row.atom_key, "status":row.status}
    row.atom_key = canonical_key
    row.canonical_name = canonical_name
    row.category = category
    row.fingerprint = fingerprint
    enriched_profile = dict(profile)
    enriched_profile.setdefault("profile_schema_version", "1.0")
    enriched_profile["curation"] = {"review_status":"human_approved", "reviewed_at":datetime.now(timezone.utc).isoformat()}
    enriched_profile.setdefault("correctness_profile", {"status":"not_locally_validated", "checks":["reference_output_comparison","shape_and_dtype_contract","numerical_error_budget"]})
    enriched_profile.setdefault("performance_profile", {"status":"not_measured", "metrics":{}})
    enriched_profile.setdefault("agent_guidance", {"decision_inputs":["model_config","tensor_shapes","dtype","hardware_profile","engine_operator_map"],
        "must_not_assume":["local_kernel_exists","hardware_support_is_verified","performance_gain_is_measured"]})
    row.profile_json = _dump(enriched_profile)
    row.aliases_json = _dump(proposed_aliases)
    row.verification_status = "human_reviewed"
    row.status = "active"
    # Re-key all model-version proposals; they become reviewed atom occurrences.
    for edge in db.query(ModelKnowledgeRelation).filter_by(target_type="atom", target_key=old_key).all():
        edge.target_key = canonical_key
        if edge.relation == "proposes_atom": edge.relation = "contains_atom"
        edge.confidence = max(edge.confidence or 0, 0.95)
    db.commit(); db.refresh(row)
    return {"decision":"approved", "key":row.atom_key, "status":row.status,
            "verification_status":row.verification_status, "fingerprint":row.fingerprint}


def list_atoms(db: Session, query: str = "", category: str = "", limit: int = 100,
               include_candidates: bool = False) -> dict[str, Any]:
    q = db.query(ModelAtomProfile)
    if include_candidates:
        q = q.filter(ModelAtomProfile.status.in_(("active", "candidate")))
    else:
        q = q.filter_by(status="active")
    if category: q = q.filter(ModelAtomProfile.category == category)
    rows = q.order_by(ModelAtomProfile.category,ModelAtomProfile.atom_key).limit(max(1,min(limit,300))).all()
    data = [{**atom_to_dict(x), **({"atom_role":"legacy_algorithm_reference","canonical_algorithm":"attention_treecode_approx"} if x.atom_key=="treecode_attention" else {"atom_role":"model_semantics"})} for x in rows]
    if query:
        needle = _normal(query)
        data = [x for x in data if (needle and needle in _normal(_dump(x))) or query.casefold() in _dump(x).casefold()]
    return {"total":len(data),"profiles":data}


def get_atom(db: Session, key: str) -> dict[str, Any] | None:
    row = db.query(ModelAtomProfile).filter_by(atom_key=key).first()
    from .execution_atoms import model_associations
    from .algorithm_atoms import model_algorithms
    def detail(r):
        data = atom_to_dict(r)
        return {**data, "execution_atom_associations": model_associations(db, [r.atom_key]),
                "algorithm_atom_associations": model_algorithms(r.atom_key),
                **({"atom_role":"legacy_algorithm_reference", "canonical_algorithm":"attention_treecode_approx"}
                   if r.atom_key=="treecode_attention" else {"atom_role":"model_semantics"})}
    if row: return detail(row)
    needle = _normal(key)
    for row in db.query(ModelAtomProfile).filter_by(status="active").all():
        names = [row.atom_key, row.canonical_name, *json.loads(row.aliases_json or "[]")]
        if key in names or (needle and needle in {_normal(x) for x in names}):
            return detail(row)
    return None


def list_engines(db: Session, query: str = "", limit: int = 50) -> dict[str, Any]:
    rows = db.query(InferenceEngineProfile).order_by(InferenceEngineProfile.engine_key).limit(max(1,min(limit,100))).all()
    result = [engine_to_dict(x) for x in rows]
    if query:
        n = _normal(query); result = [x for x in result if n in _normal(x["key"]+x["name"]+_dump(x["profile"]))]
    return {"total":len(result),"profiles":result}


def get_engine(db: Session, key: str) -> dict[str, Any] | None:
    row = db.query(InferenceEngineProfile).filter_by(engine_key=key).first()
    if not row: return None
    data = engine_to_dict(row)
    from .engine_synthesis import catalogue
    data["runtime"] = catalogue(key)
    bindings = db.query(EngineOperatorBinding).filter_by(engine_key=key).all()
    data["operators"] = []
    for binding in bindings:
        op = db.query(InferenceOperatorProfile).filter_by(operator_key=binding.operator_key).first()
        if op:
            data["operators"].append({**operator_to_dict(op),"support_status":binding.support_status,
                "constraints":json.loads(binding.constraints_json or "{}"),"evidence":json.loads(binding.evidence_json or "{}")})
    return data


def list_operators(db: Session, query: str = "", engine: str = "", limit: int = 100) -> dict[str, Any]:
    q = db.query(InferenceOperatorProfile)
    if engine:
        keys = [r.operator_key for r in db.query(EngineOperatorBinding).filter_by(engine_key=engine).all()]
        q = q.filter(InferenceOperatorProfile.operator_key.in_(keys or ["__none__"]))
    result = [operator_to_dict(x) for x in q.order_by(InferenceOperatorProfile.category,InferenceOperatorProfile.operator_key).limit(max(1,min(limit,300))).all()]
    if query:
        n=_normal(query);result=[x for x in result if n in _normal(x["key"]+x["name"]+x["category"]+_dump(x["profile"]))]
    return {"total":len(result),"profiles":result}


def model_graph(db: Session, model_id: str = "", limit: int = 300) -> dict[str, Any]:
    q = db.query(ModelKnowledgeRelation)
    if model_id:
        q = q.filter(or_((ModelKnowledgeRelation.source_type=="model") & (ModelKnowledgeRelation.source_key==model_id),
                         (ModelKnowledgeRelation.source_type=="model_version") & (ModelKnowledgeRelation.source_key.like(model_id+"@%"))))
    edges = q.order_by(ModelKnowledgeRelation.source_type,ModelKnowledgeRelation.source_key).limit(max(1,min(limit,1000))).all()
    nodes: dict[str,dict[str,Any]]={}
    links=[]
    for e in edges:
        for typ,key in ((e.source_type,e.source_key),(e.target_type,e.target_key)):
            nid=f"{typ}:{key}"
            if nid not in nodes:
                title=key
                if typ=="atom":
                    r=db.query(ModelAtomProfile).filter_by(atom_key=key).first();title=r.canonical_name if r else key
                elif typ=="engine":
                    r=db.query(InferenceEngineProfile).filter_by(engine_key=key).first();title=r.name if r else key
                elif typ=="operator":
                    r=db.query(InferenceOperatorProfile).filter_by(operator_key=key).first();title=r.canonical_name if r else key
                nodes[nid]={"id":nid,"type":typ,"key":key,"label":title}
        links.append({"source":f"{e.source_type}:{e.source_key}","target":f"{e.target_type}:{e.target_key}","relation":e.relation,
                      "confidence":e.confidence,"evidence":json.loads(e.evidence_json or "{}")})
    # Project conceptual associations from the same versioned execution catalogue.
    from .execution_atoms import model_associations
    atom_keys = [n["key"] for n in nodes.values() if n["type"] == "atom"]
    from .algorithm_atoms import graph_links
    graph_links(db, atom_keys, nodes, links, min(limit,1000))
    for relation in model_associations(db, atom_keys):
        if len(links) >= min(limit, 1000):
            break
        target = "execution_atom:" + relation["execution_atom"]
        nodes.setdefault(target, {"id":target, "type":"execution_atom", "key":relation["execution_atom"], "label":relation["execution_atom"]})
        links.append({"source":"atom:"+relation["model_atom"], "target":target,
                      "relation":relation["relation"], "confidence":None, "evidence":relation})
    return {"nodes":list(nodes.values()),"edges":links,"total_nodes":len(nodes),"total_edges":len(links),"filters":{"model_id":model_id}}


_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_REV = re.compile(r"^[A-Fa-f0-9]{7,64}$")
_EXCLUDED_MODELS = {"glm-5-4", "glm-5.4", "zai-glm-5-4"}
_MODEL_REPOSITORY_ATOMS = {
    "deepseek-ai/deepseek-v2": MODEL_ATOMS["deepseek-v2"],
    "deepseek-ai/deepseek-v3": MODEL_ATOMS["deepseek-v3"],
    "deepseek-ai/deepseek-v3.2": MODEL_ATOMS["deepseek-v3.2"],
    "deepseek-ai/deepseek-v4-pro": MODEL_ATOMS["deepseek-v4-pro"],
    "deepseek-ai/deepseek-v4-flash": MODEL_ATOMS["deepseek-v4-flash"],
    "deepseek-ai/deepseek-v4.1-flash": MODEL_ATOMS["deepseek-v4.1-flash"],
    "deepseek-ai/deepseek-v4.1-flash-1017": MODEL_ATOMS["deepseek-v4.1-flash-1017"],
    "moonshotai/kimi-k2-base": MODEL_ATOMS["kimi-k2-base"],
    "moonshotai/kimi-k3.1-pro": MODEL_ATOMS["kimi-k3.1-pro"],
    "qwen/qwen3-235b-a22b-instruct-2507": MODEL_ATOMS["qwen3-235b-a22b-instruct-2507"],
    "qwen/qwen3.8-flash-next": MODEL_ATOMS["qwen3.8-flash-next"],
    "qwen/qwen4-35b-a3b": MODEL_ATOMS["qwen4-35b-a3b"],
    "minimaxai/minimax-m3.1-flash": MODEL_ATOMS["minimax-m3.1-flash"],
    "amazon-fmr/ergo": MODEL_ATOMS["amazon-ergo"],
    "meta-llama/llama-4-scout-17b-16e-instruct": MODEL_ATOMS["llama4-scout"],
    "meta-llama/llama-4-maverick-17b-128e-instruct": MODEL_ATOMS["llama4-maverick"],
}


class _HubRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow Hugging Face's public file redirects, but never cross to arbitrary hosts."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlparse(newurl)
        host = (parsed.hostname or "").casefold()
        if parsed.scheme != "https" or not (host == "huggingface.co" or host.endswith(".huggingface.co")):
            raise urllib.error.HTTPError(newurl, code, "Refusing non-Hugging-Face redirect", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_public_hub_config(repository_id: str, revision: str, timeout: float = 15.0) -> tuple[dict[str, Any], str]:
    """Fetch only config.json from a pinned public Hugging Face commit (1 MiB cap)."""
    if not isinstance(repository_id, str) or not _REPO.fullmatch(repository_id.strip()):
        raise ValueError("repository_id must be an owner/repository identifier")
    if not isinstance(revision, str) or not _REV.fullmatch(revision.strip()):
        raise ValueError("revision must be an immutable 7-64 character hexadecimal commit hash")
    if any(token in repository_id.casefold() for token in ("glm-5.4", "glm_5_4", "glm-5-4")):
        raise ValueError("GLM-5.4 is excluded from this model intelligence catalogue")
    owner, repo = repository_id.strip().split("/", 1)
    url = f"https://huggingface.co/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}/resolve/{revision.lower()}/config.json"
    request = urllib.request.Request(url, headers={"Accept":"application/json", "User-Agent":"HeteroForge-Model-Intelligence/1.0.11"})
    opener = urllib.request.build_opener(_HubRedirectHandler())
    try:
        with opener.open(request, timeout=timeout) as response:
            final_url = response.geturl()
            parsed = urlparse(final_url)
            host = (parsed.hostname or "").casefold()
            if parsed.scheme != "https" or not (host == "huggingface.co" or host.endswith(".huggingface.co")):
                raise ValueError("The model metadata URL resolved outside the Hugging Face domain")
            length = response.headers.get("Content-Length")
            if length and int(length) > 1024 * 1024:
                raise ValueError("Upstream config.json exceeds the 1 MiB metadata limit")
            raw = response.read(1024 * 1024 + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError("config.json was not found at the pinned public model revision") from exc
        raise RuntimeError(f"Hugging Face metadata request failed with HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Unable to retrieve pinned model metadata from Hugging Face: {exc}") from exc
    if len(raw) > 1024 * 1024:
        raise ValueError("Upstream config.json exceeds the 1 MiB metadata limit")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Upstream config.json is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict) or not value:
        raise ValueError("Upstream config.json must be a non-empty JSON object")
    return value, url


def _extract_atoms(config: dict[str, Any], source_symbols: list[str] | None = None) -> tuple[list[str], list[dict[str, str]]]:
    """Conservative config + static-AST parser. Unknown structures become review candidates."""
    source_symbols = source_symbols or []
    raw_json = json.dumps(config, ensure_ascii=False, sort_keys=True)
    source_text = " ".join(str(x) for x in source_symbols)
    raw = _dump(config).casefold()
    # Preserve word boundaries from PascalCase/camelCase layer identifiers before
    # lower-casing (e.g. GatedDeltaNet -> "gated delta net").
    boundary_text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw_json).casefold()
    source_boundary = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", source_text).casefold()
    model_type = str(config.get("model_type", "")).casefold()
    architectures = " ".join(map(str,config.get("architectures",[]) or [])).casefold()
    haystack = f"{model_type} {architectures} {raw} {boundary_text} {source_boundary}"
    compact = re.sub(r"[\W_]+", "", haystack)
    matches: set[str] = set()
    if "deepseek" in haystack and "v4" not in haystack and ("kv_lora_rank" in config or "q_lora_rank" in config or "mla" in haystack): matches.add("mla")
    if "multi head latent attention" in haystack or "multi_head_latent_attention" in haystack: matches.add("mla")
    if "lightning" in haystack or "indexer" in haystack: matches.add("lightning_indexer")
    # DSA is vendor-specific here: a bare "DSA" token must not absorb Kimi's Gated DSA.
    if "deepseek sparse attention" in haystack or "deepseek_sparse_attention" in haystack or ("deepseek" in haystack and re.search(r"\bdsa\b", haystack) and "gated dsa" not in haystack): matches.add("dsa")
    if "qwen sparse attention" in haystack or "qwen_sparse_attention" in haystack or "qwensparseattention" in compact or re.search(r"\bqsa\b", haystack): matches.add("qwen_sparse_attention")
    if "minimax sparse attention" in haystack or "minimax_sparse_attention" in haystack or "minimaxsparseattention" in compact or re.search(r"\bmsa\b", haystack): matches.add("minimax_sparse_attention")
    if "gated delta net" in haystack or "gated_deltanet" in haystack or "gated_delta_net" in haystack or "gateddeltanet" in compact or re.search(r"\bgdn\b", haystack): matches.add("gated_delta_net")
    if "gated residual" in haystack or "gated_residual" in haystack or "gatedresidual" in compact: matches.add("gated_residual")
    if "ngram" in haystack or "n-gram" in haystack or re.search(r"\bple\b", haystack): matches.add("ngram_embedding")
    if "kimi delta attention" in haystack or "kimi_delta_attention" in haystack or "kimideltaattention" in compact or re.search(r"\bkda\b", haystack): matches.add("kimi_delta_attention")
    if "gated dsa" in haystack or "gated_dsa" in haystack or "gateddsa" in compact: matches.add("gated_dsa")
    if "csa2" in haystack: matches.add("csa2")
    elif "compressed sparse attention" in haystack or re.search(r"\bcsa\b", haystack): matches.add("csa")
    if "heavily compressed attention" in haystack or re.search(r"\bhca\b", haystack): matches.add("hca")
    if "mhc" in haystack or "mhc" in compact or "manifold" in haystack: matches.add("mhc")
    if "causal_encoder_decoder" in haystack or "causal encoder decoder" in haystack or re.search(r"\bced\b", haystack): matches.add("ced")
    if "mtp" in haystack or config.get("num_nextn_predict_layers"): matches.add("mtp")
    if "hierarchical" in haystack and "index" in haystack: matches.add("hierarchical_sparse_indexer")
    if "bounded_replay" in haystack or "swa_bounded_replay" in haystack: matches.add("swa_bounded_replay")
    if "dspark" in haystack: matches.add("dspark_speculative_decoding")
    if "engram" in haystack: matches.add("engram_memory")
    if "single_pass_mhc" in haystack or "single-pass mhc" in haystack: matches.add("single_pass_mhc")
    if "sliding_window" in haystack or config.get("sliding_window"): matches.add("sliding_window_attention")
    if "num_key_value_heads" in config and config.get("num_attention_heads") and config.get("num_key_value_heads") != config.get("num_attention_heads"):
        matches.add("gqa")
    if "num_local_experts" in config or "num_experts" in config or "moe" in model_type or "moe" in architectures: matches.add("moe_routing")
    declared_treecode = {"treecode_attention", "treecode attention", "birch-tc"}
    declared_types = config.get("layer_types", [])
    if (str(config.get("attention_type", "")).casefold() in declared_treecode
            or isinstance(declared_types, list) and any(isinstance(x, str) and x.casefold() in declared_treecode for x in declared_types)):
        matches.add("treecode_attention")
    explicit = [config.get("block_type"), config.get("recurrence_type"), *source_symbols]
    if isinstance(declared_types, list):
        explicit.extend(declared_types)
    if any(isinstance(x,str) and _normal(x) in {"recurrentdepthblock","recursivedepthblock"} for x in explicit):
        matches.add("recurrent_depth_block")
    candidates=[]
    # Known but unmodelled layer names are not promoted into the reviewed atom corpus.
    layer_types = config.get("layer_types")
    if isinstance(layer_types,list):
        known={"full_attention","sliding_attention","sliding_window_attention","sparse_attention","linear_attention","mlp","moe"}
        for atom in ATOM_SEEDS:
            known.add(_normal(atom["key"]))
            known.add(_normal(atom["name"]))
            known.update(_normal(alias) for alias in atom.get("aliases", []))
        candidate_seen=set()
        for item in layer_types:
            value=str(item).strip().casefold()
            norm=_normal(value)
            if value and value not in known and norm not in known and norm not in candidate_seen:
                candidates.append({"name":str(item)[:120],"reason":"unknown_layer_type_requires_review"})
                candidate_seen.add(norm)
    # Static source scanning provides class identifiers, not executable behavior.
    # Only architecture-like class names become candidates for human review.
    source_markers = ("attention", "indexer", "cache", "memory", "residual", "linear",
                      "mixer", "moe", "router", "gated", "compress", "encoder", "decoder")
    for symbol in source_symbols[:1000]:
        name = str(symbol).strip()
        normalized = _normal(name)
        compact_name = re.sub(r"[\W_]+", "", name).casefold()
        has_architecture_marker = any(marker in compact_name for marker in source_markers)
        has_kv_marker = bool(re.search(r"\bkv\b", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).casefold()))
        if not name or not (has_architecture_marker or has_kv_marker):
            continue
        known_norms = set()
        for atom in ATOM_SEEDS:
            known_norms.update({_normal(atom["key"]), _normal(atom["name"])})
            known_norms.update(_normal(alias) for alias in atom.get("aliases", []))
        if any(item and item in normalized for item in known_norms):
            continue
        if not any(_normal(x["name"]) == normalized for x in candidates):
            candidates.append({"name":name[:120],"reason":"unknown_architecture_class_requires_review"})
    return sorted(matches), candidates


def ingest_model_snapshot(db: Session, repository_id: str, revision: str, model_config: dict[str, Any],
                          model_id: str = "", model_name: str = "", tokenizer_config: dict[str, Any] | None = None,
                          weight_manifest: list[dict[str, Any]] | None = None, source_url: str = "",
                          source_scan: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(repository_id,str) or not _REPO.fullmatch(repository_id.strip()):
        raise ValueError("repository_id must be an immutable Hub-style owner/repository identifier")
    if not isinstance(revision,str) or not _REV.fullmatch(revision.strip()):
        raise ValueError("revision must be an immutable 7-64 character hexadecimal commit hash")
    exclusion_text = " ".join((repository_id, model_id or "", model_name or "")).casefold()
    if any(token in exclusion_text for token in ("glm-5.4", "glm_5_4", "glm-5-4")):
        raise ValueError("GLM-5.4 is excluded from this model intelligence catalogue")
    if not isinstance(model_config,dict) or not model_config:
        raise ValueError("model_config must be a non-empty JSON object")
    encoded = _dump(model_config)
    if len(encoded.encode("utf-8")) > 1024*1024:
        raise ValueError("model_config exceeds 1 MiB metadata limit")
    digest=hashlib.sha256(encoded.encode()).hexdigest()
    row=db.query(ModelIntelligenceSnapshot).filter_by(repository_id=repository_id,revision=revision,config_sha256=digest).first()
    duplicate=bool(row)
    source_scan = source_scan or {}
    source_symbols = source_scan.get("class_symbols", []) if isinstance(source_scan, dict) else []
    if row:
        existing_profile = json.loads(row.profile_json or "{}")
        old_scan = existing_profile.get("source_scan", {})
        if source_scan.get("status") == "scanned" and old_scan.get("status") != "scanned":
            # A config-only manual intake may be enriched later by automatic AST discovery
            # for the same immutable revision, without creating a duplicate snapshot.
            atoms_found, candidates_found = _extract_atoms(model_config, source_symbols=source_symbols)
            atoms_found = sorted(set(atoms_found).union(_MODEL_REPOSITORY_ATOMS.get(repository_id.casefold(), [])))
            merged_atoms = sorted(set(json.loads(row.extracted_atoms_json or "[]")).union(atoms_found))
            model_key = model_id or row.model_id
            for atom_key in set(merged_atoms) - set(json.loads(row.extracted_atoms_json or "[]")):
                _add_relation(db,"model_version",f"{model_key}@{revision}","contains_atom","atom",atom_key,
                    {"repository_id":repository_id,"revision":revision,"config_sha256":digest,"extraction":"static_ast_and_config"},0.9)
            active_atoms = db.query(ModelAtomProfile).filter_by(status="active").all()
            for candidate in candidates_found:
                normalized = _normal(candidate["name"])
                canonical_match = None
                for known_row in active_atoms:
                    known_names = {_normal(known_row.atom_key), _normal(known_row.canonical_name)}
                    known_names.update(_normal(alias) for alias in json.loads(known_row.aliases_json or "[]"))
                    if normalized in known_names:
                        canonical_match = known_row
                        break
                if canonical_match:
                    if canonical_match.atom_key not in merged_atoms:
                        merged_atoms.append(canonical_match.atom_key)
                        _add_relation(db,"model_version",f"{model_key}@{revision}","contains_atom","atom",canonical_match.atom_key,
                            {"repository_id":repository_id,"revision":revision,"config_sha256":digest,"extraction":"reviewed_alias_resolution"},0.9)
                    continue
                cand_key="candidate-"+hashlib.sha256(normalized.encode()).hexdigest()[:16]
                fp=_fingerprint("candidate_layer",candidate["name"],candidate["reason"])
                candidate_row=db.query(ModelAtomProfile).filter(or_(ModelAtomProfile.atom_key==cand_key,ModelAtomProfile.fingerprint==fp)).first()
                if not candidate_row:
                    db.add(ModelAtomProfile(atom_key=cand_key,canonical_name=candidate["name"],category="candidate_layer",fingerprint=fp,
                        profile_json=_dump({"reason":candidate["reason"],"origin_repository":repository_id,"review_required":True}),
                        aliases_json="[]",source_refs_json=_dump([source_url]),verification_status="pending_review",status="candidate"))
                _add_relation(db,"model_version",f"{model_key}@{revision}","proposes_atom","atom",cand_key,
                    {"repository_id":repository_id,"revision":revision,"evidence":candidate["reason"]},0.5)
            merged_atoms = sorted(set(merged_atoms))
            existing_profile["source_scan"] = source_scan
            row.profile_json = _dump(existing_profile)
            row.extracted_atoms_json = _dump(merged_atoms)
            existing_refs = json.loads(row.source_refs_json or "[]")
            row.source_refs_json = _dump(sorted(set(existing_refs + [item.get("source_url") for item in source_scan.get("files_scanned",[]) if item.get("source_url")])))
            db.commit(); db.refresh(row)
            return {"snapshot_id":row.id,"duplicate":True,"repository_id":repository_id,"revision":revision,
                    "config_sha256":digest,"matched_atoms":merged_atoms,"candidate_atoms":candidates_found,
                    "status":"existing_snapshot_enriched_by_static_ast","source_scan":source_scan}
        return {"snapshot_id":row.id,"duplicate":True,"repository_id":repository_id,"revision":revision,
                "config_sha256":digest,"matched_atoms":json.loads(row.extracted_atoms_json or "[]"),"candidate_atoms":[],"status":"already_ingested"}
    atoms,candidates=_extract_atoms(model_config, source_symbols=source_symbols)
    # Also resolve layer names against dynamically reviewed atoms. This allows a
    # newly curated component to become canonical for later model imports.
    unresolved=[]
    for candidate in candidates:
        normalized_candidate = _normal(candidate["name"])
        matched_row = None
        for known_row in db.query(ModelAtomProfile).filter_by(status="active").all():
            known_names = {_normal(known_row.atom_key), _normal(known_row.canonical_name)}
            known_names.update(_normal(x) for x in json.loads(known_row.aliases_json or "[]"))
            if normalized_candidate in known_names:
                matched_row = known_row
                break
        if matched_row:
            atoms.append(matched_row.atom_key)
        else:
            unresolved.append(candidate)
    candidates=unresolved
    atoms=sorted(set(atoms))
    # Exact, curated publisher repository IDs can contribute verified lineage atoms
    # when config.json omits custom component names. No fuzzy repository matching.
    curated_atoms = _MODEL_REPOSITORY_ATOMS.get(repository_id.casefold(), [])
    atoms = sorted(set(atoms).union(curated_atoms))
    profile={"model_type":model_config.get("model_type"),"architectures":model_config.get("architectures",[]),
             "hidden_size":model_config.get("hidden_size"),"num_hidden_layers":model_config.get("num_hidden_layers"),
             "num_attention_heads":model_config.get("num_attention_heads"),"num_key_value_heads":model_config.get("num_key_value_heads"),
             "torch_dtype":model_config.get("torch_dtype"),"max_position_embeddings":model_config.get("max_position_embeddings"),
             "tokenizer_metadata_supplied":bool(tokenizer_config),"weight_manifest_entries":len(weight_manifest or []),
             "weight_files_verified":False,"config_sha256":digest,"source_url":source_url or f"https://huggingface.co/{repository_id}/tree/{revision}",
             "source_scan":source_scan,
             "intake_policy":"metadata_and_static_ast_only_no_remote_code_no_weight_loading"}
    source_refs = [profile["source_url"]] + [item.get("source_url") for item in source_scan.get("files_scanned",[]) if item.get("source_url")]
    row=ModelIntelligenceSnapshot(model_id=model_id or repository_id.split("/")[-1],model_name=model_name or model_id or repository_id,
        repository_id=repository_id,revision=revision,config_sha256=digest,profile_json=_dump(profile),
        extracted_atoms_json=_dump(atoms),source_refs_json=_dump(sorted(set(source_refs))))
    db.add(row);db.flush()
    model_key=model_id or repository_id.split("/")[-1]
    for atom_key in atoms:
        extraction = "config_and_static_ast" if source_scan.get("status") == "scanned" else "config_metadata_rule"
        _add_relation(db,"model_version",f"{model_key}@{revision}","contains_atom","atom",atom_key,
                      {"repository_id":repository_id,"revision":revision,"config_sha256":digest,"extraction":extraction},0.9)
    candidate_source_refs = [source_url] + [item.get("source_url") for item in source_scan.get("files_scanned",[]) if item.get("source_url")]
    for candidate in candidates:
        cand_key="candidate-"+hashlib.sha256(_normal(candidate["name"]).encode()).hexdigest()[:16]
        fp=_fingerprint("candidate_layer",candidate["name"],candidate["reason"])
        exists=db.query(ModelAtomProfile).filter(or_(ModelAtomProfile.atom_key==cand_key,ModelAtomProfile.fingerprint==fp)).first()
        # A layer name that is already a canonical atom alias must not create a
        # parallel review candidate under a different spelling.
        normalized_candidate = _normal(candidate["name"])
        if not exists:
            for known_row in db.query(ModelAtomProfile).all():
                known_names = {_normal(known_row.atom_key), _normal(known_row.canonical_name)}
                known_names.update(_normal(x) for x in json.loads(known_row.aliases_json or "[]"))
                if normalized_candidate in known_names:
                    exists = known_row
                    break
        if not exists:
            db.add(ModelAtomProfile(atom_key=cand_key,canonical_name=candidate["name"],category="candidate_layer",fingerprint=fp,
                profile_json=_dump({"reason":candidate["reason"],"origin_repository":repository_id,"review_required":True,
                                    "source_scan_method":source_scan.get("parser"),"source_scan_revision":revision}),
                aliases_json="[]",source_refs_json=_dump(sorted(set(candidate_source_refs))),verification_status="pending_review",status="candidate"))
        if exists is None or exists.status == "candidate":
            _add_relation(db,"model_version",f"{model_key}@{revision}","proposes_atom","atom",cand_key,
                          {"repository_id":repository_id,"revision":revision,"evidence":candidate["reason"]},0.5)
    db.commit();db.refresh(row)
    return {"snapshot_id":row.id,"duplicate":duplicate,"repository_id":repository_id,"revision":revision,"config_sha256":digest,
            "matched_atoms":atoms,"candidate_atoms":candidates,"status":"ingested_with_review" if candidates else "ingested",
            "source_scan":source_scan}


def _fetch_hf_response(url: str, timeout: float, max_bytes: int, expected_host: str = "huggingface.co") -> tuple[bytes, str]:
    parsed = urlparse(url)
    host = (parsed.hostname or "").casefold()
    if parsed.scheme != "https" or not (host == expected_host or host.endswith("." + expected_host)):
        raise ValueError("Hugging Face metadata URL must use the HTTPS Hugging Face domain")
    request = urllib.request.Request(url, headers={"Accept":"application/json, text/plain;q=0.9", "User-Agent":"HeteroForge-Model-Intelligence/1.0.11"})
    opener = urllib.request.build_opener(_HubRedirectHandler())
    try:
        with opener.open(request, timeout=timeout) as response:
            final_url = response.geturl()
            final = urlparse(final_url)
            final_host = (final.hostname or "").casefold()
            if final.scheme != "https" or not (final_host == expected_host or final_host.endswith("." + expected_host)):
                raise ValueError("Hugging Face metadata resolved outside the allowed domain")
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise ValueError(f"Upstream metadata exceeds the {max_bytes} byte limit")
            body = response.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise ValueError("Requested metadata file was not found at the pinned public model revision") from exc
        raise RuntimeError(f"Hugging Face metadata request failed with HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Unable to retrieve pinned Hugging Face metadata: {exc}") from exc
    if len(body) > max_bytes:
        raise ValueError(f"Upstream metadata exceeds the {max_bytes} byte limit")
    return body, final_url


def fetch_public_hub_source_scan(repository_id: str, revision: str, model_config: dict[str, Any],
                                 timeout: float = 15.0) -> dict[str, Any]:
    """Scan a bounded set of pinned Python architecture files with AST only (never import/execute)."""
    if not _REPO.fullmatch(repository_id.strip()):
        raise ValueError("repository_id must be an owner/repository identifier")
    if not _REV.fullmatch(revision.strip()):
        raise ValueError("revision must be an immutable 7-64 character hexadecimal commit hash")
    owner, repo = repository_id.strip().split("/", 1)
    tree_url = (f"https://huggingface.co/api/models/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
                f"/tree/{revision.lower()}?recursive=true&expand=false")
    try:
        raw_tree, tree_final_url = _fetch_hf_response(tree_url, timeout, 2 * 1024 * 1024)
        tree = json.loads(raw_tree.decode("utf-8"))
    except (ValueError, RuntimeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"status":"unavailable", "reason":str(exc)[:240], "files_scanned":[], "class_symbols":[], "remote_code_executed":False}
    if not isinstance(tree, list):
        return {"status":"unavailable", "reason":"Hub tree response was not a file list", "files_scanned":[], "class_symbols":[], "remote_code_executed":False}

    auto_map = model_config.get("auto_map", {})
    preferred_modules: set[str] = set()
    if isinstance(auto_map, dict):
        for value in auto_map.values():
            values = value if isinstance(value, list) else [value]
            for item in values:
                if isinstance(item, str):
                    module = item.split("--")[-1].split(".", 1)[0]
                    if re.fullmatch(r"[A-Za-z0-9_.-]+", module):
                        preferred_modules.add(module + ".py")
    files = []
    for item in tree:
        if not isinstance(item, dict) or item.get("type") not in ("file", None):
            continue
        path = str(item.get("path", ""))
        parts = path.split("/")
        if not path or ".." in parts or not path.endswith(".py"):
            continue
        base = parts[-1]
        relevant = (base in preferred_modules or base in {"modeling.py", "configuration.py"}
                    or re.match(r"^(modeling|configuration)_[A-Za-z0-9_.-]+\.py$", base, re.I))
        if relevant:
            size = item.get("size")
            if size is not None and (not isinstance(size, int) or size < 0 or size > 256 * 1024):
                continue
            files.append((path, size))
    files.sort(key=lambda x: (x[0].split("/")[-1] not in preferred_modules, x[0]))
    files = files[:8]
    symbols: set[str] = set()
    evidence = []
    total_bytes = 0
    for path, declared_size in files:
        remaining = 1024 * 1024 - total_bytes
        if remaining <= 0:
            break
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))
        file_url = f"https://huggingface.co/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}/resolve/{revision.lower()}/{encoded_path}"
        try:
            body, final_url = _fetch_hf_response(file_url, timeout, min(256 * 1024, remaining))
            text_value = body.decode("utf-8")
            parsed = ast.parse(text_value, filename=path, mode="exec")
        except (ValueError, RuntimeError, UnicodeDecodeError, SyntaxError) as exc:
            evidence.append({"path":path,"status":"skipped","reason":str(exc)[:160]})
            continue
        file_symbols = sorted({node.name for node in ast.walk(parsed) if isinstance(node, ast.ClassDef)})
        symbols.update(file_symbols)
        total_bytes += len(body)
        evidence.append({"path":path,"status":"parsed","sha256":hashlib.sha256(body).hexdigest(),
                         "bytes":len(body),"class_symbols":file_symbols,"source_url":final_url})
    return {"status":"scanned" if evidence and any(x["status"]=="parsed" for x in evidence) else "no_architecture_files",
            "files_scanned":evidence,"class_symbols":sorted(symbols)[:1000],"bytes_scanned":total_bytes,
            "tree_source_url":tree_final_url,"remote_code_executed":False,"weights_downloaded":False,
            "parser":"python_ast_static_symbols_only"}


def discover_and_ingest_model_snapshot(db: Session, repository_id: str, revision: str,
                                         model_id: str = "", model_name: str = "", include_source_scan: bool = True) -> dict[str, Any]:
    """Fetch pinned config and optionally scan bounded Python architecture sources with AST only."""
    config, source_url = fetch_public_hub_config(repository_id, revision)
    source_scan = (fetch_public_hub_source_scan(repository_id, revision, config)
                   if include_source_scan else {"status":"not_requested", "files_scanned":[], "class_symbols":[], "remote_code_executed":False})
    result = ingest_model_snapshot(db, repository_id, revision, config, model_id=model_id,
                                   model_name=model_name, source_url=source_url, source_scan=source_scan)
    result["discovery"] = {"source":"huggingface_public_resolve_api", "config_fetched":True,
                           "static_source_scan":source_scan.get("status"),
                           "source_files_scanned":len([x for x in source_scan.get("files_scanned",[]) if x.get("status")=="parsed"]),
                           "remote_code_executed":False, "weights_downloaded":False,
                           "config_sha256":result["config_sha256"]}
    return result


def model_engine_hardware_plan(db: Session, model_id: str, backend_id: str) -> dict[str, Any]:
    """Evidence coverage planner; deliberately does not claim runtime compatibility."""
    if model_id.casefold() in _EXCLUDED_MODELS: raise ValueError("GLM-5.4 is excluded from this catalogue")
    atom_edges=db.query(ModelKnowledgeRelation).filter_by(source_type="model",source_key=model_id,relation="uses_atom",target_type="atom").all()
    atoms=sorted({x.target_key for x in atom_edges})
    if not atoms:
        # Include latest ingested model version relations.
        atom_edges=db.query(ModelKnowledgeRelation).filter(ModelKnowledgeRelation.source_type=="model_version",
            ModelKnowledgeRelation.source_key.like(model_id+"@%"),ModelKnowledgeRelation.relation=="contains_atom").all()
        atoms=sorted({x.target_key for x in atom_edges})
    if not atoms: return {"model_id":model_id,"backend_id":backend_id,"status":"insufficient_model_evidence","required_atoms":[],"engines":[]}
    engine_rows=db.query(InferenceEngineProfile).all()
    model_engine_edges = db.query(ModelKnowledgeRelation).filter_by(source_type="model", source_key=model_id,
        relation="documented_serving_path", target_type="engine").all()
    documented_model_engines = {edge.target_key: json.loads(edge.evidence_json or "{}") for edge in model_engine_edges}
    results=[]
    for engine in engine_rows:
        hw_edge=db.query(ModelKnowledgeRelation).filter_by(source_type="engine",source_key=engine.engine_key,
            relation="documented_hardware_path",target_type="hardware_backend",target_key=backend_id).first()
        if not hw_edge: continue
        covered=[];missing=[];operator_map={}
        for atom in atoms:
            op_edges=db.query(ModelKnowledgeRelation).filter_by(source_type="atom",source_key=atom,relation="implemented_by",target_type="operator").all()
            op_keys=[e.target_key for e in op_edges]
            matching=[]
            for op_key in op_keys:
                binding=db.query(EngineOperatorBinding).filter_by(engine_key=engine.engine_key,operator_key=op_key).first()
                if binding: matching.append({"operator":op_key,"support_status":binding.support_status,"evidence":json.loads(binding.evidence_json or "{}")})
            if matching: covered.append(atom);operator_map[atom]=matching
            else: missing.append(atom)
        score=len(covered)/len(atoms) if atoms else 0
        results.append({"engine":engine.engine_key,"name":engine.name,"documented_hardware_path":backend_id,
            "atom_coverage":score,"covered_atoms":covered,"missing_atoms":missing,"operator_bindings":operator_map,
            "model_specific_integration": documented_model_engines.get(engine.engine_key),
            "local_installation":"not_probed","performance_evidence":"none","status":"candidate_requires_exact_release_and_runtime_validation" if score else "insufficient_operator_coverage"})
    results.sort(key=lambda x:(x["atom_coverage"],x["engine"]),reverse=True)
    from .execution_atoms import model_associations
    return {"model_id":model_id,"backend_id":backend_id,"required_atoms":atoms,"engines":results,
            "execution_atom_associations":model_associations(db, atoms),
            "decision":"candidate_ranking_only","warning":"Upstream documentation links are not proof of local engine installation, model acceptance, device support or measured performance."}
