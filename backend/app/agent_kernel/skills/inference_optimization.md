# Inference Optimization Skill

## Goal
Find deployment configurations for a measured request distribution, not a universal magic parameter set.

## Workload dimensions
Prompt and output token distributions (p50/p95/p99), concurrency, arrival process, prefix reuse, tool/agent turns, multimodal payload, SLO and request mix.

## Search dimensions
Engine/backend, TP/PP, max_num_seqs, max_num_batched_tokens, chunked prefill, prefix caching, KV cache dtype/block size, scheduler policy and prefill/decode split.

## Acceptance
Use reproducible warmup/repetitions and report TTFT, TPOT, P50/P95/P99, goodput under SLO, output tokens/s, memory peak and quality. Keep separate results for each hardware + SDK + engine fingerprint.

## Long-context approximation: Treecode Attention
For single-token causal GQA decode with bandwidth pressure, search the computational algorithm
library for `attention_treecode_approx`; the model atom `treecode_attention` is a legacy provenance reference. The algorithm is a research strategy, not a native
model architecture or proven GPU backend. Never infer applicability from model
name. Inspect the actual graph, RoPE/mask, KV state and target profile first.
Use `treecode_attention_reference` (DSH MCP: `hforge_treecode_reference`) with
real caller-provided post-RoPE tensors and an explicit per-head quality budget.
The CPU reference always evaluates exact attention and returns exact output
when the budget is absent or failed. Tune bounded candidates through
`inference_search_space` / `hforge_inference_search_space` object
`treecode_attention`. Keep raw KV and exact fallback. GPU kernel generation
should use the five conceptual execution atoms, without aliasing them to exact
SDPA or claiming historical equivalence. Require measured target hardware,
operator and model quality, cross-device/system regression and independently
reviewed promotion; current generic RSI learning rejects this approximate
strategy. Read-byte estimates and paper measurements are not local evidence.


## Three-layer joint algorithm and execution search
Use `algorithm_atoms` (MCP: `hforge_algorithm_atoms`) actions catalog, search,
history, and audit. Match the real model atom and semantic family, then bind the
actual project/device, shape, dtype, mask, source model, evaluation dataset,
exact baseline, probe manifest and engine configuration by immutable hashes.
Provide explicit allowed algorithm and execution axes; hardware inventory limits
further constrain them. Do not interpret a declared backend as a tested device.
Use bitwise or numerical_equivalent mode for unchanged math; native attention
windows are exact ONLY for models with that mask. The approximate_allowed mode
requires an explicit model quality budget in addition to operator and system gates.
Candidate digest binds both algorithm and execution choices. The read-only
Agent tool does not dispatch: an operator prepares a campaign in the business API
and separately approves it. Require artifact-resolved signed Worker reports;
operator-only generic Kernel RSI evidence is insufficient. Even a passing report
is research-only, not automatic deployment or knowledge promotion.

## Algorithm implementation and evolution
Use algorithm_evolution (MCP hforge_algorithm_evolution) with extract on a typed
ONNX graph, then plan with a project-bound device, unit and quality budgets.
Use list and inspect to compare measured candidates. A missing observation is
unknown. Only the knowledge action with a currently active TEC digest can
supply a trusted search seed. Archive, approval and activation are separate.
