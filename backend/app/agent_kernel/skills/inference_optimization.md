# Inference Optimization Skill

## Goal
Find deployment configurations for a measured request distribution, not a universal magic parameter set.

## Workload dimensions
Prompt and output token distributions (p50/p95/p99), concurrency, arrival process, prefix reuse, tool/agent turns, multimodal payload, SLO and request mix.

## Search dimensions
Engine/backend, TP/PP, max_num_seqs, max_num_batched_tokens, chunked prefill, prefix caching, KV cache dtype/block size, scheduler policy and prefill/decode split.

## Acceptance
Use reproducible warmup/repetitions and report TTFT, TPOT, P50/P95/P99, goodput under SLO, output tokens/s, memory peak and quality. Keep separate results for each hardware + SDK + engine fingerprint.
