# v1.0.11 — Kernel RSI managed candidate reconciliation

Incremental release, not full production acceptance. Existing DSH and Worker are retained.

Use the existing `/api/kernel-rsi/action` or MCP tool. Create an episode as before, then `submit` with project_id, episode_id, source_code, level, direction, hypothesis and options (required search_space, optional architecture, optimization, framework_version, reference_artifact_id). Source SHA256 is computed server-side. `advance` with trial_id reconciles one stage, waits for pending work, or records a terminal result. A managed trial cannot use manual dispatch. Optional dedicated CPU process: `PYTHONPATH=backend python -m app.kernel_rsi_worker` (same DB and environment as API, after migrations). It polls every five seconds. No GPU work is performed in this process. Deploy a single reconciler initially. Existing Worker must be configured independently. Tuning that changes binary identity is blocked pending explicit artifact binding. Existing manual trials remain supported.

Offline `abba` accepts 5–1000 blocks of positive latency samples [A1,B1,B2,A2], reports median log speedup; `native_bits` compares same-layout hex bytes for bf16/fp16/fp32/fp64. Neither authorizes promotion or establishes real hardware execution. These are analysis primitives, not a device ABBA runner or BitExact LLM implementation.

Not implemented: autonomous model-driven hypothesis/code regeneration, native cross-device execution, reference library/GPU Wiki integration, numerical probe generation, held-out improver evaluation, dedicated UI, automatic deployment of reconciler. No GPU or upstream project runtime integration tested. Test fixtures are not production evidence.
