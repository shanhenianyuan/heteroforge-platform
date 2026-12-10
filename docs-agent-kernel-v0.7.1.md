# HeteroForge Agent Kernel v0.7.1 (incremental continuation from v0.7.0)

## Design principles

1. **Memory is a governed data plane, not a prompt transcript.** Keep working state, historical episodes, stable facts and reusable procedures separate.
2. **History is evidence.** Compact model context, never overwrite immutable user/assistant messages or bounded tool evidence.
3. **Self-improvement is proposal-driven.** The Agent may create evidence-backed memory candidates and strategy proposals, but cannot silently promote unverified knowledge or change its own production code/security policy.
4. **Observability is part of runtime semantics.** Every model/tool/specialist call and major Agent phase should have persistent events and spans.
5. **Bound every loop.** Limit rounds, tool calls, wall-clock time, repeated actions, context size and external effects.
6. **Never promote a plan as an execution result.** Hardware execution, numerical correctness and performance results require a version-pinned device adapter and evidence artifacts.

## Memory lifecycle

```text
New turn
  -> recall working/project/workspace memories
  -> record rolling Session working memory (36h default TTL)
  -> execute bounded Agent loop
  -> persist Run episode and tool evidence
  -> Memory Curator extracts candidate facts/procedures
  -> exact quote check against source tool outputs
  -> human approve/reject
  -> versioned active memory / rejected candidate
  -> feedback reinforces or demotes / TTL expiry / forget
```

### Memory classes

| Class | Scope | Source | Retrieval status |
|---|---|---|---|
| Working | Session | Latest task goal and short-term continuity | Active until superseded or TTL expired |
| Episodic | Project or Session | Run goal, final result, tool sequence and outcome class | Active for real-provider runs; fallback entries remain candidates |
| Semantic | Project or Workspace | Evidence-gated Memory Curator candidate | Candidate until reviewed |
| Procedural | Project or Workspace | Curator evidence from multiple tools or repeated successful episodes | Candidate until reviewed |

Programmatic sequence consolidation requires at least three distinct Run IDs, two or more tools, identical ordered tool sequence, zero tool errors and successful outcomes. This is intentionally conservative: repetition alone is not proof of a good method.

The current retrieval implementation is an explainable BM25-style lexical scorer plus tags, phrase match, recency decay, importance, confidence, memory type and scope weights. It does not yet use vector embeddings or a learned memory policy. A future retrieval interface can combine lexical retrieval, vector recall and graph relationships while preserving the same source/provenance contract.

### Evidence-backed reflection

After a provider-backed Run with tool evidence, one bounded Memory Curator model call may extract up to three candidates. The server validates each proposed evidence quote as an exact substring of the normalized result for the named tool. Procedural memories require at least two distinct tools. The memory remains a candidate and cannot enter normal retrieval until reviewed. Candidate content and provenance are redacted before storage. Set `HETEROFORGE_AGENT_MEMORY_REFLECTION_ENABLED=false` to disable reflection.

Exact quote matching proves that the cited evidence exists; it does **not** prove semantic entailment. Human review remains mandatory. The review UI should compare candidate text with provenance, and future versions should add model-based entailment checks plus human adjudication.

### Feedback and forgetting

`POST /api/agent/runs/{run_id}/feedback` records human scores by dimension. High scores modestly reinforce confidence; low scores reduce confidence and move active memories back to candidate state. Key updates are versioned; superseded content remains auditable. Explicit forget soft-deletes from recall. TTL expiry marks active TTL-bound memories as `expired`; the Agent Worker sweeps at 60-second intervals and retrieval performs a second expiry check.

## Context manager

`context_manager.py` maintains a digest-linked summary chain. It preferentially preserves recent turns, task goals, constraints, important facts, errors and tool evidence. Older material is moved into a compact summary; oversized messages use bounded head/tail excerpts. `AgentMessage` and Run checkpoint tool evidence remain unchanged. Every compaction stores a Context Snapshot with source digest, source count and before/after token estimates.

Token estimates are a UTF-8 bytes heuristic (approximately bytes / 3.2), **not** exact model tokenizer output. For deployments with a known model, add its tokenizer as a pluggable estimator and report both estimates and actual Provider usage when available.

## Agent loop and checkpoints

The runtime records explicit phases (`retrieve`, `plan`, `act`, `observe`, `reflect`, `verify`, `complete`, `blocked`) and persists loop state: rounds, tool calls, elapsed time, action signatures, stagnation counter and phase history. The loop applies bounds for rounds, total tool calls, wall-clock duration and identical repeated calls. Lack of new evidence is a stop condition.

A Run checkpoint stores model message history, tool events, pending call batch, pending index, round index, Provider and loop state. It is committed at each tool boundary. Worker retry resumes from that point instead of asking the model to produce a completed tool batch again. This checkpoint semantics protects database-controlled operations; external side effects still require execution-side idempotency keys and explicit approval.

## Observability

- `AgentSpan`: parent/child trace relationship for Agent, model, tools and specialists.
- `AgentTraceEvent`: loop phases, tool calls, checkpoints, memory retrieval/write/reflection/consolidation, compression and errors.
- `AgentContextSnapshot`: digest, source count and estimated compression ratio.
- Dashboard: Run success/failure, queued/running count, model/tool calls, span errors, estimated tokens, latency, memory inventory, reflection/consolidation activity, compression reduction, Run span waterfall and event timeline.
- Optional OTLP/HTTP JSON export uses a bounded asynchronous worker and up to three attempts. Local DB spans remain the source of truth. Queue overflow or collector failure must not block Agent execution.

## Model-lightening lifecycle

Quantization, pruning and distillation are represented as one `lighten` task with a common model/hardware/runtime fingerprint and quality/performance objective:

1. Freeze baseline model hash, quality and performance measurements.
2. Probe target hardware SKU, driver, firmware, SDK, compiler, runtime, inference engine and dtype/kernel capabilities.
3. Analyze layer/channel/operator sensitivity.
4. Search compatible quantization, structured pruning/sparsity and Teacher/Student distillation candidates.
5. Run model-quality gates (task accuracy and perplexity regression).
6. Load exported artifacts in the actual target inference Runtime and verify operator coverage/numerical parity.
7. Collect clean repeated latency/throughput/goodput/memory/energy measurements separately from Profiler runs.
8. Compute Pareto frontier and preserve teacher/baseline rollback artifacts.

`select_pareto_candidates` rejects candidates without explicit real measurement metadata, hardware/software fingerprint, quality metrics or all requested objective metrics. It is an internal selector for trusted Worker-produced records; the API intentionally does not accept client-asserted performance metrics as evidence.

The `HardwareAdapter` extension contract exposes `quantize_model`, `prune_model`, `distill_model`, `evaluate_lightened_model` and `export_lightened_model`. Built-in vendor adapters do not implement these methods yet and return `AdapterCapabilityUnavailable`; plugin implementations must pin toolchain versions, verify data access, run in isolation and emit signed/immutable measurement artifacts before the Pareto selector is trusted.

## Configuration

```dotenv
HETEROFORGE_AGENT_CONTEXT_BUDGET_TOKENS=16000
HETEROFORGE_AGENT_MAX_ROUNDS=9
HETEROFORGE_AGENT_MAX_TOOL_CALLS=20
HETEROFORGE_AGENT_MAX_SECONDS=900
HETEROFORGE_AGENT_MEMORY_RECALL_LIMIT=6
HETEROFORGE_AGENT_MEMORY_AUTO_WORKING=true
HETEROFORGE_AGENT_WORKING_MEMORY_TTL_HOURS=36
HETEROFORGE_AGENT_MEMORY_AUTO_EPISODES=true
HETEROFORGE_AGENT_MEMORY_REFLECTION_ENABLED=true
HETEROFORGE_OTEL_EXPORTER_OTLP_ENDPOINT=
HETEROFORGE_OTEL_EXPORTER_OTLP_HEADERS=
HETEROFORGE_OTEL_SERVICE_NAME=heteroforge-agent
```

## Production gaps

Before production multi-tenant deployment: implement OIDC/SSO + RBAC, authorization on every project/session/memory/trace API, secrets manager, encryption/key rotation, audit signatures, rate/cost budgets, database retention policy, signed measurement provenance, remote isolated GPU workers, plugin sandboxing, per-tenant vector/graph retrieval, actual tokenizer integration, OTLP backpressure metrics and SSE/WebSocket human-in-the-loop control. The current implementation is a tested engineering foundation, not a claim of world-leading capability or a finished self-modifying autonomous system.


## v0.7.1: coding harness and model federation

HeteroForge remains the owner of the native Agent Loop, tool contract, checkpoint, memory, trace, policy, approvals and domain workflow. Codex/Claude Code strengths are incorporated as internal modules: disposable workspace, bounded file search/read/edit, staged full Diff, approval-gated batch application, progressive skill loading, typed lifecycle hooks, fixed-profile validation and isolated-workspace export. There is no generic model-controlled shell tool.

### Project model pool and task router

Each project can register one or more compatible endpoints. The router classifies the active task, rejects endpoints whose declared task scope does not match or whose context window is too small, and scores capability evidence, operational reliability, human quality feedback, latency and priority. A declared capability is only a weak signal; verified task capability requires an explicit task-specific benchmark or execution evidence. The current Smoke Probe verifies only basic text generation and adds a small availability signal. It does not prove code generation, tool calling, technical reasoning or long-context quality.

The first endpoint that returns a usable response is associated with the Run for later human feedback. Failed primary endpoints are not credited when a fallback produces the answer. Human feedback updates a bounded quality EMA by endpoint and dimension. This is routing adaptation, not online model-weight training.

Credentials are represented in SQL only by a validated environment-variable name. The API does not resolve credentials or perform model probes. Probe jobs are persisted and executed by the Agent Worker, which holds the referenced environment variables. Container deployments must explicitly map each `HETEROFORGE_MODEL_KEY_*` variable into the `agent-worker` service.

### Coding workspace lifecycle

```text
uploaded source (immutable)
    -> hash-pinned disposable workspace
    -> bounded read / source evidence
    -> multi-file patch proposal (1..20 files)
    -> complete Diff and SHA256 preconditions
    -> one human approval
    -> all-file preflight / conflict rejection
    -> atomic-replacement attempt in disposable workspace
    -> fixed validation profile (separate approval)
    -> safe ZIP export
```

Workspace edits are not written back to the original source upload. ZIP export packages the safe disposable copy and includes a manifest; credential directories, `.env`, private keys, model weights, Git metadata, virtual environments, unsupported binary assets and development directories are excluded. Recognized inline token/secret patterns are redacted in exported text and original/exported hashes are recorded. Pattern-based redaction is not a guarantee that every secret is detected; exported artifacts still require review. Validation profiles are a fixed allowlist and require an explicitly configured no-network, read-only, resource-limited Docker sandbox. If unavailable, validation is blocked rather than run on the host.

## Remaining engineering work

- Add language-server/AST symbol index, test impact analysis and repo-scale code navigation.
- Add Git branch/commit integration and signed patch provenance; current ZIP export is the controlled delivery path and does not commit source control.
- Add provider-native tokenizer and real token/cost usage ingestion; context capacity currently uses estimates.
- Add task-specific benchmark packs for code generation, kernel reasoning, quantitative technical reasoning, tool selection and structured output. Do not infer these capabilities from the basic Smoke Probe.
- Add tenant identity and RBAC around every project/session/model/trace/memory endpoint before multi-user production deployment.
