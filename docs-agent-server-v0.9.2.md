# HeteroForge v0.9.2 — Agent Server contract and execution boundary

## One execution owner

```text
ForgeShell (OpenTUI/Solid) ─┐
Desktop Agent Workspace ────┼── Agent Server API ── Agent Kernel ── Runtime / Oversight / RSI / Co-evolution
                           │                         │
                           ├── Sessions / Messages    ├── Context / Memory / Skills / Strategy
                           ├── Runs / Events          ├── Tool Registry / Policy / Approvals
                           ├── Approvals              └── Tool-call execution evidence
                           ├── Code Changes / Diff                 │
                           └── Model Factory campaigns ── Model Factory services ── Hardware Worker
```

Agent Kernel is the only execution owner. ForgeShell and desktop are clients; they do not own task state, tool execution, approval state or workflow truth. OpenCode contributes interaction patterns and selected MIT-licensed rendering components, not its server, protocol, session engine or Agent Runtime.

## Session snapshot and event feed

`GET /api/agent/sessions/{id}` remains the authoritative additive snapshot and now returns `contract_version: "1.0"` and `event_cursor`. Existing fields are retained: messages, runs, active run, approvals, trace events, code changes, Model Factory campaigns and governed memories.

`GET /api/agent/sessions/{id}/events?after_id={cursor}&limit={n}` returns an ordered incremental event page, `next_cursor`, and `has_more`. `limit` is bounded to 1–1000. Clients deduplicate by event ID and may fall back to the complete session snapshot when incremental retrieval fails. The feed is read-only; all mutations continue through existing Agent Server endpoints.

## Canonical tool-call record

Every completed Agent Kernel tool invocation is persisted in assistant-message metadata using a renderer-neutral shape:

```json
{
  "call_id": "provider-tool-call-id",
  "tool": "compile_kernel",
  "status": "completed | failed | approval_required",
  "arguments": {"target": "nvidia"},
  "result": {"...": "bounded evidence"},
  "duration_ms": 12.5
}
```

Large result payloads are bounded before persistence and explicitly marked as truncated. Trace events include tool-call ID, status, duration, argument keys, result preview and checkpoint state. UI clients must not infer success from the presence of a tool card: only the persisted status and result are authoritative.

## ForgeShell component adaptation

- `AgentMessage`: role, run/provider metadata, timestamp and native Markdown body.
- `ToolCallCard`: collapsible tool name/status/duration and separately readable input/output.
- `PatchDiff`: adapted OpenCode component with hunk splitting, line-number gutters and large-new-file patch virtualization.
- Approval, event, session and Run views continue to read the same Agent Server snapshot and mutation endpoints.
- Desktop uses the same tool-call record and incremental event feed; it does not maintain a separate tool protocol.

The upstream `@opencode/tui` package is not imported wholesale because it depends on OpenCode workspace packages and its own server/session protocol. Component extraction is performed against the HeteroForge contract to avoid introducing a competing runtime. The adapted Diff source retains its OpenCode MIT notice in `cli/tui/licenses/OPENCODE-MIT.txt`.

## AI Model Factory architecture baseline

The product's core is the intelligent production and optimization of models. The architecture is layered as follows:

1. **Agent Kernel (intelligent foundation):** runtime, context and memory, model routing, tool/skill registry, policy and approvals, workflow planning, observability, failure recovery, evaluation, oversight, RSI and cross-model experience transfer.
2. **AI atomic capabilities:** training and test-data production; model design and structure analysis; kernel generation and optimization; compilation; profiler attribution; correctness/performance/quality evaluation; monitoring and tracking; model, compute and data management; optimization-strategy management; training and inference framework/toolchain management. Each capability must expose a versioned contract, inputs/outputs, execution state, evidence artifacts, cancellation/retry semantics and safety policy.
3. **Four model-production pipelines:** model training optimization; model inference optimization; model lightening (quantization/pruning/distillation); heterogeneous accelerator migration. Pipelines compose atomic capabilities as dependency-aware, resumable and verifiable DAGs.
4. **Intelligent Agent Hub:** interprets goals, retrieves project/hardware evidence, plans and delegates pipeline stages, schedules specialists, monitors execution, corrects deviations and deposits reusable experience.
5. **Interaction surfaces:** ForgeShell terminal and desktop application. They are two views of the same server-side task/session/event/approval state.

The order above is the product architecture, not a claim that every listed capability is already production-complete. Capabilities must be promoted only after real adapter/worker execution, evidence-backed verification and hardware acceptance; no UI placeholder is considered an implemented capability.

## Acceptance status

- Python API and Agent Kernel regression suite: 159 passed.
- Session contract versioning, incremental event cursor, event pagination and not-found behavior: covered by API tests.
- Tool-call record normalization and output bounding: covered by unit test.
- ForgeShell AgentMessage/ToolCallCard/PatchDiff TSX syntax: validated.
- Full Bun typecheck, Bun install, native terminal launch, PTY and Windows/macOS/Linux acceptance: pending.
- Real NVIDIA/MetaX/Ascend compiler, kernel execution, correctness, profiler attribution and optimization pipeline acceptance: not claimed by this UI/contract release.
