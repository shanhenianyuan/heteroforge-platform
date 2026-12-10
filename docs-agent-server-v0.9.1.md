# HeteroForge v0.9.1 — Agent Server integration contract

## Architecture boundary

```text
ForgeShell (OpenTUI/Solid) ─┐
Desktop Agent Workspace ────┼── HTTP Agent Server ── Agent Kernel ── Runtime / Oversight / RSI / Co-evolution
Desktop browser terminal ──┘          │                         │
                                      ├── Sessions / Messages    ├── Tools / Skills / Memory
                                      ├── Runs / Events          ├── Policy / Approvals
                                      ├── Approvals              └── Model Factory campaign tools
                                      └── State snapshots                    │
                                                                    Model Factory services
                                                                              │
                                                                  Hardware Worker / vendor adapter
```

There is one execution owner: HeteroForge Agent Kernel. OpenCode is used as a terminal UX/component reference and OpenTUI/Solid is the rendering runtime; OpenCode's server, session engine, tool executor and Agent Runtime are not embedded.

## Shared session snapshot

`GET /api/agent/sessions/{session_id}` is the authoritative snapshot used by desktop and ForgeShell. It preserves the original fields and adds bounded, additive collections:

- `messages`: persisted conversation messages, with `run_id` and tool metadata.
- `runs`: up to 50 recent runs with state, result and timestamps.
- `active_run`: current queued/running run, if any.
- `approvals`: approval state and decision metadata.
- `trace_events`: recent execution events with structured details.
- `code_changes`: session-scoped code change records and unified Diff payloads.
- `factory_campaigns`: Model Factory campaigns created by runs in this session, including campaign state and plan.
- `memories`: governed session memory records.

Existing endpoints remain authoritative for mutations:

- `POST /api/agent/sessions/{id}/turn`
- `POST /api/agent/approvals/{id}/decision`
- `GET /api/agent/runs/{id}` and `GET /api/agent/runs/{id}/events`
- `POST /api/model-factory/optimization/jobs/{id}/dispatch`

The desktop reconciles the session snapshot while idle and while a run is active. ForgeShell reads the same snapshot and uses the same mutation routes. It can list run-linked campaigns with `/factory`; dispatch requires the explicit `/dispatch CAMPAIGN_ID confirm` command and calls the same approval-gated Model Factory dispatch endpoint used by Desktop. No client is allowed to become the source of truth for session state.

## Model Factory bridge

The Agent Kernel exposes `create_model_factory_campaign` and `get_model_factory_campaign` tools. Campaign creation validates project scope and persists `created_by_run_id`, so a campaign can be traced back to the exact Agent Run. It creates a plan only; it does not launch a hardware job. Dispatch remains behind the Model Factory API's explicit approval check and real-device/trusted-adapter checks. The execution worker remains the only component that performs hardware work.

## ForgeShell migration boundary

ForgeShell now uses OpenTUI/Solid components for a persistent session transcript, native Markdown rendering, the adapted OpenCode `PatchDiff` component (including hunk splitting and large new-file patch virtualization), event and approval views, session switching, and keyboard shortcuts based on OpenCode interaction conventions. The adapted `PatchDiff` and patch utilities retain the upstream MIT notice in `cli/tui/licenses/OPENCODE-MIT.txt`. The upstream `@opencode/tui` still has a workspace dependency closure (`@opencode/client`, `@opencode/core`, `@opencode/schema`, `@opencode/ui`, theme/plugin packages and its server protocol). Copying it wholesale would bring in a second backend/session model. Therefore this release ports the UX patterns and selected renderer-level components, not the entire upstream application package. The next migration slice should extract and adapt individual independent components against this contract rather than importing OpenCode's runtime.

## Acceptance status

- Python API and Agent Kernel regression suite: validated.
- Agent Kernel → Model Factory campaign creation and run linkage: covered by API smoke test.
- Desktop and ForgeShell shared contract: implemented through the same session snapshot and mutation routes.
- Native ForgeShell Bun dependency install, typecheck, interactive terminal/PTY, and OS matrix: pending in environments with Bun and supported terminals.
