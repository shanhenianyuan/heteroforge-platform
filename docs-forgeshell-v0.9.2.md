# ForgeShell v0.9.2 — message and tool interaction

ForgeShell uses the HeteroForge Agent Server API and OpenTUI/Solid. It does not start or embed the OpenCode server or Agent Runtime.

## Message components

`AgentMessage` renders the persisted role, Run ID, provider, timestamp and Markdown body. It does not fabricate interim assistant messages; pending state is shown separately from committed messages.

`ToolCallCard` renders each persisted tool event as an expandable card. The collapsed row exposes tool name, status and measured duration. Expanded content separates INPUT from OUTPUT and bounds terminal output to keep large results from destabilizing the viewport. `failed` and `approval_required` are distinct states; clients must not mark approval-required work as completed.

`PatchDiff` is adapted from OpenCode's MIT-licensed TUI Diff component. It supports hunk headers, line-number gutters and virtualized large added patches. Source attribution and the license are included.

## Server synchronization

- Session and messages: `GET /api/agent/sessions/{id}`
- Incremental events: `GET /api/agent/sessions/{id}/events?after_id={cursor}&limit={n}`
- Submit turn: `POST /api/agent/sessions/{id}/turn`
- Run state: `GET /api/agent/runs/{id}`
- Approval decision: `POST /api/agent/approvals/{id}/decision`

The server snapshot is authoritative. The event cursor supports efficient updates; if incremental reads fail, clients retain the last known state and can rehydrate from the full snapshot.

## Shortcuts and commands

`Ctrl+N` new session · `Ctrl+P` previous session · `Ctrl+1..4` switch Chat/Approvals/Diff/Events · `Ctrl+C` exit. Commands include `/new`, `/sessions`, `/use ID`, `/runs`, `/approvals`, `/approve ID`, `/reject ID`, `/diff`, `/events`, `/factory`, `/dispatch ID confirm`, `/status` and `/help`.

## Runtime acceptance

The source passes TSX syntax transpilation. Bun dependency installation, full typecheck and PTY execution still need to be run in a Bun-enabled build environment before claiming native terminal runtime acceptance.
