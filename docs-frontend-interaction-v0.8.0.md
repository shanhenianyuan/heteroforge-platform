# HeteroForge v0.8.0 — Agent-first Interaction Architecture

## Product interaction contract

There are exactly two global user entry surfaces:

1. **Desktop** — the default application surface. It contains two modes: Agent Workspace for goal-oriented collaboration with the SuperAgent, and Control Center for operational visibility and governed configuration.
2. **Agent Shell** — a command-oriented interaction surface. It accepts natural-language engineering goals and a small, explicit set of platform commands. It is not an unrestricted host operating-system shell and does not execute arbitrary user-provided shell strings.

## Desktop information architecture

The Desktop Agent Workspace is the primary entry. The user states a goal; HeteroForge automatically uses the active project context, session memory, model router, specialist roles, tools, workflows and hardware capability registry. The user is asked to intervene only for approvals, risk decisions or missing information. The right rail is intentionally limited to the current run, pending decisions, recent trace events and platform-managed capabilities.

The Control Center is grouped by operational responsibility:

- Command & Runtime: overview, SuperAgent control plane, task execution records.
- Model Factory: optimization workbench, adaptation, kernels, profiler/performance, inference and model lightening.
- Resources & Assets: projects/models, hardware and compatibility.
- Agent Governance: observability, memory/experience, RSI evolution and endpoint/specialist configuration.
- Automation & Extensibility: declarative custom workflows.

The control navigation is searchable; it does not expose a flat, ever-growing list of unrelated pages.

## Agent Shell

Supported commands are `/help`, `/status`, `/projects`, `/project <id>`, `/runs`, `/new`, `/clear`, `/desktop` and `/control`. Other non-command input is passed to the SuperAgent as an engineering goal. Up/down arrows navigate command history, Tab completes known slash commands, Ctrl/Cmd+L clears the visible terminal and Ctrl/Cmd+J opens the terminal. Ctrl/Cmd+K returns to the Agent Workspace.

The Shell explicitly avoids unrestricted host command execution. A real host shell would require a separately governed, sandboxed command-execution capability with per-command authorization; it is not implicitly exposed through this UI.

## Session and execution behavior

- Agent sessions are project-scoped and their IDs are remembered in browser session storage.
- The active project is remembered in local storage, and validated against the server project list on refresh.
- The active run is rehydrated from the session after surface switches or page refreshes.
- Runs are submitted through the existing durable Agent Run API and polled until a terminal state.
- Approval actions remain explicit and are surfaced in the Agent Workspace; the Control Center retains detailed audit and management views.
- Changing project context is disabled while an Agent Run is active in the workspace. A run is never silently rebound to another project.

## Security and UX boundaries

- API tokens remain in session storage, not local storage.
- The desktop Agent Workspace does not require manual source upload as a prerequisite; it uses available project context and asks for additional input only when needed.
- Existing advanced resource, workflow and hardware configuration stays in Control Center, not in the default conversational surface.
- The Agent Shell is a platform command interface, not an unrestricted operating-system terminal.

## Validation

The v0.8.0 frontend receives JSX syntax validation, TypeScript module/binder diagnostics and static information-architecture regression tests (8 dedicated UI tests). A Vite production build and Tauri package build require npm/Rust dependencies and must run in connected release CI; they are not represented as completed by static validation.
