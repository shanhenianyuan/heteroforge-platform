# ForgeShell Agent Execution and Output Recovery — v0.9.8

## End-to-end path

`ForgeShell composer -> POST /api/agent/sessions/{id}/turn -> durable AgentRun + user message + run_queued -> Agent Worker claim -> Agent Kernel runtime -> model/tool/fallback trace events -> AgentMessage assistant -> AgentRun terminal result -> ForgeShell CHAT renderer`

## Why the old UI could look idle after a successful submit

The UI treated trace feeds as required dependencies of the actual conversation state. Session refresh awaited `/api/agent/sessions/{id}/events` before applying the session snapshot; Run polling awaited `/api/agent/runs/{id}/events` before publishing the Run state. If either optional event endpoint failed (API version skew, proxy route omission or transient network error), ForgeShell stopped before showing queued/running/completed state and before rendering the final response.

## New synchronization contract

- The session snapshot is applied immediately. Incremental events only enrich it.
- `/api/agent/runs/{id}` contract `1.1` is self-contained: it returns Run status, up to 250 persisted trace events and the persisted assistant message with content/metadata.
- Run status/result is applied immediately after the Run endpoint responds. Its embedded trace events are rendered without waiting for a second request.
- ForgeShell does not call separate event-feed endpoints in its core loop. It polls the self-contained Run API and session snapshot independently; a stalled session snapshot cannot block the Run poll. API requests have a bounded timeout and abort instead of holding a poll forever.
- A slow/unavailable session snapshot cannot block the Run poll. On completion, the assistant message embedded in the Run response is restored into chat; `result.reply` is a compatibility fallback.
- Same-Run polling is serialized, and every async update verifies the currently selected session.
- Chat scroll follows new conversation and execution items.

## Worker and model distinction

The API process does not execute Agent Runs. A separate `python -m app.agent_worker` process must be online and heartbeat-fresh. `/api/agent/worker/status` reports liveness and LLM readiness separately. When no LLM endpoint is configured, the kernel still writes a clearly labelled deterministic `rule_based_fallback` response; this is a fallback, not autonomous model inference.

## PTY acceptance

`python scripts/smoke_forgeshell_pty.py` launches the actual Bun TUI under a Linux pseudo-terminal. Its fake Agent Server deliberately returns 404 for both event endpoints and 503 for session snapshots after submit. The test still requires exact `/turn` payload, Worker-claimed stage, model-call stage, tool-call stage, completed stage, final assistant reply and terminal mode restoration, proving the Run response is sufficient for output. This guards the critical case where optional event routes are unavailable.
