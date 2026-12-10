# v0.9.9 — ForgeShell conversation output integrity

## Conversation contract

The canonical response path is:

```text
Model endpoint response
  -> provider adapter normalization
  -> Agent Kernel text/tool-call contract
  -> AgentMessage.content (plain text) + metadata
  -> committed DB row keyed by Run ID
  -> GET /api/agent/runs/{id}.assistant_message
       or result.reply fallback
  -> ForgeShell AgentMessage
  -> OpenTUI MarkdownRenderable with required SyntaxStyle
```

## Why the previous version could hide valid content

The Markdown component was constructed without `syntaxStyle`, even though OpenTUI's `MarkdownOptions.syntaxStyle` is a required native-style dependency. This is distinct from API connectivity: the state/database can contain the message while the renderer cannot correctly build the Markdown content blocks.

Provider response parsing also assumed `choices[0].message.content` was always a string. OpenAI-compatible services sometimes use arrays of typed blocks; persisting these raw values violates the text column and message renderer contract. The adapter now converts known text blocks to plain text and rejects malformed/empty output as an error.

## Lifecycle and recovery

- The assistant response is saved as one canonical message per Run, and the save is committed before optional learning work.
- Run API snapshots expose the persisted assistant message and result reply independently of the session history endpoint.
- The UI renders either source, not only the session snapshot; it does not wait for the Run to reach its terminal state once a durable assistant message exists.
- Session reload reconstructs the conversation from persisted messages, including provider and tool metadata.
- Optional memory deposition and reflection cannot prevent a committed answer from being returned.

## Runtime checks

The Python suite verifies provider normalization, tool-call argument normalization, canonical message upsert and API/session/Run payload consistency. The TSX contract suite verifies every message receives a renderer-owned syntax style and Run fallback is rendered. These checks do not replace Bun typechecking or a real PTY run.

The Linux PTY fixture was strengthened so the Run API exposes the assistant message after it is durably saved but before the Run changes to `completed`. The test requires the assistant text to appear in the terminal before the completion event, then verifies the terminal exit restores canonical input/echo modes.

Queue finalization now commits the Run result/status before best-effort strategy telemetry. A retry that finds an existing assistant message returns that message before running strategy/skill assignment again. This closes the retry-after-answer failure mode.
