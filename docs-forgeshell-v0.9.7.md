# ForgeShell v0.9.7 — Core-owned native input path

## Problem statement

The previous prompt was still represented inside the Solid render tree. Although the Solid binding exposes an `input` component, that left the critical terminal interaction path dependent on Solid reconciliation, bridge focus handling, and the installed bundle behavior. The previous renderer configuration also disabled OpenTUI mouse auto-focus, while the prompt did not have a sufficiently independent Core-owned focus lifecycle. In OpenTUI 0.9.13, `InputRenderableOptions` no longer includes `onSubmit`; Core documents that submit must be handled through the `enter` event. A prompt that relies on an obsolete submit option can render without delivering Enter to the application. The earlier release also had no executed Linux PTY acceptance result.

## New ownership model

- Solid owns the application/business view: session list, messages, tool output, approvals, Diff, events, Model Factory status.
- OpenTUI Core owns the prompt: a `BoxRenderable` + `TextRenderable` + `InputRenderable` panel attached directly to `CliRenderer.root`.
- The `InputRenderable` owns its edit buffer, cursor and focus. It is explicitly focusable with `showCursor: true`; its fixed one-line height is left to the Core renderable instead of passing an unsupported `height` constructor option. The app listens to Core `InputRenderableEvents.INPUT` and `InputRenderableEvents.ENTER` and forwards the committed text to the existing Agent Server `POST /api/agent/sessions/{id}/turn` route.
- The Core parent panel is absolute-positioned over a three-row reserved slot. It remains independent of the Solid reconciler and survives Solid signal-driven view updates.
- Mouse-down on the prompt panel focuses the input. OpenTUI default mouse auto-focus remains enabled. The app explicitly calls `focus()` after mounting and verifies `renderer.currentFocusedRenderable`.
- Global shortcuts use `renderer.keyInput` only for Ctrl shortcuts, Escape and prompt history. They call `preventDefault()` only when they intentionally consume a shortcut. Normal characters, Enter, Backspace, Delete, arrows and paste are not consumed globally.

## Input path

`terminal stdin -> OpenTUI terminal parser -> focused InputRenderable -> INPUT/ENTER events -> ForgeShell submit() -> HeteroForge Agent Server /turn -> Agent Kernel -> persisted Run/session state -> Solid message/event presentation`

The input does not use a controlled JSX `value` prop and does not use a synthetic cursor glyph. Programmatic history replacement updates the native `value` and calls `gotoBufferEnd()`.

## Tests added

### OpenTUI renderable input tests

`cli/tui/tests/native-composer.test.ts` uses `@opentui/core/testing.createTestRenderer`, not a hand-written mock. It tests:

- exact focus ownership (`currentFocusedRenderable === composer.input`)
- keyboard text entry and live INPUT events
- left arrow, backspace, insert, bracketed paste and Unicode
- frame output and native cursor reporting
- Enter event payload
- focus loss/recovery and programmatic history restoration

Run from `cli/tui`:

```bash
bun install
bun run typecheck
bun run test:input
```

### Linux PTY end-to-end test

`scripts/smoke_forgeshell_pty.py` launches `bun run start` attached to a real POSIX pseudo-terminal and starts a local fake Agent Server. It sends actual keyboard bytes (typing, cursor movement, Backspace, Delete, UTF-8 bracketed paste and Enter) and verifies the exact submitted message reaches the server's `/turn` route. The fake Agent Server returns an assistant response after receiving the turn; the test waits until that response is actually present in the terminal output. It then submits `/exit` and checks that the original canonical/echo terminal modes are restored.

Run from the repository root:

```bash
python scripts/smoke_forgeshell_pty.py
```

or from `cli/tui`:

```bash
bun run smoke:pty
```

The test requires Bun and installed OpenTUI dependencies. It intentionally fails with a clear prerequisite message rather than reporting a simulated pass.

## Compatibility and boundaries

- `@opentui/core` and `@opentui/solid` remain pinned to 0.9.13; `solid-js` remains pinned to 1.9.16.
- The v0.9.5 Solid redraw patch remains for the rest of the Solid application. The composer no longer depends on the patch because it is a Core-only renderable subtree.
- Agent Server routes, Agent Kernel runtime, session ownership, task execution, and backend state contracts are unchanged.
- The PTY test covers Linux/POSIX. It does not claim Windows ConPTY acceptance.

## Acceptance status

The source implementation and Python-side regression contract can be checked in the build environment. Bun is not installed in this environment and external package download is unavailable, so the Bun typecheck, OpenTUI parser tests and actual Linux PTY process test are not claimed as passed here. A production acceptance is only established after the commands above pass on the target host with the exact locked dependency set.
