# ForgeShell v0.9.6 — Native input and focus repair

## Root cause

The previous ForgeShell composer was not an input control. It rendered a prompt Text node, a Text node containing the current signal value, and a literal `▌` glyph. A global `useKeyboard` callback manually appended single-character key names and intercepted Return and Backspace. That design had no OpenTUI InputRenderable, no native focus state, no real cursor, and incomplete editing/paste/Unicode behavior. A visual cursor glyph is not a terminal cursor.

## Repair

The composer now uses the built-in Solid `<input>` component supplied by `@opentui/solid` 0.9.13. It is explicitly focused after mount and supports the native InputRenderable editing buffer, cursor, selection, paste, deletion and Enter event. `onInput` synchronizes the controlled Solid signal; `onSubmit` hands the submitted text to the existing Agent Server `/turn` API.

The global `useKeyboard` handler is limited to app-wide commands (Ctrl+C, Ctrl+N, Ctrl+P, Ctrl+1..4, Escape and history navigation when the input is empty). It no longer synthesizes text or intercepts normal Enter/Backspace.

All exit paths call `renderer.destroy()` rather than `process.exit()`, allowing OpenTUI to restore terminal modes and cursor state. The v0.9.5 render-invalidation patch remains in place. Agent execution and state continue to be owned by HeteroForge Agent Kernel / Agent Server.

## Acceptance

Static source checks and TSX syntax transpilation are part of this release. A full runtime acceptance must still be performed on Linux with Bun 1.4.5 and the pinned OpenTUI 0.9.13 pair: focus on startup; type ASCII and CJK; move cursor; delete; paste; submit; navigate history and panels; resize terminal; exit with Ctrl+C and `/exit`; verify the parent shell receives input normally afterward.
