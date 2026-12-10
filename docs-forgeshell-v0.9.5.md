# ForgeShell v0.9.5 — TUI render invalidation repair

## Incident diagnosis

The reported failure is a renderer invalidation problem, not an Agent Server connectivity problem. The application can receive successful API responses and update Solid signals while the terminal remains on its initial frame if the Solid reconciler does not schedule a Core render after mutating the renderable tree.

The v0.9.4 source also contained two independent packaging/configuration defects that had to be corrected:

- `@opentui/core` and `@opentui/solid` were declared as `0.9.42`, which is not the requested/published 0.9.13 package pair.
- `tsconfig.json` used `jsxImportSource: "solid-js"` instead of `"@opentui/solid"`, and the Bun preload entry was missing.

## Changes

1. Pin `@opentui/core` and `@opentui/solid` to `0.9.13`, and `solid-js` to `1.9.16`.
2. Set `jsxImportSource` to `@opentui/solid`.
3. Add `bunfig.toml` with `preload = ["@opentui/solid/preload"]`.
4. Apply `patch-opentui-solid.mjs` to the installed Bun entrypoint. The patch is version-guarded and idempotent. It requests a render from the topmost owning renderable after:
   - `_insertNode` and `_removeNode` tree mutations, including the slot-removal early-return path;
   - `setProperty` writes, including early-return branches such as text style and href;
   - `replaceText` dynamic text changes.
5. Coalesce invalidations per root with `queueMicrotask` and `WeakSet`, avoiding a fixed-rate unconditional redraw loop.
6. Run connection and polling side effects from `onMount`, stop polling on cleanup, and guard against overlapping poll requests.

## Runtime boundary

The patch only changes the OpenTUI Solid-to-Core render notification path. It does not replace the renderer, introduce a second Agent Runtime, change Agent Server APIs, or change Agent Kernel task execution. ForgeShell still sends tasks to the single HeteroForge Agent Server and reads the same persisted session/run/event state as the desktop client.

## Installation behavior

The installer runs `bun install`, then applies the patch in the staging directory before atomically replacing the installed CLI. ForgeShell also verifies/applies the patch at TUI startup, so an existing installation that has dependencies present is repaired on the next launch. If package versions or bundle layout differ from the supported 0.9.13 pair, the patch fails loudly rather than silently starting an unpatched TUI.

## Verification status

- Python regression suite: recorded in `BUILD_STATUS.md`.
- Patch installer: tested against a fixture with the same reconciler function signatures; idempotence and unsupported-version refusal are tested.
- JavaScript patch script syntax: checked with Node.js.
- Bun install, TypeScript typecheck, actual Linux PTY redraw test and live API session test: not run in this build environment because Bun is unavailable. These remain release acceptance gates; this release must not be represented as having passed a real terminal runtime test.
