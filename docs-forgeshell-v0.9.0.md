# ForgeShell v0.9.0 — OpenTUI terminal and Agent Kernel boundary

## Architecture

`hforge` is a thin Python launcher/configuration entry point. The interactive terminal is implemented in `cli/tui` using the same OpenTUI renderer and Solid integration versions used by the supplied OpenCode source baseline (`@opentui/core` / `@opentui/solid` 0.9.12). It talks directly to HeteroForge's existing session, turn, Run, event and approval APIs.

HeteroForge Native Agent Kernel remains the only Agent Runtime. The terminal has no model loop, tool executor, planner, permission engine or independent task state machine. Run status is read from the server; monitoring interruption does not cancel server-side execution.

## Why the upstream `@opencode/tui` package is not imported wholesale

The inspected OpenCode stable source's `@opencode/tui` package depends on `@opencode/client`, `@opencode/core`, `@opencode/schema`, `@opencode/theme`, `@opencode/ui`, plugin/session providers and OpenCode-specific route/event models. Its entrypoint constructs `OpenCode.make(...)` and reads OpenCode location/session APIs. Directly importing that package would require either running OpenCode's Agent Server or implementing a broad OpenCode API compatibility server, both of which violate the single-runtime boundary or create an excessive compatibility surface. This release therefore reuses the upstream OpenTUI renderer/component runtime and reproduces only the HeteroForge terminal workflows against native HeteroForge APIs. It does not claim byte-for-byte reuse of OpenCode's complete TUI screens.

## Current interaction

- Natural-language task submission to the active HeteroForge session.
- Run status polling and incremental Agent event display.
- Session create/list, readiness status, approvals list/decision and Run inspection.
- Bearer token supplied through `HFORGE_TOKEN`; token is not persisted by the CLI.
- `Ctrl+C` exits the terminal process. It does not cancel the server-side Run.

## Install and upgrade

The standard platform installer invokes `scripts/install_cli.py`. It installs the `hforge` launcher in the selected user/system scope, copies the Python launcher and `cli/tui` as one release unit, and installs the OpenTUI package dependencies in the isolated TUI directory. Bun is required. When Bun is absent and npm is available, the installer installs Bun using npm. For offline installation, preinstall Bun and populate its package cache, then use the platform's controlled offline deployment process.

`--skip-deps` is intended for installer smoke tests and offline staging; it does not make an uninstalled TUI runtime executable.

## Verification boundary

The Python launcher, API contract wiring, installer copy layout and Python regression tests can be validated without Bun. The OpenTUI package must additionally pass `bun install`, `bun run typecheck`, terminal smoke tests and OS-specific PTY tests in connected CI. Until those are run, this release must not be represented as a fully verified native TUI binary release.
