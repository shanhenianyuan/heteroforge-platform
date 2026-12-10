# HeteroForge v1.0.1 — DSH-native TUI integration

## Objective

ForgeShell is no longer an independent terminal application. The `hforge` command launches the official DeepSeek Harness TUI profile. HeteroForge owns the model-factory domain and exposes its business capabilities to DSH through MCP. There is no OpenTUI/Solid renderer, Bun runtime, or legacy TUI fallback in this release.

## Runtime pairing

- DSH CLI: `@deepseek-ai/dsh@0.2.2-rc.5`
- DSH TUI profile bundle: `@deepseek-harness-tui/dsh-tui@0.20.2`
- pnpm: `11.29.0`
- Node.js: `>=24.9.0`

The TUI package's published getting-started guide specifies Node `>=24.9.0`, pnpm 10+, an interactive TTY, the `dsh-tui` profile, and `dsh --profile dsh-tui` launch. Do not launch it with stdout redirected. The DSH CLI package ships `@deepseek-ai/dsh-mcp-client` as a dependency, so the HeteroForge patch does not need to add a duplicate MCP Client bundle row.

## Startup flow

```text
hforge
  -> read local HeteroForge URL / optional API token / project context
  -> check Agent Server readiness
  -> verify Node + DSH CLI + dsh-tui profile + generated MCP patch
  -> dsh --profile dsh-tui --patch <hforge-mcp-overlay>
  -> DSH native TUI + DSH Agent Loop + DSH session store
  -> @deepseek-ai/dsh-mcp-client
  -> local hforge.mcp_proxy (stdio JSON-RPC)
  -> authenticated HeteroForge Agent Server REST API
  -> model-factory atomic capabilities and four pipeline composition
```

The generated overlay is separate from the user's DSH profile file. It adds only one MCP client entry named `heteroforge`; it does not copy DSH's built-in TUI bundle patch or overwrite user profile configuration. DSH TUI owns message rendering, terminal input, Agent activity and local CLI session persistence. For pnpm 11, the installer handles the official TUI guide's `ERR_PNPM_IGNORED_BUILDS` remediation by adding only the documented `@google/genai: false` and `protobufjs: false` allowBuilds entries, preserving existing workspace settings, then retrying once.

## Business capabilities

The bridge exposes four read/planning tools: `hforge_get_project_context`, `hforge_list_atomic_capabilities`, `hforge_match_atomic_capabilities`, and `hforge_compose_model_factory_pipeline`. The API route uses an allow-list and calls capability services with `load_code=False` so it does not import external plugin code into the API server. Later implementation/execution tools must be added as typed business APIs with real worker evidence; they must not be simulated by this UI bridge.

## Security and state boundaries

- The local bridge writes only JSON-RPC to stdout; diagnostics go to stderr.
- The HeteroForge API token is passed only to the child process environment and is not written to the DSH patch or CLI config file. It authenticates HeteroForge MCP calls; DSH model-provider credentials remain in DSH's own provider/auth store and are not copied from Agent Worker secrets.
- The bridge sends requests to the protected HeteroForge API; it never connects to the platform database.
- HeteroForge API authorization and tool allow-list remain in force.
- HeteroForge project ID is passed per tool call.
- CLI DSH-TUI history is held by the DSH native profile. Desktop sessions are held by HeteroForge Agent Server/Worker. They share business APIs but not transcript persistence in v1.0.1.

## Install / launch

```bash
python scripts/install_cli.py --scope user
hforge doctor
hforge --project-id 1
```

The installer uses pinned package versions and isolated directories. If Node is older than 24.9, DSH TUI will not launch; upgrade Node and rerun the installer. On the first launch, the CLI creates the dedicated `dsh-tui` profile if missing. The profile package is installed with the DSH plugin command.

## Verification boundary

Automated tests cover the HForge MCP bridge protocol, API contracts, launcher behavior and installation staging. They do not simulate a DSH terminal or claim live token streaming. Actual interactive acceptance requires the exact packages installed on a Node 24.9+ host, a real TTY and a configured DSH model route.
