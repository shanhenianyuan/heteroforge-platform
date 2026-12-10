# HeteroForge v1.0.7

HeteroForge is an intelligent AI model factory for heterogeneous compute environments. The **agent foundation is loosely coupled from the model-factory business layer**: the current DSH CLI runtime is pinned to `@deepseek-ai/dsh@0.2.3-alpha.4`, the terminal entry uses the DSH TUI compatible with that version, and browser interaction uses the official DSH Web UI of the same runtime. TUI and Web UI share one `DSH_HOME`, including DSH sessions, model settings, and credentials.

The model factory is the core of the platform and does not depend on DSH internals. Atomic capabilities — training/test data production, model design, kernel generation and optimization, compilation, profiler attribution, evaluation, run monitoring/tracing, model/compute/data management, optimization-strategy management, and framework/toolchain management — are exposed through the HeteroForge Agent Server and MCP. On top of them, four production pipelines are composed: model training optimization, model inference optimization, model lightweighting, and heterogeneous architecture migration. Swapping the agent does not require rewriting these business capabilities or pipelines.

> **v1.0.7 business-layer upgrade:** building on cross-model/cross-hardware profiling and a unified Model IR, this release adds a persistent **model-atom library** and an **inference-engine knowledge base**. The model-atom library establishes independent portraits, model lineage, state contracts, constraints, and tuning dimensions for model sub-units such as MLA, DSA, Lightning Indexer, CSA, HCA, mHC, CSA2, CED, Engram, hierarchical sparse index, SWA Bounded Replay, DSpark, Gated DeltaNet, QSA, Gated Residual, N-gram/PLE, KDA, Gated DSA, and MiniMax Sparse Attention. New models are parsed via fixed-revision config metadata plus a restricted Python AST static architecture scan and normalized fingerprinting for deduplication; unknown structures enter a candidate review queue. No remote code is executed and no weights are downloaded. The inference-engine knowledge base covers vLLM, SGLang, TensorRT-LLM, DeepInfer, LMDeploy, llama.cpp, MLC LLM, and maintenance-mode TGI, and builds a engine–operator–model-atom–FlagTree hardware relationship graph. Upstream capabilities, device measurements, installation state, and performance evidence are recorded separately; anything not probed or measured is explicitly marked unknown. This version only admits verifiable real model and architecture sources into the model catalogue. **v1.0.6** added FlagTree's full 20 compile-backend capability portraits, the unified Model IR, L1/L2/L3 kernel generation strategy, and a real-hardware validation plan. **v1.0.5** completed the DSH Web Host system-prompt identity takeover fix. The DSH Web UI listens on `127.0.0.1:3080` by default; the HeteroForge business Web workbench remains on `127.0.0.1:8080`.

**DSH version boundary:** the DSH CLI/TUI/Web interaction runtime is pinned to alpha.4. The Agent Worker currently uses the official PyPI `deepseek-harness-sdk==0.2.3a3`, because an official Python SDK/runtime wheel for alpha.4 had not been published at release time; it is a separate Python distribution and must not be called alpha.4. The Worker runtime will be synced once the matching official SDK version is published.

## 1. Capability structure

- **Control plane:** declarative Workflow Definitions, `generation`, `resourceVersion`, `observedGeneration`, Conditions, Reconcile controllers, graceful deletion, and immutable WorkflowRun snapshots (Kubernetes-style resource lifecycle).
- **Agent foundation:** runtime is provided by a pluggable Agent Backend; the CLI/TUI/Web interaction runtime is pinned to DSH 0.2.3-alpha.4; the Desktop Agent Worker uses the separately published official Python SDK 0.2.3a3. HeteroForge keeps Agent Server session/Run/event persistence and model-factory domain tool contracts; the legacy self-hosted runtime is only an explicitly opt-in compatibility backend.
- **AI atomic capability layer:** data production, model design, kernel generation and optimization, compilation, profiler attribution, correctness/performance evaluation, run monitoring, model/compute/data management, optimization-strategy management, and training/inference framework and toolchain management.
- **Four model production pipelines:** training optimization, inference optimization, lightweighting (quantization/pruning/distillation), and heterogeneous migration. Pipelines compose atomic capabilities into resumable, observable, verifiable DAGs.
- **Extension mechanism:** a unified atomic-capability catalog with versioned contracts; external plugins use namespacing, JSON Schema, Ed25519 distribution signatures, file-digest and dependency-lock validation, and an explicit allow-list; hardware SDKs are carried by dedicated Hardware Worker adapters.
- **Interaction:** both client entry points use DSH — `hforge` launches the DSH native TUI, `hforge web` launches the official DSH Web Profile. TUI and Web share one `DSH_HOME` (sessions and credentials); HeteroForge business state and capabilities are still served by the Agent Server.

## 2. Atomic capability discovery and pipeline composition

- `POST /api/agent/capabilities/match` — match candidate capabilities by task type, hardware vendor/model, framework and version, compiler/runtime version, and evidence type.
- `GET /api/agent/capabilities/pipelines` — list the four pipelines and their stage definitions.
- `POST /api/agent/capabilities/pipelines/{pipeline_id}/compose` — produce a dependency-ordered pipeline DAG with candidate plugins, alternatives, evidence requirements, and unbound stages.
- Plugin manifest `compatibility` may declare `vendors`, `hardware_models`, `frameworks`, `versions`, `task_types`, and `evidence_types`. Declarations are for filtering only; only real execution evidence on the target hardware/software stack proves compatibility.

Design docs: `docs-capability-matching-pipelines-v0.9.4.md`, `docs-atomic-capability-platform-v0.9.3.md` (earlier OpenTUI/ForgeShell documents are kept as historical records and are not part of the current v1.0.7 interaction implementation).

## 3. Install and start

### Linux / macOS

Requirements: Docker Engine, Docker Compose v2, Python 3.10+, OpenSSL, curl, npm, and Node.js `^24.22.3` or `>=26.13.1` (DSH alpha.4 TUI/Web requirement).

```bash
scripts/install.sh
```

The script generates a unique database password, `admin/operator/viewer` tokens, and audit salt, writes them into a permission-restricted `.env`, and binds `127.0.0.1:8080` by default. A public domain can be configured at install time to enable Caddy HTTPS; public use requires DNS and 80/443 inbound setup first.

### Windows

Requirements: Docker Desktop, Python 3.10+, PowerShell 5.1+, npm, and Node.js `^24.22.3` or `>=26.13.1`.

```powershell
.\scripts\install.ps1
```

### Upgrade

```bash
# Linux / macOS
scripts/upgrade.sh

# Windows PowerShell
.\scripts\upgrade.ps1
```

The upgrade flow fills missing config, checks PostgreSQL, backs up the database and application data, rotates weak legacy database passwords when needed, runs standalone schema migrations, updates services, and waits for readiness. Do not skip the backup; do not delete data volumes when an upgrade fails.

## 4. Agent entry points: DSH native TUI and Web UI

### Terminal (DSH TUI)

After deployment, in your target model project directory:

```bash
hforge
```

The `hforge` launcher drives the `@gblelis/dsh-tui@0.2.2` native terminal frontend and explicitly binds the `@deepseek-ai/dsh@0.2.3-alpha.4` `lib/bin.js` via `--dsh-bin`. This is deliberate: the TUI npm package declares an older DSH dependency, so HeteroForge must not let it resolve its own runtime. The installer pins the whole dependency tree to alpha.4 with npm `overrides`; at launch the alpha.4 path is again explicit. If the runtime version mismatches, launch fails rather than silently falling back.

### Browser (DSH Web UI)

```bash
hforge web                    # default http://127.0.0.1:3080, opens browser
hforge web --no-open          # prints the token URL instead of opening a browser
hforge web --host 127.0.0.1 --port 3081
```

This starts the official `web` Profile of the same alpha.4 runtime: model configuration, session history, agent chat, and tool activity. It binds loopback by default; `--host` must be a concrete IPv4/IPv6 address (`0.0.0.0` and hostnames are rejected). Remote access should go through a trusted reverse proxy, trusted hosts, and HTTPS — never expose the Web port directly to an untrusted network.

### Shared model-factory business capabilities

Both TUI and Web load the HeteroForge MCP client through the same DSH `--patch`. The MCP stdio proxy forwards requests to the HeteroForge Agent Server, exposing project context, the atomic capability catalogue, capability matching, and the four pipeline composers. Real execution (training, kernel generation, compile, profiler, evaluation) is provided by HeteroForge business services and Workers — never faked by the UI or DSH.

### Versions and shared session state

- DSH CLI runtime: `@deepseek-ai/dsh@0.2.3-alpha.4`
- DSH TUI: `@gblelis/dsh-tui@0.2.2` (compatible declaration `^0.2.3-alpha.2`, pinned via `--dsh-bin`)
- pnpm: `11.28.5`
- Node.js: `^24.22.3` or `>=26.13.1` (alpha.4 engines)

TUI and Web use the same `DSH_HOME`: sessions live in `$DSH_HOME/sessions`, and model config/credentials are shared. The HeteroForge MCP overlay is generated by the installer for both entry points. Note: the HeteroForge business Web workbench (projects, resources, pipelines) runs at `http://127.0.0.1:8080`; `hforge web` is the DSH agent chat Web UI (default `http://127.0.0.1:3080`). They are different surfaces.

Common usage:

```bash
hforge                         # DSH TUI
hforge web                     # DSH Web UI
hforge --url https://host      # point at a HeteroForge API
hforge --project-id 42         # set the model-factory project context
hforge --resume                # continue the most recent DSH TUI session
hforge doctor                  # check DSH TUI and Web Profile readiness
hforge config                  # show connection config and DSH runtime versions
HFORGE_TOKEN=... hforge        # supply the HeteroForge API token via env
```

## 5. Local development

Requirements: Python 3.11+, Node.js `^24.22.3` or `>=26.13.1`, npm. The Agent API and the Agent Worker are two separate processes; **starting only Uvicorn will not execute Agent Runs**. Start at least both backend processes, then the DSH TUI (`hforge`) or Web UI (`hforge web`):

```bash
# Terminal 1: prepare the database and start the API
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt -r backend/requirements-dev.txt
# For a local Agent Worker on a supported platform, install the pinned DSH runtime:
pip install --no-deps -r backend/agent-requirements.txt
PYTHONPATH=backend python -m app.migrate
PYTHONPATH=backend uvicorn app.main:app --host 127.0.0.1 --port 8080

# Terminal 2: start the single agent execution worker (required)
. .venv/bin/activate
PYTHONPATH=backend python -m app.agent_worker

# Terminal 3: with Node.js ^24.22.3 or >=26.13.1 and npm, install the DSH CLI/TUI/Web profile
python scripts/install_cli.py --scope user
# In your target project directory:
hforge --url http://127.0.0.1:8080 --project-id 1
```

For model-driven reasoning, the reachable model endpoint must be configured in the **Agent Worker process environment**, not only the API or ForgeShell process. The DeepSeek Harness SDK requires Pydantic 2.12+; `backend/requirements.txt` pins a compatible version:

```bash
export HETEROFORGE_LLM_PROVIDER=openai_compatible
export HETEROFORGE_LLM_BASE_URL=https://your-model-endpoint/v1
export HETEROFORGE_LLM_MODEL=your-model-name
export HETEROFORGE_LLM_API_KEY=your-api-key
export HETEROFORGE_AGENT_BACKEND=deepseek_harness
PYTHONPATH=backend python -m app.agent_worker
```

DeepSeek Harness is the default Agent runtime. When no model endpoint, SDK, or native runtime is available, the Agent Worker reports unavailable and `/turn` returns an explicit error; it never falls back to `rule_based_fallback` or the legacy HForge runtime. When using project-level model endpoints, make sure the session is bound to that project and the Worker container environment carries the secret variables referenced by the endpoint.

**Pluggable agent backends:** install a Python package implementing the `AgentBackend` contract in the Worker environment and register it via entry point:

```toml
[project.entry-points."heteroforge.agent_backends"]
my_agent = "my_agent_adapter:Backend"
```

The adapter must provide `backend_id = "my_agent"`, `health() -> dict`, and `run_turn(request: AgentTurnRequest, emit_event) -> AgentTurnResult`. `AgentTurnRequest` is an ORM-free DTO; adapters emit events via `emit_event({...})` and return `AgentTurnResult` without touching the HeteroForge database. The Agent Server persists messages, events, session state, and Run results. Then set `HETEROFORGE_AGENT_BACKEND=my_agent` and rebuild the Agent Worker. Client and Agent Server session contracts plus the four model-factory pipelines need no changes. See `docs-deepseek-harness-v1.0.0.md` — note that this document is Chinese; an English summary is available in this README and in `BUILD_STATUS.md`.

Development uses SQLite by default; production Compose uses PostgreSQL with an independent `migrate` service (API/Worker never auto-DDL). `hforge doctor` checks API readiness, DSH CLI, Node, the dsh-TUI profile, and the MCP patch; Agent Worker heartbeat and model availability are reported by the desktop Agent Server status surface.

## 6. Desktop client and signed updates

The desktop client is built on Tauri 2:

```bash
npm install --prefix frontend
npm install --prefix desktop
npm --prefix desktop run dev
```

Production desktop releases configure `TAURI_UPDATER_PUBLIC_KEY`, `TAURI_SIGNING_PRIVATE_KEY`, and optional `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` in CI. The updater endpoint must be HTTPS. Private keys must stay only in CI Secrets — never in the repository, images, or installers. The GitHub Release workflow uses `tauri-apps/tauri-action@v1` to build multi-platform installers, signed artifacts, and `latest.json`. Windows/macOS code-signing certificates and Tauri updater signing keys are two different trust mechanisms. See `desktop/README.md` for details.

## 7. Agent-first interaction

The platform has two global interaction entry points:

- **Desktop → Agent Workspace:** describe R&D goals in natural language; the platform attaches the current project context and plans expert collaboration, tools, workflows, and validation steps. Human input is only requested for approvals, risk decisions, or required input.
- **Agent Shell:** a safe platform terminal for CLI-oriented users, supporting `/help`, `/status`, `/projects`, `/project <id>`, `/runs`, `/new`, `/clear`, `/desktop`, `/control`. Other natural language goes to the SuperAgent. The Shell does not execute unauthorized arbitrary host commands.
- **Desktop → Control Center:** governance pages grouped by orchestration, model factory, resource assets, agent governance, and automation extensions, with search.

Shortcuts: Ctrl/Cmd+K returns to Agent Workspace, Ctrl/Cmd+J opens the Agent Shell; the terminal supports up/down history, Tab completion, and Ctrl/Cmd+L to clear.

## 8. Security and production boundaries

Current production auth is single-tenant bootstrap-token RBAC (viewer/operator/admin) — not OIDC/SSO and not organization/project multi-tenant authorization. Plugin signature validation verifies distribution source and integrity but is not an adversarial sandbox; only reviewed, allow-listed trusted plugins may run. API audit records are best-effort post-response background writes, not a compliance-grade audit Outbox.

Not provided today: multi-node HA, centralized rate limiting, a Secret Manager, PITR, object-storage disaster recovery, OIDC/SSO, full multi-tenant isolation, or K8s Helm deployment. NVIDIA / Muxi / Ascend real runtimes, numerical correctness, profiling, performance baselines, and quantization/pruning/distillation require trusted plugins for the target SKU, driver, and SDK, and must be accepted on real devices. Without real execution evidence, the platform never marks planned or simulated results as real hardware optimization success.

## 9. Automated validation

This release ships Python unit/integration tests, Workflow-controller and plugin-signature tests, installer/upgrade script tests, frontend syntax checks, and static Compose/config validation. See `BUILD_STATUS.md` for the actual executed results for this build. Container builds, native desktop packaging, real-GPU runs, and production mixed-load stress tests must be executed in the target deployment environment.

## 10. Documentation index (English)

- `docs-agent-kernel-v0.7.1.md` — agent kernel architecture baseline
- `docs-agent-server-v0.9.1.md` / `docs-agent-server-v0.9.2.md` — unified Agent Server and execution contracts
- `docs-agent-execution-forgeshell-v0.9.8.md` / `docs-agent-execution-forgeshell-v0.9.9.md` — ForgeShell execution paths
- `docs-atomic-capability-platform-v0.9.3.md` — atomic capability platform and external plugin development
- `docs-capability-matching-pipelines-v0.9.4.md` — capability matching and four-pipeline composition
- `docs-dsh-tui-v1.0.1.md` — DSH TUI integration
- `docs-forgeshell-v0.9.x.md` — ForgeShell message/tool/Diff interaction (historical)
- `docs-frontend-interaction-v0.8.0.md` — Agent-first frontend interaction architecture
- `docs-platform-architecture-v0.7.1.md` — platform architecture overview
- `docs-platform-control-plane-v0.7.9.md` — Kubernetes-style control plane and resource lifecycle

Chinese-language internal design documents are intentionally not part of this repository.
