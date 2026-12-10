# HeteroForge v1.0.7 Build & Acceptance Report

## v1.0.7 release scope — model atoms, inference engines and evidence knowledge graph

- Added a database-backed Model Atom Library with canonical atom keys, semantic fingerprints, aliases, model lineage, source provenance, IO/state contracts, correctness constraints, tuning dimensions, Agent guidance and explicitly unmeasured performance dimensions.
- Curated DeepSeek V2/V3/V3.2/V4/V4.1-Flash component lineages. Separate MLA, CSA, HCA, CSA2, CED, mHC, single-pass mHC, Engram Memory, Hierarchical Sparse Indexer, SWA Bounded Replay and DSpark rather than merging unlike mechanisms.
- Added engine profiles for vLLM, SGLang, TensorRT-LLM, DeepInfer, LMDeploy, llama.cpp, MLC LLM and TGI; added runtime operator records and engine/operator bindings sourced from upstream project documentation. TGI is marked maintenance mode.
- Connected model→atom→operator←engine→FlagTree hardware backend relationships in an evidence-bearing graph. Upstream documented hardware support is explicitly distinct from local Worker probing and measured performance.
- Added immutable model snapshot intake using repository ID + commit SHA + config SHA256. Automatic discovery reads config.json and up to eight bounded architecture Python files with AST-only parsing (max 256 KiB/file, 1 MiB total); it never imports/executes remote code or loads weights. Repeated imports are idempotent, including AST enrichment of an existing config-only snapshot; unknown layer types/classes are deduplicated into a visible review queue.
- Added REST, Agent Kernel and shared DSH Web/TUI MCP entrypoints, plus Model Atom Library, Inference Engine Library, operator inventory, graph and path-analysis views. Hardware choices are dynamically loaded from the complete FlagTree backend profile list.
- Extended the reviewed atom and model catalog with Qwen3.8/Qwen4 hybrid GDN+QSA+Gated Residual+N-gram/PLE, Kimi K3.1 KDA+Gated DSA, MiniMax M3.1 MSA+DSpark and Amazon Ergo model atoms; retained model-specific lineages and source/license references. Qwen4's parameter-card vs launch-post rounding difference is explicitly recorded in `parameter_source_variance`.
- Added model-specific serving-path links separately from engine-wide operator support. Amazon Ergo is marked as requiring its dedicated vLLM day-zero recipe image; no SGLang path is asserted for Ergo.
- Parser normalizes PascalCase/camelCase layer names and differentiates vendor-specific sparse-attention atoms; the tests cover these boundaries.
- Added pinned-revision architecture-source scanning for `modeling_*.py` / `configuration_*.py`, AST-only class symbol extraction, class-to-atom matching and review candidates for unknown architecture classes. Scan file paths, byte limits, source URLs and SHA256 evidence are retained in the model snapshot.

## Validation completed in this build environment

- Full repository regression: **258 passed** (`PYTHONPATH="$PWD:$PWD/backend:$PWD/cli" pytest -q`, 16.36s). This includes dynamic revision intake, AST-only remote source scanning, incremental snapshot enrichment, candidate review/dedup, MCP tool registration, and knowledge-path tests.
- Python compilation: passed (`python -m compileall -q cli scripts backend tests`).
- CLI distribution: wheel built successfully: `heteroforge_shell-1.0.7-py3-none-any.whl`, SHA-256 `9eea3ac3fd4f79296951077253acba78e6b443e8e1024acb4db24e4eb6d460f4`; installed with `pip --no-deps --target` and `import hforge` smoke-tested successfully. The wheel contains no bytecode/cache files.
- Frontend source syntax: passed with the installed TypeScript parser for `frontend/src/App.jsx` and `frontend/src/api.js`.
- Frontend production build: not completed; `frontend/node_modules` is not present in the offline build environment (`vite` unavailable). Syntax parsing is not reported as a production bundle build.
- Release ZIP: freshly extracted archive passed **258 tests** (`258 passed, 1 SQLite datetime-adapter deprecation warning`, 17.17s); archive root, ZIP integrity and exclusion of runtime data, `.env`, caches, bytecode and `node_modules` were checked.

## Production acceptance boundary

- The curated atom/engine/operator catalog records upstream architecture and documentation evidence. It does not claim local engine installation or accelerator execution.
- Model intake fetches `config.json` from an immutable public Hugging Face commit and optionally scans up to 8 bounded architecture Python files with Python AST only. It never imports/executes remote code, enables `trust_remote_code`, downloads/loads weights or attests caller-provided checksums. Unknown `layer_types` and architecture classes enter human review; custom semantics not expressed by config/class symbols still require implementation-specific parsing or human review.
- No local performance values are seeded. Engine/device compatibility and benchmark evidence remain unknown until an isolated Worker probes exact package/driver/compiler/device revisions and returns signed evidence.
- No NVIDIA or FlagTree-supported accelerator device is available in this build environment. Device probe, vendor SDK compilation, real Kernel execution, Profiler capture, Autotune measurement, serving launch and engine-vs-engine performance regression have not been claimed as passed.
- Production frontend bundle and each target runtime's actual acceptance still require the locked frontend dependencies and pinned vendor runtime stack in the deployment environment.

---

# HeteroForge v1.0.6 Build & Acceptance Report

## v1.0.6 release scope — cross-model / cross-compiler / cross-hardware business layer

- Added evidence-aware capability profiles for all 20 FlagTree hardware backend targets, with NVIDIA TileIR tracked separately as a compiler target variant and CPU split into ARM64 / x86_64 target variants.
- Added curated model-discovery profiles for DeepSeek-V4 Pro / Flash / V4.1-Flash, Qwen4-35B-A3B, GLM-5.3, Kimi K3.1 Pro, MiniMax M3.1 Flash and Mistral Large 4; hosted API availability is tracked separately from downloadable model weights.
- Added dynamic model artifact inspection from caller-supplied config, tokenizer and weight manifests, plus versioned unified Model IR for explicit graph topology, data types, precision constraints and dynamic control flow.
- Added Agent-callable hardware/model profile search and detail, model artifact inspection, compatibility evaluation, L1/L2/L3 Kernel strategy, validation-gate and Worker validation-plan tools to Agent Kernel and shared DSH Web/TUI MCP.
- Added Worker-attested hardware profile enrichment. Device facts are accepted only after a completed real `probe_device` operation and valid Ed25519 Worker Attestation. SKU facts and benchmark metrics remain unknown until evidenced.
- Added a dependency-ordered, plan-only Hardware Worker validation sequence: compile → real execution/correctness → profiler → correctness-first autotune → performance regression. It does not dispatch or claim hardware execution by itself.
- Added a business workbench page for profiles, compatibility screening, Kernel level recommendation and model artifact inspection.
- Added strict backend / hardware / project scope checks so inventory evidence cannot be attached to the wrong compiler backend or project.

## Validation completed in this build environment

- Python compilation: passed (`python -m compileall -q backend cli scripts tests`).
- CLI distribution: wheel built successfully (`heteroforge_shell-1.0.6-py3-none-any.whl`, SHA-256 `146623b638f81a4f7230682420776c0d425a07a4a010143d24609945491275bc`).
- Targeted profile, REST API, MCP bridge and Agent Kernel coverage is included in the full repository run.
- Full repository test suite after the dynamic model-profile compatibility-chain regression was added: **251 passed, 1 warning** from the freshly extracted release archive (`PYTHONPATH="$PWD:$PWD/backend:$PWD/cli" pytest -q`, 15.64s in final archive verification; warning is Python sqlite3 datetime-adapter deprecation).
- Frontend source syntax: passed using the installed TypeScript parser for `frontend/src/App.jsx` and `frontend/src/api.js`, from the freshly extracted release archive. Frontend production build: not run successfully; the source checkout has no `frontend/node_modules`, so `npm run build` stops with `vite: not found`. Release ZIP integrity and extraction checks passed; the archive excludes runtime database/data, `.env`, cache and `node_modules`. No dependency installation was attempted in this offline build environment.

## Not run / production acceptance boundary

- No NVIDIA or FlagTree-supported accelerator device is available in this build environment. Device probe, vendor SDK compilation, real Kernel execution, device Profiler capture, Autotune measurement and performance regression have not been claimed as passed.
- FlagTree backend documentation is a compiler target inventory, not a claim that HeteroForge has a working vendor adapter for every listed accelerator. Actual execution remains gated by installed vendor SDK, isolated Worker, adapter capabilities, allow-list and Attestation.
- Curated model profiles are discovery metadata. Dynamic inspection consumes the exact config/tokenizer/weight-manifest information passed by the caller; it does not download model weights, verify Hub state or recalculate declared SHA256 values.
- A live production release still requires running the frontend build with locked dependencies and executing the validation pipeline on each target hardware/software stack.

---


## v1.0.5 release scope — Web model-facing identity ownership

- Fixed the v1.0.4 precedence defect: the former identity was only in global `personaPrefix`, which precedes first-party Web instructions and could be overridden in the final assembled prompt.
- The Web Host Bundle now injects the `systemPrompt` service and registers the independent `heteroforge:product-identity` section at order 20000, after the known DSH Web Surface and deployment suffix positions.
- The section uses a unique name, avoiding collision with scoped `@deepseek-ai/dsh-persona` registrations that may shadow the deployment-owned `deployment:persona-suffix` section.
- The shared overlay removes `personaPrefix` and provides a short `personaSuffix` fallback. The Web-specific Host section is the authoritative identity source for the official Web Profile.
- Brand bundle version is 1.0.5. The managed installer removes/re-adds stale v1.0.4 packages, and Web readiness fails closed when the installed Host plugin is missing the prompt injection contract.

## Validation completed in this build environment

- Python full regression suite: **232 passed** (`PYTHONPATH="$PWD:$PWD/backend:$PWD/cli" pytest -q`).
- Targeted DSH install/Web identity and CLI/API smoke suite: **53 passed, 1 warning**.
- Python compilation: passed (`python -m compileall -q backend cli scripts tests`).
- CLI distribution: wheel built successfully (`heteroforge_shell-1.0.6-py3-none-any.whl`, SHA-256 `146623b638f81a4f7230682420776c0d425a07a4a010143d24609945491275bc`).
- Node syntax checks: passed for `plugins/dsh-heteroforge-brand/index.js` and `client.js`.
- Host plugin contract: Node executed the actual ES module `apply()` method against a stub Cordis context and verified `systemPrompt` injection, `heteroforge:product-identity`, order `20000`, identity wording and Web index hook.
- CLI wheel: built successfully (`heteroforge_shell-1.0.5-py3-none-any.whl`, SHA-256 `2718abedbdb9f0debdd7afcfaec756164d1c8085fe137790dfec15bc70556a15`).
- The Host plugin contract test is stronger than a text-only marker test, but it is not a live DSH runtime test and does not prove that a specific user's active Web process loaded the new bundle.

## Not run / production acceptance boundary

- This environment runs Node.js `22.16.0`, below DSH alpha.4 requirements (`^24.22.3` or `>=26.13.1`), and cannot access the user's `localhost:7864` process, its `DSH_HOME`, browser session or configured model credentials.
- Actual DSH alpha.4 Web process boot, model request capture and live “你好 / 你是谁” responses remain target-host acceptance items. Do not report them as passed until verified against the user's running DSH process.
- The default HeteroForge `hforge web` port is `127.0.0.1:3080`; any other port (including 7864) must be checked to ensure it belongs to the HeteroForge-managed Web Profile and intended `DSH_HOME`.


## Release scope

- Pinned official DSH CLI/Node runtime to `@deepseek-ai/dsh@0.2.3-alpha.4`; no npm `latest` or `next` tags are used.
- Replaced the incompatible previous TUI plugin (`@deepseek-harness-tui/dsh-tui@0.20.2`) with `@gblelis/dsh-tui@0.2.2`. Its declared engine range includes DSH `0.2.3-alpha.4`.
- The TUI launcher is invoked with an explicit `--dsh-bin` pointing to the private alpha.4 `lib/bin.js`. The npm runtime manifest overrides TUI's older transitive DSH dependency to alpha.4 and the installer verifies both package manifests after installation.
- `hforge` launches the DSH-native TUI. `hforge web` launches the official DSH `web` Profile supplied by the same alpha.4 CLI runtime, defaulting to `127.0.0.1:3080`.
- TUI and Web UI use the same `DSH_HOME`, profile directory, model configuration, credentials and session store. Both load the same HeteroForge MCP overlay and therefore reach the same HeteroForge project context, capability matching and four-pipeline composition tools.
- HeteroForge's own model-factory business frontend remains separate at `127.0.0.1:8080`.
- The Agent Worker currently uses official Python SDK/runtime `0.2.3a3`, because the official PyPI Python distribution matching Node CLI alpha.4 was not published at the release cut. This distinction is documented and is not presented as alpha.4.
- No OpenCode/OpenTUI/Solid TUI implementation remains in the active CLI path. HeteroForge does not build a parallel terminal/web chat UI.

## Validation completed in this build environment

- Python full regression suite: **224 passed** (`PYTHONPATH=.:backend:cli python -m pytest -q`).
- Python compile check: passed (`python -m compileall -q backend cli scripts tests`).
- CLI launcher wheel: built successfully with `pip wheel --no-deps --no-build-isolation` (`heteroforge_shell-1.0.2-py3-none-any.whl`).
- Shell syntax: passed (`bash -n scripts/install.sh scripts/doctor.sh`).
- Compose YAML: all four files parsed successfully (`docker-compose.yml`, `docker-compose.nvidia.yml`, `docker-compose.muxi.yml`, `docker-compose.ascend.yml`).
- User-scope offline staging test: passed; generated the current HeteroForge CLI launcher and confirmed it reports DSH/TUI as unavailable rather than pretending dependencies are installed. This is intentionally only a staging test, not a DSH runtime installation.
- DSH dependency pins, npm override, alpha.4 Node SemVer range, profile installer command construction, TUI stamp/package validation, Web profile config validation, shared `DSH_HOME`, API bridge contract and launcher command construction are covered by tests.

## Not run / production acceptance boundary

- The build environment has Node.js `22.16.0`, below DSH alpha.4's declared range `^24.22.3 || >=26.13.1`; `pnpm` and Docker are unavailable. Network package installation is not available in this environment. Therefore the actual DSH alpha.4 npm dependency tree, DSH TUI profile boot, Web server boot, TUI PTY input/rendering, live model streaming, and browser UI interaction have **not** been executed here.
- The Python SDK Worker remains on its separately published official `0.2.3a3` wheel and has not been upgraded to alpha.4. Do not describe the entire heterogeneous distribution (npm + PyPI) as one identical version.
- Real NVIDIA/MetaX/Ascend compilation, kernel execution and profiler capture are not claimed.

## Target-host acceptance

Use Node.js `^24.22.3` or `>=26.13.1`, npm, network access to the package registry, Docker Engine/Compose v2, configured model credentials and an interactive terminal:

```bash
node --version
python3 scripts/install_cli.py --scope user
hforge doctor

# DSH TUI
cd /path/to/model-project
hforge

# In a second terminal, start DSH Web UI
hforge web --no-open
```

Acceptance must verify: (1) the active DSH version is exactly `0.2.3-alpha.4`; (2) TUI input and streamed model output work; (3) DSH tool events render; (4) HeteroForge MCP project-context and pipeline tools return real API data; (5) Web UI login/chat works; (6) a conversation created by TUI is visible/resumable in Web, and vice versa, under the same `DSH_HOME`; (7) model route and credentials are shared; (8) the DSH Web service is bound only to the requested concrete IP/port and its tokenized URL is protected.
