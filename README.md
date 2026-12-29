# HeteroForge — Recursive Self-Improving (RSI) AI Model Factory for Heterogeneous Compute

> HeteroForge is an agent-native AI model factory that turns heterogeneous compute (NVIDIA, Muxi, Ascend, and beyond) into a verifiable, end-to-end model production pipeline — data production, model design, kernel optimization, compilation, profiling, evaluation, and lifecycle management — running on a pluggable agent foundation. Its defining edge is full-loop recursive self-improvement (RSI): every real execution becomes evidence, every piece of evidence becomes a gated improvement, and every improvement makes the next model cycle stronger — the platform that builds models also builds itself, better each run.

---

## Why HeteroForge

Modern AI infrastructure is fragmented: diverse accelerators, toolchains, kernels, and optimization recipes live in silos, and "optimization results" are often plans or simulations presented as hardware success. HeteroForge exists to close that gap.

- **One platform for the whole model-production loop.** From training/test data production and model design to kernel generation, compile, profiler attribution, evaluation, and deployment — all atomic capabilities are first-class, versioned, and composable.
- **Honest evidence, by construction.** The platform keeps three states strictly separate: *capability registered*, *matched/planned*, and *really executed with evidence*. No DAG plan, capability declaration, or model suggestion is ever presented as a completed training, compile, profiler, or benchmark run. Every real result carries verifiable status, artifacts, and execution evidence; anything not probed is explicitly marked unknown.
- **Heterogeneous by design.** Hardware adapters, toolchains, and flag-tree compile backends are modeled as versioned profiles, and the knowledge graph ties engines, operators, model atoms, and hardware backends together — so a capability is only ever proven by execution on the *target* hardware/software stack.
- **Agent-native, not agent-tied.** The interaction layer (terminal TUI and browser Web UI) is built on a pinned DeepSeek Harness runtime, but the model factory is an independent business layer exposed through the Agent Server and MCP. Swap the agent and your capabilities and pipelines stay untouched.
- **A platform that improves itself.** Every executed run feeds a full-loop recursive self-improvement (RSI) pipeline — evidence capture, automatic proposal generation, human-gated adoption, non-blocking policy learning, and cross-model experience distillation — so the factory gets better at its own craft with every real job. See *Full-loop RSI* below.

## What it does (feature highlights)

**Model Atom Library (v1.0.7).** A persistent, database-backed catalogue of model sub-units — MLA, DSA, Lightning Indexer, CSA2, CED, Engram Memory, Hierarchical Sparse Indexer, SWA Bounded Replay, DSpark, Gated DeltaNet, QSA, Gated Residual, N-gram/PLE, KDA, Gated DSA, MiniMax Sparse Attention, and more — each with its own portrait, lineage, state/cache contracts, correctness constraints, tuning dimensions, and explicitly unmeasured performance fields. DeepSeek V2/V3/V3.2/V4/V4.1-Flash, Qwen/Amazon Ergo-era hybrid attention, and Kimi K3.1 lineages are curated separately rather than merged into generic concepts.

**Inference Engine Knowledge Base (v1.0.7).** Engine profiles for vLLM, SGLang, TensorRT-LLM, DeepInfer, LMDeploy, llama.cpp, MLC LLM, and maintenance-mode TGI, with runtime operator records and engine–operator–model-atom–FlagTree hardware relationship graphs. Upstream-documented support is stored separately from local Worker probing and measured performance.

**Safe ingestion, no code execution.** Model snapshots are ingested by pinned-revision config metadata plus AST-only static architecture scans (bounded file size, never imported or executed, weights never downloaded), normalized fingerprinting, and a visible review queue for unknown structures.

**Four production pipelines.** Model training optimization, inference optimization, lightweighting (quantization/pruning/distillation), and heterogeneous migration — each composes atomic capabilities into resumable, observable, verifiable DAGs.

**Two agent entry points, one shared state.** `hforge` launches the DSH native TUI; `hforge web` launches the official DSH Web UI. Both use the same `DSH_HOME` (sessions, model config, credentials) and the same HeteroForge MCP overlay exposing project context, capability matching, and pipeline composition.

### Recent capability waves (v1.0.8 → v1.0.34)

HeteroForge has been expanding the model factory's own intelligence across consecutive waves:

- **Unified portal & native shell (v1.0.8).** An integrated business Web workbench joins the DSH TUI/Web agent surfaces; project/run/pipeline management, algorithm workbench entry, and visualization land in one place.
- **Computational algorithm atoms & joint optimization (v1.0.16).** Nine versioned computational algorithms (five conditional math-equivalent, four approximate-replacement), structural-semantic portraits for Attention/MatMul, five hardware-scheduling execution modes, and a model-structure → computational-algorithm → execution-mode knowledge graph. Joint search is explicit-semantics based, constrained by real project/device/candidate domains, deterministically bounded, and backed by a candidate database with enforcements that forbid generic-RSI bypasses during approximation.
- **Autonomous evolution engine (v1.0.17).** Typed ONNX import, static-semantic subgraph extraction, a built-in Kernel source generator, resumable native plan execution, signed model quality & timing verification, Pareto-frontier selection, knowledge versioning, and an independent TEC (trusted evolution/comparison) bridge.
- **Inference-engine self-synthesis (v1.0.18).** Reuses engine profiles, three-level atoms, inference-optimization campaigns, and TEC to add ten classes of runtime components, capability constraints, engine-config generation with live version checks, token-trace import, a CPU autoregressive scheduler, trusted-device plugin streaming replay, per-request timing recomputation, seven-dimensional Pareto, and promoted-knowledge retrieval.
- **Native conversation workspace (v1.0.19).** A dedicated native chat workspace joins the agent surfaces, bringing project/run context directly into conversation workflows.
- **Inference optimization plugin library (v1.0.20).** An extensible plugin library for inference optimizations, with capability constraints and engine-config generation integrated into the self-synthesis pipeline.
- **Recursive deep computation blocks (v1.0.21).** RSInfer recursive-depth computation blocks for structurally deep models, with gateway protocol support for signed, replay-verifiable runs.
- **Dual-engine inference optimization (v1.0.22).** Dual-engine (RSInfer + gateway) inference optimization on CPU-verifiable paths: metrics import, dual replay, and protocol-level testing — release evidence stays bounded to what was actually executed (492 tests, no live GPU claims).
- **RSI experiment runtime (v1.0.23).** Two-process CPU experiments, device life-cycle adapters, per-process barriers, failure isolation, and read-only-switch preflight for self-improvement runs.
- **Dynamic workload profiling (v1.0.24).** workload_slices profiling with trusted capture entry, window comparison, service portrait views, and dual-engine candidate ranking.
- **Global optimization budget allocator (v1.0.25).** Budget combination/member tables, global candidate allocation, and an approval worker.
- **Unified hardware execution contract (v1.0.26).** Nine contract classes, combined-capability judgment, pre-execution review, and receipt audit for hardware adapters.
- **Signed portal session & embedded console verification (v1.0.27).** 557 tests; built dist and verified the signed portal session across restart, against a real DSH Web and Agent Worker with a local streaming-protocol fixture.
- **RSI resource hub (v1.0.28).** Centralized hub for recursive-self-improvement resources and experiments.
- **Engine synthesis (v1.0.29).** Synthesis pipeline refinements across engine profiles and runtime components.
- **Serving monitor (v1.0.30).** Serving-focused monitoring and observability views.
- **Request lengths (v1.0.31).** Request-length profiling and budget handling for inference workloads.
- **Dense feedback (v1.0.32).** Dense human/measurement feedback capture into the improvement loop.
- **State IR (v1.0.33).** State-level intermediate representation alignment across the model-factory pipeline.
- **Failure atoms (v1.0.34).** Failure-atom modelling with Chromium failure-detail fixtures; 607 tests, SQLite schema upgraded from 1.0.33. No vendor-GPU fault injection or conversation-service validation claimed.

Execution autonomy and evidence boundaries are documented in the English design docs below (Chinese-language internal docs are intentionally excluded from this repository).

## Architecture strengths

- **Agent foundation loosely coupled from the business layer.** The CLI/TUI/Web runtime is pinned to `@deepseek-ai/dsh@0.2.3-alpha.4` via npm overrides plus an explicit `--dsh-bin`; a version mismatch fails loudly instead of silently drifting. The Agent Worker runs a pluggable `AgentBackend` contract (default `deepseek_harness`), and legacy runtimes survive only as explicit opt-in compatibility backends.
- **Kubernetes-style control plane.** Declarative Workflow Definitions, `generation` / `observedGeneration` / Conditions, Reconcile controllers, optimistic concurrency, and immutable WorkflowRun snapshots give resource-lifecycle discipline to AI workloads.
- **Security-first extension model.** External plugins are namespaced, schema-validated, Ed25519-signed, dependency-locked, and allow-listed. Distribution signatures verify source and integrity; the sandbox boundary is explicit (audited, allow-listed plugins only).
- **Fail-closed readiness.** `hforge doctor` checks API readiness, DSH CLI/Node versions, the TUI profile, the MCP patch, and the Web brand bundle; the Web profile's identity takeover is verified by contract before launch. `hforge web` refuses wildcard hosts and requires concrete bind addresses + trusted hosts for any non-loopback exposure.
- **Verifiable, not just fast.** Declared `compatibility` metadata only filters candidates — real evidence on the target stack proves compatibility. Evidence is recorded separately by source (publisher documentation vs. local runtime probing vs. measured performance).

## Full-loop recursive self-improvement (RSI)

HeteroForge treats its own operation as training data. Every executed run — every tool call, model invocation, loop decision, verification gate, and evidence check — can make the platform measurably better at the next run:

1. **Evidence capture (Oversight lane).** Outcomes, failures, and error clusters of every run are recorded as auditable oversight records — the raw material for improvement.
2. **Automatic proposal generation (RSI lane).** A dedicated evidence-to-proposal lane continuously turns recurring evidence into improvement proposals along five dimensions: tool reliability (repeated tool-error clusters), model-routing resilience (timeouts / rate limits / quality failures), loop-progression detection (stagnant runs), verification gating (results promoted without evidence), and evidence-contract completeness (missing provenance, hardware fingerprints, or artifact hashes).
3. **Human-gated deployment.** Proposals are generated automatically but deployed only through an explicit gated review — *the platform proposes, people dispose*. RSI never silently rewrites behavior.
4. **Non-blocking policy learning (UCB).** Difficulty-stratified UCB policy learning refines selection without ever blocking the hot path: runs read one immutable in-process policy snapshot with O(1) selection; human feedback is coalesced in a durable inbox and consumed by a dedicated worker; a stale or missing snapshot falls back to the last known snapshot or baseline — the learner never holds up a run.
5. **Cross-model experience distillation.** Verified skills are distilled into transferable experiences only when they hold across at least three independent cases and two distinct model endpoints — improvements must generalize, not overfit a single stack.
6. **Coevolution lane.** Multi-lane evolution (oversight → RSI → policy → transfer) is coordinated as one system rather than a set of disconnected workers.

The result is a closed improvement loop — *real execution → evidence → proposals → gated adoption → learned policy → better execution* — applied across every atomic capability, production pipeline, and hardware profile the platform manages.

## Platform vision

HeteroForge is heading toward a closed-loop, evidence-grounded *model production ecosystem*:

1. **Complete the agent loop.** As soon as the official Python SDK (currently pinned `deepseek-harness-sdk==0.2.3a3`) publishes a matching release, the Agent Worker runtime syncs and the full TUI/Web → agent → execution → evidence loop ships end-to-end — no fallback shims, no silent degradation.
2. **Hardware acceptance as a first-class artifact.** Plan-driven real-device acceptance campaigns for NVIDIA / Muxi / Ascend SKUs: every claimed optimization carries probe logs, profiler traces, and benchmark artifacts, making "optimized on hardware X" an auditable claim rather than a slide.
3. **An open capability ecosystem.** Versioned atomic-capability domains, signed plugins, and a curated review queue for unknown model architectures — so vendors, toolchain teams, and model teams contribute capabilities the same way, safely.
4. **Enterprise production readiness.** Multi-node HA, OIDC/SSO, centralized rate limiting, a Secret Manager, PITR and object-storage disaster recovery, full multi-tenant isolation, and K8s Helm deployment are on the roadmap, in that spirit of not overstating what ships today.
5. **Knowledge graphs that learn.** The model-atom and engine knowledge bases evolve from curated, cited sources into continuously updated graphs fed by executed workloads — every real run strengthens lineage, operator coverage, and tuning guidance across the fleet.

## Quick start

Requirements: Docker Engine, Docker Compose v2, Python 3.10+, and Node.js `^24.22.3` or `>=26.13.1` (DSH alpha.4).

```bash
scripts/install.sh            # Linux / macOS   (.\scripts\install.ps1 on Windows)
```

- Business Web workbench: `http://127.0.0.1:8080`
- DSH TUI: `hforge` (in your model project directory)
- DSH Web UI: `hforge web` → `http://127.0.0.1:3080`

```bash
hforge doctor                 # readiness for API, DSH CLI, TUI profile, MCP patch
hforge web --no-open          # print the token URL without opening a browser
```

Local development: run the API (`uvicorn app.main:app --port 8080`) **and** the Agent Worker (`python -m app.agent_worker`, with `HETEROFORGE_LLM_*` model-endpoint env in the Worker process), then `scripts/install_cli.py --scope user` and `hforge`.

## Documentation

- `BUILD_STATUS.md` — actual validation executed for this build (build env has no Node 24 / Docker / DSH runtime; browser acceptance must run in the target deployment environment).
- `CHANGELOG.md` — release history.
- English design docs: agent kernel, agent server & execution contracts, atomic capability platform, capability matching & pipelines, DSH TUI, frontend interaction, platform architecture, the control plane, plus v1.0.9+ engineering waves — core evidence (v1.0.9), kernel RSI (v1.0.10/11), trusted evolution (v1.0.12), inference search space (v1.0.13), and the execution/runtime synthesis family (see repository root).

## Security & production boundary

Single-tenant bootstrap-token RBAC (viewer/operator/admin) — not OIDC/SSO and not multi-tenant authorization. Plugin signatures verify source and integrity, not adversarial sandboxing. Audit records are best-effort background writes. No multi-node HA, centralized rate limiting, Secret Manager, PITR, object-storage DR, or Helm chart today — and the platform says so explicitly rather than pretending otherwise.

## License

HeteroForge is released under the **MIT License with additional usage terms** (see [LICENSE](LICENSE)):

- **Personal / non-commercial use:** free of charge, in accordance with the MIT terms.
- **Attribution:** any copy, modification, or redistribution of the code must visibly note that the code is from the HeteroForge project.
- **Commercial use:** permitted under the MIT terms, provided the HeteroForge branding/logo is retained in the product UI or attribution notice.
- **Large commercial deployments:** commercial deployments serving **more than 1,000 people** require prior application and approval from the HeteroForge project.

See also `THIRD_PARTY_NOTICES.md`. Chinese-language internal design documents are intentionally not part of this public repository.
