# HeteroForge v0.7.1 — Native Agent Foundation + Intelligent Model Factory

> This release is an incremental continuation of v0.7.0. HeteroForge retains its own Agent Kernel and domain control plane. Public systems such as Codex, Claude Code, OpenHands and SWE-agent are engineering references for selected capabilities; they are not substituted as the platform runtime.

## 1. Product direction: three coupled engineering lines

HeteroForge is organized around three mutually reinforcing lines:

1. **Native Agent Foundation** — a model-independent runtime for goal handling, planning, tool execution, state/checkpoint, memory, context compaction, security, coding harness, specialist delegation and observability.
2. **Model Factory Domain** — hardware- and model-aware engineering workflows for source understanding, compatibility, kernel development, correctness, profiling, inference optimization, unified model lightening and deployment verification.
3. **Platform–Model Co-evolution** — project-level model federation, capability evidence, task routing, run feedback, experience reuse and evaluation. Model choice changes the probability/cost of solving a task, but it does not define the platform's acceptance criteria or privileged actions.

```mermaid
flowchart TB
  U[User / Project Task] --> K[HeteroForge Native Agent Kernel]
  subgraph F[Line 1 · Agent Foundation]
    K --> L[Goal & Plan]
    L --> LP[Bounded Agent Loop]
    LP --> T[Typed Tool Registry + Hooks + Policy]
    LP <--> C[Context Manager]
    LP <--> M[Working / Episodic / Semantic / Procedural Memory]
    LP --> CP[Checkpoint & Recovery]
    LP --> O[Flight Recorder: Events / Spans / Metrics]
    W[Code Engineering Harness: Workspace / Diff / Approval / Validation]
    T <--> W
  end
  subgraph D[Line 2 · Model Factory Domain]
    T --> P[Engineering DAG Planner]
    P --> S[Source & Compatibility Analysis]
    P --> H[Hardware / SDK Fingerprint]
    P --> G[Kernel & Operator Engineering]
    P --> V[Correctness / Profiler / Benchmark]
    P --> Q[Unified Model Lightening]
    P --> I[Inference & Deployment Validation]
    S --> V
    H --> G
    G --> V
    V --> Q
    Q --> I
  end
  subgraph E[Line 3 · Platform–Model Co-evolution]
    R[Project Model Pool] --> MR[Evidence-aware Model Router]
    MR --> LP
    LP --> FB[Run Quality Feedback]
    FB --> MR
    O --> EV[Evaluation & Experience Curator]
    V --> EV
    EV --> M
    EV --> KB[Versioned Skills / Vendor Knowledge]
    KB --> P
  end
```

## 2. Line 1 — Native Agent Foundation

### 2.1 Keep the Kernel as the control plane

The platform owns the following contracts and state:

- Run/session lifecycle, Agent Loop phases, checkpoint and retry semantics.
- Typed tool registry, strict argument validation, project scope, policy hooks and approval state transitions.
- Memory schema, provenance, retrieval, candidate governance, promotion, supersession, expiry and forgetting.
- Context budget, compacted summary chain, source digests and preservation of immutable message/tool evidence.
- Specialist council and task-to-DAG orchestration.
- Event/span persistence, model/Tool timing and run feedback.

No external harness can mutate platform policy, database state or vendor execution permissions. An external coding harness, where integrated in a future adapter, would be an optional execution backend with the same HeteroForge authorization and evidence contract.

### 2.2 Absorb coding-agent engineering patterns as internal modules

| Public engineering pattern | HeteroForge internal module | Intended benefit | Boundary retained |
|---|---|---|---|
| Codex-style thread/run and tool-oriented coding harness | Run/checkpoint + dedicated workspace tools | Multi-step coding work, replay and reviewable changes | Native loop owns policy, approvals and persistence |
| Claude Code-style Skills progressive disclosure | Skill Registry | Discover by metadata, load relevant skill only when needed | Skills are trusted packaged content; model cannot create executable hooks |
| Claude Code-style hooks and permission tiers | Typed HookBus + Tool Policy | Preflight controls, resource limits and fail-closed checks | Only trusted server code registers hooks |
| Subagents with independent context | Specialist Council | Parallel focused review without polluting principal context | Specialists are read-only and have bounded context/tool access |
| SWE-agent/OpenHands structured workspace interfaces | Disposable workspace + bounded file operations | Safer code navigation/editing than generic shell access | No arbitrary shell; no host execution fallback |
| Durable graph-agent execution patterns | SQL checkpoint + Worker retry | Recover from worker interruption at tool-result boundaries | External side effects still require idempotency and their own audit |

### 2.3 Coding Harness lifecycle

```text
Uploaded source package (immutable)
  -> validate project and source digest
  -> create hash-pinned disposable workspace
  -> discover / read safe text files
  -> create multi-file change set (1..20 files)
  -> produce complete Diff and before/after SHA256
  -> one approval for entire set
  -> verify all before-hashes before writing any file
  -> replace files in disposable workspace, with rollback on write failure
  -> request fixed validation profile after approval
  -> export safe workspace ZIP + manifest
```

The original uploaded source is never changed. Export returns the disposable copy; it does not commit Git. Workspace and sandbox are opt-in. Export excludes environment files, credentials, private keys, cloud/SSH/Kubernetes credential directories, model weights, Git metadata, virtual environments, unsupported binary files and development artifacts. Recognized inline tokens are redacted and the manifest stores original/exported hashes. Pattern-based secret detection is incomplete and the export must be reviewed. The archive is limited to 100 MB of source bytes.

The validation executor accepts only named profiles (`python_ast`, `pytest`, `unittest`). The intended container has no network, read-only root filesystem, dropped capabilities, no-new-privileges, resource/pid limits and a non-root user. If Docker is unavailable or the image is not configured, the Worker reports the task as not executed; it never falls back to host shell execution.

### 2.4 Memory / context / Loop contract inherited from v0.7.0

- Working memory is session scoped and rolling; episodic memory records Run outcomes; semantic and procedural memory require provenance and review before activation.
- Procedural memory consolidation requires multiple independent successful episodes with matching ordered tool traces; mere repetition is not enough.
- Context compaction preserves current goals, constraints, recent turns and evidence anchors. Original messages and committed tool results remain unchanged.
- Loop guard bounds rounds, tool count, elapsed time, repeated calls and stagnation. Checkpoints are committed at tool-result boundaries.
- Token usage remains estimated until provider-specific tokenizers/usage reporting are integrated.

## 3. Line 2 — Model Factory engineering domain

### 3.1 Workflow composition

| Domain task | Required inputs | Main DAG phases | Acceptance evidence |
|---|---|---|---|
| Model porting | Source hash, framework/model profile, reference runtime, target SKU | Source map → compatibility → dependency plan → implementation → regression | Versioned compatibility matrix, source/artifact hashes, test manifest |
| Kernel engineering | Semantic contract, shapes/dtypes/layout, reference outputs, device fingerprint | Reuse search → bottleneck diagnosis → implementation selection → codegen → compile → correctness → profile → clean benchmark → Pareto → regression | Compile artifact hash, numerical parity evidence, raw profile/benchmark artifacts |
| Inference optimization | Workload distribution, SLO, runtime/engine, hardware fingerprint | Baseline → serving profile → scheduler/KV/cache/config candidates → load test → Pareto → rollout gate | Request-distribution hash, SLO metrics, repeatable measurements, config provenance |
| Model lightening | Source model, calibration/training data manifests, teacher/student relation, target hardware and runtime | Baseline → sensitivity → quantization/pruning/distillation candidates → quality gate → target runtime → benchmark → Pareto → export | Artifact hashes, quality report, target runtime compatibility, repeated clean measurements |
| Deployment | Candidate artifact, runtime config, serving SLO, rollout policy | Package → pre-deploy correctness → canary → observability → promote/rollback | Immutable package, canary metrics, rollback artifact |

### 3.2 Vendor-specific execution path and evidence contract

NVIDIA, Muxi and Ascend are represented through one stable HeteroForge plugin contract, while the actual toolchain remains vendor/version/SKU specific.

| Layer | NVIDIA | Muxi / MetaX | Ascend |
|---|---|---|---|
| Compiler / runtime | CUDA Toolkit, CUDA Runtime, NVCC | MXMACA compiler/runtime, exact MXC SKU | CANN, Ascend C compiler/runtime, exact product generation |
| Kernel ecosystem | CUDA C++, Triton, CUTLASS/CuTe | MXMACA-supported native path, mcTriton where supported | Ascend C, CATLASS/PyPTO when supported by release |
| Profiling | Nsight Systems, Nsight Compute | mcTracer, mcProfiler where present in release | CANN Profiling, msProf |
| Model lightening | NVIDIA Model Optimizer and downstream runtime validation | Version/SKU-matched plugin required; do not infer full support | msModelSlim and release-matched runtime validation |
| Inference | TensorRT-LLM, vLLM, SGLang by version | Verified MXMACA framework/runtime integration | MindIE/vLLM Ascend when supported |

A documentation record is not proof of local installation. An installed SDK is not proof that the selected SKU supports an API. Compilation is not correctness; a profiler trace is not a clean benchmark.

The common evidence contract requires:

- Hardware/software fingerprint: vendor, device SKU, driver, runtime, compiler, SDK and framework version.
- Compile evidence: completed status, source hash, artifact SHA256 and proof of isolated real execution.
- Correctness evidence: passed status, reference hash, test-manifest hash, absolute and relative error metrics.
- Benchmark evidence: explicit real-device attestation, at least three repetitions, measured metrics, workload hash and raw artifact SHA256.
- Lightening quality gate: non-empty quality metrics and a hashed quality report before Pareto selection.

The current code includes shared validation contracts, versioned vendor knowledge and planner stages. It does not include full vendor SDK compiler/profiler/model-optimization workers. Such plugins must be added and validated on actual NVIDIA, Muxi and Ascend equipment.

## 4. Line 3 — Platform–Model co-evolution

### 4.1 Project-level model pool

Users can register multiple OpenAI-compatible or Anthropic Messages endpoints per project. Endpoint records store provider, base URL, model identifier, context/output limits, task scope, declared capability metadata, verified capability evidence, operational statistics and a Worker environment variable name for credentials. The raw secret value is not stored in the database.

### 4.2 Evidence-aware routing

For each model call the router:

1. Classifies the task family (code engineering, kernel engineering, model lightening, inference optimization, hardware analysis or general).
2. Filters endpoints by project scope, task scope and estimated context-window fit.
3. Scores task-specific verified capability evidence. User-declared capability is weak metadata, not proof.
4. Adds small availability/reliability signals from basic smoke-probe and successful/failed runtime calls.
5. Incorporates human Run quality feedback, observed latency and operator priority.
6. Attempts ordered candidates and falls back to the next endpoint or legacy environment default after provider failure.
7. Records the endpoint that returned the first usable response, so feedback is credited to the correct model.

The current smoke probe only validates a one-token text-generation response. It is not a code benchmark, reasoning benchmark, tool-call benchmark or long-context benchmark. A future evaluation service should run task-specific suites and persist dataset/version/metric evidence before marking capabilities as verified.

### 4.3 Co-evolution feedback loop

```text
Task category + context requirement
  -> route to best eligible model endpoint
  -> native Agent Loop + tools + experts + domain DAG
  -> deterministic tests / hardware evidence / human run evaluation
  -> endpoint reliability and quality feedback
  -> updated route ranking for similar future tasks
  -> approved memories / skills / reusable workflow candidates
```

This loop changes routing and reusable platform experience; it does not train or mutate the external model weights. Model vendors and user-selected models can change without changing HeteroForge's tools, memory contract, task acceptance criteria or hardware evidence rules. A model cannot self-approve a memory, code patch, tool permission or hardware performance result.

## 5. API additions in v0.7.1

- `GET/POST /api/agent/models` — list/register per-project model endpoints and routing preview.
- `PATCH /api/agent/models/{id}` — activate/deactivate endpoint.
- `POST /api/agent/models/{id}/probe` — enqueue a Worker-side Smoke Probe (HTTP 202).
- `GET /api/agent/model-probes/{id}` — poll probe status/result.
- `GET /api/projects/{id}/agent/workspace` — list safe workspace files.
- `GET /api/projects/{id}/agent/code-changes` — retrieve code changes and unified Diff.
- `GET /api/projects/{id}/agent/workspace/export` — download disposable workspace ZIP with export manifest.
- `POST /api/agent/approvals/{id}/decision` — approve/reject a complete multi-file patch set.

## 6. Environment and deployment

Workspace, code sandbox and vendor execution are disabled by default. Private model gateway hosts must be explicitly allowlisted. In Compose, provider key variables must be passed only to the `agent-worker` service under names such as `HETEROFORGE_MODEL_KEY_TEAM_A`; database records hold only the name.

Before multi-user production deployment, implement OIDC/SSO, RBAC and authorization on every project/session/model/memory/trace API, a secrets manager with rotation, audit signing, rate/cost budgets, tenant isolation, durable outbox/OTel metrics and signed hardware evidence. Project IDs alone do not constitute user authentication.

## 7. Validation status

- `python -m compileall -q backend/app tests`: passed.
- `python -m pytest -q`: 61 tests passed, including the multi-file approval/apply/export API path.
- Frontend `App.jsx`/`api.js` syntax check: passed.
- Compose YAML and frontend package JSON parse: passed.
- Docker image build and Vite production bundle: not run in the current environment.
- NVIDIA/Muxi/Ascend GPU execution, numerical correctness and real performance measurements: not run; vendor adapters remain integration targets.

## 8. Public engineering references

- OpenAI Codex platform and harness docs: https://developers.openai.com/codex/ and https://developers.openai.com/blog/codex-as-a-platform
- Claude Code architecture, skills and subagents: https://code.claude.com/docs/en/how-claude-code-works
- OpenHands Software Agent SDK: https://github.com/OpenHands/software-agent-sdk
- SWE-agent / Agent-Computer Interface: https://github.com/SWE-agent/SWE-agent
- OpenTelemetry GenAI semantic conventions: https://opentelemetry.io/docs/specs/semconv/gen-ai/
- NVIDIA Model Optimizer: https://github.com/NVIDIA/Model-Optimizer
- Ascend CANN and msModelSlim: https://www.hiascend.com/cann and https://github.com/Ascend/msmodelslim
- Muxi developer documentation: https://developer.metax-tech.com/doc

These public systems are used as design references and optional integration targets. HeteroForge does not copy proprietary source code or claim official equivalence/integration.
