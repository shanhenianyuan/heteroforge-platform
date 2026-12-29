## 1.0.34

新增项目级失败经验原子库、实验中枢排序反馈、成功反例与门户证据查询。升级前执行数据库迁移。

## 1.0.33

Mixed-state IR, lifecycle and transfer previews, device reset and rank-local state fencing.

## 1.0.32

Dense feedback for audited Kernel RSI stages and hot inference trials, bounded probes, early rejection and per-layer UI.

## 1.0.31

Windowed prompt and generation length histograms, interval quantiles and length-aware investigation hints.

## 1.0.30

Project-scoped serving monitor, separate collector, profiler export reader, deployment advice and schema migration.

## 1.0.29

Dependency-locked engine assembly, CPU package bindings, hub_synthesis and hub_build. No new database migration.

# HeteroForge 1.0.28

Added a project-scoped RSI resource hub under Super Orchestrator, exploration clients, durable candidates, device leases and affinity, speculative measurement, rollback and cold handoff, with separate token, GPU time and wall-clock limits. Schema migration 0011 required.

# 1.0.27

Added the managed 7862 portal, signed workspace login, startup probes, native WebSocket relay, prebuilt frontend, Worker installation and SDK checks, interpreter-aware MCP overlays and release metadata synchronization. See [deployment](docs-portal-v1.0.27.md).

## v1.0.26 统一硬件执行契约

新增九类契约、组合能力判断、执行前复核与回执审计。设备适配器升级要求见 docs-hardware-contract-v1.0.26.md。

## v1.0.25 全局优化预算分配器

新增预算组合和成员表、全局候选分配与审批 Worker。

## v1.0.24 动态负载画像

新增 workload_slices 表、可信采集入口、窗口对比、服务画像视图和双引擎候选排序。

## v1.0.23 RSI 实验运行时

新增双进程 CPU 实验、设备生命周期适配、逐进程屏障、故障隔离和只读切换预检。数据库版本保持 1.0.20。

## v1.0.22 双引擎推理优化

增加生产指标窗口、常驻 CPU 实验、RSInfer 控制适配器、插件固化、独立冷测、TEC 校验、影子回放与限时灰度。部署条件见 docs-dual-engine-v1.0.22.md。

## v1.0.21 递归深度计算块

新增模型结构原子、两种算法定义和两类执行模式，接入静态 ONNX 识别、模型原子库、Agent 与 MCP。提供 CPU 参考和每卡预算估算。

## v1.0.20 推理优化插件库

新增声明式插件、版本依赖解析、引擎约束与回滚验收，接入推理服务页面和只读 Agent 工具。增加数据库迁移与六类插件 CPU 回放。见 docs-inference-plugins-v1.0.20.md。

## v1.0.19 原生对话工作区

门户默认加载原生对话，支持连续跟随、回看暂停、专注模式、字号记忆、切页保留草稿、连接重试。修复无系统文档目录时首次创建工作区失败的问题。

## v1.0.18 推理引擎自主合成

- 复用引擎画像、三层原子、推理优化 Campaign 和 TEC，增加十类 Runtime 组件、能力约束、引擎配置生成与实时版本检查。
- 新增令牌轨迹导入、CPU 自回归调度器、可信设备插件流式回放、逐请求计时复算、七维 Pareto 和已晋级知识检索。
- 增加推理服务与引擎目录交互、CLI 准备脚本、离线验签及回归。未提供 runtime 的旧实验继续使用原有计时方式。数据库模式沿用 1.0.17。
- 设备接入和实验边界见 docs-runtime-synthesis-v1.0.18.md。

## v1.0.17 算法实施与自主进化引擎

- 新增类型化 ONNX 导入、静态语义子图提取、内置 Kernel 源码生成器及项目模型路由。
- 新增可恢复原生计划执行器、签名模型质量与计时验证、Pareto 前沿选择、知识版本和独立 TEC 桥接。
- 支持 CPU 运行实验、离线证据检查和业务工作台。迁移新增实验、知识两张表。
- 真实运行范围、限制和接入命令见 docs-algorithm-evolution-v1.0.17.md。

## v1.0.16 — 计算算法原子库与联合优化

- 9 个版本化算法，5 个条件数学等价、4 个近似替换；新增 Attention/MatMul 结构语义画像与 5 个硬件调度执行模式，保留历史 Treecode ID。
- 模型结构—计算算法—执行模式图谱关联，联合搜索基于显式语义、实际项目/设备和候选域约束，确定性有界采样。
- 新增不可变候选数据库迁移、幂等 Model Factory 审批任务、Worker 制品及签名报告绑定；近似强制模型质量与系统回归，禁止通用 RSI 绕过。
- 新增 CPU 数学参考、REST 和 Agent/MCP 工具、业务 Web 算法工作台、推理 Skill 与计划入口。
- 不声明新 GPU 内核实测或自动生产晋级；详见 docs-computational-algorithm-atoms-v1.0.16.md。

# v1.0.9

- Persisted Worker evidence audit, artifact signature binding, project scope checks, bounded tuning and finite tolerance validation.

# Changelog

## v1.0.8 — 统一门户、原生 Shell 与可视化工作台

- 将 HeteroForge 业务 Web 定为唯一浏览器入口，在桌面工作台中增加 Agent 控制台视图，通过同源 `/dsh/` 反向代理嵌入托管 Agent Web 界面；用户无需独立访问 Runtime 端口。
- 增加 Nginx/Vite `/dsh/` 代理规则：前缀剥离、Host 保留、WebSocket Upgrade 转发、Cookie Path 重写与同源 iframe 安全响应头；Compose 为代理添加 `host.docker.internal:host-gateway`。
- `hforge` 切换为 HeteroForge 第一方 Native Shell，随 CLI wheel 发布 `tui.mjs`，通过 Agent Server Session/Run/Trace Event API 交互，不再安装或启动第三方 DSH TUI 包。
- Native Shell 使用 HeteroForge 自有标识、中文状态、终端配色和命令提示；不以 ANSI 输出字符串替换上游 TUI 品牌，避免布局/按键破坏。
- 继续将 Web 品牌与身份作为独立 Profile Bundle 安装，不修改上游源码或 `node_modules`；安装、doctor 和 Web 启动时验证 Bundle 版本与资源，发现升级漂移时自动重装。
- `hforge web` 集成模式使用 `--public-url` 和 `--trusted-host`，统一跳转至门户 Agent 控制台；限制 portal URL 为 origin 根路径，拒绝通配监听，并增加 Docker bridge gateway / `HFORGE_DSH_BIND_HOST` 地址选择与覆盖。
- 业务工作台保留并明确可视化入口：模型与硬件画像、模型原子库、推理引擎/算子库、模型知识图谱与模型—引擎—硬件路径分析。知识图谱使用 API 的持久化节点和关系边，不在前端补造连接。
- 修正文档和 Agent capability architecture 描述，区分 Agent Server Shell 会话与内嵌 Web Runtime 会话，不再声称两者是同一底层 Session 记录。

## v1.0.7 — Model Atom Library + Inference Engine Knowledge Graph

- Added a persistent model-atom catalogue with architecture-level portraits, canonical identities, aliases, source provenance, model lineage, state/cache contracts, constraints, tuning dimensions, correctness gates and explicitly unmeasured performance fields.
- Expanded the atom corpus with Qwen Gated DeltaNet, Qwen Sparse Attention, gated residual streams, N-gram/PLE, Kimi Delta Attention, Kimi Gated DSA and MiniMax Sparse Attention; model-specific atoms remain distinct rather than being merged into generic DSA/linear-attention concepts.
- Added current model profiles for Qwen3.8-Flash-Next, Qwen4-35B-A3B, Kimi K3.1-Pro, MiniMax-M3.1-Flash, DeepSeek-V4.1-Flash-1017 and Amazon FMR Ergo; tracked Qwen4 parameter-source variance instead of inventing a single exact figure.
- Added model-scoped documented serving paths for vLLM/SGLang where upstream release/model-card evidence exists, and vLLM-only day-zero recipe evidence for Amazon Ergo. This is separate from generic engine/operator support bindings.
- Improved metadata parser normalization for PascalCase layer identifiers and added regression tests to ensure Qwen QSA, MiniMax MSA, Kimi Gated DSA and DeepSeek DSA are not misclassified as one another.
- Added DeepSeek-family atoms for MLA, DSA, Lightning Indexer, CSA, HCA, mHC, CSA2, CED, Engram Memory, Hierarchical Sparse Indexer, SWA Bounded Replay, DSpark speculative decoding and the single-pass mHC variant. Kept concept boundaries explicit: MLA is not assigned to DeepSeek-V4; mHC is not a KV-cache compression method; CED is the canonical model component name.
- Added the inference-engine and operator libraries for vLLM, SGLang, TensorRT-LLM, DeepInfer, LMDeploy, llama.cpp, MLC LLM and TGI. TGI is explicitly marked maintenance mode; install/version/benchmark fields remain unprobed unless local evidence is collected.
- Added evidence-bearing relationships between model profiles, architecture atoms, runtime operators, engines and all FlagTree hardware backend profiles. The path analyzer returns documented candidates and missing atom/operator coverage; it does not claim deployment compatibility or rank by fabricated benchmark scores.
- Added pinned-revision model snapshot intake. It hashes the config, records immutable repository/revision identity, and optionally performs bounded AST-only symbol extraction from architecture Python files (up to eight files, 256 KiB each, 1 MiB aggregate). It never imports/executes remote repository code or downloads model weights. Unknown layer types/classes enter the review queue; later AST discovery incrementally enriches a prior config-only snapshot without duplicating it.
- Added Agent Kernel tools, shared DSH MCP tools, REST endpoints and business UI pages for atom discovery/detail, candidate review, engine/operator browsing, knowledge graph and model-engine-hardware path analysis. The hardware selector now loads all FlagTree backend IDs from the hardware profile API.



## v1.0.6 — 跨模型 / 跨编译器 / 跨硬件自主适配与优化基础能力

- 新增统一模型与 FlagTree 后端画像服务：覆盖 20 个 FlagTree 硬件编译后端；将 TileIR 作为 NVIDIA 编译目标变体单独建档；CPU 显式区分 ARM64 与 x86_64 target variant。
- 建立逐字段证据状态，FlagTree 文档支持、未知 SKU 规格、真实 Worker 探测与性能测量相互隔离；未知能力保留 `null`，不制造硬件规格或性能数据。
- 加入 DeepSeek-V4 Pro / Flash / V4.1-Flash、Qwen4-35B-A3B、GLM-5.3、Kimi K3.1 Pro、MiniMax M3.1 Flash、Mistral Large 4 等模型发现画像；严格区分公开权重、托管 API 与未确认公开权重。
- 新增动态模型工件画像分析，接受指定 revision 的 model config、tokenizer、权重清单和许可证元数据；Agent 可对新模型主动重建画像，不依赖静态目录更新。
- 新增 `heteroforge.model-ir/v1` 统一 IR，校验显式导出计算图的节点、dtype、边、拓扑依赖、环路与动态控制流；仅 config 时不虚构算子图。
- 新增 L1 通用 DSL / L2 硬件感知 DSL / L3 原生 Kernel 策略建议；L3 必须具备真实设备探测和已验证的原生编译工具链。
- 将设备画像更新限定为真实 Hardware Worker `probe_device` 且 Ed25519 Attestation 验证通过的结果；设备级指标和性能画像不再由厂商名称或静态表推断。
- 新增跨模型/硬件画像 REST API、Agent Kernel 工具及 DSH Web/TUI MCP 工具，并增加业务工作台“模型与硬件画像”页面和模型工件动态解析入口。
- 新增真实硬件验证计划，依次覆盖编译、设备执行与正确性、Profiler 归因、正确性优先 Autotune、同设备指纹性能回归。计划为显式 plan-only，不会静默派发硬件任务；基线晋级继续保留人工/CI 审批。
- 加强 project / hardware / backend 作用域一致性校验，拒绝把某设备的探测证据错误合并到另一个 FlagTree backend 画像。

## v1.0.5 — Web 对话身份注入链路修复

- Fixed the precedence flaw in v1.0.4: the global `personaPrefix` was ordered before DSH Web Surface guidance and did not reliably own the final model-facing identity.
- Added a host-side `systemPrompt` contribution to the installed Web Profile Bundle. The unique `heteroforge:product-identity` section is ordered at 20000, after DSH Web Surface (10100) and deployment persona suffix (10200), and is not shadowed by scoped `dsh-persona` registrations.
- Kept a short global `personaSuffix` as a fallback for scopes that do not override it; removed the old global `personaPrefix` identity injection.
- Upgraded `hforge-dsh-web-brand` to 1.0.5. Install/upgrade and `hforge doctor` now reject an installed bundle that lacks the host-side identity prompt implementation.
- Added a Node-based contract test that executes the actual plugin `apply()` method against a stub Cordis context and verifies the registered section name, order and text.
- Validation: Python regression suite, Python bytecode compilation, Node syntax checks, live execution of the Host plugin `apply()` contract, CLI wheel build and release archive integrity checks pass. Actual DSH alpha.4 Web process boot and live model inference remain unverified in this environment.

## v1.0.4 — HeteroForge Web UI 品牌体验层

- Added the independent `hforge-dsh-web-brand@1.0.4` DSH Web client/host plugin. It replaces the sidebar brand mark/name and new-conversation hero mark using public slots, without modifying DSH source files.
- Installed the brand package as a first-class `dsh.profile.bundles` Web Profile Bundle through `dsh plugin --profile web add`. It is intentionally excluded from Runtime root dependencies and the MCP overlay to prevent duplicate Bundle loading.
- Added automatic Profile Bundle repair in `hforge doctor` and `hforge web`: compare manifest registration, package metadata, version and all owned assets; stale or missing bundles are removed/re-added using DSH's official plugin lifecycle before Web launch.
- Added a custom HeteroForge SVG glyph, teal/blue light/dark theme tokens, localized welcome headline/feature strapline, browser title and favicon handling.
- Disabled the DSH Harness identity prefix in the deployment overlay and added a HeteroForge Model Factory persona describing atomic capabilities and the four model-production pipelines.
- Re-synchronizes the managed plugin source on every install/upgrade and re-registers it into the DSH Web Profile Bundle stack when needed. The overlay carries only HeteroForge Persona and Model Factory MCP configuration.
- `hforge doctor` and the Web launcher now validate the exact branding plugin version and its runtime assets before claiming Web readiness.
- No DSH vendor source or generated bundle is patched. Branding remains isolated from the Agent runtime and model-factory domain services.
- Validation: Python full test suite, Python compilation, JavaScript syntax, CLI wheel and release archive checks pass. Actual DSH alpha.4 Web server/browser visual acceptance is not claimed in the current build environment because it lacks the required Node runtime.

## v1.0.2 — DSH alpha.4 and shared native TUI/Web UI

- Pinned the Node DSH CLI/runtime to the exact `@deepseek-ai/dsh@0.2.3-alpha.4` release; no moving npm tags are used.
- Removed the previous `@deepseek-harness-tui/dsh-tui@0.20.2` package because its runtime compatibility declaration does not include alpha.4.
- Adopted `@gblelis/dsh-tui@0.2.2`, whose compatibility range includes alpha.4. The launcher always supplies alpha.4's exact `lib/bin.js` through `--dsh-bin`; npm overrides also force the TUI dependency graph to the root alpha.4 package.
- Added `hforge web` to launch the official DSH alpha.4 `web` Profile. TUI and Web use the same `DSH_HOME`, DSH session store, model settings, credentials and HeteroForge MCP overlay.
- Added exact installed-package verification, TUI profile stamp/doctor checks, Web profile config-dump checks, Node semver validation and no-fallback behavior.
- Kept the HeteroForge model-factory atomic capabilities and four production pipelines independent of DSH internals.
- The Agent Worker Python SDK remains at official PyPI `0.2.3a3` because a matching alpha.4 Python SDK/runtime wheel was not published at this release cut; this is explicitly documented as a separate distribution track.
- Actual alpha.4 TUI PTY and Web browser boot are not claimed as passed in the current build environment, which has Node 22.16.0 and no pnpm/Docker. Target-host acceptance is required.

## v1.0.1 — DSH-native ForgeShell TUI and model-factory MCP bridge

- Replaced the legacy OpenTUI/Solid ForgeShell implementation completely. `hforge` now starts the official DeepSeek Harness `dsh-tui` profile (`dsh --profile dsh-tui`) and no longer contains a second terminal renderer or fallback path.
- Pinned a compatible DSH/TUI toolchain: `@deepseek-ai/dsh@0.2.2-rc.5`, `@deepseek-harness-tui/dsh-tui@0.20.2`, `pnpm@11.29.0`, Node.js `>=24.9.0`.
- Added a small local stdio MCP bridge. DSH discovers and calls HeteroForge project-context, atomic-capability listing/matching, and four-pipeline composition tools through the authenticated Agent Server API. It does not access platform databases directly.
- Added protected `/api/agent/mcp/tools` and `/api/agent/mcp/tools/call` endpoints; capability metadata discovery avoids importing external plugin code into the API process.
- The DSH native TUI owns terminal input, streamed conversation rendering, tool activity and its local session store. The Desktop Worker continues to use the official DSH Python SDK through the HeteroForge Agent Server. CLI-local and Desktop-server session histories are not yet bidirectionally synchronized; both share the HeteroForge business capability API.
- System-scope CLI launchers now resolve `DSH_HOME` for the invoking user at runtime instead of pinning it to the root installer account. `hforge doctor` checks the Node/DSH/TUI/MCP prerequisites. First profile installation handles the documented pnpm 11 `ERR_PNPM_IGNORED_BUILDS` case by merging the minimal `allowBuilds` policy and retrying once.
- Removed `cli/tui` and its OpenTUI/Solid dependencies, along with the earlier custom ForgeShell PTY test path.

## v1.0.0 — DeepSeek Harness as the default Agent foundation

- Introduced a backend-neutral `AgentBackend` contract and registry. DeepSeek Harness is the default runtime; the previous HeteroForge Agent Kernel is retained only as an explicit `legacy_kernel` compatibility backend. No automatic fallback is permitted.
- Integrated the official `deepseek-harness-sdk==0.2.3a3` with the full `sdk` profile so the matching bundled `dsh` runtime owns the Agent Loop, conversation session runtime, context/history, tool registry and Agent Team/subagent capabilities. Explicitly mounted `@deepseek-ai/dsh-llm-pi-ai` (not just its provider config) and the MCP client plugin. The SDK/runtime wheels are constrained with SHA-256 hashes and binary-only installation.
- Kept HeteroForge Agent Server as the stable Session/Run/Message/Event API and durable run record. ForgeShell/Desktop continue to consume this interface and do not call DeepSeek Harness internals directly.
- Added a stdio MCP bridge that exposes project context, atomic capability discovery, evidence-aware matching and four-pipeline composition to DeepSeek Harness. Hardware compilation/execution/profiling remains in evidence-producing HeteroForge Hardware Worker services.
- Added a dedicated Agent Worker image dependency install. Runtime health and selected model route are reported through Worker heartbeat; missing SDK/profile/model configuration fails closed with HTTP 503 rather than accepting unexecutable work.
- Added a genuinely ORM-free Agent plugin contract (`AgentTurnRequest` + `emit_event` + `AgentTurnResult`). The backend no longer receives SQLAlchemy sessions or HeteroForge ORM records; Agent Server alone persists canonical assistant messages, Trace Events, session state, model-route feedback and Run state. A third-party Agent integration test verifies this boundary end to end.
- Added backend contract tests for runtime selection, DSH configuration, session/run/result mapping, MCP discovery and pipeline planning.
- Validation caveat: this build container has no DeepSeek Harness SDK, Docker Engine or live model credentials; actual DSH subprocess startup and live model inference must be validated after building the dedicated Agent Worker image.

## v0.9.9 — ForgeShell conversation output and rendering integrity

- Fixed the confirmed missing `syntaxStyle` dependency of OpenTUI `MarkdownRenderable`; all persisted session messages and Run-recovered messages now receive a renderer-owned `SyntaxStyle` created from the active native scene. Empty or non-string content is normalized and rendered with an explicit diagnostic fallback instead of silently disappearing.
- Normalized OpenAI-compatible and Anthropic content blocks into plain UTF-8 text before they enter the Agent Kernel message history or SQL `Text` column. Tool-call arguments returned as JSON objects are normalized to the internal JSON-string contract. Malformed/empty provider responses are reported as provider errors, not successful blank messages.
- Made the Run response reconciliation render a persisted assistant message as soon as it exists, without waiting for the Run to become terminal. The Run API remains the critical path; final output is recovered from either `assistant_message.content` or `result.reply`.
- Persisted one canonical assistant message per Run and emitted `assistant_message_persisted` after the durable commit. Optional memory episode/reflection/consolidation work is isolated from the user-visible answer path; it cannot hold the primary Run open or invalidate an already committed reply.
- Added provider response-shape tests, canonical assistant-message idempotency tests, API/session/Run consistency tests and ForgeShell Markdown rendering contract tests.
- Validation: Python test suite and TSX syntax transpilation results are recorded in `BUILD_STATUS.md`. Bun 1.4.5 package-aware typecheck and real Linux PTY conversation acceptance remain unverified in this build environment; do not claim production TUI acceptance until those checks pass on the target host.

## v0.9.8 — Agent execution loop and ForgeShell result recovery

- Removed optional event-feed requests from the critical ForgeShell conversation loop. The Run endpoint itself now returns its bounded trace and assistant message; separate event routes cannot block progress or final output.
- Publish `runDetail` and status immediately after `GET /api/agent/runs/{id}`; event details are fetched afterward. A trace-feed 404/network error can no longer hide queued/running/completed/failed state or the final `result.reply`.
- The Run API is now self-contained (contract 1.1): one response includes status, bounded execution trace and the persisted assistant message. ForgeShell publishes that timeline immediately and polls the Run independently of session history.
- If session snapshot refresh is unavailable after a Run completes, restore the canonical assistant message directly from the terminal Run payload into the current conversation.
- Show accepted user messages optimistically with the accepted Run ID; serialize concurrent polling for the same Run; keep polling by server active/latest Run and guard stale session responses. Chat scroll follows new messages and execution events.
- Strengthened Linux PTY acceptance to deliberately return 404 for both event endpoints and 503 for the session snapshot after submit; the Run endpoint alone must still render Worker-claimed, model-call, tool-call, completion and final assistant reply. Added bounded API request timeouts so a stalled request cannot permanently occupy a polling lock.
- Added a real dedicated `app.agent_worker` subprocess integration test against the API's database. It verifies queue claim, live event persistence, rule fallback, completed Run and persisted assistant response; separate runtime tests verify model/tool start and finish stages.
- `hforge doctor` reports Agent Worker availability separately from LLM readiness. Install/upgrade scripts warn when no global or project model endpoint is configured. README local development instructions require starting both API and Agent Worker. Upgrade preparation adds model-env defaults without overwriting existing credentials.
- Validation: 187 Python tests passed; Python compile, shell syntax and TS/TSX syntax transpilation checks passed. Bun package typecheck/native renderer tests and Linux PTY acceptance remain unexecuted in this build environment because Bun is unavailable.

## v0.9.7 — ForgeShell Core-owned native composer and TTY acceptance

- Replaced the Solid-managed prompt node with a Core-owned `BoxRenderable` + `InputRenderable` panel mounted directly under `CliRenderer.root`; Solid reconciliation no longer owns or mutates the input control.
- Uses `InputRenderableEvents.INPUT` and `InputRenderableEvents.ENTER` directly; OpenTUI 0.9.13 removed the old `InputRenderableOptions.onSubmit` path, so Enter is now wired to the documented Core event. Core owns text buffer, cursor, focus, insertion/deletion, arrow navigation and bracketed paste.
- Removed the unsupported fixed-height constructor option from `InputRenderable` (its line height is controlled by Core); explicitly enables its native cursor.
- Focus is verified against `renderer.currentFocusedRenderable`; failed focus acquisition is surfaced as `INPUT FOCUS ERROR` instead of silently showing a ready session with an unusable prompt.
- Restored normal OpenTUI mouse auto-focus; clicking the native composer panel explicitly focuses the input. Global shortcuts only consume their own events and leave ordinary input events for the focused Core renderable.
- Added deterministic OpenTUI `createTestRenderer` keyboard tests and a Linux POSIX PTY smoke test that drives actual TTY bytes through the Bun process, verifies editing/paste/Enter -> `/turn`, `/exit`, and terminal `ICANON`/`ECHO` restoration.
- No Agent Server or Agent Kernel execution semantics were changed. The existing OpenTUI Solid redraw patch remains for the Solid business views; the composer itself no longer depends on it.
- Validation caveat: Bun is not installed in the build environment, so the OpenTUI Bun test suite, TypeScript package typecheck, and Linux PTY test have not been executed here. Do not treat the code release as target-host PTY acceptance; run `bun install`, `bun run typecheck`, `bun run test:input`, and `bun run smoke:pty` on the supported Linux/Bun environment.

## v0.9.6 — ForgeShell native input, focus and terminal lifecycle repair

- Replaced the decorative text prompt and manually concatenated key events with OpenTUI Solid's native `<input>` / `InputRenderable`.
- Added explicit initial focus and focus restoration after session/panel navigation.
- Delegated cursor movement, deletion, selection, paste, Unicode/grapheme editing and Enter submission to the native input renderable.
- Restricted global keyboard handling to application shortcuts and command-history navigation; it no longer intercepts ordinary characters, Backspace or Enter.
- Replaced `process.exit()` paths with `renderer.destroy()` so terminal raw mode, cursor and alternate-screen state are restored.
- Kept the v0.9.5 OpenTUI Solid render-invalidation patch and the HeteroForge Agent Kernel as the only execution runtime.
- Validation: Python regression suite and TSX transpilation pass; actual Bun 1.4.5 typecheck and Linux PTY interaction test remain required on the target runtime.

## v0.9.5 — ForgeShell TUI render invalidation and runtime repair

- Fixed the TUI dependency manifest: align `@opentui/core` and `@opentui/solid` on published 0.9.13, and pin `solid-js` to 1.9.16.
- Corrected Solid JSX transform configuration to `jsxImportSource: "@opentui/solid"` and added the documented `@opentui/solid/preload` Bun preload.
- Added an idempotent, version-guarded patch for the `@opentui/solid` 0.9.13 Bun bundle. Property writes, dynamic text replacement, insertion and removal now invalidate the owning root via public `requestRender()`, coalesced once per microtask.
- Installer applies and verifies the bridge patch after dependency installation; ForgeShell startup rechecks it before launching the TUI.
- Moved connection/poll side effects to Solid `onMount`, cleans up polling with `onCleanup`, and prevents overlapping poll requests.
- No Agent Server or Agent Kernel execution semantics were changed.

## v0.9.4 — Evidence-Aware Capability Matching and Four Pipeline Composition

- Added compatibility metadata to atomic capability contracts: accelerator vendor/model, framework/version, compiler/runtime constraints, task types and evidence types.
- Added deterministic capability matching with hard compatibility filters, explicit rejection reasons and evidence-aware ranking.
- Added four core pipeline templates: training optimization, inference optimization, model lightening and heterogeneous-card migration.
- Added dependency-ordered composition plans with selected implementations, alternatives, evidence requirements and explicit unresolved stages.
- Added API endpoints for capability matching and pipeline catalog/composition.
- Kept plugin discovery metadata-only in the API; declared compatibility is never treated as runtime proof.
- Deliberately did not expand approval, marketplace, dashboard or unrelated administrative work.

## v0.9.3 — Unified Atomic Capability Platform and External Plugin Contract

- Added a namespaced atomic capability contract for external extensions, including input/output schemas, side-effect policy, approval metadata, bounded payloads and execution budgets.
- Added signed distribution manifest verification, per-file SHA256 checks, Ed25519 trust keys and explicit plugin allowlisting.
- API catalog discovery is metadata-only and does not import third-party plugin code; Agent Worker code loading requires an explicit opt-in.
- Exposed loaded read-only external capabilities as Agent Kernel tools; mutating capabilities remain catalog-visible but cannot bypass approval-gated workflow paths.
- Added plugin authoring template, manifest signing utility, capability catalog endpoint, tests and security/deployment documentation.

## v0.9.2 — Agent Kernel tool contract and ForgeShell interaction components

- ForgeShell message rendering is decomposed into reusable AgentMessage and ToolCallCard components: role/provider/run metadata, native Markdown, expandable tool input/output, execution status and measured duration.
- Adapted OpenCode's large-patch Diff renderer remains the dedicated Diff component; upstream MIT attribution is now recorded directly in the source and license bundle.
- Agent Kernel persists a renderer-neutral tool-call contract (`call_id`, `tool`, `status`, `arguments`, bounded `result`, `duration_ms`) and emits matching trace metadata. Terminal and desktop render the same persisted records rather than reconstructing tool activity from UI-local state.
- Agent Server session snapshots now advertise contract version 1.0 and an event cursor. Added incremental session event feed `GET /api/agent/sessions/{id}/events?after_id=&limit=`; ForgeShell and desktop consume it to synchronize event timelines without treating clients as state authorities.
- Desktop Agent Workspace now renders tool calls as expandable input/output cards with status and duration, matching ForgeShell's interaction model.
- No OpenCode Agent Runtime or second session engine was introduced. Existing v0.7.9 schema and prior API mutation routes remain compatible.
- Regression suite: 159 passed. TypeScript TSX syntax transpilation passed; Bun typecheck and native PTY acceptance remain pending because Bun is unavailable in this build environment.

## v0.9.1 — Unified Agent Server state and Model Factory bridge

- Expanded the session snapshot into the authoritative client contract: persisted messages, recent runs, approvals, trace events, code changes/Diff, memories and run-linked Model Factory campaigns. Existing `/api/agent/sessions/{id}` remains backward-compatible and now returns additive fields.
- Desktop Agent Workspace and browser terminal hydrate and periodically reconcile against the same session snapshot; native ForgeShell uses the same Agent Server routes and server-persisted conversation state.
- Deepened ForgeShell's OpenTUI/ Solid presentation with persisted session history, native Markdown message rendering, the adapted OpenCode PatchDiff component, approvals, trace/event view, Model Factory campaign visibility, session switching and keyboard shortcuts inspired by OpenCode.
- Added Agent Kernel tools to create and inspect run-linked Model Factory optimization campaigns. Creation is planning-only; hardware dispatch remains a separate operation requiring explicit approval and a trusted online non-demo device.
- Preserved the existing Agent Runtime, memory, oversight/RSI/co-evolution lanes, hardware workers and existing API surface.
- Validation: 158 Python regression tests pass, including Agent Server snapshot, desktop/ForgeShell contract and Agent Kernel → Model Factory linkage tests; TSX syntax transpilation passes. Native Bun runtime/typecheck and cross-platform PTY acceptance remain pending where Bun is unavailable in the build environment.


## v0.9.0 — OpenTUI-native ForgeShell and single Agent Runtime boundary

- 移除 ForgeShell 对 `prompt_toolkit`、`Rich` 的运行时依赖；Python `hforge` 仅负责配置、认证和启动。
- 新增基于 OpenTUI 0.9.12 / Solid 的终端应用，直接通过 HeteroForge Agent API 提交任务、查看 Run 事件、会话和审批；不引入 OpenCode Agent Runtime。
- 安装器将 TUI 与 Python 启动器作为一个版本单元部署，并在联网安装时准备 Bun 与 TUI 依赖。
- 当前为 OpenTUI 原生交互层迁移阶段；尚未将 OpenCode `@opencode/tui` 整包直接嵌入，因为其 `OpenCode` Client、Schema、Session/Event 和插件上下文与 OpenCode 服务端 API 深度耦合。

- ForgeShell 交互层改为复用 `prompt_toolkit` + `rich`：持久化历史、多行编辑、斜杠命令补全、Markdown 渲染、状态面板、Trace 事件与结构化会话视图。
- Agent Runtime、会话、任务治理和审批仍由 HeteroForge 自有 Agent Kernel 管理；没有用 Codex CLI 替换底座。
- CLI 安装器改为隔离 venv，Linux/macOS root 默认系统级安装，普通用户与 Windows 使用用户级安装；自动配置 PATH。
- 首次部署与升级流程自动安装/刷新 `hforge`，并同步更新平台 API 版本。
- 发布包剔除运行数据库、测试上传数据、`.env` 和缓存，避免把部署环境状态或敏感文件打进源码包。

## v0.8.1 — ForgeShell native command launcher

- 新增 `hforge` 命令：在安装平台的主机终端输入命令即可启动 ForgeShell 交互界面。
- 新增零第三方依赖的 Python CLI 包和跨平台用户级安装器；Linux/macOS 安装到 `~/.local/bin`，Windows 安装到用户 LocalAppData 并配置 PATH。
- ForgeShell 支持健康检查、会话恢复/创建/切换、Run 状态轮询、自然语言任务提交、命令帮助和 Tab 补全。
- 服务 URL 写入用户级配置；API Token 仅从环境变量或启动时安全输入获取，不落盘。
- 将 API/服务版本更新为 0.8.1；数据库 Schema 保持 0.7.9，不涉及数据库迁移。


## v0.8.0 — Agent-first Desktop and Terminal UX

- Replaced the crowded flat left navigation with exactly two global interaction surfaces: Desktop and Agent Shell Terminal.
- Desktop now has two explicit modes: goal-oriented Agent Workspace and a searchable, grouped Control Center.
- Rebuilt the default Agent Workspace around user goals; model endpoints, skills, tool internals and detailed lifecycle controls are no longer presented as a wall of manual forms.
- Added a focused live collaboration rail for the active Run, pending approvals, recent execution traces and platform-managed capabilities.
- Added a secure Agent Shell command interface with `/help`, `/status`, `/projects`, `/project`, `/runs`, `/new`, `/clear`, `/desktop` and `/control`; natural-language input is routed to the SuperAgent.
- Added terminal command history, Tab completion, Ctrl/Cmd+L clear, Ctrl/Cmd+J terminal shortcut and Ctrl/Cmd+K Agent Workspace shortcut. The interface explicitly does not execute arbitrary host shell commands.
- Persisted the selected project and per-project Agent session; active Runs are rehydrated after switching surfaces or refreshing. Project switching is locked while a Run is active.
- Added responsive desktop/control/terminal layouts, keyboard focus styling and reduced-motion support.
- Updated application version to 0.8.0; database schema remains at 0.7.9 because this release does not change persistence schema.
- Added frontend information-architecture regression tests for the two-surface model, Agent-first flow, terminal command contract, session recovery, responsive accessibility and unique shared component declarations.
- Removed duplicate top-level UI helper declarations and added TypeScript module/binder diagnostics to catch duplicate identifiers beyond simple JSX transpilation.

## v0.7.9 — Production hardening and controller lifecycle

- Hardened declarative Workflow Controller reconciliation: graceful deletion blocks new Runs, retains active Runs and finalizes tombstones after they become terminal; deleting resources no longer cause a hot reconciliation loop.
- Added explicit `completed_with_errors` terminal handling for `continue_independent` workflows and UI status rendering.
- Prevents edits to workflows after graceful deletion has been requested.
- Added migration revision `2026-12-03-0002-production-reconciliation-hardening` with plan-derived checksum, preserving the v0.7.8 revision checksum.
- Hardened install/upgrade flow: missing API role tokens/audit salt are generated without overwriting existing credentials; PostgreSQL is backed up before legacy weak password rotation; migrations run through the dedicated service; readiness is checked after deployment.
- Added binary-safe PowerShell backup using container-side archive creation plus `docker compose cp`; Windows `.env` is written as UTF-8 without BOM.
- Strengthened production preflight for HTTPS CORS, public bind/domain requirements, migration ownership, and plugin trust key JSON.
- Corrected Tauri release pipeline to use `tauri-apps/tauri-action@v1`, which publishes updater bundles/signatures and `latest.json`; added missing dialog ask permission.
- Added production operations, security boundaries, backup/restore, plugin trust and desktop update documentation.
- Completed the custom Workflow desktop workbench: load an existing resource, edit its DAG, save with latest `resourceVersion` compare-and-swap, surface conflicts, and request graceful deletion while retaining historical Runs.
- Fixed API smoke-test bootstrap so a clean temporary database initializes its own schema; the full suite no longer depends on a leftover local SQLite database.

## v0.7.8 — Production control-plane baseline

- Introduced token-based single-tenant RBAC, request IDs, audit records, security headers and fail-closed production auth.
- Added versioned declarative workflows, optimistic concurrency, immutable Run specs, Controller worker and signed plugin manifest verification.
- Added desktop Tauri v2 shell, signed updater configuration, connection UX and workflow workbench.
- Added separate migration service and production preflight/installation scripts.

## Previous

See `BUILD_STATUS.md` and the versioned design documents for inherited v0.7.6 platform architecture, four SuperAgent lanes, Model Factory optimization domains and non-blocking UCB learning.

## 1.0.10
- Persistent Kernel RSI episode/trial ledger, bounded deduplication, signed-stage dispatch, offline numerical comparator and additive migration.

## 1.0.11
Managed candidate reconciliation, optional CPU reconciler and offline ABBA/native-bit metrics. See docs-kernel-rsi-v1.0.11.md.

## 1.0.12
- Independent TEC reference control plane; see docs-trusted-evolution-v1.0.12.md for deployment limits.

## 1.0.13
- Add versioned inference strategy search space, bounded candidate sampling and signed evidence learning interface.

## 1.0.14
- Execution Atom Library: versioned 21-pattern vocabulary, reviewed custom selectors and aliases, explicit IR matching and Kernel source references.
- Add signed RSI history association, optional accepted-trial learning, additive schema migration, project-scoped REST/MCP/legacy Agent planning and frontend catalogue/graph.
- No automatic deployment or compatibility claims; real target hardware verification required.

## 1.0.15

- Add evidence-scoped Treecode Attention model atom based on arXiv:2612.18616v1, linked to the paper and five conceptual execution patterns; evaluated models are not claimed native users.
- Add bounded NumPy CPU implementation: causal KV partition, optional query-weighted greedy reference clustering, P2M, EVT-MAC group routing, P0/P2/P2P merge, per-head exact differential and quality-budget fallback.
- Add explicit Treecode inference research search space, Web reference panel and REST/legacy Agent/DSH MCP tool. Generic exact-equivalence bindings and generic inference strategy learning remain blocked for this approximation.
- No database migration; schema stays 1.0.14. No target GPU, external repository import or engine adapter validation claimed.
