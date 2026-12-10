# HeteroForge v0.9.3 — Atomic Capability Platform

## 1. Design objective

The atomic capability layer is the platform's stable extension boundary. Training/data production, model design, kernel generation, compilation, profiler attribution, evaluation, monitoring, model/compute/data management and framework management are exposed as versioned, composable capabilities. The four model-factory pipelines orchestrate these capabilities; the Agent Kernel plans and invokes them; ForgeShell and Desktop remain clients of the same Agent Server.

## 2. Capability domain taxonomy

The catalog exposes a stable domain taxonomy shared by the four pipelines: data production, training, testing, model design, Kernel generation, compilation, Profiler attribution, evaluation, monitoring, model management, compute management, data management, optimization strategy, framework management, runtime execution, artifact management and workflow support. The domain catalog identifies extension boundaries and native implementation entry points; it is not a readiness score.

## 3. Plugin contract

External Python distributions register entry points in `heteroforge.atomic_capabilities`. Each distribution must contain a signed `heteroforge_plugin.json` with:

- `schema_version`, `plugin_id`, `version`, `entry_point`, `api_version`;
- complete capability declarations, including domain/category, input/output JSON Schema, side-effect and approval flags, idempotency declaration, timeout budget and tags;
- exact-pinned direct dependency declarations matching wheel metadata; transitive dependencies must also be locked in the worker image build;
- SHA256 hashes for every installed code file;
- `key_id` and an Ed25519 signature over canonical JSON excluding `signature`.

Capability IDs are namespaced as `<plugin_id>.<capability_id>` and each declaration carries an independent semantic `capability_version`, so plugin distribution upgrades and capability contract changes can be versioned separately. The runtime object implements `manifest()` returning `{api_version: "1", capabilities: [local ids]}` and `execute(capability_id, inputs, context)`.

## 4. Trust and execution boundary

- API catalog discovery verifies signed distribution metadata but does not import third-party code.
- The Agent Worker imports code only when both `HETEROFORGE_TRUSTED_ATOMIC_PLUGINS` includes the exact entry-point ID and `HETEROFORGE_LOAD_ATOMIC_PLUGINS=true`.
- Direct Agent tool registration is read-only only. Side-effecting or approval-required capabilities are visible in the catalog but are not executable in v0.9.3; the generic approval-gated workflow execution adapter is a subsequent implementation gate.
- Plugin inputs are bounded to 64 KiB, outputs to 256 KiB, identifiers are namespaced, nested JSON schemas are validated, declared timeout budgets are reported (not forcibly preempted), and calls are recorded by the Agent Kernel's existing tool-call/trace evidence pipeline.
- Hardware SDK/compiler/runtime plugins remain in the dedicated Hardware Worker and its existing `heteroforge.hardware_adapters` boundary. Do not load vendor SDKs into the API or Agent Worker.

The current Agent Worker is a separate process from the API, but it is not yet a hardened per-plugin OS/container sandbox. Plugin execution timeouts are currently measured and reported after return, not forcibly interrupted. Only signed, explicitly allowlisted code from an administrator-controlled plugin source should be enabled. Untrusted third-party plugins require the next isolation stage (separate plugin worker/container, constrained filesystem/network, resource quotas and RPC protocol) before production enablement.

## 5. Plugin author workflow

1. Implement a plugin object with `manifest()` and `execute()`.
2. Create a capabilities JSON file and declare the entry point in `pyproject.toml`.
3. Generate an Ed25519 key pair with `python scripts/generate_plugin_trust_key.py --private-key /secure/path/hforge-plugin-signing.pem`; the command prints the raw public key in Base64. Keep the private key offline and store only that Base64 public key in `HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS` (JSON object keyed by `key_id`).
4. Run `scripts/sign_atomic_plugin.py` with explicit installed file paths to generate the signed manifest before building the wheel.
5. Install the wheel into the Agent Worker image, configure `HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS={"<key_id>":"<base64-raw-public-key>"}`, `HETEROFORGE_TRUSTED_ATOMIC_PLUGINS=<entry-point-id>`, and `HETEROFORGE_LOAD_ATOMIC_PLUGINS=true` only in that worker.
6. Verify `/api/agent/capabilities/catalog`, then use `list_atomic_capabilities` in an Agent session. Never advertise a capability as production-ready without integration tests and real evidence.

## 6. Current scope and next hardening gates

v0.9.3 delivers the common contract, signed metadata discovery, allowlisted worker loading, read-only Agent tool exposure, API catalog and authoring template. It does not claim a per-plugin container sandbox, dynamic hot reload, external plugin marketplace, generic side-effect approval execution, or vendor-specific device validation. These are explicit subsequent engineering gates, not simulated features.
