# HeteroForge Plugin Extension Points

HeteroForge has specialized extension boundaries for different execution classes. They are intentionally not loaded into the same process and have distinct trust policies.

## 1. Atomic capability plugins

Use `atomic_capability_template/` for external, reusable business/engineering capabilities (dataset inspection, evaluation connectors, experiment metadata, workflow helpers, etc.). Plugins register `heteroforge.atomic_capabilities` entry points and must ship a signed `heteroforge_plugin.json`.

- The Agent Worker is the only process allowed to import explicitly trusted atomic plugin code.
- Direct Agent tools expose only read-only capabilities. Side-effect capabilities are catalog-visible but disabled in v0.9.3; generic approval-gated workflow execution is a follow-on integration gate.
- Plugin IDs and capability IDs are namespaced; inputs/outputs are schema-validated and bounded.
- See [Atomic Capability Platform](../docs-atomic-capability-platform-v0.9.3.md) for signing, installation and runtime configuration.

## 2. Hardware adapter plugins

Install hardware plugins into both the API metadata environment and the dedicated Hardware Worker image/environment as appropriate. The platform discovers entry points from `heteroforge.hardware_adapters` using an explicit adapter allowlist. This existing adapter path does not yet share the atomic plugin Ed25519 manifest requirement.

The template in `vendorx_adapter/` deliberately does not implement compile/execute methods. Those methods must call documented SDK APIs in the exact tested SDK/runtime image. Never report `configured=true` or a capability as supported before a real device test.

For production plugins, test driver/runtime/compiler/operator-library/profiler version fingerprint, device discovery and health, dtype/layout/shape constraints, bounded compile and launch, numerical correctness, profiler capture/export/normalization, and serving backend compatibility.

## 3. Workflow step plugins

Workflow-controller extensions register `heteroforge.workflow_actions` entry points. They use signed distributions and an explicit step-type allowlist. Use these for declarative DAG nodes that need controller retry/idempotency semantics; side effects must be modeled as explicit workflow steps with approval gates.

Do not import vendor SDKs into the API or Agent Worker. Keep device-specific execution inside the dedicated Hardware Worker and its `heteroforge.hardware_adapters` boundary.
