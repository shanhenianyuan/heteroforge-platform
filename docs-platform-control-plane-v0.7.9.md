# HeteroForge Platform Control Plane v0.7.9

## 1. Design intent

The platform borrows Kubernetes control-plane mechanics rather than reproducing the Kubernetes scheduler or API server:

- declare desired state through versioned API resources;
- persist resource generation and optimistic `resourceVersion`;
- let independent controllers continuously reconcile desired state with observed state;
- express readiness and failure through Conditions;
- isolate execution into dedicated workers;
- make retries at-least-once but idempotency-keyed;
- use finalizer/tombstone semantics for graceful deletion;
- extend the platform through signed, namespaced plugins.

HeteroForge remains the owner of its own Native Agent Kernel, model factory domain and hardware execution evidence. Kubernetes is an optional future deployment target, not a mandatory dependency for the Compose edition.

## 2. Resource model

| Resource | Spec / desired state | Observed status | Reconciler / executor |
|---|---|---|---|
| Project | source manifest, target hardware, constraints | diagnosis state and evidence | project services / Agent Runtime |
| AgentRun | task, budget, model and policy context | checkpoints, traces, lane state | Agent Worker + SuperAgent lanes |
| WorkflowDefinition | DAG, namespace, labels, plugin step references | generation, Conditions, active/deleted | Workflow Controller |
| WorkflowRun | immutable workflow generation snapshot | node runs, approval gates, final state | Workflow Controller + Task Worker |
| ModelFactoryOptimizationJob | optimization domain, objective, workload, constraints | plan, trials, hardware job and evidence | Model Factory services + Hardware Worker |
| RSIProposal | hypothesis, target lane, replay/evaluation plan | candidate, validated, approved, rolled back | RSI Worker + replay/evaluation gates |
| SkillDeployment | skill version, cohort and rollout policy | canary metrics and rollback state | Skill deployment/evaluation services |

The WorkflowDefinition currently has the fullest Kubernetes-style resource lifecycle. Other platform subsystems keep their own specialized models and state machines; they are not all presented as CRDs before their controllers and version semantics are implemented.

## 3. Workflow resource lifecycle

```text
API Create/Patch
   │  generation++, resourceVersion++
   ▼
Desired Resource (DB)
   │
   ▼
Workflow Controller Reconcile
   ├── validate DAG and allowed plugin steps
   ├── set observedGeneration
   ├── update Ready/Degraded Conditions
   ├── queue immutable WorkflowRun snapshots
   └── graceful deletion finalizer
          │
          ▼
WorkflowRun Controller
   ├── claim with lease/heartbeat
   ├── create child Task with idempotency key
   ├── pause for human approval
   ├── retry safely after lease expiry
   └── terminal: Succeeded / Failed / CompletedWithErrors / Cancelled
```

A user may create or update a Workflow while a previous Run is executing. That Run remains pinned to its original spec snapshot and generation. A new Run can only be submitted after the controller has observed the new generation and marked the definition active.

Deletion sets `desired_state=absent`, immediately blocks new Runs, and retains historical Runs. If active Runs exist, the resource remains `deleting` but is not polled in a hot loop; it is reconciled again after active Runs become terminal. A deleting or deleted resource cannot be patched.

## 4. Controller and worker boundaries

Controllers observe state and make idempotent state transitions. They do not directly run long GPU tasks in the API process. Runtime workers perform LLM/tool execution, hardware workers perform SDK/Kernel execution, and specialized workers process policy learning, oversight, RSI and co-evolution. Worker heartbeat, lease expiry, bounded retries and safe failure states are persisted for recovery.

At-least-once execution is intentional: a process can crash after an external side effect but before recording success. Therefore every plugin and external action must honor the stable idempotency key or provide a reconciliation/read-after-write operation. Exactly-once execution is not claimed.

## 5. Extension contracts

Plugins use namespaced node types such as `vendor.nvidia.kernel_profile`. Each distribution declares an API version, entry point, step types and complete file digest list. An Ed25519 signature covers the canonical manifest. Runtime discovery checks the signing key against an operator-managed public-key trust store and checks every package file hash before import.

Signed code is still executable code. The current plugin runtime is a trusted-plugin model inside a restricted controller container, not an adversarial sandbox. Untrusted third-party plugin execution requires a separate isolated runner.

## 6. Desktop interaction

The Tauri desktop client connects to a local Compose backend or a remote HTTPS API. API base URL is persistent; bearer tokens are session-only in the frontend. The desktop app offers workflow authoring, existing DAG editing with `resourceVersion` compare-and-swap, graceful deletion, run observation, approval and signed update checks. Signed Tauri updates use HTTPS and a release updater manifest generated by CI.

## 7. Planned control-plane evolution

The next hardening steps are to add full `generation/resourceVersion/conditions` lifecycle to ModelFactoryOptimizationJob, central event/outbox transport, durable audit outbox, controller leader-election/HA tests, a plugin sandbox runtime, OIDC/SSO, project-level tenancy and a Helm deployment chart. These are explicitly not implied by the current Workflow Controller resource semantics.
