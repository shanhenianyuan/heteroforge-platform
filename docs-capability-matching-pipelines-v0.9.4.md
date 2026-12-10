# HeteroForge v0.9.4 — Capability Matching and Pipeline Composition

## Scope

This release deliberately focuses on two core model-factory capabilities: evidence-aware atomic capability matching and deterministic composition of the four model-production pipelines. It does not expand approval workflows, dashboards, marketplaces, or unrelated administration surfaces.

## Capability matching

`POST /api/agent/capabilities/match` accepts task type, accelerator vendor/model, framework/version, compiler/runtime versions, required evidence types, and evidence records keyed by capability ID. The matcher:

1. applies hard compatibility filters for declared task, vendor, device, framework and version constraints;
2. ranks remaining candidates using matched dimensions, loaded state and verified evidence coverage/reliability;
3. returns explicit rejection reasons and the evidence basis for each candidate.

Plugin manifests may declare `compatibility` metadata:

```json
{
  "vendors": ["nvidia", "muxi"],
  "hardware_models": ["mtt-s4000"],
  "frameworks": {"pytorch": {"min": "2.1.0", "max": "2.6.0"}},
  "versions": {"compiler": {"min": "1.0.0"}},
  "task_types": ["heterogeneous_migration"],
  "evidence_types": ["compile_log", "binary_artifact"]
}
```

Missing compatibility fields mean “not constrained by this declaration”, not “verified compatible”. The API never imports third-party plugin code. A metadata match is not proof that a device operation works; production routing must require successful execution evidence from the exact hardware, framework, compiler and runtime fingerprint.

## Four pipeline composition

`GET /api/agent/capabilities/pipelines` exposes the four stable pipeline templates. `POST /api/agent/capabilities/pipelines/{pipeline_id}/compose` composes a dependency-ordered DAG by matching implementations for every required stage:

- `training_optimization`
- `inference_optimization`
- `model_lightening`
- `heterogeneous_migration`

Each node includes the selected implementation, alternatives, required evidence, executability and dependencies. Missing implementations remain explicit unresolved nodes; the composer never silently drops required stages or fabricates a native implementation. `ready_for_execution` is emitted only when every stage has a loaded compatible implementation. Otherwise the plan is `needs_capability_binding`.

## Agent Kernel integration

The native Agent Kernel tool registry exposes two planning tools:

- `match_atomic_capabilities`: discover and rank implementations from the worker-visible signed catalog.
- `compose_model_factory_pipeline`: create a four-pipeline dependency DAG from the same catalog and task context.

These are read-only planning tools. They do not claim to launch compilation, training, profiling or device work. Actual execution remains owned by the corresponding native service or dedicated hardware worker and must return structured artifacts/evidence to the pipeline state.

## API examples

```http
POST /api/agent/capabilities/match
Content-Type: application/json
```

```json
{
  "task_type": "heterogeneous_migration",
  "hardware": {"vendor": "muxi", "model": "mtt-s4000", "runtime_version": "1.2.0"},
  "framework": {"name": "pytorch", "version": "2.5.1"},
  "required_evidence": ["compile_log", "binary_artifact"]
}
```

```http
POST /api/agent/capabilities/pipelines/heterogeneous_migration/compose
Content-Type: application/json
```

The request body uses the same hardware/framework/evidence context. The response is a DAG composition plan, not a claim that the tasks have been dispatched or executed.

## Validation

- Contract tests cover compatibility metadata validation and version bounds.
- Matcher tests cover hard filters, framework-version rejection and evidence-aware ranking.
- Pipeline tests cover all four DAGs, unresolved-stage preservation and selected plugin binding.
- Existing Agent Kernel, Agent Server, ForgeShell, desktop, workflow and Model Factory regression tests remain in the suite.
