"""MCP stdio bridge exposing HeteroForge's model-factory planning capabilities.

This process is launched by DeepSeek Harness as an MCP child process. stdout is
reserved for JSON-RPC messages; diagnostics must only go to stderr.
"""
from __future__ import annotations

from ..release import RELEASE_VERSION
import json
import os
import sys
import traceback
from typing import Any

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2024-11-05")
PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _text_result(value: Any) -> dict[str, Any]:
    encoded = _json(value)
    return {"content": [{"type": "text", "text": encoded}], "structuredContent": value, "isError": False}


def _tool_specs() -> list[dict[str, Any]]:
    from ..services.recurrent_depth import Request as DepthRequest
    from ..services.treecode_catalog import TREECODE_INPUT_SCHEMA
    obj = {"type": "object", "properties": {}, "additionalProperties": True}
    return [
        {"name":"hforge_algorithm_evolution","description":"Read-only graph extraction, runtime_catalog, hardware_capabilities (hardware_id), hardware_contract (hardware_id and request), failure_atoms (project failure evidence and retests), hub_list, hub_synthesis (run_id and limit), hub_options (run_id), hub_status (hub_id), hub_report (hub_id and ticket), budget_preview (config), budget_list, budget_status (budget_id), workload_streams, workload_profile (stream and seconds), state_compare (before and after state manifests and mode), state_transition (step), runtime_contract (before and after), dual_probe (two metrics snapshots in window), plugin_schema, plugin_list, plugin_resolve (plugins), plugin_derive (active digest), synthesize from spec.runtime, plan, list, inspect measured Pareto frontier, archives or TEC knowledge. Requires scoped project.","inputSchema":obj},
        {"name":"hforge_algorithm_atoms","description":"Read algorithm catalogue, scoped joint candidate search, candidate history or signed evidence audit. No campaign dispatch or deployment.","inputSchema":obj},
        {"name":"hforge_algorithm_reference","description":"Bounded CPU algorithm reference comparison, never model quality or GPU evidence.","inputSchema":obj},
        {"name":"hforge_recurrent_depth","description":"Plan recurrent depth memory and execution constraints or evaluate supplied CPU tensors. No deployment.","inputSchema":DepthRequest.model_json_schema()},
        {"name":"hforge_treecode_reference","description":"Bounded CPU Treecode Attention comparison on caller-supplied causal Q/K/V tensors; no GPU, model, or deployment evidence.","inputSchema":TREECODE_INPUT_SCHEMA},
        {"name":"hforge_list_atom_patterns","description":"List execution pattern definitions and conceptual model-atom relations; no hardware compatibility claims.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"model_atom":{"type":"string"}},"additionalProperties":False}},
        {"name":"hforge_get_kernel_source_candidate","description":"Retrieve exact existing Kernel source by ID and expected SHA256 from execution plan. Never executes source.","inputSchema":{"type":"object","properties":{"kernel_id":{"type":"integer"},"expected_source_hash":{"type":"string"}},"required":["kernel_id","expected_source_hash"],"additionalProperties":False}},
        {"name":"hforge_plan_atom_patterns","description":"Classify actual explicit model graph nodes, preserve dependencies and retrieve existing Kernel source references and re-audited historical RSI evidence. Unknown ops remain unmapped. Read-only.","inputSchema":obj},
        {"name":"hforge_inference_search_space","description":"Inference strategy catalog, extend, history, generate, learn; project scoped, research only.","inputSchema":obj},
        {"name":"hforge_kernel_rsi_action","description":"Persistent Kernel RSI episode: feedback (recent project trials, optional episode_id), create, get, propose, submit, advance, dispatch, evaluate or offline compare/abba/native_bits. Requires project scope; dispatch queues real Worker jobs.","inputSchema":obj},
        {
            "name": "hforge_get_project_context",
            "description": "Read the current HeteroForge project and model-factory context. Does not modify resources.",
            "inputSchema": obj,
        },
        {
            "name": "hforge_list_atomic_capabilities",
            "description": "Discover available HeteroForge atomic capabilities and their declared domains. Does not execute them.",
            "inputSchema": obj,
        },
        {
            "name": "hforge_match_atomic_capabilities",
            "description": "Match atomic capabilities to a task, target hardware, framework, versions, and required evidence. Planning only.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task_type": {"type": "string"},
                    "task": {"type": "string"},
                    "hardware": {"type": "object"},
                    "framework": {"type": "object"},
                    "compiler_version": {"type": "string"},
                    "runtime_version": {"type": "string"},
                    "required_evidence": {"type": "array", "items": {"type": "string"}},
                    "evidence": {"type": "object"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "additionalProperties": True,
            },
        },
        {
            "name": "hforge_search_hardware_profiles",
            "description": "Search all FlagTree hardware compiler backends and target variants. Device SKU specifications remain unknown until a real Hardware Worker probe.",
            "inputSchema": {"type":"object","properties":{"query":{"type":"string"},"kind":{"type":"string"}},"additionalProperties":True},
        },
        {
            "name": "hforge_get_hardware_profile",
            "description": "Read the full capability profile for one FlagTree backend, including compiler/TLE, memory, compute, parallelism, communication and profiler evidence status.",
            "inputSchema": {"type":"object","properties":{"backend_id":{"type":"string"},"hardware_id":{"type":"integer"}},"required":["backend_id"],"additionalProperties":True},
        },
        {
            "name": "hforge_search_model_profiles",
            "description": "Search curated current mainstream open-weight and hosted model profiles, including exact weight availability and source metadata.",
            "inputSchema": {"type":"object","properties":{"query":{"type":"string"},"weights_status":{"type":"string"}},"additionalProperties":True},
        },
        {
            "name": "hforge_get_model_profile",
            "description": "Read one model's architecture, weight availability, license, context, modality and serving profile.",
            "inputSchema": {"type":"object","properties":{"model_id":{"type":"string"}},"required":["model_id"],"additionalProperties":True},
        },
        {
            "name": "hforge_build_model_ir",
            "description": "Build a typed unified model IR from explicit config and optional exported graph; supports explicit model_config.state_manifest, validates dependencies, cycles, dtypes and dynamic control flow and never invents graph nodes.",
            "inputSchema": {"type":"object","properties":{"model_id":{"type":"string"},"model_config":{"type":"object"},"graph_document":{"type":"object"}},"required":["model_config"],"additionalProperties":True},
        },
        {
            "name": "hforge_inspect_model_artifacts",
            "description": "Dynamically inspect caller-supplied model config, tokenizer metadata and weight manifest; metadata only, no Hub download or weight loading.",
            "inputSchema": {"type":"object","properties":{"repository_id":{"type":"string"},"revision":{"type":"string"},"license_id":{"type":"string"},"model_config":{"type":"object"},"tokenizer_config":{"type":"object"},"weight_manifest":{"type":"array","items":{"type":"object"}}},"required":["model_config"],"additionalProperties":True},
        },
        {
            "name": "hforge_evaluate_model_hardware_compatibility",
            "description": "Assess candidate model-to-FlagTree backend paths without claiming runtime or SKU readiness.",
            "inputSchema": {"type":"object","properties":{"model_id":{"type":"string"},"model_profile":{"type":"object"},"backend_id":{"type":"string"},"hardware_id":{"type":"integer"}},"required":["backend_id"],"additionalProperties":True},
        },
        {
            "name": "hforge_recommend_kernel_level",
            "description": "Recommend L1 portable DSL, L2 hardware-aware DSL or L3 native kernel based on operator complexity, backend compiler features, live probe and verified history.",
            "inputSchema": {"type":"object","properties":{"backend_id":{"type":"string"},"hardware_id":{"type":"integer"},"operator":{"type":"string"},"shape":{"type":["object","string"]},"dtype":{"type":"string"},"history":{"type":"array","items":{"type":"object"}}},"required":["backend_id","operator"],"additionalProperties":True},
        },
        {
            "name": "hforge_evaluate_kernel_validation_gate",
            "description": "Evaluate distinct compile, real execution, numerical correctness, profiler, autotune and regression gates; simulated evidence is never promoted.",
            "inputSchema": {"type":"object","properties":{"evidence":{"type":"object"},"job_ids":{"type":"object"},"project_id":{"type":"integer"},"hardware_id":{"type":"integer"}},"additionalProperties":True},
        },
        {
            "name": "hforge_build_kernel_validation_plan",
            "description": "Build a dependency-ordered, non-dispatching Hardware Worker plan for real compile, execute, correctness, profiler, autotune and regression with evidence hashes.",
            "inputSchema": {"type":"object","properties":{"project_id":{"type":"integer"},"hardware_id":{"type":"integer"},"backend_id":{"type":"string"},"kernel_key":{"type":"string"},"source_hash":{"type":"string"},"reference_hash":{"type":"string"},"test_manifest_hash":{"type":"string"},"workload_hash":{"type":"string"},"search_space":{"type":"object"}},"required":["hardware_id","kernel_key","source_hash","reference_hash","test_manifest_hash","workload_hash"],"additionalProperties":True},
        },
        {
            "name": "hforge_compose_model_factory_pipeline",
            "description": "Compose a capability-aware DAG plan for one of HeteroForge's four model-factory pipelines. Planning only; does not execute jobs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "pipeline_id": {"type": "string", "enum": ["training_optimization", "inference_optimization", "model_lightening", "heterogeneous_migration"]},
                    "task_type": {"type": "string"},
                    "hardware": {"type": "object"},
                    "framework": {"type": "object"},
                    "model": {"type": "object"},
                    "compiler_version": {"type": "string"},
                    "runtime_version": {"type": "string"},
                    "required_evidence": {"type": "array", "items": {"type": "string"}},
                    "evidence": {"type": "object"},
                },
                "required": ["pipeline_id"],
                "additionalProperties": True,
            },
        },
        {"name":"hforge_search_model_atoms","description":"Search evidence-backed, deduplicated architecture atoms such as MLA, DSA, Lightning Indexer, CSA, HCA, mHC, CSA2, CED, Engram, DSpark, MoE and MTP.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"category":{"type":"string"},"limit":{"type":"integer"}},"additionalProperties":True}},
        {"name":"hforge_get_model_atom_profile","description":"Read the complete profile of one model atom: mechanism, tensor/state contract, constraints, tuning knobs, model lineage and source evidence.","inputSchema":{"type":"object","properties":{"atom_key":{"type":"string"}},"required":["atom_key"],"additionalProperties":True}},
        {"name":"hforge_search_inference_engines","description":"Search upstream engine profiles, capabilities, source links, documented hardware paths and local verification state for vLLM, SGLang, TensorRT-LLM, DeepInfer, LMDeploy, llama.cpp, MLC LLM and TGI.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"additionalProperties":True}},
        {"name":"hforge_get_inference_engine_profile","description":"Read an inference engine profile and its operator-level support evidence. Upstream documentation is not local installation or benchmark proof.","inputSchema":{"type":"object","properties":{"engine_key":{"type":"string"}},"required":["engine_key"],"additionalProperties":True}},
        {"name":"hforge_search_inference_operators","description":"Search the normalized inference operator/kernel catalog and optionally filter by serving engine.","inputSchema":{"type":"object","properties":{"query":{"type":"string"},"engine":{"type":"string"},"limit":{"type":"integer"}},"additionalProperties":True}},
        {"name":"hforge_get_model_knowledge_graph","description":"Return live model-atom-engine-operator-hardware knowledge graph nodes and evidence-bearing edges; optionally filter to one model.","inputSchema":{"type":"object","properties":{"model_id":{"type":"string"},"limit":{"type":"integer"}},"additionalProperties":True}},
        {"name":"hforge_analyze_model_engine_hardware_path","description":"Rank candidate inference engines for a model and FlagTree backend by documented atom/operator coverage. Does not claim local runtime compatibility or performance.","inputSchema":{"type":"object","properties":{"model_id":{"type":"string"},"backend_id":{"type":"string"}},"required":["model_id","backend_id"],"additionalProperties":True}},
        {"name":"hforge_ingest_model_architecture_snapshot","description":"Persist a metadata-only model architecture snapshot from an explicit immutable repository revision and config. Duplicate config hashes are idempotent; unknown layers stay pending review; no Hub download, custom code or weights are executed.","inputSchema":{"type":"object","properties":{"repository_id":{"type":"string"},"revision":{"type":"string"},"model_id":{"type":"string"},"model_name":{"type":"string"},"model_config":{"type":"object"},"tokenizer_config":{"type":"object"},"weight_manifest":{"type":"array","items":{"type":"object"}},"source_url":{"type":"string"}},"required":["repository_id","revision","model_config"],"additionalProperties":True}},
        {"name":"hforge_discover_and_ingest_model_architecture","description":"Fetch pinned config.json and optionally scan up to eight architecture Python files with bounded AST-only symbol extraction; strict Hugging Face host allow-list and byte limits; never imports/executes remote code or downloads weights. Then deduplicates and persists architecture atoms.","inputSchema":{"type":"object","properties":{"repository_id":{"type":"string"},"revision":{"type":"string"},"model_id":{"type":"string"},"model_name":{"type":"string"},"include_source_scan":{"type":"boolean"}},"required":["repository_id","revision"],"additionalProperties":True}},
    ]


def _registry(*, load_code: bool = True):
    from ..agent_kernel.atomic_capabilities import get_atomic_capability_registry
    registry = get_atomic_capability_registry()
    registry.discover(load_code=load_code)
    return registry


def _call_tool(name: str, arguments: dict[str, Any], *, project_id_override: int | None = None, load_code: bool = True) -> Any:
    project_id = int(project_id_override if project_id_override is not None else (os.getenv("HFORGE_DSH_PROJECT_ID", "0") or 0))
    if name == "hforge_get_project_context":
        from ..db import SessionLocal
        from ..models import Project, Hardware
        db = SessionLocal()
        try:
            project = db.get(Project, project_id) if project_id else None
            if project_id and project is None:
                raise ValueError(f"HeteroForge project {project_id} does not exist")
            target_hardware = db.get(Hardware, project.target_hardware_id) if project and project.target_hardware_id else None
            try:
                model_profile = json.loads(project.model_profile_json or "{}") if project else {}
            except (TypeError, json.JSONDecodeError):
                model_profile = {}
            try:
                source_manifest = json.loads(project.source_manifest_json or "{}") if project else {}
            except (TypeError, json.JSONDecodeError):
                source_manifest = {}
            return {
                "project": ({"id": project.id, "name": project.name, "model_name": project.model_name,
                             "reference_hardware": project.reference_hardware,
                             "target_hardware": ({"id": target_hardware.id, "vendor": target_hardware.vendor,
                                                  "name": target_hardware.name, "architecture": target_hardware.architecture,
                                                  "sdk_name": target_hardware.sdk_name, "sdk_version": target_hardware.sdk_version}
                                                 if target_hardware else None),
                             "source_available": bool(project.source_path and project.source_hash),
                             "source_hash": project.source_hash,
                             "model_profile": model_profile, "source_manifest": source_manifest}
                            if project else None),
                "agent_backend": "deepseek_harness",
                "model_factory_domains": ["training", "inference", "model_lightening", "heterogeneous_migration"],
                "note": "Context only. Hardware execution and benchmark claims require worker-generated evidence.",
            }
        finally:
            db.close()

    if name == "hforge_algorithm_evolution":
        from ..db import SessionLocal
        from ..services.algorithm_evolution import action
        with SessionLocal() as db:
            return action(db,arguments,project_id or None,read_only=True)
    if name == "hforge_algorithm_atoms":
        from ..db import SessionLocal
        from ..services.algorithm_atoms import read_action
        with SessionLocal() as db:
            return read_action(db,arguments,project_id or None)
    if name == "hforge_algorithm_reference":
        from ..services.algorithm_reference import evaluate
        return evaluate(arguments)
    if name == "hforge_recurrent_depth":
        from ..services.recurrent_depth import evaluate
        return evaluate(arguments)
    if name == "hforge_treecode_reference":
        from ..services.treecode_attention import evaluate
        return evaluate(arguments)

    if name in {"hforge_list_atom_patterns", "hforge_plan_atom_patterns", "hforge_get_kernel_source_candidate"}:
        from ..db import SessionLocal
        from ..services import execution_atoms as ea
        with SessionLocal() as db:
            if name == "hforge_list_atom_patterns":
                return ea.catalogue(db, arguments.get("query", ""), arguments.get("model_atom", ""))
            if name == "hforge_get_kernel_source_candidate":
                return ea.get_source_candidate(db, arguments.get("kernel_id"), arguments.get("expected_source_hash"))
            return ea.plan(db, arguments, project_scope=project_id or None)

    intelligence_tools = {"hforge_search_model_atoms", "hforge_get_model_atom_profile", "hforge_search_inference_engines",
        "hforge_get_inference_engine_profile", "hforge_search_inference_operators", "hforge_get_model_knowledge_graph",
        "hforge_analyze_model_engine_hardware_path", "hforge_ingest_model_architecture_snapshot",
        "hforge_discover_and_ingest_model_architecture"}
    if name in intelligence_tools:
        from ..db import SessionLocal
        from ..services import model_intelligence as mi
        db = SessionLocal()
        try:
            if name == "hforge_search_model_atoms": return mi.list_atoms(db, arguments.get("query", ""), arguments.get("category", ""), int(arguments.get("limit",100)))
            if name == "hforge_get_model_atom_profile": return mi.get_atom(db, arguments.get("atom_key", "")) or {"error":"model_atom_not_found"}
            if name == "hforge_search_inference_engines": return mi.list_engines(db, arguments.get("query", ""), int(arguments.get("limit",50)))
            if name == "hforge_get_inference_engine_profile": return mi.get_engine(db, arguments.get("engine_key", "")) or {"error":"inference_engine_not_found"}
            if name == "hforge_search_inference_operators": return mi.list_operators(db, arguments.get("query", ""), arguments.get("engine", ""), int(arguments.get("limit",100)))
            if name == "hforge_get_model_knowledge_graph": return mi.model_graph(db, arguments.get("model_id", ""), int(arguments.get("limit",300)))
            if name == "hforge_analyze_model_engine_hardware_path": return mi.model_engine_hardware_plan(db, arguments.get("model_id", ""), arguments.get("backend_id", ""))
            if name == "hforge_ingest_model_architecture_snapshot": return mi.ingest_model_snapshot(db,
                repository_id=arguments.get("repository_id", ""), revision=arguments.get("revision", ""),
                model_config=arguments.get("model_config", {}), model_id=arguments.get("model_id", ""),
                model_name=arguments.get("model_name", ""), tokenizer_config=arguments.get("tokenizer_config"),
                weight_manifest=arguments.get("weight_manifest"), source_url=arguments.get("source_url", ""))
            if name == "hforge_discover_and_ingest_model_architecture": return mi.discover_and_ingest_model_snapshot(db,
                repository_id=arguments.get("repository_id", ""), revision=arguments.get("revision", ""),
                model_id=arguments.get("model_id", ""), model_name=arguments.get("model_name", ""),
                include_source_scan=arguments.get("include_source_scan", True))
        finally:
            db.close()

    if name.startswith("hforge_") and name not in {"hforge_get_project_context", "hforge_list_atomic_capabilities",
            "hforge_match_atomic_capabilities", "hforge_compose_model_factory_pipeline"}:
        from ..services.model_hardware_profiles import (list_hardware_profiles, get_hardware_profile,
            list_model_profiles, get_model_profile, build_unified_model_ir, inspect_model_artifact_manifest, model_hardware_compatibility,
            recommend_kernel_level, evaluate_validation_state, build_kernel_validation_plan, enrich_hardware_profile_from_inventory)
        if name == "hforge_search_hardware_profiles":
            return list_hardware_profiles(arguments.get("query", ""), arguments.get("kind", ""))
        if name == "hforge_get_hardware_profile":
            result = get_hardware_profile(arguments.get("backend_id", ""))
            if arguments.get("hardware_id") is not None:
                from ..db import SessionLocal
                from ..models import Hardware
                db = SessionLocal()
                try:
                    record = db.get(Hardware, int(arguments["hardware_id"]))
                    if not record: return {"error":"hardware_inventory_not_found"}
                    from ..services.model_hardware_profiles import resolve_backend_id
                    if resolve_backend_id(record.vendor) != arguments.get("backend_id", "").lower():
                        return {"error":"hardware_backend_mismatch"}
                    result = enrich_hardware_profile_from_inventory(db, record) or result
                finally: db.close()
            return result or {"error":"hardware_profile_not_found"}
        if name == "hforge_search_model_profiles":
            return list_model_profiles(arguments.get("query", ""), arguments.get("weights_status", ""))
        if name == "hforge_get_model_profile":
            return get_model_profile(arguments.get("model_id", "")) or {"error":"model_profile_not_found"}
        if name == "hforge_inspect_model_artifacts":
            return inspect_model_artifact_manifest(arguments.get("model_config", {}),
                repository_id=arguments.get("repository_id"), revision=arguments.get("revision"),
                tokenizer_config=arguments.get("tokenizer_config"), weight_manifest=arguments.get("weight_manifest"),
                license_id=arguments.get("license_id"))
        if name == "hforge_build_model_ir":
            return build_unified_model_ir(arguments.get("model_config", {}), arguments.get("graph_document"), arguments.get("model_id"))
        if name == "hforge_evaluate_model_hardware_compatibility":
            supplied_profile = arguments.get("model_profile")
            model = supplied_profile if isinstance(supplied_profile, dict) else get_model_profile(arguments.get("model_id", ""))
            hardware = get_hardware_profile(arguments.get("backend_id", ""))
            if arguments.get("hardware_id") is not None:
                from ..db import SessionLocal
                from ..models import Hardware
                db = SessionLocal()
                try:
                    record = db.get(Hardware, int(arguments["hardware_id"]))
                    if not record: return {"error":"hardware_inventory_not_found"}
                    from ..services.model_hardware_profiles import resolve_backend_id
                    if resolve_backend_id(record.vendor) != arguments.get("backend_id", "").lower():
                        return {"error":"hardware_backend_mismatch"}
                    hardware = enrich_hardware_profile_from_inventory(db, record) or hardware
                finally: db.close()
            if not model or not hardware: return {"error":"model_or_hardware_profile_not_found"}
            return model_hardware_compatibility(model, hardware)
        if name == "hforge_recommend_kernel_level":
            hardware = get_hardware_profile(arguments.get("backend_id", ""))
            if arguments.get("hardware_id") is not None:
                from ..db import SessionLocal
                from ..models import Hardware
                db = SessionLocal()
                try:
                    record = db.get(Hardware, int(arguments["hardware_id"]))
                    if not record: return {"error":"hardware_inventory_not_found"}
                    from ..services.model_hardware_profiles import resolve_backend_id
                    if resolve_backend_id(record.vendor) != arguments.get("backend_id", "").lower():
                        return {"error":"hardware_backend_mismatch"}
                    hardware = enrich_hardware_profile_from_inventory(db, record) or hardware
                finally: db.close()
            if not hardware: return {"error":"hardware_profile_not_found"}
            return recommend_kernel_level(arguments.get("operator", ""), arguments.get("shape", {}),
                arguments.get("dtype", "unknown"), hardware, arguments.get("history", []))
        if name == "hforge_inference_search_space":
            from ..services.inference_search_space import execute_action
            from ..db import SessionLocal
            if not project_id: raise ValueError("project_scope_required")
            with SessionLocal() as db:
                result=execute_action(db,arguments,project_scope=project_id); db.commit(); return result
        if name == "hforge_kernel_rsi_action":
            from ..services.kernel_rsi import execute_action
            from ..db import SessionLocal
            with SessionLocal() as db:
                result = execute_action(db, arguments, project_scope=project_id)
                db.commit()
                return result
        if name == "hforge_evaluate_kernel_validation_gate":
            if "job_ids" in arguments:
                from ..services.kernel_evidence import audit_kernel_evidence
                from ..db import SessionLocal
                pid = arguments.get("project_id") or project_id
                if project_id and pid != project_id: raise ValueError("project_scope_violation")
                with SessionLocal() as db:
                    return audit_kernel_evidence(db, pid, arguments.get("hardware_id"), arguments["job_ids"])
            return {**evaluate_validation_state(arguments.get("evidence", arguments)), "evidence_mode":"hypothetical_flags", "promotion_authorized":False}
        if name == "hforge_build_kernel_validation_plan":
            pid = int(arguments.get("project_id") or project_id or 0)
            if not pid: raise ValueError("project_id is required; bind the HeteroForge session to a project")
            if project_id and pid != project_id: raise ValueError("project_scope_violation")
            from ..db import SessionLocal
            from ..models import Project, Hardware
            db = SessionLocal()
            try:
                if not db.get(Project, pid): raise ValueError("project_not_found")
                hardware_row = db.get(Hardware, int(arguments.get("hardware_id", 0)))
                if not hardware_row: raise ValueError("hardware_inventory_not_found")
                from ..services.model_hardware_profiles import resolve_backend_id
                inventory_backend = resolve_backend_id(hardware_row.vendor)
                requested_backend = arguments.get("backend_id") or inventory_backend
                if not inventory_backend or requested_backend != inventory_backend: raise ValueError("hardware_backend_mismatch")
                plan = build_kernel_validation_plan(project_id=pid, hardware_id=hardware_row.id,
                    backend_id=requested_backend, kernel_key=arguments.get("kernel_key", ""),
                    source_hash=arguments.get("source_hash", ""), reference_hash=arguments.get("reference_hash", ""),
                    test_manifest_hash=arguments.get("test_manifest_hash", ""), workload_hash=arguments.get("workload_hash", ""),
                    search_space=arguments.get("search_space"))
                from ..adapters.registry import get_adapter
                plan["inventory"] = {"vendor":hardware_row.vendor,"name":hardware_row.name,"status":hardware_row.status,
                                     "is_demo":bool(hardware_row.is_demo)}
                plan["adapter_manifest"] = get_adapter(hardware_row.vendor).manifest()
                plan["execution_readiness"] = "eligible_for_worker_probe" if hardware_row.status == "online" and not hardware_row.is_demo else "blocked"
                return plan
            finally: db.close()

    registry = _registry(load_code=load_code)
    catalog = registry.catalog()
    if name == "hforge_list_atomic_capabilities":
        from ..agent_kernel.atomic_capabilities import ATOMIC_DOMAINS
        return {"domains": ATOMIC_DOMAINS, "capabilities": catalog,
                "count": len(catalog), "rejected_plugins": registry.rejected()}
    if name == "hforge_match_atomic_capabilities":
        from ..agent_kernel.capability_matcher import match_capabilities
        request = dict(arguments)
        limit = request.pop("limit", 10)
        return match_capabilities(catalog, request, limit=limit)
    if name == "hforge_compose_model_factory_pipeline":
        from ..agent_kernel.pipeline_composer import compose_pipeline
        request = dict(arguments)
        pipeline_id = str(request.pop("pipeline_id"))
        from ..db import SessionLocal
        with SessionLocal() as db:
            return compose_pipeline(pipeline_id, catalog, request, db=db, project_scope=project_id or None)
    raise ValueError(f"Unknown HeteroForge MCP tool: {name}")


def _dispatch(message: dict[str, Any]) -> dict[str, Any] | None:
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    if method == "notifications/initialized" or method == "notifications/cancelled":
        return None
    if method == "initialize":
        requested = params.get("protocolVersion")
        # Negotiate only a protocol revision this bridge actually implements.
        # Echoing an arbitrary newer version can make clients assume unsupported
        # MCP features are available.
        selected = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else PROTOCOL_VERSION
        return {"jsonrpc": "2.0", "id": request_id, "result": {
            "protocolVersion": selected,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "heteroforge-model-factory", "version": RELEASE_VERSION},
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": _tool_specs()}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            result = _call_tool(name, arguments)
            return {"jsonrpc": "2.0", "id": request_id, "result": _text_result(result)}
        except Exception as exc:
            print(f"HeteroForge MCP tool {name} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return {"jsonrpc": "2.0", "id": request_id, "result": {
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True,
            }}
    if request_id is not None:
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return None


def main() -> int:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                continue
            response = _dispatch(message)
            if response is not None:
                sys.stdout.write(_json(response) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            print(f"HeteroForge MCP protocol error: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                  file=sys.stderr, flush=True)
            request_id = None
            try:
                request_id = json.loads(line).get("id")
            except Exception:
                pass
            if request_id is not None:
                sys.stdout.write(_json({"jsonrpc": "2.0", "id": request_id,
                                        "error": {"code": -32603, "message": "Internal MCP server error"}}) + "\n")
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
