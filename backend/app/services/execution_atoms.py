"""Day-0 execution planning. No graph execution, compilation or implicit promotion.

The execution contract is an identity for planning/test workload, not a proof of
semantic equivalence. Source candidates are references to existing Kernel rows.
Historical evidence is independently re-audited and never licenses execution.
"""
from __future__ import annotations

import hashlib
import json
import re
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models import (ExecutionAtomProposal, ExecutionAtomEvidence, Kernel, Hardware,
                      Project, KernelRSITrial, KernelRSIEpisode, ModelAtomProfile, now_utc)
from .execution_atom_catalog import CATALOG_VERSION, builtin_definitions
from .model_hardware_profiles import build_unified_model_ir
from .kernel_evidence import audit_kernel_evidence
from .kernel_rsi import signed_result

MAX_GRAPH_NODES = 2000
MAX_GRAPH_BYTES = 2 * 1024 * 1024
DTYPES = {"fp64", "fp32", "tf32", "bf16", "fp16", "fp8", "fp8_e4m3", "fp8_e5m2",
          "int64", "int32", "int16", "int8", "uint8", "int4", "bool", "unknown"}
DIM = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")
IDENT = re.compile(r"^[A-Za-z0-9_.:-]{1,120}$")


def dump(value):
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise ValueError("invalid canonical JSON") from exc


def digest(value):
    return hashlib.sha256(dump(value).encode("utf-8")).hexdigest()


def positive_id(value, name):
    if type(value) is not int or not 0 < value < 2**31:
        raise ValueError(f"{name} must be a positive integer")
    return value


def ident(value, name):
    if not isinstance(value, str) or not IDENT.fullmatch(value):
        raise ValueError(f"invalid {name}")
    return value


def selector(domain, op):
    domain = "ai.onnx" if domain in ("", "ai.onnx") else ident(domain, "operator domain")
    return domain, ident(op, "operator type")


def _strings(value, name, maximum=32):
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise ValueError(f"{name} requires 1–{maximum} strings")
    if any(not isinstance(x, str) or not x.strip() or len(x) > 500 for x in value):
        raise ValueError(f"invalid {name} entry")
    return list(dict.fromkeys(value))


def _shape(value):
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > 16:
        raise ValueError("shape must be an array of at most 16 dimensions")
    for dim in value:
        if dim is not None and not (type(dim) is int and 0 <= dim <= 2**40) and not (isinstance(dim, str) and DIM.fullmatch(dim)):
            raise ValueError("invalid tensor dimension")
    return value


def _dtype(value):
    if not isinstance(value, str) or value.lower() not in DTYPES:
        raise ValueError("invalid tensor dtype")
    return value.lower()


def _tensor_specs(values):
    if not isinstance(values, list) or len(values) > 64:
        raise ValueError("tensor ports must be arrays of at most 64 entries")
    specs = []
    for value in values:
        if isinstance(value, str):  # legacy IR node/tensor identifiers carry no ABI metadata
            if len(value) > 512:
                raise ValueError("oversized tensor identifier")
            specs.append({"shape": None, "dtype": "unknown", "layout": None})
        elif isinstance(value, dict):
            layout = value.get("layout")
            if layout is not None and (not isinstance(layout, str) or not layout.strip() or len(layout) > 120):
                raise ValueError("invalid tensor layout")
            specs.append({"shape": _shape(value.get("shape")), "dtype": _dtype(value.get("dtype", "unknown")), "layout": layout})
        else:
            raise ValueError("tensor port must be a name or typed descriptor")
    return specs


def normalize_contract(node):
    if not isinstance(node, dict):
        raise ValueError("node contract must be an object")
    domain, op = selector(node.get("domain", "ai.onnx"), node.get("op_type"))
    attrs, precision = node.get("attributes", {}), node.get("precision_constraints", {})
    if not isinstance(attrs, dict) or not isinstance(precision, dict):
        raise ValueError("attributes/precision_constraints must be objects")
    if len(dump([attrs, precision]).encode()) > 16384:
        raise ValueError("operator attributes exceed 16 KiB")
    dynamic = node.get("dynamic", False)
    if type(dynamic) is not bool:
        raise ValueError("dynamic must be a boolean")
    opset = node.get("opset_version")
    if opset is not None and (type(opset) is not int or not 0 < opset <= 100000):
        raise ValueError("invalid opset_version")
    return {"domain": domain, "op_type": op, "opset_version": opset,
            "shape": _shape(node.get("shape")), "dtype": _dtype(node.get("dtype", "unknown")),
            "inputs": _tensor_specs(node.get("inputs", [])), "outputs": _tensor_specs(node.get("outputs", [])),
            "attributes": attrs, "precision_constraints": precision, "dynamic": dynamic}


def complete_contract(contract):
    def concrete(shape):
        return isinstance(shape, list) and all(type(v) is int for v in shape)
    return bool(not contract["dynamic"] and contract["opset_version"] is not None
                and contract["dtype"] != "unknown" and concrete(contract["shape"])
                and contract["inputs"] and contract["outputs"]
                and all(concrete(p["shape"]) and p["dtype"] != "unknown" and p["layout"]
                        for p in contract["inputs"] + contract["outputs"])
                and contract["precision_constraints"].get("numeric_contract") == "numerical_equivalent")


def definitions(db: Session, include_candidates=False):
    result = builtin_definitions()
    query = db.query(ExecutionAtomProposal)
    if not include_candidates:
        query = query.filter_by(status="active")
    aliases = []
    for row in query.order_by(ExecutionAtomProposal.atom_key):
        value = {**json.loads(row.definition_json), "status": row.status,
                 "review_note": row.review_note, "reviewed_by": row.reviewed_by,
                 "proposal_id": row.id}
        if value.get("alias_for"):
            aliases.append(value)
        else:
            result.append(value)
    active = {row["key"]:row for row in result if row["status"]=="active"}
    for alias in aliases:
        target = active.get(alias["alias_for"])
        if alias["status"]=="active" and target is not None:
            target["selectors"] += alias["selectors"]
            target.setdefault("selector_provenance", []).append({
                "alias_key":alias["key"], "selectors":alias["selectors"], "source":alias["provenance"]})
    if include_candidates:
        result.extend(aliases)
    for item in result:
        base = {k: v for k, v in item.items() if k not in {"status", "review_note", "reviewed_by", "proposal_id"}}
        item["definition_digest"] = digest(base)
    return result


def catalogue(db, query="", model_atom="", include_candidates=False):
    if not isinstance(query, str) or len(query) > 160 or not isinstance(model_atom, str) or len(model_atom) > 120:
        raise ValueError("invalid catalogue filter")
    rows = definitions(db, include_candidates)
    if model_atom:
        rows = [r for r in rows if model_atom in r["model_atoms"]]
    if query:
        rows = [r for r in rows if query.casefold() in dump(r).casefold()]
    return {"catalog_version": CATALOG_VERSION, "total": len(rows), "profiles": rows,
            "semantics": "Execution patterns; model associations are conceptual, not a lowering recipe."}


def model_associations(db, atom_keys):
    keys = set(atom_keys)
    return [{"model_atom": a, "execution_atom": row["key"],
             "definition_digest": row["definition_digest"], "relation": "candidate_execution_pattern",
             "requires_graph_verification": True}
            for row in definitions(db) for a in row["model_atoms"] if a in keys]


def propose(db, body):
    if not isinstance(body, dict) or len(dump(body).encode()) > 32768:
        raise ValueError("proposal object exceeds 32 KiB")
    domain, op = selector(body.get("domain"), body.get("op_type"))
    # Do not infer unrecognized standard ONNX semantics from a user-supplied alias.
    key = ident(body.get("key"), "atom key")
    alias_for = body.get("alias_for")
    target = None
    if alias_for is not None:
        target = next((r for r in definitions(db) if r["key"] == alias_for), None)
        if target is None:
            raise ValueError("alias_for must reference an active canonical execution atom")
        if target.get("binding_policy") == "conceptual_only_no_exact_selector":
            raise ValueError("research-only pattern cannot receive an equivalent operator alias")
    name = body.get("name")
    source = body.get("source")
    if not isinstance(name, str) or not name.strip() or len(name) > 180 or not isinstance(source, str) or not source.strip() or len(source) > 1000:
        raise ValueError("definition name and source evidence required")
    model_atoms = body.get("model_atoms", [])
    if not isinstance(model_atoms, list) or len(model_atoms) > 32 or any(not isinstance(x, str) or len(x) > 120 for x in model_atoms):
        raise ValueError("invalid model atom associations")
    for a in set(model_atoms):
        if not db.query(ModelAtomProfile).filter_by(atom_key=a, status="active").first():
            raise ValueError("unknown or inactive model atom: " + a)
    if db.query(ExecutionAtomProposal).count() >= 1000:
        raise ValueError("custom execution atom catalogue capacity reached; archive policy required")
    item = {"key": key, "name": name.strip(), "category": target["category"] if target else ident(body.get("category"), "category"),
            "selectors": [{"domain": domain, "op_type": op}],
            "implementation_patterns": target["implementation_patterns"] if target else _strings(body.get("implementation_patterns"), "implementation_patterns"),
            "tuning_axes": target["tuning_axes"] if target else _strings(body.get("tuning_axes"), "tuning_axes"),
            "correctness_checks": target["correctness_checks"] if target else _strings(body.get("correctness_checks"), "correctness_checks"),
            "kernel_operator_labels": target["kernel_operator_labels"] if target else _strings(body.get("kernel_operator_labels"), "kernel_operator_labels"),
            "model_atoms": sorted(set(model_atoms)),
            "provenance": {"kind": "submitted_definition_requires_review", "source": source}}
    if target:
        if model_atoms:
            raise ValueError("alias inherits canonical definition; model_atoms cannot be overridden")
        item["alias_for"] = target["key"]
    fp = digest(item)
    selector_key = dump([domain, op])
    existing = db.query(ExecutionAtomProposal).filter_by(digest=fp).first()
    if existing:
        return {"proposal_id": existing.id, "status": existing.status, "duplicate": True}
    for row in definitions(db, True):
        if row["key"] == key or {"domain": domain, "op_type": op} in row["selectors"]:
            raise ValueError("execution atom key or semantic selector already registered")
    try:
        with db.begin_nested():
            row = ExecutionAtomProposal(atom_key=key, selector_key=selector_key, digest=fp, definition_json=dump(item))
            db.add(row)
            db.flush()
    except IntegrityError:
        existing = db.query(ExecutionAtomProposal).filter_by(digest=fp).first()
        if existing:
            return {"proposal_id": existing.id, "status": existing.status, "duplicate": True}
        raise ValueError("concurrent selector/key conflict")
    return {"proposal_id": row.id, "status": row.status, "duplicate": False}


def review(db, proposal_id, decision, note, actor):
    if decision not in ("approve", "reject", "retire") or not isinstance(note, str) or not note.strip() or len(note) > 4000:
        raise ValueError("valid review decision and evidence note required")
    old, new = ("active", "retired") if decision == "retire" else ("candidate", "active" if decision == "approve" else "rejected")
    proposal_id = positive_id(proposal_id, "proposal_id")
    row = db.get(ExecutionAtomProposal, proposal_id)
    if decision == "approve" and row:
        alias_for = json.loads(row.definition_json).get("alias_for")
        if alias_for and not any(x["key"]==alias_for and x.get("binding_policy") != "conceptual_only_no_exact_selector" for x in definitions(db)):
            raise ValueError("canonical execution atom is no longer active")
    result = db.execute(update(ExecutionAtomProposal).where(ExecutionAtomProposal.id == proposal_id,
                    ExecutionAtomProposal.status == old).values(status=new, review_note=note, reviewed_by=actor[:120], reviewed_at=now_utc()))
    if result.rowcount != 1:
        raise ValueError("proposal missing or invalid review state transition")
    return {"proposal_id": proposal_id, "status": new, "execution_authorized": False}


def _selector_index(rows):
    result = {}
    for row in rows:
        for entry in row["selectors"]:
            k = selector(entry["domain"], entry["op_type"])
            if k in result:
                raise ValueError("ambiguous execution selector")
            result[k] = row
    return result


def _source_hash(kernel):
    return hashlib.sha256(kernel.source_code.encode("utf-8")).hexdigest() if kernel.source_code and kernel.source_code.strip() else None


def _scope(db, project_id, hardware_id):
    project = db.get(Project, positive_id(project_id, "project_id")) if project_id is not None else None
    hardware = db.get(Hardware, positive_id(hardware_id, "hardware_id")) if hardware_id is not None else None
    if project_id is not None and project is None or hardware_id is not None and hardware is None:
        raise ValueError("project or hardware not found")
    if project and hardware and project.target_hardware_id and project.target_hardware_id != hardware.id:
        raise ValueError("hardware does not match project target")
    return project, hardware


def _verified_history(db, binding, contract, atom, kernel):
    """Recheck the signed Worker chain even after learning; fail closed."""
    if not kernel or binding.atom_digest != atom["definition_digest"] or binding.source_hash != _source_hash(kernel):
        return None
    trial = db.get(KernelRSITrial, binding.trial_id)
    episode = db.get(KernelRSIEpisode, trial.episode_id) if trial else None
    hardware = db.get(Hardware, binding.hardware_id)
    if not trial or trial.status != "accepted" or not episode or not hardware or hardware.is_demo:
        return None
    if (episode.project_id, episode.hardware_id) != (binding.project_id, binding.hardware_id):
        return None
    try:
        c = json.loads(episode.contract_json)
        jobs = json.loads(trial.jobs_json)
        if c.get("workload_hash") != digest(contract) or c.get("numeric_contract") != "numerical_equivalent":
            return None
        if c.get("kernel_key") not in {kernel.operator, kernel.name} or kernel.operator not in atom["kernel_operator_labels"]:
            return None
        report = audit_kernel_evidence(db, episode.project_id, episode.hardware_id, jobs)
        if not report.get("optimization_accepted"):
            return None
        compile_result = signed_result(db, jobs["compile_kernel"], episode.project_id, episode.hardware_id, "compile_kernel")
        run = signed_result(db, jobs["run_kernel"], episode.project_id, episode.hardware_id, "run_kernel")
        benchmark = signed_result(db, jobs["benchmark_kernel"], episode.project_id, episode.hardware_id, "benchmark_kernel")
        if compile_result["source_hash"] != binding.source_hash or any(run.get(k) != c.get(k) for k in ("reference_hash", "test_manifest_hash")):
            return None
        if benchmark.get("workload_hash") != binding.contract_digest or benchmark.get("kernel_key") != c["kernel_key"]:
            return None
        return {"trial_id": trial.id, "project_id": episode.project_id, "hardware_id": episode.hardware_id,
                "job_ids": jobs, "source_hash": binding.source_hash, "hardware_fingerprint": benchmark["hardware_fingerprint"],
                "reference_hash": c["reference_hash"], "test_manifest_hash": c["test_manifest_hash"],
                "artifact_hash": benchmark["executed_artifact_hash"],
                "scope": "historical_signed_worker_evidence_only"}
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def learn(db, body):
    if not isinstance(body, dict) or len(dump(body).encode()) > 65536:
        raise ValueError("invalid evidence body")
    contract = normalize_contract(body.get("contract"))
    atom = _selector_index(definitions(db)).get(selector(contract["domain"], contract["op_type"]))
    if not atom or not complete_contract(contract):
        raise ValueError("active exact selector and complete static tensor/precision contract required")
    kernel = db.get(Kernel, positive_id(body.get("kernel_id"), "kernel_id"))
    trial = db.get(KernelRSITrial, positive_id(body.get("trial_id"), "trial_id"))
    episode = db.get(KernelRSIEpisode, trial.episode_id) if trial else None
    if not kernel or not _source_hash(kernel) or not episode:
        raise ValueError("existing source asset and RSI trial required")
    binding = ExecutionAtomEvidence(atom_key=atom["key"], atom_digest=atom["definition_digest"],
        kernel_id=kernel.id, trial_id=trial.id, project_id=episode.project_id, hardware_id=episode.hardware_id,
        contract_digest=digest(contract), source_hash=_source_hash(kernel), evidence_json="{}")
    evidence = _verified_history(db, binding, contract, atom, kernel)
    if not evidence:
        raise ValueError("accepted RSI trial with matching real source, signed chain and workload contract required")
    existing = db.query(ExecutionAtomEvidence).filter_by(trial_id=trial.id, kernel_id=kernel.id, contract_digest=binding.contract_digest).first()
    if existing:
        if existing.atom_digest != binding.atom_digest or existing.source_hash != binding.source_hash:
            raise ValueError("existing evidence refers to a different definition/source")
        return {"evidence_id": existing.id, "duplicate": True, "execution_authorized": False}
    binding.evidence_json = dump(evidence)
    try:
        with db.begin_nested():
            db.add(binding)
            db.flush()
    except IntegrityError:
        existing = db.query(ExecutionAtomEvidence).filter_by(trial_id=trial.id, kernel_id=kernel.id, contract_digest=binding.contract_digest).first()
        if existing and existing.atom_digest == binding.atom_digest and existing.source_hash == binding.source_hash:
            return {"evidence_id": existing.id, "duplicate": True, "execution_authorized": False}
        raise ValueError("concurrent evidence conflict")
    return {"evidence_id": binding.id, "duplicate": False, "execution_authorized": False}


def plan(db, body, project_scope=None):
    if not isinstance(body, dict) or len(dump(body).encode()) > MAX_GRAPH_BYTES:
        raise ValueError("plan payload exceeds 2 MiB")
    pid = body.get("project_id", project_scope)
    if project_scope is not None and pid != project_scope:
        raise ValueError("project scope violation")
    project, hardware = _scope(db, pid, body.get("hardware_id"))
    if project and hardware is None and project.target_hardware_id:
        hardware = db.get(Hardware, project.target_hardware_id)
    graph = body.get("graph_document")
    if graph is not None:
        if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list) or len(graph["nodes"]) > MAX_GRAPH_NODES:
            raise ValueError("graph must contain at most 2000 explicit nodes")
        edges = graph.get("edges", [])
        if not isinstance(edges, list) or len(edges) > 10000:
            raise ValueError("graph must contain at most 10000 edges")
        # Validate before the legacy IR builder coerces values.
        for node in graph["nodes"]:
            normalize_contract(node)
    ir = build_unified_model_ir(body.get("model_config", {}), graph, body.get("model_id"))
    rows = definitions(db)
    index = _selector_index(rows)
    groups, unmatched, node_matches = {}, [], []
    for node in ir["nodes"]:
        contract = normalize_contract(node)
        atom = index.get(selector(contract["domain"], contract["op_type"]))
        if atom is None:
            unmatched.append({"node_id": node["id"], "domain": contract["domain"], "op_type": contract["op_type"],
                              "action": "inspect_semantics_and_propose_execution_atom"})
            node_matches.append({"node_id": node["id"], "status": "unmapped"})
            continue
        key = digest(contract)
        if key not in groups:
            groups[key] = {"contract_digest": key, "contract": contract, "execution_atom": atom["key"],
                           "definition_digest": atom["definition_digest"], "tensor_contract_complete": complete_contract(contract),
                           "implementation_patterns": atom["implementation_patterns"], "tuning_axes": atom["tuning_axes"],
                           "correctness_checks": atom["correctness_checks"], "node_count": 0, "kernel_candidates": []}
        groups[key]["node_count"] += 1
        node_matches.append({"node_id": node["id"], "status": "pattern_matched", "execution_atom": atom["key"], "contract_digest": key})
    atoms = {a["key"]: a for a in rows}
    assets = {}
    # Bound the search per distinct atom and separate stubs from compilable source references.
    for key in {g["execution_atom"] for g in groups.values()}:
        labels = atoms[key]["kernel_operator_labels"]
        candidates = db.query(Kernel).filter(Kernel.operator.in_(labels), Kernel.source_code != "").order_by(Kernel.id).limit(5).all() if labels else []
        assets[key] = [{"kernel_id": k.id, "name": k.name, "operator": k.operator, "dtype_label": k.dtype,
                        "hardware_label": k.hardware, "shape_label": k.shape_profile, "source_hash": _source_hash(k),
                        "status": "source_candidate_requires_abi_and_device_validation"} for k in candidates if _source_hash(k)]
    for g in groups.values():
        from .algorithm_atoms import pattern_options
        g["algorithm_options"] = pattern_options(g["execution_atom"])
        g["kernel_candidates"] = assets[g["execution_atom"]]
        g["historical_evidence"] = []
        if hardware and not hardware.is_demo and g["tensor_contract_complete"]:
            bindings = (db.query(ExecutionAtomEvidence).filter_by(contract_digest=g["contract_digest"], hardware_id=hardware.id)
                        .order_by(ExecutionAtomEvidence.id.desc()).limit(5).all())
            for binding in bindings:
                history = _verified_history(db, binding, g["contract"], atoms[g["execution_atom"]], db.get(Kernel, binding.kernel_id))
                if history:
                    if pid is not None and binding.project_id != pid:
                        # Preserve the cross-model transfer signal without exposing
                        # another project's job, reference or artifact identifiers.
                        g["historical_evidence"].append({"kernel_id": binding.kernel_id,
                            "source_hash": binding.source_hash, "hardware_id": binding.hardware_id,
                            "scope": "cross_project_historical_evidence", "requires_target_revalidation": True})
                    else:
                        g["historical_evidence"].append({"kernel_id": binding.kernel_id, "evidence_id": binding.id, **history})
        g["next_step"] = ("revalidate_historical_source_on_target" if g["historical_evidence"] else
                          "validate_candidate_abi_compile_and_compare" if g["kernel_candidates"] else "generate_or_find_reference_kernel")
    total = len(ir["nodes"])
    return {"catalog_version": CATALOG_VERSION, "model_id": body.get("model_id"), "project_id": pid,
            "hardware_id": hardware.id if hardware else None, "graph_status": ir["graph_status"],
            "status": "metadata_only" if graph is None else "empty_graph" if not total else "partial_mapping" if unmatched or ir["control_flow"] else "pattern_mapping_complete",
            "coverage": {"total_nodes": total, "mapped_nodes": total-len(unmatched), "unmapped_nodes": len(unmatched),
                         "ratio": (total-len(unmatched))/total if total else None},
            "node_matches": node_matches, "edges": ir["edges"], "control_flow": ir["control_flow"],
            "execution_groups": list(groups.values()), "unmatched": unmatched,
            "validation_gates": ["resolve operator semantics and complete tensor/ABI contract", "compile on pinned target stack",
                                 "numerical probes and cross-device differential correctness", "profile and benchmark exact workload",
                                 "model-level and system-level regression"],
            "execution_authorized": False, "runtime_compatibility_verified": False,
            "limitations": ["Matching is an execution-pattern classification, not equivalent graph lowering.",
                            "Historical evidence never replaces new model validation; labels do not prove hardware/ABI compatibility.",
                            "No code is executed. Control flow and unknown operators require independent review."]}


def get_source_candidate(db, kernel_id, expected_source_hash):
    """Fetch exact existing source bytes for an Agent's subsequent reviewed workflow."""
    kernel = db.get(Kernel, positive_id(kernel_id, "kernel_id"))
    if not isinstance(expected_source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_source_hash):
        raise ValueError("expected_source_hash required")
    if not kernel or _source_hash(kernel) != expected_source_hash:
        raise ValueError("source asset missing or changed; replan")
    if len(kernel.source_code.encode("utf-8")) > 512 * 1024:
        raise ValueError("source exceeds 512 KiB Agent tool limit; use existing asset API")
    return {"kernel_id":kernel.id, "operator":kernel.operator, "language":kernel.language,
            "source_hash":expected_source_hash, "source_code":kernel.source_code, "execution_authorized":False,
            "status":"source_reference_only"}


def prepare_rsi_binding(db, spec, workload_hash, kernel_key, numeric_contract):
    if not isinstance(spec, dict) or set(spec) != {"contract", "kernel_id"} or len(dump(spec).encode()) > 65536:
        raise ValueError("execution_atom_binding requires contract and kernel_id")
    contract = normalize_contract(spec["contract"])
    atom = _selector_index(definitions(db)).get(selector(contract["domain"], contract["op_type"]))
    kernel = db.get(Kernel, positive_id(spec["kernel_id"], "kernel_id"))
    if (not atom or not kernel or not _source_hash(kernel) or not complete_contract(contract)
            or digest(contract) != workload_hash or numeric_contract != "numerical_equivalent"
            or kernel.operator not in atom["kernel_operator_labels"]
            or kernel_key not in {kernel.operator, kernel.name}):
        raise ValueError("RSI execution-atom binding must match a complete contract and existing source")
    return {"contract":contract, "kernel_id":kernel.id, "source_hash":_source_hash(kernel),
            "definition_digest":atom["definition_digest"]}
