"""Evidence-aware matching for atomic capabilities and hardware/framework stacks.

Declared compatibility is a filter hint, never proof of runtime support. Verified
execution evidence is scored separately and always carries its source and versions.
"""
from __future__ import annotations

from typing import Any


def _norm(value: Any) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "沐曦": "muxi", "metax": "muxi", "mthreads": "muxi",
        "昇腾": "ascend", "华为昇腾": "ascend", "huawei ascend": "ascend",
        "英伟达": "nvidia", "英伟达gpu": "nvidia",
        "pytorch": "pytorch", "torch": "pytorch", "mindspore": "mindspore",
        "昇思": "mindspore", "tensorflow": "tensorflow", "triton": "triton",
    }
    return aliases.get(text, text)


def _list(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {_norm(value)}
    if isinstance(value, (list, tuple, set)):
        return {_norm(x) for x in value if _norm(x)}
    return set()


def _version_tuple(value: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(x) for x in value.split(".")[:4])
    except (TypeError, ValueError):
        return None


def _version_satisfies(actual: str, constraint: dict[str, str] | None) -> bool:
    if not constraint:
        return True
    parsed = _version_tuple(actual)
    if parsed is None:
        return False
    for op, expected in constraint.items():
        target = _version_tuple(expected)
        if target is None:
            return False
        width = max(len(parsed), len(target))
        left, right = parsed + (0,) * (width-len(parsed)), target + (0,) * (width-len(target))
        if op == "min" and left < right:
            return False
        if op == "max" and left > right:
            return False
        if op == "eq" and left != right:
            return False
    return True


def _evidence_for(evidence: Any, capability_id: str) -> dict[str, Any]:
    if not isinstance(evidence, dict):
        return {}
    row = evidence.get(capability_id, {})
    return row if isinstance(row, dict) else {}


def match_capabilities(catalog: list[dict[str, Any]], request: dict[str, Any], *, limit: int = 10) -> dict[str, Any]:
    """Rank compatible capability implementations for a concrete engineering task."""
    task = _norm(request.get("task_type"))
    hardware = request.get("hardware") if isinstance(request.get("hardware"), dict) else {}
    framework = request.get("framework") if isinstance(request.get("framework"), dict) else {}
    vendor = _norm(hardware.get("vendor"))
    model = _norm(hardware.get("model"))
    framework_name = _norm(framework.get("name"))
    framework_version = _norm(framework.get("version"))
    runtime_version = _norm(hardware.get("runtime_version"))
    compiler_version = _norm(hardware.get("compiler_version"))
    required_evidence = _list(request.get("required_evidence"))
    evidence_map = request.get("evidence") if isinstance(request.get("evidence"), dict) else {}
    domain_filter = _norm(request.get("domain"))
    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for item in catalog:
        compat = item.get("compatibility") if isinstance(item.get("compatibility"), dict) else {}
        reasons: list[str] = []
        declared_vendors = _list(compat.get("vendors"))
        declared_models = _list(compat.get("hardware_models"))
        declared_tasks = _list(compat.get("task_types"))
        raw_frameworks = compat.get("frameworks", {})
        declared_frameworks = {_norm(k): v for k, v in raw_frameworks.items()} if isinstance(raw_frameworks, dict) else {}
        if domain_filter and _norm(item.get("domain")) != domain_filter:
            continue
        if task and declared_tasks and task not in declared_tasks and "*" not in declared_tasks:
            rejected.append({"capability_id": item.get("id", ""), "reason": "task_type_not_supported"})
            continue
        if vendor and declared_vendors and vendor not in declared_vendors and "*" not in declared_vendors:
            rejected.append({"capability_id": item.get("id", ""), "reason": "hardware_vendor_not_supported"})
            continue
        if model and declared_models and model not in declared_models and "*" not in declared_models:
            rejected.append({"capability_id": item.get("id", ""), "reason": "hardware_model_not_supported"})
            continue
        framework_rule = declared_frameworks.get(framework_name) if isinstance(declared_frameworks, dict) else None
        if framework_name and declared_frameworks and framework_rule is None and "*" not in declared_frameworks:
            rejected.append({"capability_id": item.get("id", ""), "reason": "framework_not_supported"})
            continue
        if framework_name and isinstance(framework_rule, dict) and not _version_satisfies(framework_version, framework_rule):
            rejected.append({"capability_id": item.get("id", ""), "reason": "framework_version_mismatch"})
            continue
        version_rules = compat.get("versions", {})
        if isinstance(version_rules, dict):
            for key, actual in (("runtime", runtime_version), ("compiler", compiler_version)):
                if actual and key in version_rules and not _version_satisfies(actual, version_rules[key]):
                    reasons.append(f"{key}_version_outside_declared_range")
        if reasons:
            rejected.append({"capability_id": item.get("id", ""), "reason": ";".join(reasons)})
            continue

        score = 0.0
        matched: list[str] = []
        if task and task in declared_tasks:
            score += 0.25; matched.append("task_type")
        if vendor and vendor in declared_vendors:
            score += 0.20; matched.append("hardware_vendor")
        if model and model in declared_models:
            score += 0.15; matched.append("hardware_model")
        if framework_name and framework_name in declared_frameworks:
            score += 0.20; matched.append("framework")
        if framework_version and framework_rule is not None:
            score += 0.05; matched.append("framework_version")
        declared_evidence = _list(compat.get("evidence_types"))
        evidence = _evidence_for(evidence_map, str(item.get("id", "")))
        verified_evidence = _list(evidence.get("verified_types")) if evidence.get("status") in {"passed", "verified"} else set()
        evidence_hits = required_evidence & verified_evidence
        evidence_coverage = len(evidence_hits) / len(required_evidence) if required_evidence else 1.0
        if required_evidence and evidence_coverage < 1.0:
            score -= 0.25 * (1.0 - evidence_coverage)
        if evidence_hits:
            score += 0.15 * evidence_coverage
            matched.append("verified_evidence")
        if declared_evidence:
            score += 0.05 * len(required_evidence & declared_evidence) / max(1, len(required_evidence))
        # Loaded and previously successful implementations are preferred, but never
        # allow a declaration alone to outweigh a hard compatibility mismatch.
        if item.get("loaded"):
            score += 0.05
        success_rate = evidence.get("success_rate")
        if isinstance(success_rate, (int, float)):
            score += max(0.0, min(1.0, float(success_rate))) * 0.10
        candidates.append({
            "capability_id": item.get("id"), "plugin_id": item.get("plugin_id"),
            "name": item.get("name"), "domain": item.get("domain"),
            "capability_version": item.get("capability_version"), "loaded": bool(item.get("loaded")),
            "score": round(max(0.0, min(1.0, score)), 4), "matched_dimensions": matched,
            "evidence": evidence, "executable": bool(item.get("loaded")),
            "compatibility_basis": "declared_metadata_plus_runtime_evidence",
        })
    candidates.sort(key=lambda x: (-x["score"], not x["executable"], x["capability_id"] or ""))
    return {"request": {"task_type": task, "hardware": hardware, "framework": framework,
                        "required_evidence": sorted(required_evidence)},
            "candidates": candidates[:max(1, min(int(limit), 50))], "rejected": rejected,
            "selection_policy": "hard_compatibility_filter_then_evidence_aware_ranking",
            "warning": "Declared compatibility is not proof of support; require target-stack execution evidence."}
