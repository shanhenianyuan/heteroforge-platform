"""Deterministic canary deployment, outcome accounting and rollback for Skills."""
from __future__ import annotations
import hashlib, json
from datetime import datetime, timezone
from ..models import AgentSkillCandidate, AgentSkillDeployment, AgentSkillDeploymentAssignment, AgentRun, AgentSession

def utc_now(): return datetime.now(timezone.utc)

def assign_skill(db, project_id: int | None, task_category: str, run_id: int | None):
    if not run_id: return None
    prior = db.query(AgentSkillDeploymentAssignment).filter_by(run_id=run_id).first()
    if prior:
        dep = db.get(AgentSkillDeployment, prior.deployment_id)
        cid = dep.skill_candidate_id if dep and prior.variant == "canary" else (dep.baseline_skill_id if dep else None)
        skill = db.get(AgentSkillCandidate, cid) if cid else None
        return {"deployment_id": dep.id if dep else None, "assignment_id": prior.id, "variant": prior.variant,
                "skill": skill, "task_category": task_category} if dep else None
    dep = db.query(AgentSkillDeployment).filter(AgentSkillDeployment.task_category == task_category,
        AgentSkillDeployment.status.in_(["canary", "active"]),
        (AgentSkillDeployment.project_id == project_id) if project_id is not None else AgentSkillDeployment.project_id.is_(None)
        ).order_by(AgentSkillDeployment.id.desc()).first()
    if not dep: return None
    h = hashlib.sha256(f"skill-canary:{dep.id}:{run_id}".encode()).hexdigest()
    canary = dep.status == "active" or int(h[:8], 16) % 100 < int(dep.rollout_pct or 0)
    variant = "canary" if canary else "control"
    endpoint_id = None
    run = db.get(AgentRun, run_id)
    if run: endpoint_id = run.model_endpoint_id
    row = AgentSkillDeploymentAssignment(deployment_id=dep.id, run_id=run_id, variant=variant,
        endpoint_id=endpoint_id, outcome_status="pending")
    db.add(row); db.flush()
    skill_id = dep.skill_candidate_id if canary else dep.baseline_skill_id
    skill = db.get(AgentSkillCandidate, skill_id) if skill_id else None
    if skill and skill.status not in {"verified", "active"}: skill = None
    return {"deployment_id": dep.id, "assignment_id": row.id, "variant": variant,
            "skill": skill, "task_category": task_category}

def record_outcome(db, run_id: int, status: str, score: float | None = None):
    row = db.query(AgentSkillDeploymentAssignment).filter_by(run_id=run_id).first()
    if not row: return None
    row.outcome_status = status
    if score is not None: row.outcome_score = max(0.0, min(1.0, float(score)))
    row.updated_at = utc_now(); db.flush()
    return row

def summarize(db, deployment: AgentSkillDeployment):
    rows = db.query(AgentSkillDeploymentAssignment).filter_by(deployment_id=deployment.id).all()
    out = {}
    for variant in ("control", "canary"):
        scored = [float(x.outcome_score) for x in rows if x.variant == variant and x.outcome_score is not None]
        out[variant] = {"assignments": sum(1 for x in rows if x.variant == variant), "feedback_count": len(scored),
                        "mean_score": round(sum(scored)/len(scored), 4) if scored else None}
    canary_mean = out["canary"]["mean_score"]
    control_mean = out["control"]["mean_score"]
    out["feedback_delta"] = round(canary_mean - control_mean, 4) if canary_mean is not None and control_mean is not None else None
    endpoint_stats = {}
    for endpoint_id in sorted({x.endpoint_id for x in rows if x.endpoint_id is not None}):
        endpoint_stats[str(endpoint_id)] = {}
        for variant in ("control", "canary"):
            values = [float(x.outcome_score) for x in rows if x.endpoint_id == endpoint_id and x.variant == variant and x.outcome_score is not None]
            endpoint_stats[str(endpoint_id)][variant] = {"feedback_count": len(values),
                "mean_score": round(sum(values) / len(values), 4) if values else None}
        a = endpoint_stats[str(endpoint_id)]["canary"]["mean_score"]
        b = endpoint_stats[str(endpoint_id)]["control"]["mean_score"]
        endpoint_stats[str(endpoint_id)]["delta"] = round(a - b, 4) if a is not None and b is not None else None
    out["by_endpoint"] = endpoint_stats
    return out

def promote(db, deployment: AgentSkillDeployment):
    from .strategy import _now
    stats = summarize(db, deployment)
    required = int(deployment.min_sample_count or 20)
    if stats["canary"]["feedback_count"] < required or stats["control"]["feedback_count"] < required:
        raise ValueError("canary promotion requires min_sample_count human/validated scores in both variants")
    base = stats["control"]["mean_score"]
    cand = stats["canary"]["mean_score"]
    if cand is None or base is None or cand < base - float(deployment.max_regression_tolerance):
        raise ValueError("canary failed the non-regression gate; keep traffic or roll back")
    # When both variants have sufficient samples for the same model endpoint,
    # prevent an aggregate win from hiding a per-model regression.
    for endpoint_id, endpoint in stats.get("by_endpoint", {}).items():
        c = endpoint["canary"]; b = endpoint["control"]
        if c["feedback_count"] >= 5 and b["feedback_count"] >= 5:
            if c["mean_score"] is None or b["mean_score"] is None or c["mean_score"] < b["mean_score"] - float(deployment.max_regression_tolerance):
                raise ValueError(f"canary regressed on model endpoint {endpoint_id}; rollback or collect more evidence")
    candidate = db.get(AgentSkillCandidate, deployment.skill_candidate_id)
    if not candidate: raise ValueError("skill candidate not found")
    previous = db.get(AgentSkillCandidate, deployment.baseline_skill_id) if deployment.baseline_skill_id else None
    if previous and previous.id != candidate.id: previous.status = "superseded"
    candidate.status = "active"
    deployment.status = "active"; deployment.result_json = json.dumps({"stats": stats, "promoted_at": utc_now().isoformat()}, ensure_ascii=False)
    deployment.updated_at = utc_now(); db.flush()
    return stats

def rollback(db, deployment: AgentSkillDeployment, reason: str = "operator_rollback"):
    candidate = db.get(AgentSkillCandidate, deployment.skill_candidate_id)
    baseline = db.get(AgentSkillCandidate, deployment.baseline_skill_id) if deployment.baseline_skill_id else None
    if candidate and candidate.status == "active": candidate.status = "verified"
    if baseline and baseline.status in {"superseded", "verified"}: baseline.status = "active"
    deployment.status = "rolled_back"
    deployment.result_json = json.dumps({"reason": reason[:500], "rolled_back_at": utc_now().isoformat(), "stats": summarize(db, deployment)}, ensure_ascii=False)
    deployment.updated_at = utc_now(); db.flush()
    return deployment
