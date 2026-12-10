"""Deterministic A/B assignment and outcome accounting for Agent policies."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from ..models import AgentRun, AgentStrategyAssignment, AgentStrategyExperiment
from .task_intelligence import persist_assessment
from .model_router import classify_task

ALLOWED_KEYS = {"preferred_model_endpoint_id", "max_rounds", "max_tool_calls", "context_budget_tokens", "system_instruction", "skill_name"}


def _now(): return datetime.now(timezone.utc)

def _json(value, fallback):
    try:
        obj=json.loads(value or "")
        return obj if isinstance(obj,type(fallback)) else fallback
    except Exception: return fallback


def validate_strategy_config(config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict): raise ValueError("strategy config must be an object")
    unknown=sorted(set(config)-ALLOWED_KEYS)
    if unknown: raise ValueError("unsupported strategy keys: "+", ".join(unknown))
    out={}
    if config.get("preferred_model_endpoint_id") is not None:
        value=int(config["preferred_model_endpoint_id"])
        if value<1: raise ValueError("preferred_model_endpoint_id must be positive")
        out["preferred_model_endpoint_id"]=value
    for key,low,high in (("max_rounds",2,12),("max_tool_calls",4,48),("context_budget_tokens",4000,64000)):
        if config.get(key) is not None:
            value=int(config[key])
            if not low<=value<=high: raise ValueError(f"{key} must be between {low} and {high}")
            out[key]=value
    if config.get("system_instruction") is not None:
        value=str(config["system_instruction"]).strip()
        if len(value)>4000: raise ValueError("system_instruction exceeds 4000 characters")
        out["system_instruction"]=value
    if config.get("skill_name") is not None:
        value=str(config["skill_name"]).strip()
        if not value or len(value)>100: raise ValueError("skill_name is invalid")
        out["skill_name"]=value
    return out


def assign_strategy(db, project_id: int | None, task_text: str, run_id: int | None) -> dict[str, Any]:
    """Assign from a pre-published in-memory snapshot; never scan learning history here."""
    category = classify_task(task_text)
    assessment = persist_assessment(db, run_id, project_id, task_text, category) if run_id else None
    difficulty = assessment.difficulty if assessment else "standard"
    if not project_id or not run_id:
        return {"experiment_id": None, "variant": "baseline", "config": {}, "difficulty": difficulty}

    prior = db.query(AgentStrategyAssignment).filter_by(run_id=run_id).first()
    if prior:
        experiment = db.get(AgentStrategyExperiment, prior.experiment_id)
        if not experiment:
            return {"experiment_id": None, "variant": "baseline", "config": {}, "difficulty": difficulty,
                    "policy_learning": {"fallback": "assignment_experiment_missing"}}
        config = _json(experiment.candidate_config_json if prior.variant == "candidate" else experiment.baseline_config_json, {})
        return {"experiment_id": experiment.id, "variant": prior.variant, "config": validate_strategy_config(config),
                "assignment_id": prior.id, "difficulty": difficulty, "policy_learning": {"reused_assignment": True}}

    from .policy_learning import get_cached_experiment, choose_for_snapshot, policy_cache_status
    selection_started = __import__("time").perf_counter_ns()
    snapshot = get_cached_experiment(project_id, category)
    if not snapshot:
        # Cold/stale cache fails open to the baseline: no DB query, wait, or synchronous UCB work.
        return {"experiment_id": None, "variant": "baseline", "config": {}, "difficulty": difficulty,
                "policy_learning": {"fallback": "no_ready_policy_snapshot", "cache": policy_cache_status()}}

    variant, learning = choose_for_snapshot(snapshot, difficulty, run_id)
    learning["snapshot_lookup_us"] = round((__import__("time").perf_counter_ns() - selection_started) / 1000.0, 2)
    exp_id = int(snapshot["id"])
    config = _json(snapshot["candidate_config_json"] if variant == "candidate" else snapshot["baseline_config_json"], {})
    config = validate_strategy_config(config)
    key = hashlib.sha256(f"{exp_id}:{run_id}:heteroforge-strategy-v3:{difficulty}".encode()).hexdigest()
    assignment = AgentStrategyAssignment(experiment_id=exp_id, run_id=run_id, variant=variant,
        assignment_key=key, outcome_status="pending")
    db.add(assignment)
    db.flush()
    learning["snapshot_age_ms"] = policy_cache_status().get("last_refresh_age_ms")
    return {"experiment_id": exp_id, "variant": variant, "config": config,
            "assignment_id": assignment.id, "difficulty": difficulty, "policy_learning": learning}


def record_strategy_route(db, run_id: int | None, endpoint_id: int | None) -> None:
    if not run_id: return
    assignment=db.query(AgentStrategyAssignment).filter_by(run_id=run_id).first()
    if assignment and endpoint_id:
        assignment.endpoint_id=endpoint_id
        assignment.updated_at=_now()
        db.flush()


def record_strategy_outcome(db, run_id: int | None, *, status: str, score: float | None = None) -> None:
    if not run_id: return
    assignment=db.query(AgentStrategyAssignment).filter_by(run_id=run_id).first()
    if assignment:
        assignment.outcome_status=status
        if score is not None: assignment.outcome_score=max(0.0,min(1.0,float(score)))
        assignment.updated_at=_now()
        db.flush()


def _arm_summary(rows: list[AgentStrategyAssignment]) -> dict[str, Any]:
    scored = [float(x.outcome_score) for x in rows if x.outcome_score is not None]
    n = len(scored)
    mean = (sum(scored) / n) if n else None
    if n >= 2:
        variance = sum((x - mean) ** 2 for x in scored) / (n - 1)
        stddev = variance ** 0.5
        half_width = 1.96 * stddev / (n ** 0.5)
        interval = [round(max(0.0, mean - half_width), 4), round(min(1.0, mean + half_width), 4)]
    elif n == 1:
        stddev, interval = 0.0, [round(scored[0], 4), round(scored[0], 4)]
    else:
        stddev, interval = None, None
    return {
        "assignments": len(rows),
        "completed": sum(1 for x in rows if x.outcome_status == "completed"),
        "failed": sum(1 for x in rows if x.outcome_status == "failed"),
        "feedback_count": n,
        "mean_feedback": round(mean, 4) if mean is not None else None,
        "feedback_stddev": round(stddev, 4) if stddev is not None else None,
        "mean_feedback_ci95_approx": interval,
    }


def experiment_results(db, experiment: AgentStrategyExperiment) -> dict[str, Any]:
    """Return conservative A/B diagnostics; never auto-promote a strategy.

    The interval is a normal-approximation interval over bounded human scores,
    intended for operator triage rather than a formal causal claim.
    """
    rows = db.query(AgentStrategyAssignment).filter_by(experiment_id=experiment.id).all()
    by_variant = {name: [x for x in rows if x.variant == name] for name in ("baseline", "candidate")}
    variants = {name: _arm_summary(selected) for name, selected in by_variant.items()}
    base = [float(x.outcome_score) for x in by_variant["baseline"] if x.outcome_score is not None]
    cand = [float(x.outcome_score) for x in by_variant["candidate"] if x.outcome_score is not None]
    delta = None
    delta_interval = None
    recommendation = "insufficient_sample"
    if base and cand:
        mean_base = sum(base) / len(base)
        mean_cand = sum(cand) / len(cand)
        delta = mean_cand - mean_base
        if len(base) >= 2 and len(cand) >= 2:
            var_base = sum((x - mean_base) ** 2 for x in base) / (len(base) - 1)
            var_cand = sum((x - mean_cand) ** 2 for x in cand) / (len(cand) - 1)
            standard_error = (var_base / len(base) + var_cand / len(cand)) ** 0.5
            delta_interval = [round(delta - 1.96 * standard_error, 4), round(delta + 1.96 * standard_error, 4)]
        if min(len(base), len(cand)) < 20:
            recommendation = "insufficient_sample"
        elif delta_interval and delta_interval[0] > 0:
            recommendation = "candidate_promising_review_required"
        elif delta_interval and delta_interval[1] < 0:
            recommendation = "candidate_regression_pause_recommended"
        else:
            recommendation = "inconclusive"
    return {
        "experiment_id": experiment.id,
        "name": experiment.name,
        "status": experiment.status,
        "task_category": experiment.task_category,
        "candidate_pct": experiment.candidate_pct,
        "variants": variants,
        "candidate_minus_baseline_feedback_delta": round(delta, 4) if delta is not None else None,
        "delta_ci95_approx": delta_interval,
        "recommendation": recommendation,
        "auto_promotion": False,
        "interpretation": "反馈分数区间采用正态近似，仅用于运营筛查；至少每组 20 个有效反馈后才给出趋势建议，策略晋升仍需人工审核及独立回放验证。",
    }
