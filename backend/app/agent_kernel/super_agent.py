"""Central SuperAgent governance for parallel runtime, oversight, RSI and co-evolution lanes.

The controller is deterministic and cheap. LLM reasoning may enrich proposals, but it
cannot bypass lane budgets, evidence gates, approval policy or the production Run path.
"""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from ..models import (AgentControlPlaneRun, AgentRun, AgentSession, AgentRuntimeDirective,
                      AgentOversightRecord, AgentRSIProposal, AgentCoEvolutionTransfer,
                      ModelFactoryOptimizationJob)

CONTROLLER_VERSION = "super-agent-1.0"
LANES = ("runtime", "oversight", "rsi", "coevolution")


def now():
    return datetime.now(timezone.utc)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def create_control_plane(db, run: AgentRun, session: AgentSession, assessment: dict | None = None) -> AgentControlPlaneRun:
    """Create one central orchestration record before the Agent Worker claims the Run."""
    existing = db.query(AgentControlPlaneRun).filter_by(run_id=run.id).first()
    if existing:
        return existing
    assessment = assessment or {}
    category = str(assessment.get("task_category") or run.model_task_category or "general")
    difficulty = str(assessment.get("difficulty") or "standard")
    # Runtime has first claim on compute and wall-clock budget. Background lanes have
    # independent low-priority workers and cannot borrow Agent Worker execution slots.
    presets = {
        "routine": {"runtime_seconds": 180, "model_rounds": 5, "tool_calls": 10, "oversight_interval_s": 20, "rsi_candidates": 1, "experiences": 2},
        "standard": {"runtime_seconds": 360, "model_rounds": 7, "tool_calls": 16, "oversight_interval_s": 15, "rsi_candidates": 2, "experiences": 3},
        "complex": {"runtime_seconds": 720, "model_rounds": 9, "tool_calls": 24, "oversight_interval_s": 10, "rsi_candidates": 3, "experiences": 4},
        "expert": {"runtime_seconds": 900, "model_rounds": 11, "tool_calls": 32, "oversight_interval_s": 8, "rsi_candidates": 4, "experiences": 5},
    }
    budgets = presets.get(difficulty, presets["standard"])
    lane_states = {"runtime": "queued", "oversight": "watching", "rsi": "listening", "coevolution": "ready"}
    plan = {
        "controller": CONTROLLER_VERSION,
        "task_category": category,
        "difficulty": difficulty,
        "parallel_lanes": [
            {"lane": "runtime", "purpose": "execute the task and preserve checkpoints", "priority": 100, "writes_production": True},
            {"lane": "oversight", "purpose": "observe traces, audit progress, recommend safe corrections", "priority": 90, "writes_production": False},
            {"lane": "rsi", "purpose": "distill evidence into candidate improvements and replay plans", "priority": 40, "writes_production": False},
            {"lane": "coevolution", "purpose": "transfer verified experiences across model endpoints", "priority": 35, "writes_production": False},
        ],
        "arbitration": {
            "runtime_compute_first": True,
            "oversight_directives_only_at_safe_loop_boundaries": True,
            "rsi_changes_apply_to_future_runs_only": True,
            "coevolution_is_evidence_scoped": True,
            "external_side_effects_require_existing_approval_policy": True,
            "safety_and_correctness_override_performance": True,
        },
        "budgets": budgets,
        "rsi_resource_hub":hub_summary(db,session.project_id),
        "optimization_planning": {"allocator":"Global Optimization Budget Allocator",
            "objective":"weighted_request_p95_reduction","operator_approval":True,
            "budgets":budget_list(db,session.project_id) if session.project_id else []},
    }
    row = AgentControlPlaneRun(run_id=run.id, session_id=session.id, project_id=session.project_id,
        controller_version=CONTROLLER_VERSION, task_category=category, difficulty=difficulty,
        status="active", lane_states_json=_dump(lane_states), budgets_json=_dump(budgets), plan_json=_dump(plan),
        latest_decision_json=_dump({"decision": "launch_parallel_lanes", "reason": "new_run", "at": now().isoformat()}))
    db.add(row)
    db.flush()
    return row


def record_lane_state(db, control: AgentControlPlaneRun, lane: str, state: str, decision: dict | None = None):
    if lane not in LANES:
        raise ValueError(f"unknown SuperAgent lane: {lane}")
    states = json.loads(control.lane_states_json or "{}")
    states[lane] = state
    control.lane_states_json = _dump(states)
    if decision is not None:
        control.latest_decision_json = _dump({"lane": lane, **decision, "at": now().isoformat()})
    control.updated_at = now()
    db.flush()


def arbitrate_directive(control: AgentControlPlaneRun, *, severity: str, event_type: str, recommendation: str) -> dict:
    """Central arbitration: oversight may guide/replan, but cannot perform side effects."""
    severity = (severity or "info").lower()
    if severity == "critical":
        action = "human_review"
        priority = 95
        instruction = "暂停任何会产生外部副作用的操作；先汇报风险、已有证据与需要人工批准的事项。不要自行绕过审批。"
    elif event_type in {"repeated_tool_error", "loop_stagnation", "model_call_failures"}:
        action = "replan"
        priority = 80
        instruction = "监督链路发现当前执行路径有重复失败或进展停滞。停止重复同一工具/参数；重新检查目标与已有证据，提出最小化替代路径，必要时委派独立专家，并在继续前给出验证标准。"
    elif event_type in {"verification_gap", "evidence_gap"}:
        action = "verify"
        priority = 75
        instruction = "监督链路发现关键结论缺少证据闭环。请将已证实事实与假设分开，补充可复现验证、目标硬件/软件指纹和验收条件；未验证事项不得表述为已完成。"
    else:
        action = "hint"
        priority = 55
        instruction = (recommendation or "请复核当前执行路径和剩余预算，优先选择可验证、可回滚的最小下一步。")[:1500]
    return {"action": action, "priority": priority, "instruction": instruction,
            "apply_at": "next_model_boundary", "production_mutation": False}


def inject_runtime_directives(db, run_id: int, max_items: int = 3) -> list[dict]:
    """Consume bounded directives at a safe model-round boundary; never waits for workers."""
    rows = (db.query(AgentRuntimeDirective).filter_by(run_id=run_id, status="pending")
            .order_by(AgentRuntimeDirective.priority.desc(), AgentRuntimeDirective.id.asc())
            .limit(max(1, min(5, max_items))).all())
    if not rows:
        return []
    out = []
    for row in rows:
        row.status = "consumed"
        row.consumed_at = now()
        if row.oversight_record_id:
            observation = db.get(AgentOversightRecord, row.oversight_record_id)
            if observation:
                observation.status = "applied_at_safe_boundary"
                observation.applied_at = row.consumed_at
        out.append({"id": row.id, "kind": row.directive_kind, "priority": row.priority,
                    "instruction": row.instruction[:1500]})
    db.commit()
    return out


def create_runtime_directive(db, run_id: int, oversight: AgentOversightRecord, arbitration: dict):
    if arbitration.get("action") not in {"hint", "replan", "verify"}:
        return None
    # One outstanding directive for the same oversight record; repeated monitor passes
    # must not grow the prompt or create a feedback loop.
    prior = db.query(AgentRuntimeDirective).filter_by(oversight_record_id=oversight.id).first()
    if prior:
        return prior
    row = AgentRuntimeDirective(run_id=run_id, oversight_record_id=oversight.id,
        directive_kind=arbitration["action"], priority=int(arbitration.get("priority", 50)),
        instruction=str(arbitration.get("instruction") or "")[:1500], status="pending")
    db.add(row)
    db.flush()
    return row


def overview(db, project_id: int | None = None) -> dict:
    q = db.query(AgentControlPlaneRun)
    if project_id is not None:
        q = q.filter(AgentControlPlaneRun.project_id == project_id)
    rows = q.order_by(AgentControlPlaneRun.updated_at.desc()).limit(100).all()
    run_ids = [x.run_id for x in rows]
    oversight_q = db.query(AgentOversightRecord)
    rsi_q = db.query(AgentRSIProposal)
    transfer_q = db.query(AgentCoEvolutionTransfer)
    factory_q = db.query(ModelFactoryOptimizationJob)
    if project_id is not None:
        oversight_q = oversight_q.filter(AgentOversightRecord.run_id.in_(run_ids or [-1]))
        rsi_q = rsi_q.filter(AgentRSIProposal.project_id == project_id)
        transfer_q = transfer_q.filter(AgentCoEvolutionTransfer.project_id == project_id)
        factory_q = factory_q.filter(ModelFactoryOptimizationJob.project_id == project_id)
    oversight = oversight_q.order_by(AgentOversightRecord.created_at.desc()).limit(100).all()
    proposals = rsi_q.order_by(AgentRSIProposal.updated_at.desc()).limit(100).all()
    transfers = transfer_q.order_by(AgentCoEvolutionTransfer.updated_at.desc()).limit(100).all()
    factory_rows = factory_q.order_by(ModelFactoryOptimizationJob.updated_at.desc()).limit(100).all()
    factory_counts = {key: sum(row.module_type == key for row in factory_rows) for key in
                      ("operator", "communication_context", "inference_flow", "task_scheduling")}
    return {
        "controller": CONTROLLER_VERSION,
        "rsi_resource_hub":hub_summary(db,project_id),
        "optimization_budgets":budget_list(db,project_id) if project_id else [],
        "lanes": {"runtime": sum(json.loads(x.lane_states_json or "{}").get("runtime") in {"queued", "active", "running"} for x in rows),
                  "oversight": sum(json.loads(x.lane_states_json or "{}").get("oversight") in {"watching", "intervention"} for x in rows),
                  "rsi": sum(json.loads(x.lane_states_json or "{}").get("rsi") in {"listening", "processing", "candidate_ready"} for x in rows),
                  "coevolution": sum(json.loads(x.lane_states_json or "{}").get("coevolution") in {"ready", "processing", "feedback_recorded"} for x in rows)},
        "model_factory": {"total": len(factory_rows),
            "active": sum(x.status in {"queued", "running"} for x in factory_rows),
            "evaluated": sum(x.status == "evaluated" for x in factory_rows),
            "failed": sum(x.status == "failed" for x in factory_rows),
            "by_module": factory_counts,
            "recent": [{"id":x.id,"module_type":x.module_type,"title":x.title,"status":x.status,
                        "hardware_id":x.hardware_id,"hardware_job_id":x.hardware_job_id,
                        "updated_at":x.updated_at.isoformat() if x.updated_at else None} for x in factory_rows[:20]]},
        "runs": [{"id": x.run_id, "session_id": x.session_id, "project_id": x.project_id, "category": x.task_category,
                  "difficulty": x.difficulty, "status": x.status, "lanes": json.loads(x.lane_states_json or "{}"),
                  "budgets": json.loads(x.budgets_json or "{}"), "decision": json.loads(x.latest_decision_json or "{}"),
                  "updated_at": x.updated_at.isoformat() if x.updated_at else None} for x in rows],
        "oversight": [{"id": x.id, "run_id": x.run_id, "severity": x.severity, "event_type": x.event_type,
                       "action": x.action, "status": x.status, "title": x.title, "detail": x.detail,
                       "recommendation": json.loads(x.recommendation_json or "{}"),
                       "created_at": x.created_at.isoformat() if x.created_at else None} for x in oversight],
        "rsi_proposals": [{"id": x.id, "source_run_id": x.source_run_id, "target_lane": x.target_lane,
                           "title": x.title, "status": x.status, "hypothesis": x.hypothesis,
                           "created_at": x.created_at.isoformat() if x.created_at else None} for x in proposals],
        "coevolution": [{"id": x.id, "run_id": x.run_id, "experience_id": x.experience_id,
                          "source_endpoint_id": x.source_endpoint_id, "target_endpoint_id": x.target_endpoint_id,
                          "task_category": x.task_category, "status": x.status, "outcome_score": x.outcome_score}
                         for x in transfers],
    }


def budget_list(db,pid):
    from .optimization_budget import catalogue
    return catalogue(db,pid)


def optimization_action(db,pid,args,read_only=False):
    from .optimization_budget import action
    return action(db,pid,args,read_only)

def hub_summary(db,pid):
    from .resource_hub import summary
    return summary(db,pid) if pid else None


def resource_action(db,pid,args,read_only=False):
    from .resource_hub import action
    return action(db,pid,args,read_only)
