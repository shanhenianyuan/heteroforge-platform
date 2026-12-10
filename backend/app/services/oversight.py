"""Run-wide observation, review and safe corrective guidance lane."""
from __future__ import annotations
import hashlib, json, os
from datetime import datetime, timezone, timedelta
from sqlalchemy import or_, and_
from ..db import SessionLocal
from ..models import (AgentRun, AgentSession, AgentSpan, AgentTraceEvent,
                      AgentControlPlaneRun, AgentOversightRecord)
from ..agent_kernel.super_agent import arbitrate_directive, create_runtime_directive, record_lane_state


def now(): return datetime.now(timezone.utc)


def _age(value, current):
    if value is None: return None
    if value.tzinfo is None: value=value.replace(tzinfo=timezone.utc)
    return max(0.0,(current-value).total_seconds())


def _review_one(db, run: AgentRun, control: AgentControlPlaneRun, current):
    interval=max(3,int(os.getenv("HETEROFORGE_OVERSIGHT_REVIEW_INTERVAL_SECONDS","10")))
    if control.last_review_at and (_age(control.last_review_at,current) or 0)<interval:
        return None
    # Bounded windows: the oversight lane never loads an entire Run history.
    spans=db.query(AgentSpan).filter_by(run_id=run.id).order_by(AgentSpan.id.desc()).limit(24).all()
    events=db.query(AgentTraceEvent).filter_by(run_id=run.id).order_by(AgentTraceEvent.id.desc()).limit(32).all()
    errors=[x for x in spans if x.kind in {"tool","model"} and x.status in {"error","failed"}]
    tool_events=[x for x in events if x.event_type=="tool_call"][:12]
    repeated_tool=None
    if len(tool_events)>=5:
        names=[x.name for x in tool_events[:8]]
        if names and names.count(names[0])>=5: repeated_tool=names[0]
    event_type=None; severity="warning"; title="执行链路健康"; detail="当前未发现需要纠偏的执行异常。"; recommendation="继续观察执行进度与验证证据。"; evidence={}
    if len(errors)>=3:
        event_type="repeated_tool_error" if any(x.kind=="tool" for x in errors) else "model_call_failures"
        title="连续执行错误"; detail=f"最近窗口发现 {len(errors)} 个模型/工具错误，需要停止重复路径并重新规划。"
        evidence={"error_spans":[{"name":x.name,"status":x.status,"output":x.output_summary[:500]} for x in errors[:8]]}
        recommendation="停止重复失败调用；对照错误输出检查输入契约，必要时委派兼容性或工具专家，选择最小替代路径。"
    elif repeated_tool:
        event_type="loop_stagnation"; title="疑似工具循环"; detail=f"最近工具事件中 {repeated_tool} 连续出现，需检查是否重复执行同一动作。"
        evidence={"tool_name":repeated_tool,"recent_tool_events":[{"name":x.name,"status":x.status} for x in tool_events[:8]]}
        recommendation="不要重复调用同一工具和参数；先复用已有证据，改变检索条件或转向独立验证路径。"
    elif run.status=="running" and _age(run.heartbeat_at,current) is not None and (_age(run.heartbeat_at,current) or 0)>max(45,int(os.getenv("HETEROFORGE_OVERSIGHT_STALE_HEARTBEAT_SECONDS","90"))):
        event_type="loop_stagnation"; severity="critical"; title="Agent Runtime 心跳超时"
        detail="Run 心跳超过监督阈值，可能出现 Worker 卡死或模型请求长期未返回。"
        recommendation="检查 Worker/模型服务健康状态；确认工具副作用状态后再决定是否恢复或人工介入。"
        evidence={"heartbeat_age_seconds":round(_age(run.heartbeat_at,current) or 0,2),"attempts":run.attempts}
    elif run.status=="completed":
        # Completed is not equivalent to verified. Flag engineering categories lacking an explicit verification event.
        verification_events=[x for x in events if x.event_type in {"verification","correctness_gate","kernel_correctness","model_quality_gate"} and x.status in {"ok","passed","success"}]
        if control.task_category in {"kernel_engineering","model_lightening","inference_optimization"} and not verification_events:
            event_type="verification_gap"; severity="warning"; title="完成结果缺少正式验证事件"
            detail="Run 已结束，但未观察到与该任务类别匹配的正式验证通过事件。"
            recommendation="将结果标记为待验证；补充设备指纹、工件哈希、正确性/质量门禁和干净 Benchmark，不将计划视为执行完成。"
            evidence={"task_category":control.task_category,"verification_event_count":0}
    if not event_type:
        control.last_review_at=current; control.updated_at=current
        db.flush();return None
    digest=hashlib.sha256(json.dumps({"run_id":run.id,"event_type":event_type,"evidence":evidence},sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()[:64]
    prior=db.query(AgentOversightRecord).filter_by(run_id=run.id,event_key=digest).first()
    control.last_review_at=current
    if prior:
        db.flush();return None
    arbitration=arbitrate_directive(control,severity=severity,event_type=event_type,recommendation=recommendation)
    row=AgentOversightRecord(control_plane_id=control.id,run_id=run.id,event_key=digest,lane="oversight",severity=severity,
        event_type=event_type,action=arbitration["action"],status="observed",title=title,detail=detail,
        evidence_json=json.dumps(evidence,ensure_ascii=False),recommendation_json=json.dumps({**arbitration,"rationale":recommendation},ensure_ascii=False))
    db.add(row);db.flush()
    create_runtime_directive(db,run.id,row,arbitration)
    record_lane_state(db,control,"oversight","intervention" if arbitration["action"] in {"replan","verify","human_review"} else "watching",
                      {"decision":"issue_directive","record_id":row.id,"action":arbitration["action"]})
    return row


def review_active_runs(limit: int=100) -> dict:
    db=SessionLocal();current=now(); counts={"reviewed":0,"directives":0,"errors":0}
    try:
        rows=(db.query(AgentRun).filter(AgentRun.status.in_(["queued","running","completed","failed"]))
              .order_by(AgentRun.updated_at.desc() if hasattr(AgentRun,"updated_at") else AgentRun.created_at.desc()).limit(max(1,min(300,limit))).all())
        for run in rows:
            control=db.query(AgentControlPlaneRun).filter_by(run_id=run.id).first()
            if not control: continue
            try:
                record=_review_one(db,run,control,current)
                counts["reviewed"]+=1
                if record: counts["directives"]+=1
                if run.status in {"completed","failed"}:
                    states=json.loads(control.lane_states_json or "{}")
                    states["runtime"]="completed" if run.status=="completed" else "failed"
                    states["oversight"]="reviewed"
                    control.lane_states_json=json.dumps(states,ensure_ascii=False)
                    control.status="completed" if run.status=="completed" else "needs_review"
                db.commit()
            except Exception:
                db.rollback();counts["errors"]+=1
        return counts
    finally: db.close()
