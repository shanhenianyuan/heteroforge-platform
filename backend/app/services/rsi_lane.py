"""Evidence-to-proposal RSI lane. Candidate creation is automatic; deployment is gated."""
from __future__ import annotations
import hashlib, json, os, time
from datetime import datetime, timezone
from ..db import SessionLocal
from ..models import AgentOversightRecord, AgentRSIProposal, AgentControlPlaneRun


def now(): return datetime.now(timezone.utc)

RULES = {
    "repeated_tool_error": ("runtime", "tool_reliability", "工具失败恢复策略优化",
        "重复工具错误表明当前参数契约、错误分类或恢复路径不足。通过失败簇回放验证工具参数预检、错误到替代工具映射及重试上限能否降低重复失败。"),
    "model_call_failures": ("runtime", "model_routing", "模型调用弹性路由优化",
        "模型端点调用失败可能来自限流、超时或能力不匹配。验证按错误类型进行退避、备用模型路由和上下文预算调整能否提升任务完成率。"),
    "loop_stagnation": ("runtime", "loop_control", "Agent Loop 进展检测优化",
        "重复工具路径提示当前 Loop 的进展检测不足。验证基于工具签名、证据增量和阶段目标的停滞判断是否减少无效调用。"),
    "verification_gap": ("model_factory", "verification_gate", "研发结果验证门禁优化",
        "研发 Run 缺少正式验证证据。优化任务模板中的验证检查点和工件绑定，确保计划、编译、执行、正确性与 Benchmark 状态明确区分。"),
    "evidence_gap": ("model_factory", "evidence_contract", "研发证据链完整性优化",
        "现有结果缺少来源、硬件指纹或工件哈希。验证强制证据契约能否降低未经验证结果被晋升的风险。"),
}


def process_pending_rsi(limit: int = 32) -> dict:
    db=SessionLocal(); counts={"processed":0,"created":0,"skipped":0,"errors":0}
    try:
        rows=(db.query(AgentOversightRecord).filter(AgentOversightRecord.rsi_processed_at.is_(None))
              .order_by(AgentOversightRecord.created_at.asc()).limit(max(1,min(100,limit))).all())
        for item in rows:
            try:
                prior=db.query(AgentRSIProposal).filter_by(source_oversight_id=item.id).first()
                if prior:
                    item.rsi_processed_at=now();counts["skipped"]+=1;db.commit();continue
                if item.event_type not in RULES:
                    item.rsi_processed_at=now();counts["skipped"]+=1;db.commit();continue
                lane,ptype,title,hypothesis=RULES[item.event_type]
                evidence=json.loads(item.evidence_json or "{}")
                digest=hashlib.sha256(json.dumps({"event_key":item.event_key,"evidence":evidence},sort_keys=True,ensure_ascii=False).encode()).hexdigest()
                proposal={"change_scope":"candidate_config_or_skill_only","automatic_code_mutation":False,
                    "source_event":item.event_type,"suggested_changes":_suggest(item.event_type),
                    "rollback":"keep current stable strategy; revert candidate if correctness or latency regresses"}
                evaluation={"mode":"offline_replay_then_canary","minimum_cases":10,"model_endpoints":2,
                    "comparison":"baseline_vs_candidate","primary_metrics":["task_correctness","task_success_rate","tool_error_rate"],
                    "guardrails":{"correctness_regression_allowed":0.0,"latency_regression_pct_max":5.0,
                                  "no_production_mutation":True},
                    "required_evidence":["frozen_case_snapshot_sha256","model_endpoint_ids","run_trace_digest","human_or_assertion_score"]}
                control=db.query(AgentControlPlaneRun).filter_by(run_id=item.run_id).first()
                row=AgentRSIProposal(project_id=control.project_id if control else None,source_run_id=item.run_id,source_oversight_id=item.id,
                    target_lane=lane,proposal_type=ptype,title=title,hypothesis=hypothesis,
                    proposal_json=json.dumps(proposal,ensure_ascii=False),evaluation_plan_json=json.dumps(evaluation,ensure_ascii=False),
                    evidence_digest=digest,status="candidate")
                db.add(row);item.rsi_processed_at=now();db.flush()
                if control:
                    states=json.loads(control.lane_states_json or "{}");states["rsi"]="candidate_ready"
                    control.lane_states_json=json.dumps(states,ensure_ascii=False)
                    control.latest_decision_json=json.dumps({"lane":"rsi","decision":"create_candidate","proposal_id":row.id,
                        "promotion":"blocked_until_replay_and_approval","at":now().isoformat()},ensure_ascii=False)
                db.commit();counts["created"]+=1;counts["processed"]+=1
            except Exception:
                db.rollback();counts["errors"]+=1
        return counts
    finally:db.close()


def _suggest(event_type: str) -> list[dict]:
    map_={
        "repeated_tool_error":[{"key":"tool_error_classifier","action":"refine error-to-recovery mapping"},{"key":"tool_preflight","action":"validate schemas before invoking tools"}],
        "model_call_failures":[{"key":"provider_backoff","action":"apply bounded retry only to transient errors"},{"key":"fallback_endpoint","action":"route to a measured alternate endpoint"}],
        "loop_stagnation":[{"key":"progress_signature","action":"require new evidence or state change per repeated tool call"},{"key":"loop_budget","action":"reduce repeated calls and request replanning"}],
        "verification_gap":[{"key":"verification_checklist","action":"attach correctness and quality gates to the workflow DAG"}],
        "evidence_gap":[{"key":"artifact_binding","action":"bind each claim to source, hardware and artifact digests"}],
    }
    return map_.get(event_type,[])


def main():
    import logging, signal
    logging.basicConfig(level=os.getenv("LOG_LEVEL","INFO"))
    stop=False
    def halt(*_):
        nonlocal stop;stop=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    poll=max(.5,float(os.getenv("HETEROFORGE_RSI_POLL_SECONDS","3")))
    while not stop:
        result=process_pending_rsi(int(os.getenv("HETEROFORGE_RSI_BATCH_SIZE","16")))
        if result.get("created") or result.get("errors"):
            logging.info("RSI lane batch: %s",result)
        time.sleep(poll)

if __name__ == "__main__": main()
