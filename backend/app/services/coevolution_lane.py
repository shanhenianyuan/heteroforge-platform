"""Cross-model co-evolution lane: records and scores reuse of verified experience."""
from __future__ import annotations
import json, os, time
from datetime import datetime, timezone
from ..db import SessionLocal
from ..models import AgentTransferUsage, AgentTransferExperience, AgentRun, AgentSession, AgentCoEvolutionTransfer, AgentControlPlaneRun
from sqlalchemy import and_


def now(): return datetime.now(timezone.utc)


def process_scored_transfers(limit: int = 64) -> dict:
    db=SessionLocal();counts={"processed":0,"created":0,"skipped":0,"errors":0}
    try:
        already_recorded = db.query(AgentCoEvolutionTransfer.id).filter(
            AgentCoEvolutionTransfer.run_id == AgentTransferUsage.run_id,
            AgentCoEvolutionTransfer.experience_id == AgentTransferUsage.experience_id,
            AgentCoEvolutionTransfer.target_endpoint_id == AgentTransferUsage.endpoint_id).exists()
        rows=(db.query(AgentTransferUsage).filter(AgentTransferUsage.score.is_not(None),
                AgentTransferUsage.endpoint_id.is_not(None),~already_recorded)
                .order_by(AgentTransferUsage.created_at.asc())
                .limit(max(1,min(200,limit))).all())
        for usage in rows:
            try:
                prior=db.query(AgentCoEvolutionTransfer).filter_by(run_id=usage.run_id,
                    experience_id=usage.experience_id,target_endpoint_id=usage.endpoint_id).first()
                if prior:
                    counts["skipped"]+=1
                    db.rollback()
                    continue
                exp=db.get(AgentTransferExperience,usage.experience_id)
                run=db.get(AgentRun,usage.run_id)
                session=db.get(AgentSession,run.session_id) if run else None
                if not exp or not run or not session:
                    counts["skipped"]+=1;continue
                verified=[]
                try:verified=[int(x) for x in json.loads(exp.verified_endpoint_ids_json or "[]")]
                except Exception:pass
                target=int(usage.endpoint_id)
                source=next((x for x in verified if x!=target),None)
                score=float(usage.score or 0)
                state="positive" if score>=.75 else "negative" if score<=.4 else "neutral"
                row=AgentCoEvolutionTransfer(project_id=session.project_id,run_id=run.id,experience_id=exp.id,
                    source_endpoint_id=source,target_endpoint_id=target,task_category=exp.task_category,
                    transfer_mode="cross_model_procedure" if source and source!=target else "verified_procedure_reuse",
                    status=state,outcome_score=score,evidence_json=json.dumps({"usage_id":usage.id,"experience_sha256":exp.content_sha256,
                        "target_endpoint_id":target,"source_endpoint_id":source,"feedback_outcome":usage.outcome},ensure_ascii=False))
                db.add(row);db.flush()
                control=db.query(AgentControlPlaneRun).filter_by(run_id=run.id).first()
                if control:
                    states=json.loads(control.lane_states_json or "{}");states["coevolution"]="feedback_recorded"
                    control.lane_states_json=json.dumps(states,ensure_ascii=False)
                    control.latest_decision_json=json.dumps({"lane":"coevolution","decision":"record_transfer_feedback",
                        "transfer_id":row.id,"target_endpoint_id":target,"outcome":state,"at":now().isoformat()},ensure_ascii=False)
                db.commit();counts["created"]+=1;counts["processed"]+=1
            except Exception:
                db.rollback();counts["errors"]+=1
        return counts
    finally:db.close()


def main():
    import logging,signal
    logging.basicConfig(level=os.getenv("LOG_LEVEL","INFO"));stop=False
    def halt(*_):
        nonlocal stop;stop=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    poll=max(.5,float(os.getenv("HETEROFORGE_COEVOLUTION_POLL_SECONDS","4")))
    while not stop:
        result=process_scored_transfers(int(os.getenv("HETEROFORGE_COEVOLUTION_BATCH_SIZE","32")))
        if result.get("created") or result.get("errors"):logging.info("Co-evolution lane batch: %s",result)
        time.sleep(poll)

if __name__ == "__main__":main()
