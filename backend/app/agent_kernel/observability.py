from __future__ import annotations
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone, timedelta
from ..models import AgentSpan, AgentTraceEvent, AgentRun, AgentMemory, AgentContextSnapshot
from .redaction import redact_payload, redact_text, safe_json


def now():
    return datetime.now(timezone.utc)


def aware(value):
    if value is None:
        return now()
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


def start_span(db, session_id: int, run_id: int, name: str, kind: str, parent_span_id: str | None = None, input_summary: str = "", attributes: dict | None = None):
    trace_id = hashlib.sha256(f"heteroforge-run:{run_id}".encode()).hexdigest()[:32]
    row = AgentSpan(trace_id=trace_id, span_id=uuid.uuid4().hex[:16], parent_span_id=parent_span_id,
        session_id=session_id, run_id=run_id, name=name, kind=kind, status="running", started_at=now(),
        input_summary=redact_text(input_summary)[:8000], attributes_json=safe_json(attributes or {}, 12000))
    db.add(row); db.commit(); db.refresh(row)
    return row.span_id


def end_span(db, span_id: str, status: str = "ok", output_summary: str = "", attributes: dict | None = None,
             tokens_input: int = 0, tokens_output: int = 0, export: bool = True):
    row = db.query(AgentSpan).filter(AgentSpan.span_id == span_id).first()
    if not row:
        return
    row.ended_at = now()
    row.duration_ms = max(0, (aware(row.ended_at) - aware(row.started_at)).total_seconds() * 1000)
    row.status = status
    row.output_summary = redact_text(output_summary or "")[:8000]
    row.tokens_input = max(0, int(tokens_input)); row.tokens_output = max(0, int(tokens_output))
    payload = json.loads(row.attributes_json or "{}")
    payload.update(redact_payload(attributes or {}))
    row.attributes_json = safe_json(payload, 12000)
    db.commit(); db.refresh(row)
    if export:
        from .otel_exporter import export_span
        export_span(row)



def record_completed_span(db, session_id: int, run_id: int, name: str, kind: str, *,
                          parent_span_id: str | None = None, started_at: datetime | None = None,
                          ended_at: datetime | None = None, status: str = "ok",
                          input_summary: str = "", output_summary: str = "",
                          attributes: dict | None = None, tokens_input: int = 0, tokens_output: int = 0):
    """Persist a span after a bounded parallel activity returns, preserving actual wall times."""
    started = aware(started_at)
    ended = aware(ended_at)
    trace_id = hashlib.sha256(f"heteroforge-run:{run_id}".encode()).hexdigest()[:32]
    row = AgentSpan(trace_id=trace_id, span_id=uuid.uuid4().hex[:16], parent_span_id=parent_span_id,
        session_id=session_id, run_id=run_id, name=name, kind=kind, status=status,
        started_at=started, ended_at=ended, duration_ms=max(0, (ended-started).total_seconds()*1000),
        input_summary=redact_text(input_summary)[:8000], output_summary=redact_text(output_summary)[:8000],
        attributes_json=safe_json(attributes or {}, 12000), tokens_input=max(0,int(tokens_input)), tokens_output=max(0,int(tokens_output)))
    db.add(row); db.commit(); db.refresh(row)
    from .otel_exporter import export_span
    export_span(row)
    return row.span_id

def record_context_snapshot(db, session_id: int, run_id: int, meta: dict, source_ids: list[int] | None = None):
    if not meta:
        return None
    row = AgentContextSnapshot(session_id=session_id, run_id=run_id, strategy=meta.get("strategy", "evidence_preserving_compaction"),
        summary=redact_text(meta.get("summary", ""))[:12000], source_message_ids_json=json.dumps(source_ids or []),
        source_digest=meta.get("source_digest", ""), original_tokens=int(meta.get("original_tokens", 0)),
        compressed_tokens=int(meta.get("compressed_tokens", 0)),
        compression_ratio=float(meta.get("compressed_tokens", 0)) / max(1.0, float(meta.get("original_tokens", 0))))
    db.add(row); db.commit(); db.refresh(row)
    return row


def record_event(db, session_id: int, run_id: int, event_type: str, name: str, status: str = "ok", details: dict | None = None):
    db.add(AgentTraceEvent(session_id=session_id, run_id=run_id, event_type=event_type, name=name, status=status,
        details_json=safe_json(details or {}, 12000)))
    db.commit()


def observability_overview(db, hours: int = 24):
    since = now() - timedelta(hours=max(1, min(720, hours)))
    runs = db.query(AgentRun).filter(AgentRun.created_at >= since).order_by(AgentRun.created_at.desc()).limit(200).all()
    spans = db.query(AgentSpan).filter(AgentSpan.created_at >= since).all()
    memories = db.query(AgentMemory).filter(AgentMemory.status.in_(["active", "candidate"])).all()
    snapshots = db.query(AgentContextSnapshot).filter(AgentContextSnapshot.created_at >= since).all()
    memory_events = db.query(AgentTraceEvent).filter(AgentTraceEvent.created_at >= since,
        AgentTraceEvent.event_type.in_(["memory_retrieval", "memory_write", "memory_reflection", "memory_consolidation"])).all()
    completed = [x for x in runs if x.status == "completed"]
    durations = [max(0, (aware(x.finished_at) - aware(x.started_at)).total_seconds() * 1000) for x in completed if x.finished_at and x.started_at]
    model = [x for x in spans if x.kind == "model"]
    tools = [x for x in spans if x.kind == "tool"]
    errors = [x for x in spans if x.status in {"error", "failed"}]
    sum_original = sum(x.original_tokens for x in snapshots); sum_compressed = sum(x.compressed_tokens for x in snapshots)
    return {
        "window_hours": hours,
        "otel": {"enabled": bool((os.getenv("HETEROFORGE_OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()),
                 "transport": "OTLP/HTTP JSON via bounded asynchronous exporter"},
        "runs": {"total": len(runs), "queued": sum(x.status == "queued" for x in runs), "running": sum(x.status == "running" for x in runs),
                 "completed": len(completed), "failed": sum(x.status == "failed" for x in runs),
                 "success_rate": round(len(completed) / max(1, len([x for x in runs if x.status in {"completed", "failed"}])), 4)},
        "latency": {"completed_run_avg_ms": round(sum(durations) / len(durations), 2) if durations else None,
                    "model_avg_ms": round(sum(x.duration_ms or 0 for x in model) / len(model) if model else 0, 2) if model else None,
                    "tool_avg_ms": round(sum(x.duration_ms or 0 for x in tools) / len(tools) if tools else 0, 2) if tools else None},
        "execution": {"model_calls": len(model), "tool_calls": len(tools), "span_errors": len(errors),
                      "input_tokens_estimated": sum(x.tokens_input for x in model), "output_tokens_estimated": sum(x.tokens_output for x in model)},
        "memory": {"active": sum(x.status == "active" for x in memories), "candidates": sum(x.status == "candidate" for x in memories),
                   "working": sum(x.memory_type == "working" and x.status == "active" for x in memories),
                   "episodic": sum(x.memory_type == "episodic" and x.status == "active" for x in memories),
                   "semantic": sum(x.memory_type == "semantic" and x.status == "active" for x in memories),
                   "procedural": sum(x.memory_type == "procedural" and x.status == "active" for x in memories),
                   "candidate_semantic": sum(x.memory_type == "semantic" and x.status == "candidate" for x in memories),
                   "candidate_procedural": sum(x.memory_type == "procedural" and x.status == "candidate" for x in memories),
                   "retrieval_events": sum(x.event_type == "memory_retrieval" for x in memory_events),
                   "reflection_events": sum(x.event_type == "memory_reflection" for x in memory_events),
                   "consolidation_events": sum(x.event_type == "memory_consolidation" for x in memory_events)},
        "context": {"snapshots": len(snapshots), "tokens_before": sum_original, "tokens_after": sum_compressed,
                    "estimated_tokens_saved": max(0, sum_original - sum_compressed),
                    "compression_ratio": round(sum_compressed / max(1, sum_original), 4)},
        "recent_runs": [{"id": x.id, "session_id": x.session_id, "status": x.status,
                         "created_at": aware(x.created_at).isoformat(), "finished_at": aware(x.finished_at).isoformat() if x.finished_at else None,
                         "attempts": x.attempts} for x in runs[:30]],
        "recent_memory_events": [{"id": x.id, "run_id": x.run_id, "event_type": x.event_type, "name": x.name,
                                  "status": x.status, "details": json.loads(x.details_json or "{}"),
                                  "created_at": aware(x.created_at).isoformat()}
                                 for x in sorted(memory_events, key=lambda item: item.created_at, reverse=True)[:40]],
    }
