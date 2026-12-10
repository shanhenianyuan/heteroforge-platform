"""Durable queue and isolated worker helpers for long-running Agent turns."""
from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from datetime import datetime, timedelta, timezone

from sqlalchemy import update, and_, or_
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import (AgentMessage, AgentRun, AgentSession, AgentSpan, AgentControlPlaneRun,
                      AgentTraceEvent, AgentPolicyWorkerState, AgentModelEndpoint)

log = logging.getLogger("heteroforge.agent_worker")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _agent_backend_event_emitter(session_id: int, run_id: int, backend_id: str):
    """Persist backend-neutral runtime events through the Agent Server boundary."""
    def emit(event: dict) -> None:
        if not isinstance(event, dict):
            return
        name = str(event.get("name") or event.get("type") or "agent_backend_event")[:120]
        event_type = str(event.get("event_type") or "agent_runtime")[:40]
        status = str(event.get("status") or "ok")[:24]
        details = event.get("details", event)
        payload = {"backend": backend_id, "payload": details}
        encoded = json.dumps(payload, ensure_ascii=False, default=str)
        if len(encoded) > 24000:
            payload = {"backend": backend_id, "truncated": True, "preview": encoded[:22000]}

        event_db: Session = SessionLocal()
        try:
            event_db.add(AgentTraceEvent(
                session_id=session_id, run_id=run_id, event_type=event_type,
                name=name, status=status,
                details_json=json.dumps(payload, ensure_ascii=False, default=str),
            ))
            # Persist DSH session identity as soon as its first notification arrives,
            # so a Worker restart can resume the same Harness conversation.
            dsh_session_id = details.get("dsh_session_id") if isinstance(details, dict) else None
            if dsh_session_id and backend_id == "deepseek_harness":
                session_row = event_db.get(AgentSession, session_id)
                if session_row:
                    context = _json_context(session_row.context_json)
                    dsh_state = context.setdefault("deepseek_harness", {})
                    dsh_state.update({"backend": backend_id, "session_id": str(dsh_session_id),
                                      "initialized": True, "last_event_at": time.time()})
                    session_row.context_json = json.dumps(context, ensure_ascii=False)
            event_db.commit()
        except Exception:
            event_db.rollback()
            log.exception("Could not persist Agent backend event %s for Run %s", name, run_id)
        finally:
            event_db.close()
    return emit


def _json_context(raw: str | None) -> dict:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def claim_next_agent_run() -> int | None:
    """Claim one queued run using a compare-and-swap update, safe across workers."""
    db: Session = SessionLocal()
    try:
        candidate = (
            db.query(AgentRun.id)
            .filter(AgentRun.status == "queued")
            .order_by(AgentRun.created_at.asc(), AgentRun.id.asc())
            .first()
        )
        if not candidate:
            return None
        run_id = candidate[0]
        claimed = db.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id, AgentRun.status == "queued")
            .values(status="running", started_at=utc_now(), heartbeat_at=utc_now(), attempts=AgentRun.attempts + 1, error="")
        )
        if claimed.rowcount != 1:
            db.rollback()
            return None
        run = db.get(AgentRun, run_id)
        if run:
            db.add(AgentTraceEvent(
                session_id=run.session_id, run_id=run.id, event_type="run",
                name="agent_worker_claimed", status="running",
                details_json=json.dumps({"worker_pid": os.getpid(), "attempt": run.attempts,
                                         "queue": "agent_run_queue"}, ensure_ascii=False),
            ))
        db.commit()
        return run_id
    finally:
        db.close()



def _sync_super_agent_state(db: Session, run_id: int, runtime_state: str, *, terminal: bool = False) -> None:
    """Keep central lane state aligned with Run lifecycle without calling an LLM."""
    control = db.query(AgentControlPlaneRun).filter_by(run_id=run_id).first()
    if not control:
        return
    try:
        states = json.loads(control.lane_states_json or "{}")
    except (TypeError, json.JSONDecodeError):
        states = {}
    states["runtime"] = runtime_state
    if terminal:
        states.setdefault("oversight", "watching")
        states.setdefault("rsi", "listening")
        states.setdefault("coevolution", "ready")
        control.status = "completed" if runtime_state == "completed" else "needs_review"
    control.lane_states_json = json.dumps(states, ensure_ascii=False)
    control.latest_decision_json = json.dumps({"lane": "runtime", "decision": "run_state_transition",
        "runtime_state": runtime_state, "at": utc_now().isoformat()}, ensure_ascii=False)
    control.updated_at = utc_now()


def _persist_success_message(db: Session, run: AgentRun, result) -> None:
    """Persist backend-neutral assistant output in the Agent Server's canonical message log.

    Agent backends return data; they must not own HeteroForge message persistence.
    Existing messages from the explicit legacy backend are upserted for compatibility.
    """
    reply = str(getattr(result, "reply", "") or "").strip()
    if not reply:
        from ..agent_backends.contracts import AgentBackendProtocolError
        raise AgentBackendProtocolError("Agent backend returned an empty assistant reply")

    existing = (db.query(AgentMessage)
                .filter(AgentMessage.session_id == run.session_id,
                        AgentMessage.run_id == run.id,
                        AgentMessage.role == "assistant")
                .order_by(AgentMessage.id.desc()).first())
    try:
        metadata = json.loads(existing.metadata_json or "{}") if existing else {}
        if not isinstance(metadata, dict):
            metadata = {}
    except (TypeError, json.JSONDecodeError):
        metadata = {}

    result_metadata = getattr(result, "metadata", {}) or {}
    if not isinstance(result_metadata, dict):
        result_metadata = {"backend_metadata": str(result_metadata)}
    metadata.update(result_metadata)
    metadata.update({
        "backend": str(getattr(result, "backend", "") or "unknown"),
        "provider": str(getattr(result, "provider", "") or getattr(result, "backend", "unknown")),
        "model": str(getattr(result, "model", "") or ""),
        "tool_events": list(getattr(result, "events", []) or []),
    })
    encoded_metadata = json.dumps(metadata, ensure_ascii=False, default=str)
    if existing:
        existing.content = reply
        existing.metadata_json = encoded_metadata
    else:
        db.add(AgentMessage(
            session_id=run.session_id, role="assistant", content=reply,
            metadata_json=encoded_metadata, run_id=run.id,
        ))

    persisted_event = db.query(AgentTraceEvent.id).filter(
        AgentTraceEvent.run_id == run.id,
        AgentTraceEvent.name == "assistant_message_persisted",
    ).first()
    if not persisted_event:
        db.add(AgentTraceEvent(
            session_id=run.session_id, run_id=run.id, event_type="assistant",
            name="assistant_message_persisted", status="completed",
            details_json=json.dumps({"backend": metadata["backend"], "characters": len(reply)}, ensure_ascii=False),
        ))


def _persist_failure_message(db: Session, run: AgentRun, detail: str) -> None:
    """Persist one user-visible failure message per run so history survives reloads."""
    existing = db.query(AgentMessage.id).filter(
        AgentMessage.run_id == run.id,
        AgentMessage.role == "assistant",
    ).first()
    if existing:
        return
    db.add(AgentMessage(
        session_id=run.session_id,
        role="assistant",
        content=f"本轮执行失败：{detail}",
        metadata_json=json.dumps({"status": "failed", "run_id": run.id}, ensure_ascii=False),
        run_id=run.id,
    ))


def process_agent_run(run_id: int) -> None:
    """Execute one backend-neutral Agent turn and centralize all public state in Agent Server."""
    db: Session | None = SessionLocal()
    try:
        run = db.get(AgentRun, run_id)
        if not run or run.status != "running":
            return
        session = db.get(AgentSession, run.session_id)
        if not session:
            run.status = "failed"
            run.error = "Agent session no longer exists"
            run.finished_at = utc_now()
            run.heartbeat_at = utc_now()
            _sync_super_agent_state(db, run_id, "failed", terminal=True)
            db.commit()
            return

        try:
            from ..agent_backends.registry import get_agent_backend
            from ..agent_backends.request_factory import build_agent_turn_request
            from ..agent_backends.contracts import AgentTurnResult

            backend = get_agent_backend()
            backend_id = str(getattr(backend, "backend_id", "unknown"))
            request = build_agent_turn_request(
                db, run, session,
                require_model_route=(backend_id == "deepseek_harness"),
            )
            emitter = _agent_backend_event_emitter(session.id, run.id, backend_id)

            # Do not hold a SQLAlchemy transaction across external Agent execution.
            # The backend receives an immutable DTO and an event callback, never ORM
            # objects or direct ownership of Agent Server persistence.
            db.commit()
            db.close()
            db = None
            backend_started = time.perf_counter()
            result = backend.run_turn(request, emitter)
            if not isinstance(result, AgentTurnResult):
                from ..agent_backends.contracts import AgentBackendProtocolError
                raise AgentBackendProtocolError(
                    f"Agent backend {backend_id!r} returned {type(result).__name__}; expected AgentTurnResult"
                )
            if str(result.backend).strip().lower() != backend_id.strip().lower():
                from ..agent_backends.contracts import AgentBackendProtocolError
                raise AgentBackendProtocolError(
                    f"Agent backend identity mismatch: selected {backend_id!r}, result declares {result.backend!r}"
                )
            result.reply = str(result.reply or "").strip()
            if not result.reply:
                from ..agent_backends.contracts import AgentBackendProtocolError
                raise AgentBackendProtocolError(f"Agent backend {backend_id!r} returned an empty assistant reply")
            if not isinstance(result.events, list):
                from ..agent_backends.contracts import AgentBackendProtocolError
                raise AgentBackendProtocolError(f"Agent backend {backend_id!r} returned non-list events")
            if not isinstance(result.metadata, dict) or not isinstance(result.session_state, dict):
                from ..agent_backends.contracts import AgentBackendProtocolError
                raise AgentBackendProtocolError(
                    f"Agent backend {backend_id!r} returned invalid metadata/session_state; both must be objects"
                )

            db = SessionLocal()
            run = db.get(AgentRun, run_id)
            if not run:
                return
            session = db.get(AgentSession, request.session_id)
            _persist_success_message(db, run, result)
            if session and result.session_state:
                context = _json_context(session.context_json)
                context.update(result.session_state)
                session.context_json = json.dumps(context, ensure_ascii=False, default=str)
                session.updated_at = utc_now()

            # Persist selected model route feedback in the platform, not in a
            # runtime-specific adapter. Other Agent backends can omit endpoint_id.
            result_metadata = result.metadata if isinstance(result.metadata, dict) else {}
            endpoint_id = result_metadata.get("endpoint_id") or request.model_route.get("endpoint_id")
            if endpoint_id:
                try:
                    from .model_router import record_route_result
                    record_route_result(
                        db, int(endpoint_id), success=True,
                        duration_ms=float(result_metadata.get("duration_ms") or
                                          max(0.0, (time.perf_counter() - backend_started) * 1000)),
                        run_id=run.id, task_category=run.model_task_category,
                    )
                except Exception:
                    log.exception("Non-critical model route outcome update failed for Run %s", run_id)

            run = db.get(AgentRun, run_id)
            run.result_json = json.dumps(
                {
                    "reply": result.reply,
                    "backend": result.backend,
                    "provider": result.provider or result.backend,
                    "model": result.model,
                    "tool_events": result.events,
                    "tool_event_count": len(result.events),
                    "metadata": result.metadata,
                },
                ensure_ascii=False,
                default=str,
            )
            run.status = "completed"
            run.finished_at = utc_now()
            run.heartbeat_at = utc_now()
            _sync_super_agent_state(db, run_id, "completed", terminal=True)
            if session:
                session.status = "active"
                session.updated_at = utc_now()
            # Commit the user-visible response and terminal Run state before
            # optional learning/statistics modules execute.
            db.commit()
            try:
                from .strategy import record_strategy_outcome
                strategy_status = "inconclusive" if result.provider == "rule_based_fallback" else "completed"
                record_strategy_outcome(db, run_id, status=strategy_status)
                db.commit()
            except Exception:
                db.rollback()
                log.exception("Non-critical strategy outcome update failed for completed Agent Run %s", run_id)
        except Exception as exc:
            if db is None:
                db = SessionLocal()
            else:
                db.rollback()
            run = db.get(AgentRun, run_id)
            session = db.get(AgentSession, run.session_id) if run else None
            if run and run.status == "running":
                from ..agent_backends.contracts import AgentBackendError
                detail = f"{type(exc).__name__}: {exc}"[:4000]
                retryable = not isinstance(exc, AgentBackendError)
                # Close every partially written span before retry/terminal failure; keep the error observable.
                open_spans = db.query(AgentSpan).filter(AgentSpan.run_id == run_id, AgentSpan.status == "running").all()
                for span in open_spans:
                    span.status = "error"
                    span.ended_at = utc_now()
                    started = span.started_at.replace(tzinfo=timezone.utc) if span.started_at and span.started_at.tzinfo is None else span.started_at
                    span.duration_ms = max(0, (span.ended_at - started).total_seconds() * 1000) if started else 0
                    span.output_summary = f"Worker exception: {detail}"[:8000]
                max_attempts = max(1, int(os.getenv("HETEROFORGE_AGENT_WORKER_MAX_ATTEMPTS", "2")))
                if retryable and run.attempts < max_attempts:
                    run.status = "queued"
                    _sync_super_agent_state(db, run_id, "queued", terminal=False)
                    run.started_at = None
                    run.heartbeat_at = None
                    run.error = f"Transient execution error; retry queued ({run.attempts}/{max_attempts}): {detail}"
                else:
                    run.status = "failed"
                    run.error = (f"Agent backend failed without retry: {detail}" if not retryable
                                 else f"Retry limit reached ({run.attempts}/{max_attempts}): {detail}")
                    run.finished_at = utc_now()
                    run.heartbeat_at = utc_now()
                    _sync_super_agent_state(db, run_id, "failed", terminal=True)
                    if session:
                        session.status = "active"
                        session.updated_at = utc_now()
                    _persist_failure_message(db, run, run.error)
                    try:
                        from .strategy import record_strategy_outcome
                        record_strategy_outcome(db, run_id, status="failed")
                    except Exception:
                        db.rollback()
                        log.exception("Non-critical failed-strategy outcome update failed for Agent Run %s", run_id)
                    try:
                        from .task_intelligence import record_failure_case
                        failure = record_failure_case(db, run, run.error)
                        log.info("Agent failure clustered: %s", failure)
                    except Exception:
                        log.exception("Could not persist failure intelligence for run %s", run_id)
                db.commit()
            log.exception("Agent run %s failed", run_id)
    finally:
        if db is not None:
            db.close()


def requeue_stale_agent_runs(stale_seconds: int = 900, max_attempts: int = 2) -> dict[str, int]:
    """Recover interrupted runs; mark exhausted runs failed instead of looping forever."""
    cutoff = utc_now() - timedelta(seconds=max(30, stale_seconds))
    db: Session = SessionLocal()
    counts = {"requeued": 0, "failed": 0}
    try:
        stale = db.query(AgentRun).filter(
            AgentRun.status == "running",
            or_(
                and_(AgentRun.heartbeat_at.is_not(None), AgentRun.heartbeat_at < cutoff),
                and_(AgentRun.heartbeat_at.is_(None), AgentRun.started_at.is_not(None), AgentRun.started_at < cutoff),
            ),
        ).all()
        for run in stale:
            session = db.get(AgentSession, run.session_id)
            if run.attempts < max_attempts:
                run.status = "queued"
                run.started_at = None
                run.heartbeat_at = None
                run.error = "Worker heartbeat expired; run returned to queue"
                _sync_super_agent_state(db, run.id, "queued", terminal=False)
                counts["requeued"] += 1
            else:
                run.status = "failed"
                run.finished_at = utc_now()
                run.heartbeat_at = utc_now()
                run.error = "Worker heartbeat expired; retry limit reached"
                _sync_super_agent_state(db, run.id, "failed", terminal=True)
                if session:
                    session.status = "active"
                    session.updated_at = utc_now()
                _persist_failure_message(db, run, run.error)
                try:
                    from .task_intelligence import record_failure_case
                    record_failure_case(db, run, run.error)
                except Exception:
                    log.exception("Could not cluster stale Agent run %s", run.id)
                counts["failed"] += 1
        db.commit()
        return counts
    finally:
        db.close()


def sweep_expired_memories() -> int:
    """Periodic memory TTL maintenance, separate from retrieval-time safety filtering."""
    from .memory import expire_memories
    db: Session = SessionLocal()
    try:
        count = expire_memories(db)
        if count:
            db.commit()
        else:
            db.rollback()
        return count
    finally:
        db.close()



def claim_next_model_probe() -> int | None:
    """Claim a project model probe inside the Agent Worker process."""
    from ..models import AgentModelProbe
    db: Session = SessionLocal()
    try:
        candidate = db.query(AgentModelProbe.id).filter(AgentModelProbe.status == "queued").order_by(
            AgentModelProbe.created_at.asc(), AgentModelProbe.id.asc()).first()
        if not candidate:
            return None
        probe_id = candidate[0]
        claimed = db.execute(update(AgentModelProbe).where(
            AgentModelProbe.id == probe_id, AgentModelProbe.status == "queued").values(
                status="running", started_at=utc_now(), attempts=AgentModelProbe.attempts + 1, error=""))
        if claimed.rowcount != 1:
            db.rollback()
            return None
        db.commit()
        return probe_id
    finally:
        db.close()


def process_model_probe(probe_id: int) -> None:
    """Run an endpoint smoke test without ever passing provider credentials through API."""
    from ..models import AgentModelEndpoint, AgentModelProbe
    from .model_router import record_route_result
    from .runtime import _llm_single
    db: Session = SessionLocal()
    try:
        job = db.get(AgentModelProbe, probe_id)
        if not job or job.status != "running":
            return
        endpoint = db.get(AgentModelEndpoint, job.endpoint_id)
        if not endpoint:
            job.status = "failed"
            job.error = "model_endpoint_not_found"
            job.finished_at = utc_now()
            db.commit()
            return
        secret = os.getenv(endpoint.api_key_env, "") if endpoint.api_key_env else ""
        config = {"provider": endpoint.provider, "base_url": endpoint.base_url, "model": endpoint.model,
                  "api_key": secret, "max_output_tokens": 32, "timeout_seconds": 45}
        started = utc_now()
        message, detail = _llm_single([
            {"role": "system", "content": "Return exactly the requested probe token."},
            {"role": "user", "content": "Reply exactly: HETEROFORGE_PROBE_OK"},
        ], [], config)
        elapsed = (utc_now() - started).total_seconds() * 1000
        content = str((message or {}).get("content") or "")
        passed = bool(message and "HETEROFORGE_PROBE_OK" in content)
        verified = json.loads(endpoint.verified_capabilities_json or "{}")
        verified["text_generation"] = {"status": "passed" if passed else "failed", "timestamp": utc_now().isoformat(),
            "probe": "single_token_echo_smoke_test", "model": endpoint.model, "duration_ms": round(elapsed, 2)}
        endpoint.verified_capabilities_json = json.dumps(verified, ensure_ascii=False)
        record_route_result(db, endpoint.id, success=passed, duration_ms=elapsed, task_category="general")
        job.status = "completed" if passed else "failed"
        job.result_json = json.dumps({"endpoint_id": endpoint.id, "probe": verified["text_generation"],
            "response_received": bool(message), "is_capability_benchmark": False}, ensure_ascii=False)
        job.error = "" if passed else str(detail or "probe_token_mismatch")[:1000]
        job.finished_at = utc_now()
        db.commit()
    except Exception as exc:
        db.rollback()
        job = db.get(AgentModelProbe, probe_id)
        if job:
            max_attempts = max(1, int(os.getenv("HETEROFORGE_AGENT_MODEL_PROBE_MAX_ATTEMPTS", "2")))
            job.error = f"{type(exc).__name__}: {exc}"[:1000]
            job.status = "queued" if job.attempts < max_attempts else "failed"
            job.finished_at = None if job.status == "queued" else utc_now()
            db.commit()
        log.exception("Model endpoint probe %s failed", probe_id)
    finally:
        db.close()


def recover_stale_model_probes(stale_seconds: int = 300, max_attempts: int = 2) -> dict[str, int]:
    from ..models import AgentModelProbe
    cutoff = utc_now() - timedelta(seconds=max(30, stale_seconds))
    db: Session = SessionLocal()
    counts = {"requeued": 0, "failed": 0}
    try:
        rows = db.query(AgentModelProbe).filter(AgentModelProbe.status == "running", AgentModelProbe.started_at < cutoff).all()
        for row in rows:
            if row.attempts < max_attempts:
                row.status = "queued"; row.started_at = None; row.error = "probe_worker_heartbeat_expired"; counts["requeued"] += 1
            else:
                row.status = "failed"; row.finished_at = utc_now(); row.error = "probe_worker_retry_limit_reached"; counts["failed"] += 1
        db.commit()
        return counts
    finally:
        db.close()


def claim_next_benchmark() -> int | None:
    """Claim a deterministic replay job through the same isolated Agent Worker."""
    from ..models import AgentBenchmarkRun
    db: Session = SessionLocal()
    try:
        candidate = db.query(AgentBenchmarkRun.id).filter(AgentBenchmarkRun.status == "queued").order_by(
            AgentBenchmarkRun.created_at.asc(), AgentBenchmarkRun.id.asc()).first()
        if not candidate:
            return None
        benchmark_id = candidate[0]
        changed = db.execute(update(AgentBenchmarkRun).where(
            AgentBenchmarkRun.id == benchmark_id, AgentBenchmarkRun.status == "queued"
        ).values(status="running", started_at=utc_now(), heartbeat_at=utc_now(), attempts=AgentBenchmarkRun.attempts + 1, error=""))
        db.commit()
        return benchmark_id if changed.rowcount == 1 else None
    finally:
        db.close()


def _write_agent_worker_heartbeat(status: str, current_run_id: int | None, started_at: str, poll: float) -> None:
    """Persist the Agent Worker liveness independently of a long-running model call."""
    db: Session = SessionLocal()
    try:
        row = db.query(AgentPolicyWorkerState).filter_by(state_key="agent_worker_heartbeat").first()
        provider = str(os.getenv("HETEROFORGE_LLM_PROVIDER", "openai_compatible")).lower()
        env_model = str(os.getenv("HETEROFORGE_LLM_MODEL", "")).strip()
        env_base = str(os.getenv("HETEROFORGE_LLM_BASE_URL", "")).strip()
        env_key = str(os.getenv("HETEROFORGE_LLM_API_KEY", ""))
        env_auth_or_base_ready = bool(env_key) if provider in {"anthropic", "claude"} else bool(env_base or env_key)
        env_ready = bool(env_model and env_auth_or_base_ready)
        ready_project_ids: list[int] = []
        active_endpoint_count = 0
        try:
            endpoints = db.query(AgentModelEndpoint).filter(AgentModelEndpoint.status == "active").all()
            active_endpoint_count = len(endpoints)
            for endpoint in endpoints:
                provider_name = str(endpoint.provider or "openai_compatible").lower()
                secret_ready = (not endpoint.api_key_env or bool(os.getenv(endpoint.api_key_env)))
                if endpoint.model and endpoint.base_url and secret_ready and (provider_name not in {"anthropic", "claude"} or secret_ready):
                    ready_project_ids.append(int(endpoint.project_id))
        except Exception:
            # Do not let optional model-readiness diagnostics suppress the core
            # Worker heartbeat. The API will report environment config only.
            db.rollback()
            log.exception("Could not inspect project-scoped model endpoint readiness")
        from ..agent_backends.registry import get_agent_backend_health, selected_backend_name
        agent_backend = get_agent_backend_health()
        payload = {
            "status": status, "heartbeat_at": utc_now().isoformat(),
            "agent_backend": {**agent_backend, "selected": selected_backend_name()},
            "started_at": started_at, "pid": os.getpid(), "hostname": socket.gethostname(),
            "current_run_id": current_run_id, "poll_seconds": poll,
            "model_runtime": {
                "environment_default_ready": env_ready,
                "environment_provider": provider if env_ready else None,
                "environment_model_hint": env_model if env_ready else None,
                "active_project_endpoint_count": active_endpoint_count,
                "ready_project_ids": sorted(set(ready_project_ids)),
                "mode": "external_llm" if env_ready or ready_project_ids else "not_configured",
            },
        }
        if row is None:
            db.add(AgentPolicyWorkerState(state_key="agent_worker_heartbeat",
                                          state_value=json.dumps(payload, ensure_ascii=False)))
        else:
            row.state_value = json.dumps(payload, ensure_ascii=False)
            row.updated_at = utc_now()
        db.commit()
    except Exception:
        db.rollback()
        log.exception("Could not persist Agent Worker heartbeat")
    finally:
        db.close()


def run_worker() -> None:
    """Run the single Agent execution worker and publish liveness from process startup.

    The heartbeat starts before policy hydration and stale-job recovery. The API can
    therefore distinguish a worker that is starting from one that is ready to claim
    work, instead of accepting silent queue submissions while the worker is absent.
    """
    poll = max(0.2, float(os.getenv("HETEROFORGE_AGENT_WORKER_POLL_SECONDS", "0.75")))
    stale_seconds = int(os.getenv("HETEROFORGE_AGENT_WORKER_STALE_SECONDS", "900"))
    max_attempts = max(1, int(os.getenv("HETEROFORGE_AGENT_WORKER_MAX_ATTEMPTS", "2")))

    stop = threading.Event()
    heartbeat_stop = threading.Event()
    state_lock = threading.Lock()
    worker_state = {"status": "starting", "current_run_id": None}
    worker_started_at = utc_now().isoformat()
    heartbeat_seconds = max(2.0, float(os.getenv("HETEROFORGE_AGENT_WORKER_HEARTBEAT_SECONDS", "5")))
    policy_refresher_started = False

    def heartbeat_loop():
        while not heartbeat_stop.is_set():
            with state_lock:
                current_status = worker_state["status"]
                current_run = worker_state["current_run_id"]
            _write_agent_worker_heartbeat(current_status, current_run, worker_started_at, poll)
            if heartbeat_stop.wait(heartbeat_seconds):
                break

    heartbeat_thread = threading.Thread(target=heartbeat_loop, name="agent-worker-heartbeat", daemon=True)
    heartbeat_thread.start()

    def request_stop(*_):
        stop.set()

    # Signal registration is deliberately after the heartbeat is alive so startup
    # failures are observable by the API and the CLI can provide actionable detail.
    import signal
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    try:
        from .policy_learning import start_policy_cache_refresher, stop_policy_cache_refresher
        start_policy_cache_refresher()
        policy_refresher_started = True

        recovered = requeue_stale_agent_runs(stale_seconds=stale_seconds, max_attempts=max_attempts)
        recovered_probes = recover_stale_model_probes(stale_seconds=stale_seconds, max_attempts=max_attempts)
        from .evaluation import recover_stale_benchmarks
        recovered_benchmarks = recover_stale_benchmarks(stale_seconds=stale_seconds, max_attempts=max_attempts)
        log.info("Agent worker started; recovered_runs=%s model_probes=%s benchmarks=%s",
                 recovered, recovered_probes, recovered_benchmarks)

        with state_lock:
            worker_state["status"] = "idle"
        _write_agent_worker_heartbeat("idle", None, worker_started_at, poll)

        recovery_interval = max(5.0, min(30.0, stale_seconds / 10.0))
        last_recovery = time.monotonic()
        last_memory_sweep = time.monotonic()
        while not stop.is_set():
            if time.monotonic() - last_memory_sweep >= 60.0:
                expired = sweep_expired_memories()
                if expired:
                    log.info("Expired %s TTL-bound Agent memory record(s)", expired)
                last_memory_sweep = time.monotonic()

            if time.monotonic() - last_recovery >= recovery_interval:
                recovered = requeue_stale_agent_runs(stale_seconds=stale_seconds, max_attempts=max_attempts)
                recovered_probes = recover_stale_model_probes(stale_seconds=stale_seconds, max_attempts=max_attempts)
                from .evaluation import recover_stale_benchmarks
                recovered_benchmarks = recover_stale_benchmarks(stale_seconds=stale_seconds, max_attempts=max_attempts)
                if any((recovered["requeued"], recovered["failed"], recovered_probes["requeued"],
                        recovered_probes["failed"], recovered_benchmarks["requeued"], recovered_benchmarks["failed"])):
                    log.warning("Recovered stale Agent work: runs=%s probes=%s benchmarks=%s",
                                recovered, recovered_probes, recovered_benchmarks)
                last_recovery = time.monotonic()

            benchmark_id = claim_next_benchmark()
            if benchmark_id is not None:
                from .evaluation import process_benchmark_run
                with state_lock:
                    worker_state["status"] = "busy"
                    worker_state["current_run_id"] = None
                _write_agent_worker_heartbeat("busy", None, worker_started_at, poll)
                log.info("Claimed Agent benchmark %s", benchmark_id)
                try:
                    process_benchmark_run(benchmark_id)
                finally:
                    with state_lock:
                        worker_state["status"] = "idle"
                continue

            probe_id = claim_next_model_probe()
            if probe_id is not None:
                with state_lock:
                    worker_state["status"] = "busy"
                    worker_state["current_run_id"] = None
                _write_agent_worker_heartbeat("busy", None, worker_started_at, poll)
                log.info("Claimed model endpoint probe %s", probe_id)
                try:
                    process_model_probe(probe_id)
                finally:
                    with state_lock:
                        worker_state["status"] = "idle"
                continue

            run_id = claim_next_agent_run()
            if run_id is None:
                with state_lock:
                    worker_state["status"] = "idle"
                    worker_state["current_run_id"] = None
                time.sleep(poll)
                continue

            with state_lock:
                worker_state["status"] = "running"
                worker_state["current_run_id"] = run_id
            _write_agent_worker_heartbeat("running", run_id, worker_started_at, poll)
            log.info("Claimed Agent run %s", run_id)
            try:
                process_agent_run(run_id)
            finally:
                with state_lock:
                    worker_state["status"] = "idle"
                    worker_state["current_run_id"] = None
    except Exception:
        log.exception("Agent Worker failed during startup or execution loop")
        raise
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join(timeout=max(2.0, heartbeat_seconds + 1.0))
        _write_agent_worker_heartbeat("stopped", None, worker_started_at, poll)
        if policy_refresher_started:
            stop_policy_cache_refresher()
        log.info("Agent worker stopped")
