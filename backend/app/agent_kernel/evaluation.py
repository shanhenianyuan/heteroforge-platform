"""Deterministic replay, model capability scoring and skill verification.

Benchmarks intentionally use a restricted read-only Agent run. Assertions are
machine-checkable; no LLM-as-a-judge score is silently treated as ground truth.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import update, or_, and_
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import (
    AgentBenchmarkResult, AgentBenchmarkRun, AgentModelCapabilityProfile,
    AgentReplayCase, AgentReplaySuite, AgentRun, AgentSession, AgentSkillCandidate,
)

log = logging.getLogger("heteroforge.agent_evaluation")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def json_obj(value: str | None, fallback: Any):
    try:
        parsed = json.loads(value or "")
        return parsed if isinstance(parsed, type(fallback)) else fallback
    except Exception:
        return fallback


def validate_assertions(assertions: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(assertions, dict) or not assertions:
        raise ValueError("each replay case must define at least one deterministic task assertion")
    allowed = {"must_contain", "must_not_contain", "min_response_chars", "expected_tool_names", "max_latency_ms"}
    unknown = sorted(set(assertions) - allowed)
    if unknown:
        raise ValueError("unsupported assertion fields: " + ", ".join(unknown))
    for key in ("must_contain", "must_not_contain", "expected_tool_names"):
        value = assertions.get(key, [])
        if not isinstance(value, list) or len(value) > 30 or any(not isinstance(x, str) or len(x) > 300 for x in value):
            raise ValueError(f"{key} must be a list of at most 30 short strings")
    if "min_response_chars" in assertions and not 0 <= int(assertions["min_response_chars"]) <= 20000:
        raise ValueError("min_response_chars must be between 0 and 20000")
    if "max_latency_ms" in assertions and not 100 <= int(assertions["max_latency_ms"]) <= 600000:
        raise ValueError("max_latency_ms must be between 100 and 600000")
    return assertions


def evaluate_response(response: str, tool_events: list[dict], assertions: dict[str, Any], latency_ms: float, provider: str) -> dict[str, Any]:
    """Evaluate only deterministic, declared checks and keep each check auditable."""
    text = response or ""
    lower = text.casefold()
    tools = {str(x.get("tool", "")) for x in (tool_events or [])}
    checks: list[dict[str, Any]] = []
    for needle in assertions.get("must_contain", []):
        passed = str(needle).casefold() in lower
        checks.append({"name": "must_contain", "target": needle, "passed": passed})
    for needle in assertions.get("must_not_contain", []):
        passed = str(needle).casefold() not in lower
        checks.append({"name": "must_not_contain", "target": needle, "passed": passed})
    minimum = int(assertions.get("min_response_chars", 0) or 0)
    if minimum:
        checks.append({"name": "min_response_chars", "target": minimum, "actual": len(text), "passed": len(text) >= minimum})
    for name in assertions.get("expected_tool_names", []):
        checks.append({"name": "expected_tool_names", "target": name, "passed": name in tools})
    if assertions.get("max_latency_ms") is not None:
        checks.append({"name": "max_latency_ms", "target": assertions["max_latency_ms"], "actual": round(latency_ms, 2), "passed": latency_ms <= float(assertions["max_latency_ms"])})
    model_ok = provider != "rule_based_fallback"
    checks.append({"name": "model_execution", "target": "configured_model_endpoint", "actual": provider, "passed": model_ok})
    total = len(checks)
    passed_count = sum(1 for c in checks if c["passed"])
    return {"score": round(passed_count / total, 4) if total else (1.0 if model_ok else 0.0),
            "passed": bool(total and passed_count == total and model_ok), "passed_checks": passed_count,
            "total_checks": total, "checks": checks, "tool_count": len(tool_events or []),
            "response_chars": len(text), "model_execution": model_ok}


def claim_next_benchmark() -> int | None:
    db = SessionLocal()
    try:
        candidate = db.query(AgentBenchmarkRun.id).filter(AgentBenchmarkRun.status == "queued").order_by(
            AgentBenchmarkRun.created_at.asc(), AgentBenchmarkRun.id.asc()).first()
        if not candidate:
            return None
        run_id = candidate[0]
        changed = db.execute(update(AgentBenchmarkRun).where(
            AgentBenchmarkRun.id == run_id, AgentBenchmarkRun.status == "queued").values(
                status="running", started_at=utc_now(), heartbeat_at=utc_now(), attempts=AgentBenchmarkRun.attempts + 1))
        db.commit()
        return run_id if changed.rowcount == 1 else None
    finally:
        db.close()


def _run_one_case(db: Session, benchmark: AgentBenchmarkRun, case: AgentReplayCase,
                  endpoint_id: int, variant: str, skill: AgentSkillCandidate | None) -> dict[str, Any]:
    from .runtime import run_turn
    # Reuse a prior result row for crash-safe retries. Terminal results are not rerun.
    result_row = db.query(AgentBenchmarkResult).filter_by(
        benchmark_run_id=benchmark.id, case_id=case.id, endpoint_id=endpoint_id, variant=variant
    ).first()
    if result_row and result_row.status in {"passed", "failed", "inconclusive"}:
        return {"case_id": case.id, "endpoint_id": endpoint_id, "variant": variant,
                "status": result_row.status, "score": float(result_row.score or 0),
                "latency_ms": float(result_row.latency_ms or 0), "reused_checkpoint": True}
    suite = db.get(AgentReplaySuite, benchmark.suite_id)
    project_id = suite.project_id if suite else benchmark.project_id
    session = AgentSession(project_id=project_id, title=f"Replay {benchmark.id}/{case.case_key}/{endpoint_id}/{variant}", status="benchmark")
    db.add(session)
    db.flush()
    agent_run = AgentRun(session_id=session.id, user_message=case.prompt, status="running", attempts=1)
    db.add(agent_run)
    db.commit()
    db.refresh(agent_run)

    # SQLAlchemy Session.info is process-local execution context; nothing is persisted as authority.
    db.info["agent_run_id"] = agent_run.id
    db.info["agent_session_id"] = session.id
    db.info["agent_read_only_mode"] = True
    db.info["agent_disable_memory_writes"] = True
    db.info["forced_model_endpoint_id"] = endpoint_id
    db.info["disable_environment_model_fallback"] = True
    if variant == "candidate" and skill:
        db.info["benchmark_skill_content"] = skill.content
        db.info["benchmark_skill_name"] = skill.name
    else:
        db.info.pop("benchmark_skill_content", None)
        db.info.pop("benchmark_skill_name", None)

    # Existing error rows are reclaimed by this attempt; successful rows are immutable.
    started = time.perf_counter()
    try:
        result = run_turn(db, session.id, case.prompt, run_id=agent_run.id)
        latency = (time.perf_counter() - started) * 1000
        provider = str(result.get("provider", "unknown"))
        events = result.get("tool_events") or []
        response = str(result.get("reply") or "")
        assertions = json_obj(case.assertions_json, {})
        verdict = evaluate_response(response, events, assertions, latency, provider)
        agent_run = db.get(AgentRun, agent_run.id)
        if agent_run:
            agent_run.status = "completed" if verdict["model_execution"] else "failed"
            agent_run.result_json = json.dumps({"reply_digest": hashlib.sha256(response.encode()).hexdigest(), "provider": provider, "benchmark": True}, ensure_ascii=False)
            agent_run.finished_at = utc_now()
            agent_run.heartbeat_at = utc_now()
        row = result_row or AgentBenchmarkResult(
            benchmark_run_id=benchmark.id, case_id=case.id, endpoint_id=endpoint_id, variant=variant)
        row.agent_run_id = agent_run.id if agent_run else None
        row.status = "passed" if verdict["passed"] else ("failed" if verdict["model_execution"] else "inconclusive")
        row.score = verdict["score"]
        row.latency_ms = round(latency, 2)
        row.tool_count = verdict["tool_count"]
        row.checks_json = json.dumps(verdict, ensure_ascii=False)
        row.response_digest = hashlib.sha256(response.encode()).hexdigest()
        row.provider = provider
        row.error = ""
        db.add(row)
        db.commit()
        return {"case_id": case.id, "endpoint_id": endpoint_id, "variant": variant, **verdict,
                "latency_ms": round(latency, 2), "agent_run_id": agent_run.id if agent_run else None}
    except Exception as exc:
        db.rollback()
        agent_run = db.get(AgentRun, agent_run.id)
        if agent_run:
            agent_run.status = "failed"
            agent_run.error = f"{type(exc).__name__}: {exc}"[:2000]
            agent_run.finished_at = utc_now()
        row = result_row or AgentBenchmarkResult(benchmark_run_id=benchmark.id, case_id=case.id,
            endpoint_id=endpoint_id, variant=variant)
        row.agent_run_id = agent_run.id if agent_run else None
        row.status = "error"
        row.score = 0.0
        row.checks_json = "{}"
        row.error = f"{type(exc).__name__}: {exc}"[:2000]
        db.add(row)
        db.commit()
        return {"case_id": case.id, "endpoint_id": endpoint_id, "variant": variant, "status": "error", "score": 0.0, "error": f"{type(exc).__name__}: {exc}"[:1000]}
    finally:
        for key in ("agent_run_id", "agent_session_id", "agent_read_only_mode", "agent_disable_memory_writes",
                    "forced_model_endpoint_id", "disable_environment_model_fallback", "benchmark_skill_content", "benchmark_skill_name"):
            db.info.pop(key, None)


def _update_capability_profile(db: Session, endpoint_id: int, task_category: str, rows: list[AgentBenchmarkResult], benchmark_id: int, case_weights: dict[int, float] | None = None) -> dict:
    from statistics import median
    case_weights = case_weights or {}
    weights = [max(0.01, float(case_weights.get(x.case_id, 1.0))) for x in rows]
    scores = [float(x.score or 0) for x in rows]
    if not scores:
        return {"endpoint_id": endpoint_id, "sample_count": 0}
    passed = sum(weight for x, weight in zip(rows, weights) if x.status == "passed")
    total_weight = sum(weights)
    latency = [float(x.latency_ms or 0) for x in rows if x.latency_ms]
    profile = db.query(AgentModelCapabilityProfile).filter_by(endpoint_id=endpoint_id, task_category=task_category).first()
    if profile is None:
        profile = AgentModelCapabilityProfile(endpoint_id=endpoint_id, task_category=task_category)
        db.add(profile)
    evidence = json_obj(profile.evidence_json, {})
    accounted = {int(x) for x in evidence.get("benchmark_runs", []) if str(x).isdigit()}
    if benchmark_id in accounted:
        return {"endpoint_id": endpoint_id, "task_category": task_category, "score": profile.score,
                "success_rate": profile.success_rate, "sample_count": profile.sample_count,
                "confidence_level": profile.confidence_level, "latency_p50_ms": profile.latency_p50_ms,
                "idempotent_replay": True}
    old_n = int(profile.sample_count or 0)
    old_score = float(profile.score or 0)
    old_weight = float(evidence.get("sample_weight_total", old_n) or old_n)
    count = len(scores)
    weighted_score = sum(score * weight for score, weight in zip(scores, weights)) / max(0.01, total_weight)
    weighted_pass_rate = passed / max(0.01, total_weight)
    profile.score = round((old_score * old_weight + weighted_score * total_weight) / (old_weight + total_weight), 4)
    profile.success_rate = round((float(profile.success_rate or 0) * old_weight + weighted_pass_rate * total_weight) / (old_weight + total_weight), 4)
    profile.sample_count = old_n + count
    evidence["sample_weight_total"] = round(old_weight + total_weight, 4)
    profile.latency_p50_ms = round(median(latency), 2) if latency else float(profile.latency_p50_ms or 0)
    profile.confidence_level = "low" if profile.sample_count < 5 else ("medium" if profile.sample_count < 20 else "high")
    evidence.setdefault("benchmark_runs", []).append(benchmark_id)
    evidence["last_benchmark"] = {"run_id": benchmark_id, "sample_count": count, "passed": passed}
    profile.evidence_json = json.dumps(evidence, ensure_ascii=False)
    profile.updated_at = utc_now()
    return {"endpoint_id": endpoint_id, "task_category": task_category, "score": profile.score,
            "success_rate": profile.success_rate, "sample_count": profile.sample_count,
            "confidence_level": profile.confidence_level, "latency_p50_ms": profile.latency_p50_ms}


def process_benchmark_run(benchmark_id: int) -> None:
    db = SessionLocal()
    heartbeat_stop = __import__("threading").Event()
    heartbeat_thread = None
    try:
        benchmark = db.get(AgentBenchmarkRun, benchmark_id)
        if not benchmark or benchmark.status != "running":
            return
        suite = db.get(AgentReplaySuite, benchmark.suite_id)
        if not suite:
            benchmark.status = "failed"; benchmark.error = "replay_suite_not_found"; benchmark.finished_at = utc_now(); db.commit(); return
        replay_snapshot = json_obj(benchmark.snapshot_json, {})
        snapshot_cases = replay_snapshot.get("cases") if isinstance(replay_snapshot, dict) else None
        if isinstance(snapshot_cases, list) and snapshot_cases:
            from types import SimpleNamespace
            cases = [SimpleNamespace(**item) for item in snapshot_cases]
        else:
            # Backward compatibility for benchmark records created before snapshotting.
            cases = db.query(AgentReplayCase).filter(AgentReplayCase.suite_id == suite.id,
                AgentReplayCase.status == "active").order_by(AgentReplayCase.id).all()
        endpoint_ids = [int(x) for x in json_obj(benchmark.endpoint_ids_json, [])]
        if not cases or not endpoint_ids:
            benchmark.status = "failed"; benchmark.error = "benchmark_requires_active_cases_and_model_endpoints"; benchmark.finished_at = utc_now(); db.commit(); return
        skill = db.get(AgentSkillCandidate, benchmark.skill_candidate_id) if benchmark.skill_candidate_id else None
        if benchmark.skill_candidate_id and not skill:
            benchmark.status = "failed"; benchmark.error = "skill_candidate_not_found"; benchmark.finished_at = utc_now(); db.commit(); return
        # A replay can take minutes. Keep its lease alive independently of a model call.
        import threading
        def heartbeat_loop():
            interval = max(5.0, float(os.getenv("HETEROFORGE_BENCHMARK_HEARTBEAT_SECONDS", "15")))
            while not heartbeat_stop.wait(interval):
                hb = SessionLocal()
                try:
                    hb.query(AgentBenchmarkRun).filter(
                        AgentBenchmarkRun.id == benchmark_id, AgentBenchmarkRun.status == "running"
                    ).update({AgentBenchmarkRun.heartbeat_at: utc_now()}, synchronize_session=False)
                    hb.commit()
                finally:
                    hb.close()
        heartbeat_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        heartbeat_thread.start()
        evaluation_mode = str(getattr(benchmark, "evaluation_mode", "strict") or "strict")
        variants = ["baseline", "candidate"] if skill and evaluation_mode == "strict" else ["baseline"]
        outputs = []
        total = len(cases) * len(endpoint_ids) * len(variants)
        completed = 0
        for endpoint_id in endpoint_ids:
            for variant in variants:
                for case in cases:
                    db.refresh(benchmark)
                    if benchmark.status == "cancelled":
                        return
                    outputs.append(_run_one_case(db, benchmark, case, endpoint_id, variant, skill))
                    completed += 1
                    benchmark.progress = int(completed / max(1, total) * 100)
                    benchmark.heartbeat_at = utc_now()
                    db.commit()
        result_rows = db.query(AgentBenchmarkResult).filter(AgentBenchmarkResult.benchmark_run_id == benchmark.id).all()
        case_weights = {x.id: float(x.weight or 1.0) for x in cases}
        aggregates = {}
        for endpoint_id in endpoint_ids:
            endpoint_agg = {}
            for variant in variants:
                rows = [r for r in result_rows if r.endpoint_id == endpoint_id and r.variant == variant]
                weights = [max(0.01, case_weights.get(r.case_id, 1.0)) for r in rows]
                weight_sum = sum(weights)
                endpoint_agg[variant] = {
                    "sample_count": len(rows), "weighted_mean_score": round(sum(float(r.score or 0) * w for r, w in zip(rows, weights)) / max(0.01, weight_sum), 4),
                    "mean_score": round(sum(float(r.score or 0) for r in rows) / max(1, len(rows)), 4),
                    "weighted_pass_rate": round(sum(w for r, w in zip(rows, weights) if r.status == "passed") / max(0.01, weight_sum), 4),
                    "pass_rate": round(sum(1 for r in rows if r.status == "passed") / max(1, len(rows)), 4),
                    "p50_latency_ms": round(sorted([float(r.latency_ms or 0) for r in rows])[len(rows)//2], 2) if rows else 0,
                }
                if variant == "baseline" and evaluation_mode == "strict":
                    profile = _update_capability_profile(db, endpoint_id, suite.task_category, rows, benchmark.id, case_weights)
                    endpoint_agg[variant]["capability_profile"] = profile
            aggregates[str(endpoint_id)] = endpoint_agg
        benchmark.result_json = json.dumps({"evaluation_mode": evaluation_mode, "suite_id": suite.id, "suite_version": replay_snapshot.get("suite_version", suite.version),
            "replay_snapshot_sha256": hashlib.sha256((benchmark.snapshot_json or "{}").encode()).hexdigest(),
            "task_category": replay_snapshot.get("task_category", suite.task_category),
            "case_count": len(cases), "endpoint_ids": endpoint_ids, "variants": variants,
            "aggregates": aggregates, "results": outputs}, ensure_ascii=False)
        benchmark.status = "completed"
        benchmark.progress = 100
        benchmark.finished_at = utc_now()
        benchmark.heartbeat_at = utc_now()
        if skill and evaluation_mode == "strict":
            candidate_scores = [v.get("candidate", {}).get("mean_score", 0) for v in aggregates.values()]
            baseline_scores = [v.get("baseline", {}).get("mean_score", 0) for v in aggregates.values()]
            deltas = [c - b for c, b in zip(candidate_scores, baseline_scores)]
            no_regression = bool(deltas) and all(x >= -0.02 for x in deltas)
            cross_model = len(endpoint_ids) >= 2
            enough_cases = len(cases) >= 3
            passed = enough_cases and cross_model and no_regression and all(x.get("candidate", {}).get("weighted_pass_rate", 0) >= 0.8 for x in aggregates.values())
            skill.status = "verified" if passed else "verification_failed"
            skill.validation_json = json.dumps({"benchmark_run_id": benchmark.id, "suite_id": suite.id,
                "case_count": len(cases), "endpoint_count": len(endpoint_ids), "endpoint_ids": endpoint_ids, "cross_model_verified": cross_model,
                "no_regression": no_regression, "deltas": deltas, "passed": passed, "aggregates": aggregates}, ensure_ascii=False)
        db.commit()
    except Exception as exc:
        db.rollback()
        benchmark = db.get(AgentBenchmarkRun, benchmark_id)
        if benchmark:
            max_attempts = max(1, int(os.getenv("HETEROFORGE_BENCHMARK_MAX_ATTEMPTS", "2")))
            benchmark.error = f"{type(exc).__name__}: {exc}"[:3000]
            benchmark.status = "queued" if benchmark.attempts < max_attempts else "failed"
            benchmark.finished_at = None if benchmark.status == "queued" else utc_now()
            if benchmark.status == "failed" and benchmark.skill_candidate_id:
                candidate = db.get(AgentSkillCandidate, benchmark.skill_candidate_id)
                if candidate and candidate.status == "validating":
                    candidate.status = "verification_failed"
            db.commit()
        log.exception("Benchmark run %s failed", benchmark_id)
    finally:
        heartbeat_stop.set()
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=2)
        db.close()


def recover_stale_benchmarks(stale_seconds: int = 1800, max_attempts: int = 2) -> dict[str, int]:
    cutoff = utc_now() - timedelta(seconds=max(60, stale_seconds))
    db = SessionLocal()
    counts = {"requeued": 0, "failed": 0}
    try:
        rows = db.query(AgentBenchmarkRun).filter(AgentBenchmarkRun.status == "running",
            or_(and_(AgentBenchmarkRun.heartbeat_at.is_not(None), AgentBenchmarkRun.heartbeat_at < cutoff),
                and_(AgentBenchmarkRun.heartbeat_at.is_(None), AgentBenchmarkRun.started_at < cutoff))).all()
        for row in rows:
            if row.attempts < max_attempts:
                row.status = "queued"; row.started_at = None; row.heartbeat_at = None; row.error = "worker_heartbeat_expired"; counts["requeued"] += 1
            else:
                row.status = "failed"; row.finished_at = utc_now(); row.error = "benchmark_retry_limit_reached"; counts["failed"] += 1
        db.commit()
        return counts
    finally:
        db.close()
