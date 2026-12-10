"""Non-blocking, difficulty-stratified UCB policy learning.

Hot-path invariant:
- Agent Runs never scan assignment history or calculate UCB from the DB.
- Runs read one immutable in-process policy snapshot and do O(1) selection.
- Human feedback is coalesced in a durable inbox and processed by a dedicated worker.
- Policy snapshots are refreshed in a background thread; a stale/missing snapshot falls
  back to the last known snapshot or baseline, never waits for the learner.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import signal
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, func, or_, update
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import (
    AgentEvaluation,
    AgentPolicySnapshot,
    AgentPolicyWorkerState,
    AgentRun,
    AgentStrategyAssignment,
    AgentStrategyExperiment,
    AgentStrategyFeedbackEvent,
    AgentStrategyPolicyStat,
    AgentTaskAssessment,
)

log = logging.getLogger("heteroforge.policy_learning")

MIN_ARM_SAMPLES = 5
DEFAULT_EXPLORATION = 0.7
BOOTSTRAP_STATE_KEY = "strategy_policy_stats_bootstrap_v1"
POLICY_SNAPSHOT_STATE_KEY = "active_policy_snapshot_v1"
POLICY_SNAPSHOT_SCHEMA_VERSION = 1
POLICY_SNAPSHOT_POINTER_FORMAT = 2

# The whole pointer is swapped atomically after refresh. Readers only grab a reference;
# no reader lock, DB access, aggregation, or UCB computation happens on the Run hot path.
_POLICY_CACHE: dict[tuple[int, str], dict[str, Any]] = {}
_POLICY_CACHE_READY = False
_POLICY_CACHE_REFRESHED_AT = 0.0
_POLICY_CACHE_ERROR = ""
_POLICY_CACHE_VERSION = 0
_POLICY_CACHE_DIGEST = ""
_POLICY_CACHE_LOCK = threading.Lock()
_POLICY_CACHE_STOP = threading.Event()
_POLICY_CACHE_THREAD: threading.Thread | None = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _json(value: str | None, fallback: Any) -> Any:
    try:
        result = json.loads(value or "")
        return result if isinstance(result, type(fallback)) else fallback
    except Exception:
        return fallback


def _as_arm_stats(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    arms: dict[str, dict[str, float | int]] = {
        "baseline": {"n": 0, "sum": 0.0, "sum_sq": 0.0},
        "candidate": {"n": 0, "sum": 0.0, "sum_sq": 0.0},
    }
    for row in rows:
        arm = row.get("variant")
        score = row.get("score")
        if arm not in arms or score is None:
            continue
        value = max(0.0, min(1.0, float(score)))
        arms[arm]["n"] += 1
        arms[arm]["sum"] += value
        arms[arm]["sum_sq"] += value * value
    return arms


def choose_variant_ucb(rows: list[dict[str, Any]], exploration: float = DEFAULT_EXPLORATION) -> str:
    """Compatibility helper used by tests/offline diagnostics; never called on Run hot path."""
    arms = _as_arm_stats(rows)
    return choose_variant_from_stats(arms, exploration=exploration)


def choose_variant_from_stats(
    arms: dict[str, dict[str, Any]],
    exploration: float = DEFAULT_EXPLORATION,
    min_samples: int = MIN_ARM_SAMPLES,
    tie_break: str = "baseline",
) -> str:
    """O(1) UCB1 decision from pre-aggregated counters.

    Under-sampled arms are explored first. The caller applies a deterministic candidate
    traffic ceiling after this choice, so UCB can never exceed the configured canary cap.
    """
    baseline = arms.get("baseline") or {}
    candidate = arms.get("candidate") or {}
    bn = max(0, int(baseline.get("n", 0)))
    cn = max(0, int(candidate.get("n", 0)))
    if bn < min_samples or cn < min_samples:
        if cn < bn:
            return "candidate"
        if bn < cn:
            return "baseline"
        return "candidate" if tie_break == "candidate" else "baseline"
    total = max(2, bn + cn)
    bmean = float(baseline.get("sum", 0.0)) / bn
    cmean = float(candidate.get("sum", 0.0)) / cn
    bscore = bmean + exploration * math.sqrt(math.log(total) / bn)
    cscore = cmean + exploration * math.sqrt(math.log(total) / cn)
    # Deterministic tie-breaking preserves controlled exploration when both arms have
    # identical UCB values; otherwise a mature A/A experiment could become baseline-only.
    if math.isclose(cscore, bscore, rel_tol=1e-12, abs_tol=1e-12):
        return "candidate" if tie_break == "candidate" else "baseline"
    return "candidate" if cscore > bscore else "baseline"


def _deterministic_bucket(experiment_id: int, run_id: int) -> int:
    # A per-100-run keyed permutation provides an exact rollout quota in every full
    # cohort while remaining deterministic across retries and Agent Worker replicas.
    block, slot = divmod(max(0, int(run_id) - 1), 100)
    digest = hashlib.sha256(f"hf-policy-v3:{experiment_id}:{block}".encode()).hexdigest()
    offset = int(digest[:8], 16) % 100
    return (slot + offset) % 100


def choose_for_snapshot(snapshot: dict[str, Any], difficulty: str, run_id: int) -> tuple[str, dict[str, Any]]:
    """Choose from a previously published snapshot without touching a DB session."""
    started_ns = time.perf_counter_ns()
    candidate_pct = max(0, min(100, int(snapshot.get("candidate_pct", 0))))
    by_difficulty = snapshot.get("stats", {}).get(difficulty, {})
    arms = {
        "baseline": by_difficulty.get("baseline", {"n": 0, "sum": 0.0, "sum_sq": 0.0}),
        "candidate": by_difficulty.get("candidate", {"n": 0, "sum": 0.0, "sum_sq": 0.0}),
    }
    bucket = _deterministic_bucket(int(snapshot["id"]), run_id)
    tie_break = "candidate" if bucket % 2 else "baseline"
    ucb_choice = choose_variant_from_stats(arms, tie_break=tie_break)
    # candidate_pct is a hard exposure ceiling, not a target or forced rollout share.
    variant = "candidate" if ucb_choice == "candidate" and bucket < candidate_pct else "baseline"
    decision_latency_us = (time.perf_counter_ns() - started_ns) / 1000.0
    return variant, {
        "strategy": "difficulty_stratified_ucb_async",
        "policy_version": int(snapshot.get("policy_version", 0)),
        "difficulty": difficulty,
        "exploration": DEFAULT_EXPLORATION,
        "min_arm_samples": MIN_ARM_SAMPLES,
        "arms": {key: {"n": int(value.get("n", 0)), "mean": round(float(value.get("sum", 0.0)) / max(1, int(value.get("n", 0))), 4)} for key, value in arms.items()},
        "ucb_choice": ucb_choice,
        "candidate_bucket": bucket,
        "candidate_pct_ceiling": candidate_pct,
        "candidate_gate_passed": bucket < candidate_pct,
        "decision_latency_us": round(decision_latency_us, 2),
    }


def _build_policy_snapshot_payload(session: Session) -> dict[str, Any]:
    """Build compact policy state. Called only by policy-worker or offline tests."""
    experiments = (
        session.query(AgentStrategyExperiment)
        .filter(AgentStrategyExperiment.status == "active")
        .order_by(AgentStrategyExperiment.id.desc())
        .all()
    )
    ids = [int(item.id) for item in experiments]
    stat_rows = (
        session.query(AgentStrategyPolicyStat)
        .filter(AgentStrategyPolicyStat.experiment_id.in_(ids))
        .all()
        if ids else []
    )
    grouped: dict[int, dict[str, dict[str, dict[str, float | int]]]] = {}
    revision_by_experiment: dict[int, int] = {}
    for row in stat_rows:
        exp_id = int(row.experiment_id)
        grouped.setdefault(exp_id, {}).setdefault(str(row.difficulty), {})[str(row.variant)] = {
            "n": int(row.sample_count), "sum": float(row.reward_sum), "sum_sq": float(row.reward_square_sum),
        }
        revision_by_experiment[exp_id] = revision_by_experiment.get(exp_id, 0) + int(row.revision or 1)
    payload_experiments: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for experiment in experiments:
        key = (int(experiment.project_id), str(experiment.task_category))
        if key in seen:
            continue
        seen.add(key)
        payload_experiments.append({
            "id": int(experiment.id),
            "project_id": int(experiment.project_id),
            "task_category": str(experiment.task_category),
            "candidate_pct": int(experiment.candidate_pct),
            "baseline_config_json": str(experiment.baseline_config_json or "{}"),
            "candidate_config_json": str(experiment.candidate_config_json or "{}"),
            "stats": grouped.get(int(experiment.id), {}),
            "policy_version": revision_by_experiment.get(int(experiment.id), 0),
            "experiment_updated_at": experiment.updated_at.isoformat() if experiment.updated_at else None,
        })
    return {
        "schema_version": POLICY_SNAPSHOT_SCHEMA_VERSION,
        "experiments": payload_experiments,
        "active_experiments": len(payload_experiments),
        "arm_rows": len(stat_rows),
    }


def _snapshot_content_digest(payload: dict[str, Any]) -> str:
    content = {key: payload[key] for key in ("schema_version", "experiments", "active_experiments", "arm_rows")}
    encoded = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _apply_policy_snapshot_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate then atomically swap a published immutable in-process snapshot."""
    global _POLICY_CACHE, _POLICY_CACHE_READY, _POLICY_CACHE_REFRESHED_AT
    global _POLICY_CACHE_ERROR, _POLICY_CACHE_VERSION, _POLICY_CACHE_DIGEST
    if int(payload.get("schema_version", 0)) != POLICY_SNAPSHOT_SCHEMA_VERSION:
        raise ValueError("unsupported policy snapshot schema")
    expected_digest = _snapshot_content_digest(payload)
    if not payload.get("content_sha256") or payload.get("content_sha256") != expected_digest:
        raise ValueError("published policy snapshot content hash mismatch")
    version = int(payload.get("snapshot_version", 0))
    experiments = payload.get("experiments")
    if version < 1 or not isinstance(experiments, list):
        raise ValueError("invalid policy snapshot envelope")
    new_cache: dict[tuple[int, str], dict[str, Any]] = {}
    for item in experiments:
        if not isinstance(item, dict):
            raise ValueError("invalid policy snapshot experiment")
        project_id = int(item["project_id"])
        task_category = str(item["task_category"])
        if project_id < 1 or not task_category or not isinstance(item.get("stats", {}), dict):
            raise ValueError("invalid policy snapshot key or statistics")
        new_cache[(project_id, task_category)] = item
    with _POLICY_CACHE_LOCK:
        if _POLICY_CACHE_READY and version < _POLICY_CACHE_VERSION:
            return {"loaded": False, "reason": "snapshot_older", "snapshot_version": _POLICY_CACHE_VERSION,
                    "experiments": len(_POLICY_CACHE)}
        if _POLICY_CACHE_READY and version == _POLICY_CACHE_VERSION:
            if _POLICY_CACHE_DIGEST and _POLICY_CACHE_DIGEST != expected_digest:
                raise ValueError("snapshot version reused with different content digest")
            return {"loaded": False, "reason": "snapshot_not_newer", "snapshot_version": _POLICY_CACHE_VERSION,
                    "experiments": len(_POLICY_CACHE)}
        _POLICY_CACHE = new_cache
        _POLICY_CACHE_READY = True
        _POLICY_CACHE_REFRESHED_AT = time.monotonic()
        _POLICY_CACHE_ERROR = ""
        _POLICY_CACHE_VERSION = version
        _POLICY_CACHE_DIGEST = expected_digest
    return {"loaded": True, "snapshot_version": version, "experiments": len(new_cache),
            "content_sha256": expected_digest}


def _snapshot_pointer(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": POLICY_SNAPSHOT_POINTER_FORMAT,
        "snapshot_version": int(payload["snapshot_version"]),
        "content_sha256": str(payload["content_sha256"]),
        "published_at": str(payload.get("published_at") or _now().isoformat()),
        "active_experiments": int(payload.get("active_experiments", 0)),
        "arm_rows": int(payload.get("arm_rows", 0)),
    }


def publish_policy_snapshot(db: Session | None = None) -> dict[str, Any]:
    """Publish an immutable versioned payload and atomically move a small DB pointer.

    Agent Workers poll only the pointer row. The potentially large JSON body is fetched
    once per version change, so unchanged polling does not transfer or parse the payload.
    """
    own_session = db is None
    session = SessionLocal() if own_session else db
    try:
        state = session.query(AgentPolicyWorkerState).filter_by(state_key=POLICY_SNAPSHOT_STATE_KEY).first()
        previous = _json(state.state_value, {}) if state else {}
        payload = _build_policy_snapshot_payload(session)
        digest = _snapshot_content_digest(payload)
        is_v2_pointer = int(previous.get("format", 0) or 0) == POLICY_SNAPSHOT_POINTER_FORMAT
        previous_version = int(previous.get("snapshot_version", 0) or 0)

        # Legacy v0.7.4 stored the entire envelope in the state row. Migrate it once
        # into the immutable snapshot table without forcing a needless version bump.
        if is_v2_pointer and previous.get("content_sha256") == digest:
            existing = session.query(AgentPolicySnapshot).filter_by(snapshot_version=previous_version).first()
            if existing is not None:
                stored_payload = _json(existing.payload_json, {})
                stored_digest = _snapshot_content_digest(stored_payload) if isinstance(stored_payload, dict) else ""
                if existing.content_sha256 == digest and stored_digest == digest:
                    return {"published": False, "reason": "unchanged", "snapshot_version": previous_version,
                            "experiments": int(payload["active_experiments"]), "arms": int(payload["arm_rows"])}
                # A corrupted immutable row is never overwritten; the same logical state is
                # republished under a new version so fresh workers can recover safely.
            else:
                # Repair a missing immutable payload without bumping the policy version.
                session.add(AgentPolicySnapshot(snapshot_version=previous_version, content_sha256=digest,
                    payload_json=json.dumps(payload, ensure_ascii=False, separators=(",", ":"))))
                pointer = _snapshot_pointer({"snapshot_version": previous_version, "content_sha256": digest,
                    "published_at": _now().isoformat(), **payload})
                state.state_value = json.dumps(pointer, separators=(",", ":"))
                state.updated_at = _now()
                session.commit()
                return {"published": True, "repaired": True, "snapshot_version": previous_version,
                        "experiments": int(payload["active_experiments"]), "arms": int(payload["arm_rows"])}

        legacy_same = (not is_v2_pointer and previous.get("content_sha256") == digest
                       and int(previous.get("snapshot_version", 0) or 0) > 0)
        version = previous_version if legacy_same else previous_version + 1
        if version < 1:
            version = 1
        encoded_payload = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        snapshot = session.query(AgentPolicySnapshot).filter_by(snapshot_version=version).first()
        if snapshot is None:
            session.add(AgentPolicySnapshot(snapshot_version=version, content_sha256=digest,
                                             payload_json=encoded_payload))
        elif snapshot.content_sha256 != digest:
            # Never overwrite an immutable version; advance to a fresh version instead.
            version += 1
            session.add(AgentPolicySnapshot(snapshot_version=version, content_sha256=digest,
                                             payload_json=encoded_payload))
        envelope_pointer = {"snapshot_version": version, "content_sha256": digest,
                            "published_at": _now().isoformat(), **payload}
        pointer = _snapshot_pointer(envelope_pointer)
        if state is None:
            state = AgentPolicyWorkerState(state_key=POLICY_SNAPSHOT_STATE_KEY,
                                           state_value=json.dumps(pointer, separators=(",", ":")))
            session.add(state)
        else:
            state.state_value = json.dumps(pointer, separators=(",", ":"))
            state.updated_at = _now()
        session.commit()
        return {"published": True, "snapshot_version": version,
                "experiments": int(payload["active_experiments"]), "arms": int(payload["arm_rows"]),
                "content_sha256": digest, "pointer_only": True, "legacy_migrated": legacy_same}
    except Exception:
        session.rollback()
        raise
    finally:
        if own_session:
            session.close()


def prune_policy_snapshots(db: Session | None = None, keep: int = 100) -> dict[str, int]:
    """Retain recent immutable policy snapshots while always preserving the active version."""
    own_session = db is None
    session = SessionLocal() if own_session else db
    try:
        pointer_state = session.query(AgentPolicyWorkerState).filter_by(state_key=POLICY_SNAPSHOT_STATE_KEY).first()
        pointer = _json(pointer_state.state_value, {}) if pointer_state else {}
        active_version = int(pointer.get("snapshot_version", 0) or 0)
        limit = max(2, min(1000, int(keep)))
        rows = session.query(AgentPolicySnapshot.snapshot_version).order_by(
            AgentPolicySnapshot.snapshot_version.desc()).offset(limit).all()
        versions = [int(row[0]) for row in rows if int(row[0]) != active_version]
        deleted = 0
        if versions:
            deleted = session.query(AgentPolicySnapshot).filter(
                AgentPolicySnapshot.snapshot_version.in_(versions)).delete(synchronize_session=False)
            if own_session:
                session.commit()
        return {"deleted": int(deleted), "retained_limit": limit, "active_version": active_version}
    except Exception:
        if own_session:
            session.rollback()
        raise
    finally:
        if own_session:
            session.close()


def load_published_policy_snapshot(db: Session) -> dict[str, Any]:
    """Read a tiny pointer every poll; fetch and verify payload only on version change."""
    state = db.query(AgentPolicyWorkerState).filter_by(state_key=POLICY_SNAPSHOT_STATE_KEY).first()
    if state is None:
        return {"loaded": False, "reason": "snapshot_not_published", "experiments": len(_POLICY_CACHE)}
    pointer_or_legacy = _json(state.state_value, {})
    if not isinstance(pointer_or_legacy, dict):
        raise ValueError("published policy state is not an object")

    # Backward compatibility with the v0.7.4 inline snapshot envelope.
    if int(pointer_or_legacy.get("format", 0) or 0) != POLICY_SNAPSHOT_POINTER_FORMAT:
        return _apply_policy_snapshot_payload(pointer_or_legacy)

    version = int(pointer_or_legacy.get("snapshot_version", 0) or 0)
    pointer_digest = str(pointer_or_legacy.get("content_sha256") or "")
    with _POLICY_CACHE_LOCK:
        cached_version = _POLICY_CACHE_VERSION if _POLICY_CACHE_READY else 0
        cached_digest = _POLICY_CACHE_DIGEST if _POLICY_CACHE_READY else ""
    if version < 1 or len(pointer_digest) != 64:
        raise ValueError("invalid policy snapshot pointer")
    if version < cached_version:
        return {"loaded": False, "reason": "pointer_older", "snapshot_version": cached_version,
                "experiments": len(_POLICY_CACHE)}
    if version == cached_version:
        global _POLICY_CACHE_REFRESHED_AT
        if cached_digest and cached_digest != pointer_digest:
            raise ValueError("snapshot pointer digest changed without a version bump")
        # A verified pointer read is a successful freshness check even when the payload
        # itself did not change. This keeps the max-staleness fail-safe meaningful.
        _POLICY_CACHE_REFRESHED_AT = time.monotonic()
        return {"loaded": False, "reason": "snapshot_unchanged", "snapshot_version": cached_version,
                "experiments": len(_POLICY_CACHE), "content_sha256": cached_digest}

    snapshot = db.query(AgentPolicySnapshot).filter_by(snapshot_version=version).first()
    if snapshot is None:
        raise ValueError(f"policy snapshot payload missing for version {version}")
    if snapshot.content_sha256 != pointer_digest:
        raise ValueError("policy snapshot pointer/payload digest mismatch")
    payload = _json(snapshot.payload_json, {})
    if not isinstance(payload, dict):
        raise ValueError("policy snapshot payload is not an object")
    envelope = {**payload, "snapshot_version": version, "content_sha256": pointer_digest,
                "published_at": pointer_or_legacy.get("published_at")}
    return _apply_policy_snapshot_payload(envelope)

def refresh_policy_cache(db: Session | None = None) -> dict[str, Any]:
    """Refresh from the policy-worker-published snapshot.

    Production Agent Workers only perform a single-row snapshot read. Passing an explicit
    session is reserved for deterministic tests/offline diagnostics and builds directly.
    """
    global _POLICY_CACHE_ERROR
    own_session = db is None
    session = SessionLocal() if own_session else db
    try:
        if own_session:
            result = load_published_policy_snapshot(session)
            if result.get("loaded"):
                try:
                    state = session.query(AgentPolicyWorkerState).filter_by(state_key="agent_worker_policy_cache").first()
                    payload = {"active_experiments": result["experiments"],
                               "snapshot_version": result["snapshot_version"],
                               "content_sha256": result.get("content_sha256", _POLICY_CACHE_DIGEST),
                               "refreshed_at": _now().isoformat(),
                               "refresh_interval_seconds": max(5.0, float(os.getenv("HETEROFORGE_POLICY_CACHE_REFRESH_SECONDS", "5")))}
                    if state is None:
                        session.add(AgentPolicyWorkerState(state_key="agent_worker_policy_cache", state_value=json.dumps(payload)))
                    else:
                        state.state_value = json.dumps(payload)
                        state.updated_at = _now()
                    session.commit()
                except Exception as heartbeat_error:
                    # A telemetry write must never invalidate a successfully loaded local policy pointer.
                    session.rollback()
                    log.warning("Policy snapshot loaded but cache heartbeat could not be persisted: %s", heartbeat_error)
                    result["cache_heartbeat_persisted"] = False
            return {**result, "source": "published_policy_snapshot"}
        payload = _build_policy_snapshot_payload(session)
        payload["snapshot_version"] = max(1, int(payload.get("snapshot_version", 0)))
        payload["content_sha256"] = _snapshot_content_digest(payload)
        return {**_apply_policy_snapshot_payload(payload), "source": "direct_test_session",
                "arms": int(payload["arm_rows"])}
    except Exception as exc:
        with _POLICY_CACHE_LOCK:
            _POLICY_CACHE_ERROR = f"{type(exc).__name__}: {exc}"[:500]
        if own_session:
            session.rollback()
        raise
    finally:
        if own_session:
            session.close()

def get_cached_experiment(project_id: int, task_category: str) -> dict[str, Any] | None:
    # CPython pointer read is atomic. Do not take a lock or open a session in the Run path.
    # An excessively stale policy fails closed to baseline instead of applying old canaries.
    max_stale = max(30.0, float(os.getenv("HETEROFORGE_POLICY_CACHE_MAX_STALE_SECONDS", "900")))
    refreshed_at = _POLICY_CACHE_REFRESHED_AT
    if not _POLICY_CACHE_READY or not refreshed_at or (time.monotonic() - refreshed_at) > max_stale:
        return None
    cache = _POLICY_CACHE
    item = cache.get((int(project_id), str(task_category)))
    return dict(item) if item else None


def policy_cache_status() -> dict[str, Any]:
    return {
        "ready": _POLICY_CACHE_READY,
        "active_experiment_count": len(_POLICY_CACHE),
        "snapshot_version": _POLICY_CACHE_VERSION,
        "content_sha256": _POLICY_CACHE_DIGEST,
        "max_stale_seconds": max(30.0, float(os.getenv("HETEROFORGE_POLICY_CACHE_MAX_STALE_SECONDS", "900"))),
        "stale": bool(_POLICY_CACHE_READY and _POLICY_CACHE_REFRESHED_AT and
                      (time.monotonic() - _POLICY_CACHE_REFRESHED_AT) > max(30.0, float(os.getenv("HETEROFORGE_POLICY_CACHE_MAX_STALE_SECONDS", "900")))),
        "last_refresh_age_ms": round(max(0.0, time.monotonic() - _POLICY_CACHE_REFRESHED_AT) * 1000, 1) if _POLICY_CACHE_REFRESHED_AT else None,
        "last_error": _POLICY_CACHE_ERROR,
        "hot_path": "immutable_in_process_snapshot_o1",
    }


def start_policy_cache_refresher() -> None:
    """Start a jittered background refresher; never block Agent Worker startup."""
    global _POLICY_CACHE_THREAD
    if _POLICY_CACHE_THREAD and _POLICY_CACHE_THREAD.is_alive():
        return
    _POLICY_CACHE_STOP.clear()

    def loop() -> None:
        interval = max(5.0, float(os.getenv("HETEROFORGE_POLICY_CACHE_REFRESH_SECONDS", "5")))
        startup_jitter = max(0.0, float(os.getenv("HETEROFORGE_POLICY_CACHE_START_JITTER_SECONDS", "2")))
        jitter_ratio = max(0.0, min(0.5, float(os.getenv("HETEROFORGE_POLICY_CACHE_JITTER_RATIO", "0.2"))))
        # A unique per-process phase (hostname + PID + OS entropy) avoids synchronized
        # polling even when containerized workers all run as PID 1.
        phase_seed = f"{os.getenv('HOSTNAME', '')}:{os.getpid()}:{os.urandom(16).hex()}"
        phase = int(hashlib.sha256(phase_seed.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        initial_delay = startup_jitter * phase
        if _POLICY_CACHE_STOP.wait(initial_delay):
            return
        backoff = interval
        while not _POLICY_CACHE_STOP.is_set():
            try:
                result = refresh_policy_cache()
                if result.get("loaded"):
                    log.info("Policy snapshot refreshed in background: %s", result)
                backoff = interval
                wait = interval * (1.0 + ((phase * 2.0 - 1.0) * jitter_ratio))
            except Exception:
                log.exception("Background policy snapshot refresh failed; retaining last known snapshot")
                backoff = min(max(interval, backoff * 2.0), max(interval, 60.0))
                wait = backoff
            # Small post-failure jitter spreads database reconnect attempts.
            if _POLICY_CACHE_STOP.wait(max(1.0, wait)):
                return

    _POLICY_CACHE_THREAD = threading.Thread(target=loop, name="policy-snapshot-refresh", daemon=True)
    _POLICY_CACHE_THREAD.start()

def stop_policy_cache_refresher() -> None:
    _POLICY_CACHE_STOP.set()
    thread = _POLICY_CACHE_THREAD
    if thread and thread.is_alive():
        thread.join(timeout=1.0)


def enqueue_strategy_feedback(db: Session, run_id: int) -> dict[str, Any]:
    """Durably enqueue/coalesce human feedback; never calculate or update UCB here."""
    assignment = db.query(AgentStrategyAssignment.id).filter_by(run_id=run_id).first()
    if not assignment:
        return {"queued": False, "reason": "run_has_no_strategy_assignment"}
    event = db.query(AgentStrategyFeedbackEvent).filter_by(run_id=run_id).first()
    if event is None:
        event = AgentStrategyFeedbackEvent(run_id=run_id, requested_version=1, processed_version=0,
            status="queued", next_attempt_at=_now())
        db.add(event)
    else:
        event.requested_version = int(event.requested_version or 0) + 1
        event.status = "queued"
        event.next_attempt_at = _now()
        event.last_error = ""
        event.updated_at = _now()
    db.flush()
    return {"queued": True, "event_id": event.id, "requested_version": event.requested_version,
            "learning": "asynchronous"}


def bootstrap_legacy_policy_stats(db: Session) -> dict[str, int]:
    """One-time migration of v0.7.3 inline feedback scores into compact arm aggregates."""
    state = db.query(AgentPolicyWorkerState).filter_by(state_key=BOOTSTRAP_STATE_KEY).first()
    if state:
        return {"bootstrapped": 0, "skipped": 1}
    rows = (
        db.query(AgentStrategyAssignment.experiment_id, AgentTaskAssessment.difficulty,
                 AgentStrategyAssignment.variant, func.count(AgentStrategyAssignment.id),
                 func.sum(AgentStrategyAssignment.outcome_score),
                 func.sum(AgentStrategyAssignment.outcome_score * AgentStrategyAssignment.outcome_score))
        .join(AgentTaskAssessment, AgentTaskAssessment.run_id == AgentStrategyAssignment.run_id)
        .filter(AgentStrategyAssignment.outcome_score.is_not(None))
        .group_by(AgentStrategyAssignment.experiment_id, AgentTaskAssessment.difficulty, AgentStrategyAssignment.variant)
        .all()
    )
    created = 0
    for exp_id, difficulty, variant, count, reward_sum, square_sum in rows:
        existing = db.query(AgentStrategyPolicyStat).filter_by(experiment_id=exp_id, difficulty=difficulty, variant=variant).first()
        if existing:
            continue
        db.add(AgentStrategyPolicyStat(experiment_id=exp_id, difficulty=difficulty, variant=variant,
            sample_count=int(count or 0), reward_sum=float(reward_sum or 0.0), reward_square_sum=float(square_sum or 0.0)))
        created += 1
    db.add(AgentPolicyWorkerState(state_key=BOOTSTRAP_STATE_KEY,
        state_value=json.dumps({"rows": created, "completed_at": _now().isoformat()})))
    db.commit()
    return {"bootstrapped": created, "skipped": 0}


def process_feedback_event(db: Session, event_id: int, commit: bool = True) -> dict[str, Any]:
    """Apply one coalesced feedback event and update the aggregate via score deltas."""
    event = db.query(AgentStrategyFeedbackEvent).filter_by(id=event_id).with_for_update().first()
    if not event:
        return {"processed": False, "reason": "event_not_found"}
    if int(event.processed_version or 0) >= int(event.requested_version or 0):
        event.status = "processed"
        if commit:
            db.commit()
        return {"processed": False, "reason": "already_processed"}
    version = int(event.requested_version or 0)
    assignment = db.query(AgentStrategyAssignment).filter_by(run_id=event.run_id).with_for_update().first()
    if not assignment:
        event.processed_version = version
        event.status = "processed"
        if commit:
            db.commit()
        return {"processed": False, "reason": "assignment_missing"}
    scores = [float(row[0]) for row in db.query(AgentEvaluation.score).filter(
        AgentEvaluation.run_id == event.run_id, AgentEvaluation.evaluator == "human").all()]
    if not scores:
        event.processed_version = version
        event.status = "processed"
        if commit:
            db.commit()
        return {"processed": False, "reason": "human_score_missing"}
    new_score = max(0.0, min(1.0, sum(scores) / len(scores)))
    old_score = float(assignment.outcome_score) if assignment.outcome_score is not None else None
    assessment = db.query(AgentTaskAssessment).filter_by(run_id=event.run_id).first()
    difficulty = assessment.difficulty if assessment else "standard"
    stat = db.query(AgentStrategyPolicyStat).filter_by(
        experiment_id=assignment.experiment_id, difficulty=difficulty, variant=assignment.variant).with_for_update().first()
    if stat is None:
        stat = AgentStrategyPolicyStat(experiment_id=assignment.experiment_id, difficulty=difficulty,
            variant=assignment.variant, sample_count=0, reward_sum=0.0, reward_square_sum=0.0)
        db.add(stat)
        db.flush()
    if old_score is None:
        stat.sample_count = int(stat.sample_count or 0) + 1
        stat.reward_sum = float(stat.reward_sum or 0.0) + new_score
        stat.reward_square_sum = float(stat.reward_square_sum or 0.0) + new_score * new_score
    else:
        stat.reward_sum = max(0.0, float(stat.reward_sum or 0.0) + new_score - old_score)
        stat.reward_square_sum = max(0.0, float(stat.reward_square_sum or 0.0) + new_score * new_score - old_score * old_score)
    stat.revision = int(stat.revision or 1) + 1
    stat.updated_at = _now()
    assignment.outcome_score = new_score
    assignment.outcome_status = "completed"
    assignment.updated_at = _now()
    event.processed_version = version
    event.claimed_at = None
    event.last_error = ""
    event.status = "processed" if int(event.requested_version or 0) <= version else "queued"
    event.updated_at = _now()
    if commit:
        db.commit()
    return {"processed": True, "run_id": event.run_id, "experiment_id": assignment.experiment_id,
            "difficulty": difficulty, "variant": assignment.variant, "score": round(new_score, 4),
            "sample_count": int(stat.sample_count), "version": version}


def _claim_feedback_events(db: Session, batch_size: int, stale_seconds: int = 120) -> list[int]:
    """Claim a bounded event batch atomically; PostgreSQL workers skip locked rows."""
    cutoff = _now() - timedelta(seconds=max(30, stale_seconds))
    eligible = or_(
        AgentStrategyFeedbackEvent.status == "queued",
        and_(AgentStrategyFeedbackEvent.status == "processing", AgentStrategyFeedbackEvent.claimed_at < cutoff),
    )
    query = (db.query(AgentStrategyFeedbackEvent.id)
             .filter(AgentStrategyFeedbackEvent.requested_version > AgentStrategyFeedbackEvent.processed_version,
                     AgentStrategyFeedbackEvent.next_attempt_at <= _now(), eligible)
             .order_by(AgentStrategyFeedbackEvent.created_at.asc(), AgentStrategyFeedbackEvent.id.asc())
             .limit(max(1, min(128, int(batch_size)))))
    if db.bind is not None and db.bind.dialect.name == "postgresql":
        query = query.with_for_update(skip_locked=True)
    candidate_ids = [int(row[0]) for row in query.all()]
    if not candidate_ids:
        return []
    claimed: list[int] = []
    for event_id in candidate_ids:
        result = db.execute(update(AgentStrategyFeedbackEvent).where(
            AgentStrategyFeedbackEvent.id == event_id,
            AgentStrategyFeedbackEvent.requested_version > AgentStrategyFeedbackEvent.processed_version,
            AgentStrategyFeedbackEvent.next_attempt_at <= _now(), eligible,
        ).values(status="processing", claimed_at=_now(), attempts=AgentStrategyFeedbackEvent.attempts + 1))
        if result.rowcount == 1:
            claimed.append(event_id)
    db.commit()
    return claimed


def process_next_feedback_batch(batch_size: int = 16) -> dict[str, int]:
    """Claim one bounded batch and apply it with one outer transaction + per-event savepoints."""
    size = max(1, min(128, int(batch_size)))
    claim_db = SessionLocal()
    try:
        event_ids = _claim_feedback_events(claim_db, size)
    except Exception:
        claim_db.rollback()
        raise
    finally:
        claim_db.close()
    if not event_ids:
        return {"processed": 0, "failed": 0, "claimed": 0}

    db = SessionLocal()
    processed = failed = 0
    try:
        for event_id in event_ids:
            try:
                with db.begin_nested():
                    result = process_feedback_event(db, event_id, commit=False)
                if result.get("processed"):
                    processed += 1
            except Exception as exc:
                failed += 1
                event = db.get(AgentStrategyFeedbackEvent, event_id)
                if event:
                    attempts = int(event.attempts or 1)
                    event.status = "failed" if attempts >= 8 else "queued"
                    event.claimed_at = None
                    event.last_error = f"{type(exc).__name__}: {exc}"[:1000]
                    event.next_attempt_at = _now() + timedelta(seconds=min(300, 2 ** min(attempts, 8)))
                log.exception("Policy feedback event failed inside batch")
        db.commit()
    except Exception:
        db.rollback()
        log.exception("Policy feedback batch transaction failed")
        raise
    finally:
        db.close()
    return {"processed": processed, "failed": failed, "claimed": len(event_ids)}

def policy_worker_status(db: Session) -> dict[str, Any]:
    pending = db.query(func.count(AgentStrategyFeedbackEvent.id)).filter(
        AgentStrategyFeedbackEvent.requested_version > AgentStrategyFeedbackEvent.processed_version,
        AgentStrategyFeedbackEvent.status.in_(["queued", "processing"])).scalar() or 0
    processing = db.query(func.count(AgentStrategyFeedbackEvent.id)).filter(
        AgentStrategyFeedbackEvent.status == "processing").scalar() or 0
    failed = db.query(func.count(AgentStrategyFeedbackEvent.id)).filter(
        AgentStrategyFeedbackEvent.status == "failed").scalar() or 0
    latest = db.query(func.max(AgentStrategyPolicyStat.updated_at)).scalar()
    oldest_pending = db.query(func.min(AgentStrategyFeedbackEvent.created_at)).filter(
        AgentStrategyFeedbackEvent.requested_version > AgentStrategyFeedbackEvent.processed_version,
        AgentStrategyFeedbackEvent.status.in_(["queued", "processing"])).scalar()
    if oldest_pending and oldest_pending.tzinfo is None:
        oldest_pending = oldest_pending.replace(tzinfo=timezone.utc)
    queue_lag_seconds = max(0.0, (_now() - oldest_pending).total_seconds()) if oldest_pending else 0.0
    policy_state = db.query(AgentPolicyWorkerState).filter_by(state_key="policy_worker_heartbeat").first()
    cache_state = db.query(AgentPolicyWorkerState).filter_by(state_key="agent_worker_policy_cache").first()
    snapshot_state = db.query(AgentPolicyWorkerState).filter_by(state_key=POLICY_SNAPSHOT_STATE_KEY).first()
    snapshot_payload = _json(snapshot_state.state_value, {}) if snapshot_state else {}
    return {"mode": "asynchronous_dedicated_worker", "run_hot_path_learning": False,
            "pending_events": int(pending),
            "processing_events": int(processing), "failed_events": int(failed),
            "oldest_pending_age_seconds": round(queue_lag_seconds, 2),
            "latest_policy_update": latest.isoformat() if latest else None,
            "policy_worker": _json(policy_state.state_value, {}) if policy_state else {"status": "not_seen"},
            "agent_worker_policy_cache": _json(cache_state.state_value, {}) if cache_state else {"status": "not_seen"},
            "policy_snapshot": {"snapshot_version": snapshot_payload.get("snapshot_version"),
                                "published_at": snapshot_payload.get("published_at"),
                                "active_experiments": snapshot_payload.get("active_experiments", 0),
                                "content_sha256": snapshot_payload.get("content_sha256"),
                                "storage": "immutable_versioned_payload_pointer" if snapshot_payload.get("format") == POLICY_SNAPSHOT_POINTER_FORMAT else "legacy_inline"},
            "worker_poll_seconds": float(os.getenv("HETEROFORGE_POLICY_WORKER_POLL_SECONDS", "1.5"))}


def run_policy_worker() -> None:
    """Dedicated low-priority process; never shares Agent execution slots."""
    db = SessionLocal()
    try:
        result = bootstrap_legacy_policy_stats(db)
        log.info("Strategy policy stats bootstrap: %s", result)
        snapshot_result = publish_policy_snapshot(db)
        log.info("Initial policy snapshot publication: %s", snapshot_result)
    finally:
        db.close()
    poll = max(0.5, float(os.getenv("HETEROFORGE_POLICY_WORKER_POLL_SECONDS", "1.5")))
    batch = max(1, min(128, int(os.getenv("HETEROFORGE_POLICY_WORKER_BATCH_SIZE", "16"))))
    log.info("Dedicated policy learner started; poll=%.2fs batch=%s", poll, batch)
    stop = threading.Event()
    def _request_stop(*_):
        stop.set()
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    last_heartbeat = 0.0
    last_snapshot_publish = time.monotonic()
    last_snapshot_prune = time.monotonic()
    last_batch_metrics: dict[str, Any] = {"claimed": 0, "processed": 0, "failed": 0, "duration_ms": 0.0}
    publish_interval = max(5.0, float(os.getenv("HETEROFORGE_POLICY_SNAPSHOT_PUBLISH_SECONDS", "10")))
    while not stop.is_set():
        if time.monotonic() - last_heartbeat >= 15.0:
            hb_db = SessionLocal()
            try:
                state = hb_db.query(AgentPolicyWorkerState).filter_by(state_key="policy_worker_heartbeat").first()
                payload = {"status": "running", "heartbeat_at": _now().isoformat(), "pid": os.getpid(),
                           "poll_seconds": poll, "batch_size": batch,
                           "last_batch": dict(last_batch_metrics)}
                if state is None:
                    hb_db.add(AgentPolicyWorkerState(state_key="policy_worker_heartbeat", state_value=json.dumps(payload)))
                else:
                    state.state_value = json.dumps(payload)
                    state.updated_at = _now()
                hb_db.commit()
            except Exception:
                hb_db.rollback()
                log.exception("Could not persist policy-worker heartbeat")
            finally:
                hb_db.close()
            last_heartbeat = time.monotonic()
        batch_started = time.perf_counter()
        result = process_next_feedback_batch(batch)
        last_batch_metrics = {**result, "duration_ms": round((time.perf_counter() - batch_started) * 1000.0, 2),
                              "completed_at": _now().isoformat()}
        publish_due = time.monotonic() - last_snapshot_publish >= publish_interval
        if result["processed"] > 0 or publish_due:
            try:
                published = publish_policy_snapshot()
                if published.get("published"):
                    log.info("Published policy snapshot: %s", published)
                last_snapshot_publish = time.monotonic()
            except Exception:
                log.exception("Policy snapshot publication failed; Agent Workers retain their last known snapshot")
        retention_seconds = max(3600.0, float(os.getenv("HETEROFORGE_POLICY_SNAPSHOT_RETENTION_SECONDS", "86400")))
        if time.monotonic() - last_snapshot_prune >= retention_seconds:
            try:
                log.info("Policy snapshot retention: %s", prune_policy_snapshots(
                    keep=int(os.getenv("HETEROFORGE_POLICY_SNAPSHOT_KEEP", "100"))))
            except Exception:
                log.exception("Policy snapshot retention sweep failed")
            last_snapshot_prune = time.monotonic()
        if result.get("claimed", 0) == 0:
            time.sleep(poll)
        else:
            # Cooperative yield between committed batches to preserve DB headroom.
            time.sleep(max(0.02, float(os.getenv("HETEROFORGE_POLICY_WORKER_BATCH_YIELD_SECONDS", "0.05"))))
