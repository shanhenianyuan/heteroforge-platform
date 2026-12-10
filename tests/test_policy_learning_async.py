from __future__ import annotations

import json
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from sqlalchemy import create_engine, event as sa_event
from sqlalchemy.orm import sessionmaker

from app.db import Base
from app.models import (
    AgentEvaluation,
    AgentPolicySnapshot,
    AgentPolicyWorkerState,
    AgentRun,
    AgentSession,
    AgentStrategyAssignment,
    AgentStrategyExperiment,
    AgentStrategyFeedbackEvent,
    AgentStrategyPolicyStat,
    AgentTaskAssessment,
    Project,
)
from app.agent_kernel import policy_learning as policy
from app.agent_kernel.strategy import assign_strategy


def make_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)(), engine


class TestAsyncPolicyLearning:
    def setup_method(self):
        self.db, self.engine = make_db()
        policy._POLICY_CACHE = {}
        policy._POLICY_CACHE_READY = False
        policy._POLICY_CACHE_REFRESHED_AT = 0.0
        policy._POLICY_CACHE_ERROR = ""
        policy._POLICY_CACHE_VERSION = 0
        policy._POLICY_CACHE_DIGEST = ""

    def teardown_method(self):
        self.db.close()
        self.engine.dispose()

    def _experiment(self, candidate_pct=50):
        project = Project(name="async-policy", model_name="test")
        self.db.add(project)
        self.db.flush()
        experiment = AgentStrategyExperiment(
            project_id=project.id,
            name="kernel-canary",
            task_category="kernel_engineering",
            baseline_config_json=json.dumps({"max_rounds": 6}),
            candidate_config_json=json.dumps({"max_rounds": 8}),
            candidate_pct=candidate_pct,
            status="active",
        )
        self.db.add(experiment)
        self.db.flush()
        return project, experiment

    def test_ucb_selection_uses_only_preaggregated_stats(self):
        arms = {
            "baseline": {"n": 12, "sum": 9.6, "sum_sq": 7.8},
            "candidate": {"n": 12, "sum": 4.8, "sum_sq": 2.4},
        }
        assert policy.choose_variant_from_stats(arms) == "baseline"
        # This function receives only O(1) aggregates; no DB/session or assignment rows.
        assert policy.choose_variant_from_stats({"baseline": {"n": 0}, "candidate": {"n": 0}}, tie_break="candidate") == "candidate"
        equal_mature_arms = {
            "baseline": {"n": 100, "sum": 80.0, "sum_sq": 66.0},
            "candidate": {"n": 100, "sum": 80.0, "sum_sq": 66.0},
        }
        assert policy.choose_variant_from_stats(equal_mature_arms, tie_break="candidate") == "candidate"
        assert policy.choose_variant_from_stats(equal_mature_arms, tie_break="baseline") == "baseline"

    def test_equal_reward_arms_continue_bounded_deterministic_exploration(self):
        snapshot = {"id": 333, "candidate_pct": 20, "stats": {"complex": {
            "baseline": {"n": 100, "sum": 80.0, "sum_sq": 66.0},
            "candidate": {"n": 100, "sum": 80.0, "sum_sq": 66.0},
        }}}
        choices = [policy.choose_for_snapshot(snapshot, "complex", run_id)[0] for run_id in range(1, 1001)]
        candidate_count = sum(value == "candidate" for value in choices)
        assert candidate_count == 100  # half of the 20% ceiling under an A/A tie
        assert candidate_count / len(choices) <= 0.20

    def test_candidate_traffic_never_exceeds_configured_ceiling(self):
        _, experiment = self._experiment(candidate_pct=25)
        snapshot = {"id": experiment.id, "candidate_pct": 25, "policy_version": 7,
                    "stats": {"complex": {
                        "baseline": {"n": 8, "sum": 5.6, "sum_sq": 4.2},
                        "candidate": {"n": 8, "sum": 7.2, "sum_sq": 6.6},
                    }}}
        candidate = 0
        n = 1000
        for run_id in range(1, n + 1):
            variant, detail = policy.choose_for_snapshot(snapshot, "complex", run_id)
            candidate += variant == "candidate"
            if variant == "candidate":
                assert detail["candidate_bucket"] < 25
        assert candidate <= 250

    def test_run_assignment_reads_cached_snapshot_and_falls_back_without_waiting(self):
        project, experiment = self._experiment(candidate_pct=100)
        policy._POLICY_CACHE = {
            (project.id, "kernel_engineering"): {
                "id": experiment.id, "project_id": project.id, "task_category": "kernel_engineering",
                "candidate_pct": 100, "baseline_config_json": experiment.baseline_config_json,
                "candidate_config_json": experiment.candidate_config_json,
                "stats": {"complex": {"baseline": {"n": 0, "sum": 0.0}, "candidate": {"n": 0, "sum": 0.0}}},
                "policy_version": 0,
            }
        }
        policy._POLICY_CACHE_READY = True
        import time
        policy._POLICY_CACHE_REFRESHED_AT = time.monotonic()
        session = AgentSession(project_id=project.id, title="s")
        self.db.add(session)
        self.db.flush()
        run = AgentRun(session_id=session.id, user_message="实现 CUDA kernel 的优化和正确性验证", status="queued")
        self.db.add(run)
        self.db.flush()
        assigned = assign_strategy(self.db, project.id, run.user_message, run.id)
        self.db.flush()
        assert assigned["experiment_id"] == experiment.id
        assert assigned["variant"] in {"baseline", "candidate"}
        assert assigned["policy_learning"]["strategy"] == "difficulty_stratified_ucb_async"
        # A cold cache is baseline-safe and does not synchronously query experiment history.
        policy._POLICY_CACHE = {}
        fallback_run = AgentRun(session_id=session.id, user_message="实现 CUDA kernel 的优化和正确性验证", status="queued")
        self.db.add(fallback_run)
        self.db.flush()
        fallback = assign_strategy(self.db, project.id, fallback_run.user_message, fallback_run.id)
        assert fallback["variant"] == "baseline"
        assert fallback["policy_learning"]["fallback"] == "no_ready_policy_snapshot"

    def test_feedback_is_coalesced_and_learning_is_not_applied_inline(self):
        project, experiment = self._experiment()
        session = AgentSession(project_id=project.id, title="s")
        self.db.add(session)
        self.db.flush()
        run = AgentRun(session_id=session.id, user_message="kernel task", status="completed")
        self.db.add(run)
        self.db.flush()
        self.db.add(AgentTaskAssessment(run_id=run.id, project_id=project.id, task_category="kernel_engineering",
                                        difficulty="complex", difficulty_score=75, features_json="{}"))
        assignment = AgentStrategyAssignment(experiment_id=experiment.id, run_id=run.id, variant="candidate",
                                             assignment_key="a" * 64, outcome_status="completed")
        self.db.add(assignment)
        self.db.add(AgentEvaluation(run_id=run.id, session_id=session.id, dimension="correctness", score=0.8, evaluator="human"))
        self.db.flush()
        first = policy.enqueue_strategy_feedback(self.db, run.id)
        self.db.commit()
        assert first["queued"] is True
        assert assignment.outcome_score is None  # API thread only enqueues; does not update UCB aggregates.
        second = policy.enqueue_strategy_feedback(self.db, run.id)
        self.db.commit()
        event = self.db.query(AgentStrategyFeedbackEvent).filter_by(run_id=run.id).one()
        assert second["requested_version"] == 2
        assert event.requested_version == 2 and event.processed_version == 0

    def test_dedicated_learner_updates_aggregate_once_and_uses_score_delta(self):
        project, experiment = self._experiment()
        session = AgentSession(project_id=project.id, title="s")
        self.db.add(session)
        self.db.flush()
        run = AgentRun(session_id=session.id, user_message="kernel task", status="completed")
        self.db.add(run)
        self.db.flush()
        self.db.add(AgentTaskAssessment(run_id=run.id, project_id=project.id, task_category="kernel_engineering",
                                        difficulty="complex", difficulty_score=75, features_json="{}"))
        assignment = AgentStrategyAssignment(experiment_id=experiment.id, run_id=run.id, variant="candidate",
                                             assignment_key="b" * 64, outcome_status="completed")
        self.db.add(assignment)
        self.db.add(AgentEvaluation(run_id=run.id, session_id=session.id, dimension="correctness", score=0.8, evaluator="human"))
        self.db.flush()
        policy.enqueue_strategy_feedback(self.db, run.id)
        event = self.db.query(AgentStrategyFeedbackEvent).filter_by(run_id=run.id).one()
        first = policy.process_feedback_event(self.db, event.id)
        stat = self.db.query(AgentStrategyPolicyStat).filter_by(experiment_id=experiment.id, difficulty="complex", variant="candidate").one()
        assert first["processed"] is True
        assert stat.sample_count == 1 and abs(stat.reward_sum - 0.8) < 1e-6
        revision = stat.revision
        # A second dimension revises the same Run mean; it must not increment sample_count.
        self.db.add(AgentEvaluation(run_id=run.id, session_id=session.id, dimension="helpfulness", score=0.6, evaluator="human"))
        self.db.flush()
        policy.enqueue_strategy_feedback(self.db, run.id)
        self.db.commit()
        second = policy.process_feedback_event(self.db, event.id)
        self.db.refresh(stat)
        self.db.refresh(assignment)
        assert second["processed"] is True
        assert stat.sample_count == 1
        assert abs(stat.reward_sum - 0.7) < 1e-6
        assert abs(assignment.outcome_score - 0.7) < 1e-6
        assert stat.revision == revision + 1

    def test_policy_cache_refresh_publishes_atomic_snapshot(self):
        project, experiment = self._experiment()
        self.db.add(AgentStrategyPolicyStat(experiment_id=experiment.id, difficulty="complex", variant="baseline",
                                            sample_count=10, reward_sum=8.0, reward_square_sum=6.5, revision=4))
        self.db.commit()
        result = policy.refresh_policy_cache(self.db)
        snapshot = policy.get_cached_experiment(project.id, "kernel_engineering")
        assert result["experiments"] == 1
        assert snapshot["stats"]["complex"]["baseline"]["n"] == 10
        assert snapshot["policy_version"] == 4

    def test_policy_worker_publishes_immutable_snapshot_and_small_pointer(self):
        project, experiment = self._experiment(candidate_pct=35)
        self.db.add(AgentStrategyPolicyStat(experiment_id=experiment.id, difficulty="expert", variant="candidate",
                                            sample_count=11, reward_sum=9.2, reward_square_sum=8.0, revision=6))
        self.db.commit()
        published = policy.publish_policy_snapshot(self.db)
        assert published["published"] is True
        state = self.db.query(AgentPolicyWorkerState).filter_by(state_key=policy.POLICY_SNAPSHOT_STATE_KEY).one()
        pointer = json.loads(state.state_value)
        assert pointer["format"] == 2
        assert pointer["snapshot_version"] == 1
        assert len(pointer["content_sha256"]) == 64
        assert "experiments" not in pointer  # pointer remains small
        payload_row = self.db.query(AgentPolicySnapshot).filter_by(snapshot_version=1).one()
        assert payload_row.content_sha256 == pointer["content_sha256"]
        policy._POLICY_CACHE = {}
        policy._POLICY_CACHE_READY = False
        statements = []
        def capture_sql(conn, cursor, statement, parameters, context, executemany):
            statements.append(statement.lower())
        sa_event.listen(self.engine, "before_cursor_execute", capture_sql)
        try:
            loaded = policy.load_published_policy_snapshot(self.db)
        finally:
            sa_event.remove(self.engine, "before_cursor_execute", capture_sql)
        assert len(statements) == 2
        assert "agent_policy_worker_state" in statements[0]
        assert "agent_policy_snapshots" in statements[1]
        assert all("agent_strategy_experiments" not in q for q in statements)
        assert all("agent_strategy_policy_stats" not in q for q in statements)
        assert loaded["loaded"] is True
        snapshot = policy.get_cached_experiment(project.id, "kernel_engineering")
        assert snapshot["candidate_pct"] == 35
        assert snapshot["stats"]["expert"]["candidate"]["n"] == 11

        # Once the process has this version, every poll reads only the pointer row.
        statements.clear()
        sa_event.listen(self.engine, "before_cursor_execute", capture_sql)
        try:
            unchanged_load = policy.load_published_policy_snapshot(self.db)
        finally:
            sa_event.remove(self.engine, "before_cursor_execute", capture_sql)
        assert unchanged_load["reason"] == "snapshot_unchanged"
        assert len(statements) == 1 and "agent_policy_worker_state" in statements[0]
        unchanged = policy.publish_policy_snapshot(self.db)
        assert unchanged["published"] is False
        assert unchanged["snapshot_version"] == 1

    def test_missing_snapshot_payload_is_repaired_without_version_bump(self):
        self._experiment()
        self.db.commit()
        policy.publish_policy_snapshot(self.db)
        self.db.query(AgentPolicySnapshot).filter_by(snapshot_version=1).delete()
        self.db.commit()
        repaired = policy.publish_policy_snapshot(self.db)
        assert repaired["published"] is True and repaired["repaired"] is True
        assert repaired["snapshot_version"] == 1
        assert self.db.query(AgentPolicySnapshot).filter_by(snapshot_version=1).count() == 1

    def test_policy_snapshot_retention_preserves_active_version(self):
        self._experiment()
        self.db.commit()
        for version in range(1, 6):
            self.db.add(AgentPolicySnapshot(snapshot_version=version, content_sha256=f"{version:064x}",
                                            payload_json="{}"))
        self.db.add(AgentPolicyWorkerState(state_key=policy.POLICY_SNAPSHOT_STATE_KEY,
            state_value=json.dumps({"format": 2, "snapshot_version": 1, "content_sha256": "0" * 64})))
        self.db.commit()
        result = policy.prune_policy_snapshots(self.db, keep=2)
        versions = [row[0] for row in self.db.query(AgentPolicySnapshot.snapshot_version).order_by(
            AgentPolicySnapshot.snapshot_version.asc()).all()]
        assert result["active_version"] == 1
        assert 1 in versions and 5 in versions and len(versions) == 3

    def test_legacy_inline_snapshot_is_migrated_to_immutable_payload_pointer(self):
        project, experiment = self._experiment(candidate_pct=42)
        self.db.commit()
        legacy_payload = policy._build_policy_snapshot_payload(self.db)
        digest = policy._snapshot_content_digest(legacy_payload)
        legacy_envelope = {**legacy_payload, "snapshot_version": 7, "content_sha256": digest,
                           "published_at": "2026-12-01T00:00:00+00:00"}
        self.db.add(AgentPolicyWorkerState(state_key=policy.POLICY_SNAPSHOT_STATE_KEY,
                                           state_value=json.dumps(legacy_envelope)))
        self.db.commit()
        migrated = policy.publish_policy_snapshot(self.db)
        assert migrated["published"] is True and migrated["legacy_migrated"] is True
        assert migrated["snapshot_version"] == 7
        pointer = json.loads(self.db.query(AgentPolicyWorkerState).filter_by(
            state_key=policy.POLICY_SNAPSHOT_STATE_KEY).one().state_value)
        assert pointer["format"] == 2 and "experiments" not in pointer
        assert self.db.query(AgentPolicySnapshot).filter_by(snapshot_version=7).one().content_sha256 == digest
        loaded = policy.load_published_policy_snapshot(self.db)
        assert loaded["loaded"] is True
        assert policy.get_cached_experiment(project.id, "kernel_engineering")["candidate_pct"] == 42

    def test_tampered_published_snapshot_is_rejected_and_last_good_cache_is_kept(self):
        project, experiment = self._experiment(candidate_pct=35)
        self.db.commit()
        policy.publish_policy_snapshot(self.db)
        policy.load_published_policy_snapshot(self.db)
        assert policy.get_cached_experiment(project.id, "kernel_engineering")["candidate_pct"] == 35
        payload_row = self.db.query(AgentPolicySnapshot).filter_by(snapshot_version=1).one()
        envelope = json.loads(payload_row.payload_json)
        envelope["experiments"][0]["candidate_pct"] = 99
        payload_row.payload_json = json.dumps(envelope)
        self.db.flush()
        # Point a new version at a payload whose bytes were modified without changing
        # its digest; the existing worker must reject it and retain its last-good cache.
        state = self.db.query(AgentPolicyWorkerState).filter_by(state_key=policy.POLICY_SNAPSHOT_STATE_KEY).one()
        pointer = json.loads(state.state_value)
        self.db.add(AgentPolicySnapshot(snapshot_version=2, content_sha256=pointer["content_sha256"],
                                        payload_json=json.dumps(envelope)))
        pointer["snapshot_version"] = 2
        state.state_value = json.dumps(pointer)
        self.db.flush()
        with pytest.raises(ValueError, match="content hash mismatch"):
            policy.load_published_policy_snapshot(self.db)
        assert policy.get_cached_experiment(project.id, "kernel_engineering")["candidate_pct"] == 35


    def _create_feedback_run(self, project, experiment, score=0.8, difficulty="complex", variant="baseline"):
        session = AgentSession(project_id=project.id, title="batch-feedback")
        self.db.add(session)
        self.db.flush()
        run = AgentRun(session_id=session.id, user_message="batch feedback task", status="completed")
        self.db.add(run)
        self.db.flush()
        self.db.add(AgentTaskAssessment(run_id=run.id, project_id=project.id,
                                        task_category="kernel_engineering", difficulty=difficulty,
                                        difficulty_score=72, features_json="{}"))
        self.db.add(AgentStrategyAssignment(experiment_id=experiment.id, run_id=run.id, variant=variant,
                                            assignment_key=(str(run.id) * 64)[:64], outcome_status="completed"))
        self.db.add(AgentEvaluation(run_id=run.id, session_id=session.id, dimension="correctness",
                                    score=score, evaluator="human"))
        self.db.flush()
        policy.enqueue_strategy_feedback(self.db, run.id)
        self.db.commit()
        return run.id

    def test_feedback_batch_uses_single_processing_transaction_for_multiple_events(self, monkeypatch):
        project, experiment = self._experiment()
        run_ids = [self._create_feedback_run(project, experiment, 0.8),
                   self._create_feedback_run(project, experiment, 0.6)]
        factory = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        monkeypatch.setattr(policy, "SessionLocal", factory)
        result = policy.process_next_feedback_batch(batch_size=8)
        assert result == {"processed": 2, "failed": 0, "claimed": 2}
        events = self.db.query(AgentStrategyFeedbackEvent).filter(
            AgentStrategyFeedbackEvent.run_id.in_(run_ids)).all()
        assert all(event.status == "processed" for event in events)
        stat = self.db.query(AgentStrategyPolicyStat).filter_by(
            experiment_id=experiment.id, difficulty="complex", variant="baseline").one()
        assert stat.sample_count == 2
        assert abs(stat.reward_sum - 1.4) < 1e-6

    def test_feedback_batch_savepoint_isolates_one_bad_event(self, monkeypatch):
        project, experiment = self._experiment()
        bad_run = self._create_feedback_run(project, experiment, 0.1)
        good_run = self._create_feedback_run(project, experiment, 0.9)
        bad_event = self.db.query(AgentStrategyFeedbackEvent).filter_by(run_id=bad_run).one()
        factory = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        monkeypatch.setattr(policy, "SessionLocal", factory)
        original = policy.process_feedback_event
        def flaky(db, event_id, commit=True):
            if event_id == bad_event.id:
                raise RuntimeError("injected batch failure")
            return original(db, event_id, commit=commit)
        monkeypatch.setattr(policy, "process_feedback_event", flaky)
        result = policy.process_next_feedback_batch(batch_size=8)
        assert result == {"processed": 1, "failed": 1, "claimed": 2}
        self.db.expire_all()
        bad = self.db.query(AgentStrategyFeedbackEvent).filter_by(run_id=bad_run).one()
        good = self.db.query(AgentStrategyFeedbackEvent).filter_by(run_id=good_run).one()
        assert bad.status == "queued" and "injected batch failure" in bad.last_error
        assert good.status == "processed"

    def test_policy_cache_staleness_fails_closed_to_baseline(self, monkeypatch):
        project, experiment = self._experiment()
        policy._POLICY_CACHE = {(project.id, "kernel_engineering"): {
            "id": experiment.id, "project_id": project.id, "task_category": "kernel_engineering",
            "candidate_pct": 100, "stats": {},
        }}
        policy._POLICY_CACHE_READY = True
        policy._POLICY_CACHE_REFRESHED_AT = 1.0
        monkeypatch.setenv("HETEROFORGE_POLICY_CACHE_MAX_STALE_SECONDS", "30")
        assert policy.get_cached_experiment(project.id, "kernel_engineering") is None
        assert policy.policy_cache_status()["stale"] is True

    def test_policy_refresher_start_does_not_block_worker_startup(self, monkeypatch):
        import time
        monkeypatch.setenv("HETEROFORGE_POLICY_CACHE_START_JITTER_SECONDS", "0")
        monkeypatch.setenv("HETEROFORGE_POLICY_CACHE_REFRESH_SECONDS", "5")
        original = policy.refresh_policy_cache
        def slow_refresh(*args, **kwargs):
            time.sleep(0.25)
            return {"loaded": False}
        monkeypatch.setattr(policy, "refresh_policy_cache", slow_refresh)
        started = time.perf_counter()
        policy.start_policy_cache_refresher()
        elapsed = time.perf_counter() - started
        policy.stop_policy_cache_refresher()
        monkeypatch.setattr(policy, "refresh_policy_cache", original)
        assert elapsed < 0.1

    def test_legacy_policy_stats_bootstrap_is_one_time(self):
        project, experiment = self._experiment()
        session = AgentSession(project_id=project.id, title="s")
        self.db.add(session)
        self.db.flush()
        run = AgentRun(session_id=session.id, user_message="old run", status="completed")
        self.db.add(run)
        self.db.flush()
        self.db.add(AgentTaskAssessment(run_id=run.id, project_id=project.id, task_category="kernel_engineering",
                                        difficulty="standard", difficulty_score=40, features_json="{}"))
        self.db.add(AgentStrategyAssignment(experiment_id=experiment.id, run_id=run.id, variant="baseline",
                                            assignment_key="c" * 64, outcome_score=0.9, outcome_status="completed"))
        self.db.commit()
        first = policy.bootstrap_legacy_policy_stats(self.db)
        second = policy.bootstrap_legacy_policy_stats(self.db)
        stat = self.db.query(AgentStrategyPolicyStat).filter_by(experiment_id=experiment.id, difficulty="standard", variant="baseline").one()
        assert first["bootstrapped"] == 1
        assert second["skipped"] == 1
        assert stat.sample_count == 1 and abs(stat.reward_sum - 0.9) < 1e-6
