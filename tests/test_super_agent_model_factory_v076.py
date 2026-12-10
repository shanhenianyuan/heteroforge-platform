"""v0.7.6 tests for the parallel SuperAgent lanes and Model Factory core."""
from __future__ import annotations
import json
import sys
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.db import Base
from app.models import (
    Project, Hardware, AgentSession, AgentRun, AgentControlPlaneRun,
    AgentOversightRecord, AgentRuntimeDirective, ModelFactoryOptimizationJob,
)
from app.agent_kernel.super_agent import (
    create_control_plane, arbitrate_directive, inject_runtime_directives,
)
from app.services.model_factory_optimizer import MODULES, build_plan, create_job, validate_trial_result
from app.services.hardware_jobs import OPERATIONS


def database():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)(), engine


class TestSuperAgentAndModelFactoryV076:
    def setup_method(self):
        self.db, self.engine = database()

    def teardown_method(self):
        self.db.close()
        self.engine.dispose()

    def test_control_plane_builds_parallel_lanes_and_difficulty_budgets(self):
        project = Project(name="super-agent", model_name="test-model")
        self.db.add(project)
        self.db.flush()
        session = AgentSession(project_id=project.id, title="complex task")
        self.db.add(session)
        self.db.flush()
        run = AgentRun(session_id=session.id, user_message="Cross-vendor kernel performance optimization")
        self.db.add(run)
        self.db.flush()
        control = create_control_plane(self.db, run, session, {"task_category": "kernel_engineering", "difficulty": "expert"})
        self.db.commit()
        lanes = json.loads(control.plan_json)["parallel_lanes"]
        budgets = json.loads(control.budgets_json)
        assert {x["lane"] for x in lanes} == {"runtime", "oversight", "rsi", "coevolution"}
        assert budgets["runtime_seconds"] == 900
        assert budgets["tool_calls"] == 32
        assert control.project_id == project.id

    def test_supervisor_arbitration_never_turns_critical_review_into_autonomous_mutation(self):
        result = arbitrate_directive(None, severity="critical", event_type="model_call_failures", recommendation="stop")
        assert result["action"] == "human_review"
        assert result["production_mutation"] is False
        assert result["apply_at"] == "next_model_boundary"
        assert arbitrate_directive(None, severity="warning", event_type="loop_stagnation", recommendation="retry") ["action"] == "replan"

    def test_runtime_directives_are_consumed_once_and_parent_observation_is_audited(self):
        project = Project(name="directive", model_name="m")
        self.db.add(project)
        self.db.flush()
        session = AgentSession(project_id=project.id, title="s")
        self.db.add(session)
        self.db.flush()
        run = AgentRun(session_id=session.id, user_message="diagnose tool loop", status="running")
        self.db.add(run)
        self.db.flush()
        control = AgentControlPlaneRun(run_id=run.id, session_id=session.id, project_id=project.id)
        self.db.add(control)
        self.db.flush()
        observation = AgentOversightRecord(control_plane_id=control.id, run_id=run.id, event_key="a" * 64,
            event_type="loop_stagnation", title="Repeated tool loop", detail="tool repeated", status="observed")
        self.db.add(observation)
        self.db.flush()
        directive = AgentRuntimeDirective(run_id=run.id, oversight_record_id=observation.id,
            directive_kind="replan", priority=80, instruction="Stop repeating the same tool call.")
        self.db.add(directive)
        self.db.commit()

        injected = inject_runtime_directives(self.db, run.id)
        self.db.refresh(directive)
        self.db.refresh(observation)
        assert len(injected) == 1
        assert injected[0]["kind"] == "replan"
        assert directive.status == "consumed"
        assert observation.status == "applied_at_safe_boundary"
        assert inject_runtime_directives(self.db, run.id) == []

    def test_model_factory_exposes_four_deep_optimization_domains(self):
        expected = {"operator", "communication_context", "inference_flow", "task_scheduling"}
        assert set(MODULES) == expected
        assert all(MODULES[k]["workflow"] and MODULES[k]["dimensions"] and MODULES[k]["required_evidence"] and MODULES[k]["strategies"] for k in expected)
        assert MODULES["communication_context"]["operation"] == "optimize_communication"
        from app.services.model_factory_optimizer import OBJECTIVE_METRICS
        for module, objectives in OBJECTIVE_METRICS.items():
            for _, (metric, direction) in objectives.items():
                assert metric in MODULES[module]["metrics"]
                assert direction in {"lower", "higher"}
        assert "kv_cache_reuse" in MODULES["communication_context"]["dimensions"]
        assert "prefill_chunking" in MODULES["inference_flow"]["dimensions"]
        assert "topology_aware_placement" in MODULES["task_scheduling"]["dimensions"]

    def test_all_model_factory_operations_are_routable_to_hardware_adapter_methods(self):
        for key in ("optimize_operator", "optimize_communication", "optimize_inference", "optimize_scheduling"):
            assert OPERATIONS[key] == key

    def test_model_factory_trial_requires_worker_verified_execution_contract_fields(self):
        project = Project(name="factory", model_name="m")
        hardware = Hardware(vendor="NVIDIA", name="H100", architecture="Hopper", sdk_name="CUDA",
            sdk_version="12.x", driver_version="550", memory_gb=80, status="online", is_demo=False)
        self.db.add_all([project, hardware])
        self.db.flush()
        job = create_job(self.db, project_id=project.id, hardware_id=hardware.id, module_type="operator",
            title="GEMM kernel", objective="latency", workload={"m": 4096, "n": 4096, "k": 4096},
            constraints={"correctness_regression_allowed": 0})
        self.db.commit()
        result = {
            "status": "completed", "is_real_execution": True, "module_type": "operator",
            "request_sha256": "a" * 64, "job_input_sha256": "a" * 64,
            "workload_hash": json.loads(job.plan_json)["workload_hash"],
            "hardware_fingerprint": {"vendor": "NVIDIA", "device_sku": "H100", "driver_version": "550"},
            "baseline_metrics": {"kernel_p50_us": 100.0},
            "candidate_metrics": {"kernel_p50_us": 80.0}, "repetitions": 5,
            "evidence_artifact_hash": "b" * 64, "candidate_key": "tile-128-warp-4",
            "quality_gates": {"correctness": True, "slo": True},
        }
        accepted = validate_trial_result(job, result)
        assert accepted["objective_metric"] == "kernel_p50_us"
        assert accepted["candidate_metrics"]["kernel_p50_us"] == 80.0
        invalid = dict(result, evidence_artifact_hash="not-a-digest")
        try:
            validate_trial_result(job, invalid)
        except ValueError as exc:
            assert "hexadecimal SHA256" in str(exc)
        else:
            raise AssertionError("invalid evidence digest should be rejected")

    def test_model_factory_objectives_are_domain_scoped_and_platform_computed(self):
        project = Project(name="objective-governance", model_name="m")
        hardware = Hardware(vendor="NVIDIA", name="H100", architecture="Hopper", sdk_name="CUDA",
            sdk_version="12.x", driver_version="550", memory_gb=80, status="online", is_demo=False)
        self.db.add_all([project, hardware]); self.db.flush()
        try:
            create_job(self.db, project_id=project.id, hardware_id=hardware.id, module_type="operator",
                title="invalid objective", objective="fairness", workload={"shape": [1024, 1024]}, constraints={})
        except ValueError as exc:
            assert "not supported for operator" in str(exc)
        else:
            raise AssertionError("operator campaign must reject scheduling fairness objective")
        job = create_job(self.db, project_id=project.id, hardware_id=hardware.id, module_type="operator",
            title="latency campaign", objective="latency", workload={"shape": [1024, 1024]}, constraints={})
        result = {
            "status": "completed", "is_real_execution": True, "module_type": "operator",
            "request_sha256": "c" * 64, "job_input_sha256": "c" * 64,
            "workload_hash": json.loads(job.plan_json)["workload_hash"],
            "hardware_fingerprint": {"vendor": "NVIDIA", "device_sku": "H100"},
            "baseline_metrics": {"kernel_p50_us": 100.0},
            "candidate_metrics": {"kernel_p50_us": 90.0}, "repetitions": 5,
            "evidence_artifact_hash": "d" * 64, "candidate_key": "good-candidate",
            "quality_gates": {"correctness": True, "slo": True},
            "improvement_pct": 999999.0,
        }
        accepted = validate_trial_result(job, result)
        assert accepted["objective_direction"] == "lower"
        assert accepted["objective_improvement_pct"] == 10.0
        assert accepted["objective_improvement_pct"] != result["improvement_pct"]
        regressed = dict(result, candidate_metrics={"kernel_p50_us": 101.0})
        try:
            validate_trial_result(job, regressed)
        except ValueError as exc:
            assert "regresses objective metric" in str(exc)
        else:
            raise AssertionError("a slower kernel must not pass the latency objective gate")

    def test_campaign_plan_is_plan_only_until_real_worker_dispatch(self):
        project = Project(name="plan-only", model_name="m")
        self.db.add(project)
        self.db.flush()
        plan = build_plan("communication_context", {"requests_per_second": 20, "shared_prefix_ratio": 0.7},
            {"max_p95_ms": 100}, "latency", None)
        assert plan["execution_contract"]["is_real_execution_required"] is True
        assert plan["execution_contract"]["plan_only_until_trusted_hardware_worker"] is True
        assert plan["execution_contract"]["simulator_evidence_accepted_for_promotion"] is False

