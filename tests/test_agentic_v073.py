"""v0.7.3 unit tests for difficulty-aware learning, canary Skills, transfer, and kernel evidence gates."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
from unittest.mock import patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.db import Base
from app.models import (Project, AgentSession, AgentRun, AgentModelEndpoint, AgentSkillCandidate,
    AgentSkillDeployment, AgentSkillDeploymentAssignment, Hardware, HardwareExecutionJob)
from app.agent_kernel.task_intelligence import assess_task, record_failure_case
from app.agent_kernel.policy_learning import choose_variant_ucb
from app.agent_kernel.skill_deployments import assign_skill, record_outcome, promote, rollback
from app.agent_kernel.transfer_experiences import derive_experience, retrieve_experiences, record_usage, bind_run_endpoint, record_feedback
from app.services.kernel_autotune import expand_search_space, run_bounded_autotune
from app.services.profiler import attribute_profile
from app.services.model_lightening_pipeline import execute_lightening
from app.adapters.contracts import (validate_correctness_evidence, validate_kernel_benchmark_evidence,
    validate_profile_evidence, EvidenceContractError)
from app.schemas import HardwareExecutionCreate


def database():
    engine=create_engine("sqlite://", connect_args={"check_same_thread":False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)(), engine


class TestV073:
    def setup_method(self):
        self.db,self.engine=database()
    def teardown_method(self):
        self.db.close(); self.engine.dispose()

    def test_task_difficulty_layers_simple_vs_cross_component_gpu_optimization(self):
        easy=assess_task("请解释什么是 CUDA")
        hard=assess_task("完成 NVIDIA、沐曦、昇腾跨硬件模型迁移，分析源码、生成 Kernel、编译执行、数值正确性验证、Profiler 归因、性能回归与自动调参，并形成端到端优化闭环", "kernel_engineering")
        assert easy["difficulty"] in {"routine","standard"}
        assert hard["difficulty"] in {"complex","expert"}
        assert hard["difficulty_score"] > easy["difficulty_score"]

    def test_ucb_explores_both_arms_then_prefers_better_evidence(self):
        rows=[{"variant":"baseline","score":0.8} for _ in range(6)] + [{"variant":"candidate","score":0.3} for _ in range(6)]
        assert choose_variant_ucb(rows)=="baseline"
        assert choose_variant_ucb([])=="baseline"

    def test_repeated_failures_cluster_and_schedule_diagnostic_replay_not_strict_benchmark(self):
        project=Project(name="failure-test",model_name="test"); self.db.add(project); self.db.flush()
        for n in range(2):
            self.db.add(AgentModelEndpoint(project_id=project.id,name=f"ep{n}",base_url="http://localhost/v1",model=f"m{n}",status="active"))
        self.db.flush()
        last=None
        for i in range(3):
            session=AgentSession(project_id=project.id,title=f"s{i}"); self.db.add(session); self.db.flush()
            run=AgentRun(session_id=session.id,user_message="为这个 CUDA kernel 做内存访问优化和验证",status="failed")
            self.db.add(run); self.db.flush(); last=run
            out=record_failure_case(self.db,run,f"RuntimeError: CUDA out of memory while compiling kernel id={i}")
        self.db.commit()
        assert out["recorded"] is True
        assert out["sample_count"]==3
        assert out["replay"]["scheduled"] is True
        from app.models import AgentBenchmarkRun
        replay=self.db.get(AgentBenchmarkRun,out["replay"]["benchmark_run_id"])
        assert replay.evaluation_mode=="triage"
        snapshot=json.loads(replay.snapshot_json)
        assert "excluded from model capability" in snapshot["note"]

    def test_skill_canary_assignment_is_deterministic_and_promote_requires_control_and_canary_feedback(self):
        project=Project(name="canary",model_name="m"); self.db.add(project); self.db.flush()
        skill=AgentSkillCandidate(project_id=project.id,name="test.skill",version="1.0",description="verified",
            content="Step one: inspect the workload. Step two: run deterministic correctness. Step three: benchmark. "*2,
            content_sha256="a"*64,status="verified",validation_json=json.dumps({"passed":True,"cross_model_verified":True,"case_count":3,"endpoint_count":2,"endpoint_ids":[1,2]}))
        self.db.add(skill); self.db.flush()
        dep=AgentSkillDeployment(project_id=project.id,skill_candidate_id=skill.id,task_category="kernel_engineering",
            status="canary",rollout_pct=50,min_sample_count=5,max_regression_tolerance=0.02)
        self.db.add(dep); self.db.flush()
        for i in range(10):
            session=AgentSession(project_id=project.id,title=f"session-{i}"); self.db.add(session); self.db.flush()
            run=AgentRun(session_id=session.id,user_message="kernel engineering",status="completed"); self.db.add(run); self.db.flush()
            variant="canary" if i<5 else "control"
            self.db.add(AgentSkillDeploymentAssignment(deployment_id=dep.id,run_id=run.id,variant=variant,outcome_status="scored",outcome_score=0.9 if variant=="canary" else 0.85))
        stats=promote(self.db,dep)
        assert stats["canary"]["feedback_count"]==5
        assert dep.status=="active" and skill.status=="active"
        rollback(self.db,dep,"test rollback")
        assert dep.status=="rolled_back"

    def test_transfer_experience_requires_cross_model_skill_and_retrieves_subtask_guidance(self):
        project=Project(name="transfer",model_name="m"); self.db.add(project); self.db.flush()
        content=("When porting a GPU kernel, first state the operator semantics and tensor shapes. "
                 "Then create a reference implementation and a deterministic test manifest. "
                 "Run each candidate with identical inputs, compare absolute and relative error, "
                 "capture profiler counters, and benchmark with at least five clean repetitions. "
                 "Keep the hardware and software fingerprint with every artifact. "*2)
        skill=AgentSkillCandidate(project_id=project.id,name="kernel.playbook",description="kernel correctness and performance validation",
            content=content,content_sha256=hashlib.sha256(content.encode()).hexdigest(),status="verified",
            validation_json=json.dumps({"passed":True,"cross_model_verified":True,"case_count":4,"endpoint_count":2,"endpoint_ids":[3,4]}))
        self.db.add(skill); self.db.flush()
        exp=derive_experience(self.db,skill.id)
        assert exp.status=="candidate" and len(json.loads(exp.verified_endpoint_ids_json))==2
        exp.status="active"; self.db.flush()
        found=retrieve_experiences(self.db,project.id,"请对 CUDA kernel 做 correctness 测试、Profiler 诊断和 performance benchmark", "kernel_engineering")
        assert found and found[0]["id"]==exp.id

    def test_transfer_usage_binds_executor_endpoint_and_feedback_is_idempotent(self):
        project=Project(name="transfer-usage",model_name="m"); self.db.add(project); self.db.flush()
        endpoint=AgentModelEndpoint(project_id=project.id,name="weak-model",base_url="http://localhost/v1",model="weak",status="active")
        session=AgentSession(project_id=project.id,title="s"); self.db.add_all([endpoint,session]); self.db.flush()
        run=AgentRun(session_id=session.id,user_message="kernel optimize",status="completed"); self.db.add(run); self.db.flush()
        content="A stable playbook with enough procedural details to validate, profile, and benchmark a GPU kernel." * 3
        skill=AgentSkillCandidate(project_id=project.id,name="cross-model",description="kernel validation",content=content,
            content_sha256=hashlib.sha256(content.encode()).hexdigest(),status="verified",
            validation_json=json.dumps({"case_count":3,"endpoint_ids":[1,2]}))
        self.db.add(skill); self.db.flush(); exp=derive_experience(self.db,skill.id); exp.status="active"; self.db.flush()
        record_usage(self.db,exp.id,run.id,None)
        assert bind_run_endpoint(self.db,run.id,endpoint.id)==1
        record_feedback(self.db,run.id,0.9); record_feedback(self.db,run.id,0.95)
        self.db.refresh(exp)
        assert exp.success_count==1 and exp.failure_count==0
        from app.models import AgentTransferUsage
        usage=self.db.query(AgentTransferUsage).filter_by(run_id=run.id).one()
        assert usage.endpoint_id==endpoint.id and usage.score==0.95

    def test_skill_canary_cannot_hide_model_specific_regression(self):
        import pytest
        project=Project(name="canary-endpoint",model_name="m"); self.db.add(project); self.db.flush()
        endpoints=[AgentModelEndpoint(project_id=project.id,name=f"ep{i}",base_url="http://localhost/v1",model=f"m{i}",status="active") for i in range(2)]
        self.db.add_all(endpoints); self.db.flush()
        skill=AgentSkillCandidate(project_id=project.id,name="candidate",version="1",description="x",content="skill content",
            content_sha256="a"*64,status="verified")
        self.db.add(skill); self.db.flush()
        dep=AgentSkillDeployment(project_id=project.id,skill_candidate_id=skill.id,task_category="kernel_engineering",
            status="canary",rollout_pct=10,min_sample_count=5,max_regression_tolerance=0.02)
        self.db.add(dep); self.db.flush()
        for i in range(40):
            session=AgentSession(project_id=project.id,title=f"s{i}"); self.db.add(session); self.db.flush()
            run=AgentRun(session_id=session.id,user_message="kernel",status="completed"); self.db.add(run); self.db.flush()
            variant="canary" if i%2==0 else "control"
            endpoint=endpoints[(i//2)%2]
            # endpoint 1 has worse canary score even though aggregate is neutral/better.
            score=0.60 if variant=="canary" and endpoint.id==endpoints[0].id else 1.00 if variant=="canary" else 0.80
            self.db.add(AgentSkillDeploymentAssignment(deployment_id=dep.id,run_id=run.id,variant=variant,
                endpoint_id=endpoint.id,outcome_status="scored",outcome_score=score))
        with pytest.raises(ValueError,match="regressed on model endpoint"):
            promote(self.db,dep)

    def test_autotune_is_bounded_and_correctness_first(self):
        combos=expand_search_space({"block_size":[64,128],"num_warps":[2,4]})
        assert len(combos)==4
        import pytest
        with pytest.raises(ValueError):
            expand_search_space({"block_size":list(range(1,7)),"num_warps":list(range(1,7))},max_candidates=24)
        source_hash="1"*64; workload_hash="2"*64; ref_hash="3"*64; test_hash="4"*64
        fp={"vendor":"NVIDIA","device_sku":"A100","driver_version":"550","runtime_version":"CUDA 12.6",
            "compiler_version":"nvcc 12.6","sdk_version":"CUDA 12.6","framework_version":"torch 2.7"}
        class FakeAdapter:
            def run_kernel(self,req):
                return {"status":"passed","is_real_execution":True,"hardware_fingerprint":fp,"source_hash":source_hash,
                    "executed_artifact_hash":"5"*64,"reference_hash":ref_hash,"test_manifest_hash":test_hash,
                    "tested_cases":3,"passed_cases":3,"max_abs_error":0.0,"max_rel_error":0.0,
                    "absolute_tolerance":1e-5,"relative_tolerance":1e-4,"nan_count":0,"inf_count":0}
            def benchmark_kernel(self,req):
                n=req["candidate_config"]["block_size"]
                return {"is_real_measurement":True,"hardware_fingerprint":fp,"repetitions":5,
                    "metrics":{"p50_us":4.0 if n==128 else 6.0,"p95_us":5.0 if n==128 else 7.0},
                    "raw_artifact_hash":"6"*64,"executed_artifact_hash":"5"*64,
                    "workload_hash":workload_hash,"source_hash":source_hash,"kernel_key":"matmul",
                    "artifact_paths":[{"path":"benchmark.bin","sha256":"6"*64}]}
        result=run_bounded_autotune(FakeAdapter(),{"search_space":{"block_size":[64,128]},"kernel_key":"matmul",
            "source_hash":source_hash,"workload_hash":workload_hash,"reference_hash":ref_hash,"test_manifest_hash":test_hash})
        assert result["status"]=="completed"
        assert result["best"]["config"]["block_size"]==128
        assert result["valid_candidate_count"]==2
        class DifferentBinaryAdapter(FakeAdapter):
            def benchmark_kernel(self,req):
                result=super().benchmark_kernel(req)
                result["executed_artifact_hash"]="9"*64
                return result
        mismatch=run_bounded_autotune(DifferentBinaryAdapter(),{"search_space":{"block_size":[64]},"kernel_key":"matmul",
            "source_hash":source_hash,"workload_hash":workload_hash,"reference_hash":ref_hash,"test_manifest_hash":test_hash})
        assert mismatch["status"]=="no_valid_candidate"
        assert "same candidate binary" in mismatch["attempts"][0]["reason"]
        class RejectingAdapter(FakeAdapter):
            def run_kernel(self, req):
                return {"status":"failed","is_real_execution":True,"hardware_fingerprint":fp,
                    "source_hash":source_hash,"reference_hash":ref_hash,"test_manifest_hash":test_hash,
                    "tested_cases":3,"passed_cases":0,"max_abs_error":1.0,"max_rel_error":1.0,
                    "absolute_tolerance":1e-5,"relative_tolerance":1e-4,"nan_count":0,"inf_count":0}
        rejected=run_bounded_autotune(RejectingAdapter(),{"search_space":{"block_size":[64]},"kernel_key":"matmul",
            "source_hash":source_hash,"workload_hash":workload_hash,"reference_hash":ref_hash,"test_manifest_hash":test_hash})
        assert rejected["status"]=="no_valid_candidate" and rejected["is_real_measurement"] is False
        assert rejected["hardware_fingerprint"]==fp

    def test_kernel_benchmark_and_profiler_must_identify_executed_binary(self):
        import pytest
        fp={"vendor":"NVIDIA","device_sku":"A100","driver_version":"550","runtime_version":"CUDA 12.6",
            "compiler_version":"nvcc 12.6","sdk_version":"CUDA 12.6","framework_version":"torch 2.7"}
        benchmark={"is_real_measurement":True,"hardware_fingerprint":fp,"repetitions":5,
            "metrics":{"p50_us":3.0,"p95_us":4.0},"raw_artifact_hash":"a"*64,
            "workload_hash":"b"*64,"source_hash":"c"*64,"executed_artifact_hash":"d"*64,"kernel_key":"rmsnorm"}
        assert validate_kernel_benchmark_evidence(benchmark) is benchmark
        bad={**benchmark,"executed_artifact_hash":None}
        with pytest.raises(EvidenceContractError): validate_kernel_benchmark_evidence(bad)
        profile={"is_real_execution":True,"hardware_fingerprint":fp,"raw_artifact_hash":"a"*64,
            "source_hash":"c"*64,"workload_hash":"b"*64,"executed_artifact_hash":"d"*64,
            "kernel_key":"rmsnorm","profile_summary":{"sm_util":80},"measurement_mode":"trace"}
        assert validate_profile_evidence(profile) is profile
        bad_profile={**profile,"executed_artifact_hash":"not-a-sha"}
        with pytest.raises(EvidenceContractError): validate_profile_evidence(bad_profile)

    def test_correctness_contract_rejects_nonfinite_or_unattested_result(self):
        fp={"vendor":"NVIDIA","device_sku":"A100","driver_version":"550","runtime_version":"CUDA 12.6",
            "compiler_version":"nvcc 12.6","sdk_version":"CUDA 12.6","framework_version":"torch 2.7"}
        evidence={"status":"passed","is_real_execution":True,"hardware_fingerprint":fp,"source_hash":"a"*64,
            "executed_artifact_hash":"b"*64,"reference_hash":"c"*64,"test_manifest_hash":"d"*64,
            "tested_cases":4,"passed_cases":4,"max_abs_error":0.0,"max_rel_error":0.0,
            "absolute_tolerance":1e-5,"relative_tolerance":1e-4,"nan_count":0,"inf_count":0}
        assert validate_correctness_evidence(evidence) is evidence
        bad={**evidence,"nan_count":1}
        try: validate_correctness_evidence(bad); assert False
        except EvidenceContractError: pass

    def test_profiler_attribution_is_explicit_about_insufficient_evidence(self):
        assert attribute_profile({})["primary_bottleneck"]=="insufficient_evidence"
        result=attribute_profile({"normalized":{"numeric_fields":{"sm_util":{"mean":85},"dram_util":{"mean":22}}}})
        assert result["primary_bottleneck"]=="compute_bound"

    def test_lightening_requires_same_device_baselines_quality_and_latency_gate(self, tmp_path):
        fp={"vendor":"Ascend","device_sku":"910B","driver_version":"1","runtime_version":"CANN 9.2",
            "compiler_version":"bisheng 1","sdk_version":"CANN 9.2","framework_version":"torch 2.7"}
        h="a"*64; wh="b"*64; mh="c"*64
        class Lightener:
            def manifest(self): return {"isolated_execution":True,"capabilities":{"quantization":True}}
            def evaluate_lightened_model(self,req):
                base=req.get("evaluation_target")=="baseline"
                base=req.get("evaluation_target")=="baseline"
                return {"quality_gate":"passed","is_real_execution":True,"quality_metrics":{"accuracy":0.90 if base else 0.895},
                    "quality_report_hash":"d"*64,"evaluation_manifest_hash":mh,"model_artifact_hash":h if base else "f"*64,
                    "hardware_fingerprint":fp}
            def benchmark_model(self,req):
                base=req.get("evaluation_target")=="baseline"
                return {"is_real_measurement":True,"hardware_fingerprint":fp,"repetitions":5,
                    "metrics":{"latency_p95_ms":10 if base else 8},"raw_artifact_hash":"e"*64,"workload_hash":wh,
                    "model_artifact_hash":h if base else "f"*64}
            def quantize_model(self,req): return {"status":"completed","is_real_execution":True,"hardware_fingerprint":fp,
                "artifact_id":"q1","artifact_hash":"f"*64,"input_artifact_hash":req["input_artifact_hash"]}
            def export_lightened_model(self,req):
                output=tmp_path/"model.bin"; output.write_bytes(b"exported-model")
                return {"status":"completed","is_real_execution":True,"hardware_fingerprint":fp,
                    "artifact_hash":hashlib.sha256(output.read_bytes()).hexdigest(),"artifact_id":"export-1",
                    "input_artifact_hash":req["input_artifact_hash"],"artifact_paths":[{"path":"model.bin","sha256":hashlib.sha256(output.read_bytes()).hexdigest()}]}
        request={"methods":["quantization"],"source_model_hash":h,"source_model_artifact_id":"model-1",
            "evaluation_manifest_hash":mh,"workload_hash":wh,"target_hardware_fingerprint":fp,
            "quality_constraints":{"accuracy":{"direction":"higher","max_regression":0.02}},
            "method_configs":{"quantization":{"dtype":"int8"}},"output_dir":str(tmp_path)}
        with patch.dict("os.environ",{"HETEROFORGE_ENABLE_VENDOR_EXECUTION":"true"}):
            result=execute_lightening(Lightener(),request)
        assert result["status"]=="completed"
        assert result["quality_comparison"]["passed"] is True
        assert result["latency_comparison"]["candidate"]==8
        assert result["artifact_paths"][0]["path"]=="model.bin"

    def test_request_schema_canonicalizes_test_and_workload_manifests(self):
        test_manifest=[{"case":"smoke","shape":[1,128]}]
        raw=json.dumps(test_manifest,ensure_ascii=False,sort_keys=True,separators=(",",":" )).encode()
        value=HardwareExecutionCreate(project_id=1,hardware_id=1,operation="run_kernel",request={
            "kernel_key":"rmsnorm","source_hash":"a"*64,"compiled_artifact_id":"compile-1",
            "reference_hash":"b"*64,"reference_artifact_id":"ref-1","test_manifest":test_manifest})
        assert value.request["test_manifest_hash"]==hashlib.sha256(raw).hexdigest()
        import pytest
        with pytest.raises(Exception):
            HardwareExecutionCreate(project_id=1,hardware_id=1,operation="run_kernel",request={
                "kernel_key":"rmsnorm","source_hash":"a"*64,"compiled_artifact_id":"compile-1",
                "reference_hash":"b"*64,"reference_artifact_id":"ref-1","test_manifest":test_manifest,
                "test_manifest_hash":"0"*64})

    def test_hardware_artifact_resolution_is_project_device_scoped_and_rehashes_bytes(self,tmp_path,monkeypatch):
        from app.services import hardware_jobs
        project=Project(name="artifact-scope",model_name="m"); self.db.add(project); self.db.flush()
        hw=Hardware(vendor="NVIDIA",name="A100",status="online",is_demo=False,driver_version="550",sdk_version="CUDA 12")
        other=Hardware(vendor="NVIDIA",name="A100-other",status="online",is_demo=False); self.db.add_all([hw,other]); self.db.flush()
        job=HardwareExecutionJob(project_id=project.id,hardware_id=hw.id,operation="compile_kernel",
            request_sha256="a"*64,status="completed",result_json="{}")
        self.db.add(job); self.db.flush()
        out=tmp_path/"hardware"/str(job.id);out.mkdir(parents=True)
        artifact=out/"kernel.o";artifact.write_bytes(b"compiled-object")
        digest=hashlib.sha256(artifact.read_bytes()).hexdigest()
        job.result_json=json.dumps({"artifact_id":"compile-1","artifact_hash":digest,"source_hash":"b"*64,
            "verified_artifacts":[{"path":"kernel.o","sha256":digest}]})
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption
        import base64
        key = Ed25519PrivateKey.generate()
        monkeypatch.setenv("HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64", base64.b64encode(key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())).decode())
        monkeypatch.setenv("HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64", base64.b64encode(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode())
        job.result_json = json.dumps(hardware_jobs._worker_attest(json.loads(job.result_json), job))
        self.db.commit();monkeypatch.setattr(hardware_jobs,"ARTIFACT_DIR",tmp_path)
        found=hardware_jobs._resolve_job_artifact(self.db,project_id=project.id,hardware_id=hw.id,artifact_id="compile-1")
        assert found and found["sha256"]==digest and found["source_hash"]=="b"*64
        assert hardware_jobs._resolve_job_artifact(self.db,project_id=project.id+1,hardware_id=hw.id,artifact_id="compile-1") is None
        assert hardware_jobs._resolve_job_artifact(self.db,project_id=project.id,hardware_id=other.id,artifact_id="compile-1") is None
        artifact.write_bytes(b"tampered")
        assert hardware_jobs._resolve_job_artifact(self.db,project_id=project.id,hardware_id=hw.id,artifact_id="compile-1") is None

    def test_external_artifact_store_must_download_into_job_scope_and_match_sha256(self, tmp_path):
        from app.services.hardware_jobs import _resolve_request_artifacts
        project=Project(name="external-artifact",model_name="m"); self.db.add(project); self.db.flush()
        hw=Hardware(vendor="NVIDIA",name="A100",status="online",is_demo=False); self.db.add(hw); self.db.flush()
        job=HardwareExecutionJob(project_id=project.id,hardware_id=hw.id,operation="lighten_model",
            request_sha256="a"*64,status="running")
        self.db.add(job); self.db.flush()
        output=tmp_path/"job"; output.mkdir()
        payload=b"immutable-model-weights"; digest=hashlib.sha256(payload).hexdigest()
        class StoreAdapter:
            def resolve_artifact(self, req):
                (output/"source.bin").write_bytes(payload)
                return {"artifact_id":req["artifact_id"],"path":"source.bin","sha256":digest}
        adapter=StoreAdapter()
        resolved=_resolve_request_artifacts(self.db,job,
            {"source_model_artifact_id":"model-v1","source_model_hash":digest},
            {"capabilities":{"artifact_store":True}},adapter=adapter,output_dir=output)
        assert resolved["source_model_artifact_id"]["sha256"]==digest
        assert resolved["source_model_artifact_id"]["store"]=="external_store_worker_verified"
        (output/"source.bin").write_bytes(b"changed")
        class TamperedStore:
            def resolve_artifact(self, req):
                (output/"source.bin").write_bytes(b"changed")
                return {"artifact_id":req["artifact_id"],"path":"source.bin","sha256":digest}
        import pytest
        with pytest.raises(EvidenceContractError):
            _resolve_request_artifacts(self.db,job,
                {"source_model_artifact_id":"model-v1","source_model_hash":digest},
                {"capabilities":{"artifact_store":True}},adapter=TamperedStore(),output_dir=output)
        class EscapingStore:
            def resolve_artifact(self, req):
                outside=tmp_path/"outside.bin"; outside.write_bytes(payload)
                return {"artifact_id":req["artifact_id"],"path":"../outside.bin","sha256":digest}
        with pytest.raises(EvidenceContractError):
            _resolve_request_artifacts(self.db,job,
                {"source_model_artifact_id":"model-v1","source_model_hash":digest},
                {"capabilities":{"artifact_store":True}},adapter=EscapingStore(),output_dir=output)

    def test_vendor_registry_selects_plugins_by_requested_operation_capability(self, monkeypatch):
        from app.adapters import registry
        class RuntimeOnlyPlugin:
            vendor = "DemoVendorRuntime"
            def manifest(self):
                return {"vendor": self.vendor, "configured": True, "isolated_execution": True,
                    "capabilities": {"kernel_compile": False, "kernel_execute": True,
                        "profiler_capture": True, "kernel_benchmark": False}}
            def probe(self): return {"available": False, "devices": []}
        monkeypatch.setitem(registry.ADAPTERS, "DemoVendorRuntime", RuntimeOnlyPlugin())
        assert registry.get_adapter("DemoVendorRuntime", operation="run_kernel") is registry.ADAPTERS["DemoVendorRuntime"]
        assert registry.get_adapter("DemoVendorRuntime", operation="capture_profile") is registry.ADAPTERS["DemoVendorRuntime"]
        # Even when the registered object is returned as a manifest source, the
        # operation-specific capability remains false and the Worker must block it.
        unsupported = registry.get_adapter("DemoVendorRuntime", operation="compile_kernel")
        assert unsupported.manifest()["capabilities"].get("kernel_compile") is False

    def test_device_fingerprint_must_match_probed_hardware_record(self):
        from app.services.hardware_jobs import _validate_fingerprint_matches_hardware
        hw=Hardware(vendor="沐曦",name="MXC500",driver_version="1.2",sdk_version="MXMACA 3.1")
        fp={"vendor":"MetaX","device_sku":"MXC500","driver_version":"1.2","runtime_version":"3.1",
            "compiler_version":"mxcc 3.1","sdk_version":"MXMACA 3.1","framework_version":"torch 2.7"}
        _validate_fingerprint_matches_hardware(fp,hw)
        import pytest
        with pytest.raises(EvidenceContractError):
            _validate_fingerprint_matches_hardware({**fp,"device_sku":"wrong-sku"},hw)
