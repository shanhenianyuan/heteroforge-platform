"""Semantic separation, bounded search, immutable campaign and signed quality gates."""
import copy
import hashlib
import json
import base64

import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from backend.app.db import Base
from backend.app.models import Project, Hardware, AlgorithmCandidate, ModelFactoryOptimizationJob, HardwareExecutionJob
from backend.app.services import algorithm_atoms as aa
from backend.app.services.algorithm_catalog import EXACT, APPROX
from backend.app.services.algorithm_reference import evaluate
from backend.app.services.model_intelligence import seed_model_intelligence_catalog, get_atom, model_graph
from backend.app.services.execution_atoms import catalogue as execution_catalogue, propose

@pytest.fixture
def db():
    engine=create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        seed_model_intelligence_catalog(session)
        hw=Hardware(name="fixture device",vendor="NVIDIA",architecture="fixture",sdk_version="12.0",driver_version="1.0",memory_gb=16,is_demo=False,status="online")
        session.add(hw);session.flush()
        p=Project(name="test",target_hardware_id=hw.id);session.add(p);session.commit()
        yield session
    engine.dispose()


def h(s): return hashlib.sha256(s.encode()).hexdigest()


def work(family="attention_decode"):
    identity={k:h(k) for k in aa.HASH_FIELDS}
    identity["artifact_refs"]={"source_model_artifact_id":"model:1","evaluation_dataset_artifact_id":"dataset:1","reference_artifact_id":"baseline:1"}
    if family=="matmul": return {**identity,"semantic_family":family,"dtype":"fp16","m":64,"n":64,"k":64}
    base={**identity,"semantic_family":family,"dtype":"fp16","context_tokens":256,"query_heads":4,"head_dim":64,
          "query_tokens":1,"kv_heads":1,"mask":"causal_prefix","post_rope":True,"raw_kv_retained":True}
    if family=="windowed_attention_decode": base.update(mask="native_causal_window",window_size=64)
    return base


def policy(mode="approximate_allowed"):
    base={"operator":{"max_abs":.1,"max_relative_l2":.1,"min_cases":16},
          "system":{"min_slo_hit_rate":.98,"min_cases":32,"max_failure_rate":.01}}
    if mode=="approximate_allowed":
        base["model"]={"max_accuracy_drop":.02,"max_mean_kl":.01,"max_relative_ppl_increase":.03,"min_top1_agreement":.98,"min_samples":64}
    return base


def search_body(db,keys=("attention_dense_exact","attention_online_exact","attention_topk_approx"),mode="approximate_allowed",family="attention_decode"):
    hw=db.query(Hardware).first();p=db.query(Project).first()
    rows=aa._catalog()
    return {"project_id":p.id,"hardware_id":hw.id,"model_atom":"gqa" if family=="attention_decode" else "matmul_semantics" if family=="matmul" else "sliding_window_attention",
            "workload":work(family),"numeric_mode":mode,"quality_policy":policy(mode),"limit":8,"seed":42,
            "supported":{k:{"algorithm":copy.deepcopy(rows[k]["algorithm_axes"]),"execution":copy.deepcopy(rows[k]["execution_axes"])} for k in keys}}


def test_catalogue_and_three_layer_graph(db):
    cat=aa.catalogue();assert cat["total"]==11
    assert len([x for x in cat["profiles"] if x["numeric_semantics"]==APPROX])==5
    assert get_atom(db,"treecode_attention")["atom_role"]=="legacy_algorithm_reference"
    assert get_atom(db,"treecode_attention")["canonical_algorithm"]=="attention_treecode_approx"
    g=get_atom(db,"gqa");assert len(g["algorithm_atom_associations"])==5
    graph=model_graph(db,limit=1000)
    assert any(e["source"]=="atom:gqa" and e["target"]=="algorithm_atom:attention_treecode_approx" for e in graph["edges"])
    assert any(e["source"]=="algorithm_atom:attention_treecode_approx" and e["target"]=="execution_atom:treecode_p2m" for e in graph["edges"])
    tile=next(r for r in execution_catalogue(db)["profiles"] if r["key"]=="exec_tile")
    assert tile["selectors"]==[] and tile["binding_policy"]=="conceptual_only_no_exact_selector"
    with pytest.raises(ValueError): propose(db,{"key":"bad_tile","name":"bad","domain":"vendor","op_type":"Tile","source":"test","alias_for":"exec_tile"})


def test_joint_search_determinism_and_balance(db):
    body=search_body(db)
    result=aa.search(db,body)
    assert result==aa.search(db,body)
    assert result["candidate_count"]==8 and not result["execution_authorized"]
    assert len({r["candidate_digest"] for r in result["candidates"]})==8
    assert len({r["contract"]["algorithm"] for r in result["candidates"][:3]})==3
    for item in result["candidates"]:
        c=item["contract"];assert aa.digest(c)==item["candidate_digest"]
        pats={x["key"] for x in c["execution_atoms"]}
        assert ("exec_fusion" in pats)==(c["execution_config"]["fusion"]!="none")
        assert ("model_quality" in item["required_gates"])==(c["numeric_semantics"]==APPROX)


@pytest.mark.parametrize("mode",["numerical_equivalent","bitwise"])
def test_exact_policy_never_returns_approximation(db,mode):
    result=aa.search(db,search_body(db,mode=mode))
    assert all(x["contract"]["numeric_semantics"]==EXACT for x in result["candidates"])
    assert any(x["reason"]=="approximation_not_authorized_by_policy" for x in result["rejected"])


def test_native_window_not_equivalent_to_full(db):
    body=search_body(db,("attention_window_exact",))
    with pytest.raises(ValueError,match="semantic"): aa.search(db,body)
    assert aa.search(db,search_body(db,("attention_window_exact",),family="windowed_attention_decode"))["candidate_count"]>0


def test_inventory_constraints_and_alignment(db):
    body=search_body(db,("attention_dense_exact",));body["workload"]["head_dim"]=65
    hw=db.query(Hardware).first()
    hw.capabilities_json=json.dumps({"algorithm_search":{"attention_dense_exact":{"run_tile":[32],"run_backend":["native"]}}})
    result=aa.search(db,body)
    assert result["candidate_count"]>0
    assert all(x["contract"]["execution_config"]["tile"]==32 and x["contract"]["execution_config"]["backend"]=="native" and x["contract"]["execution_config"]["vector_width"]==1 for x in result["candidates"])


def test_treecode_conditional_pairs_and_low_rank(db):
    body=search_body(db,("attention_treecode_approx","attention_low_rank_approx"))
    result=aa.search(db,body)
    assert {x["contract"]["algorithm"] for x in result["candidates"]}==set(body["supported"])
    for x in result["candidates"]:
        cfg=x["contract"]["algorithm_config"]
        assert cfg["rank"]<64
        if "sink_tokens" in cfg: assert cfg["sink_tokens"]+cfg["recent_tokens"]<256


@pytest.mark.parametrize("key,value",[("query_tokens",2),("post_rope",False),("mask","native_causal_window"),("dtype","unknown"),("model_artifact_hash","bad")])
def test_workload_validation(db,key,value):
    body=search_body(db);body["workload"][key]=value
    with pytest.raises(ValueError): aa.search(db,body)


def test_explicit_capabilities_and_scope(db):
    body=search_body(db);del body["supported"]["attention_dense_exact"]["execution"]["tile"]
    with pytest.raises(ValueError,match="every axis"): aa.search(db,body)
    body=search_body(db)
    with pytest.raises(ValueError,match="scope"): aa.search(db,body,project_scope=99)
    del body["quality_policy"]["model"]
    with pytest.raises(ValueError): aa.search(db,body)


def test_prepare_recomputes_and_persists(db):
    body=search_body(db); result=aa.search(db,body)
    with pytest.raises(ValueError,match="absent"): aa.prepare(db,{"search":body,"candidate_digest":h("forged")})
    request={"search":body,"candidate_digest":result["candidates"][0]["candidate_digest"]}
    a=aa.prepare(db,request);db.commit()
    assert aa.prepare(db,request)==a
    assert db.query(AlgorithmCandidate).count()==1 and db.query(ModelFactoryOptimizationJob).count()==1
    assert aa.audit(db,a["project_id"],a["id"])["status"]=="awaiting_signed_validation"
    with pytest.raises(ValueError): aa.audit(db,99,a["id"])
    hw=db.get(Hardware,a["hardware_id"]);hw.driver_version="changed"
    with pytest.raises(ValueError,match="inventory changed"): aa.audit(db,a["project_id"],a["id"])


def test_cpu_attention_math():
    x={"q":[[1.,0.,0.],[0.,1.,0.]],"k":[[1.,0.,1.],[0.,2.,1.],[3.,0.,0.]],"v":[[1.,2.,0.],[3.,4.,5.],[0.,0.,9.]]}
    budget={"max_abs":1e-10,"max_relative_l2":1e-10}
    r=evaluate({"algorithm":"attention_online_exact","inputs":x,"parameters":{"block_size":1},"operator_budget":budget})
    assert r["operator_budget_status"]=="passed" and np.allclose(r["candidate_output"],r["exact_output"])
    sparse=evaluate({"algorithm":"attention_topk_approx","inputs":x,"parameters":{"top_k":1},"operator_budget":budget})
    assert sparse["operator_budget_status"]=="failed" and sparse["output"]==sparse["exact_output"]
    low=evaluate({"algorithm":"attention_low_rank_approx","inputs":x,"parameters":{"rank":1}})
    assert low["numeric_semantics"]==APPROX and not low["model_quality_validated"] and low["output"]==low["exact_output"]
    window=evaluate({"algorithm":"attention_window_exact","inputs":{**x,"window_size":1}})
    assert window["exact_output"]==[[0.,0.,9.],[0.,0.,9.]]


def test_cpu_matmul_and_treecode():
    inputs={"a":[[1.,2.],[3.,4.]],"b":[[2.,1.],[4.,3.]]}
    r=evaluate({"algorithm":"matmul_splitk_exact","inputs":inputs,"parameters":{"splits":2},"operator_budget":{"max_abs":0,"max_relative_l2":0}})
    assert r["candidate_output"]==[[10.,7.],[22.,15.]] and r["operator_budget_status"]=="passed"
    r=evaluate({"algorithm":"matmul_low_rank_approx","inputs":inputs,"parameters":{"rank":1}})
    assert r["candidate_output"]!=r["exact_output"] and not r["deployment_authorized"]
    r=evaluate({"algorithm":"attention_treecode_approx","inputs":{"q":[[1.]],"k":[[-1.],[1.],[0.]],"v":[[-1.],[1.],[0.]]},
        "parameters":{"sink_tokens":0,"recent_tokens":1,"tau0":1,"gamma":1}})
    assert r["tier_tokens"]["p0"]==2 and not r["model_quality_validated"]


@pytest.mark.parametrize("body",[
    {"algorithm":"attention_topk_approx","inputs":{"q":[[1]],"k":[[1]],"v":[[1]]},"parameters":{"top_k":1}},
    {"algorithm":"matmul_direct_exact","inputs":{"a":[[1,2]],"b":[[1,2]]}},
    {"algorithm":"matmul_direct_exact","inputs":{"a":[[float("nan")]],"b":[[1]]}},
    {"algorithm":"matmul_low_rank_approx","inputs":{"a":[[1,2]],"b":[[1,2],[3,4]]},"parameters":{"rank":2}},
])
def test_cpu_rejects_invalid_inputs(body):
    with pytest.raises(ValueError): evaluate(body)


def signed_fixture(db,tmp_path,monkeypatch,key="attention_topk_approx",mode="approximate_allowed"):
    """Synthetic test fixture only; actual production Worker must create device evidence."""
    from backend.app.services.hardware_jobs import canonical_hash, _worker_attest
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    private=Ed25519PrivateKey.generate()
    monkeypatch.setenv("HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64",base64.b64encode(private.private_bytes_raw()).decode())
    monkeypatch.setenv("HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64",base64.b64encode(private.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw)).decode())
    body=search_body(db,(key,),mode=mode)
    c=aa.search(db,body)["candidates"][0]
    persisted=aa.prepare(db,{"search":body,"candidate_digest":c["candidate_digest"]})
    row=db.get(AlgorithmCandidate,persisted["id"]);campaign=db.get(ModelFactoryOptimizationJob,row.campaign_id)
    contract=c["contract"];workload=contract["workload"]
    request={"model_factory_job_id":campaign.id,"workload":workload,"constraints":json.loads(campaign.constraints_json),**aa.dispatch_artifacts(contract)}
    job=HardwareExecutionJob(project_id=row.project_id,hardware_id=row.hardware_id,operation="optimize_inference",
         request_json=json.dumps(request),request_sha256=canonical_hash(request),status="running",worker_id="test-fixture")
    db.add(job);db.flush();campaign.hardware_job_id=job.id;campaign.status="queued";db.flush()
    artifacts=[]
    def artifact(name,data):
        file=tmp_path/name;file.write_bytes(data.encode());digest=hashlib.sha256(file.read_bytes()).hexdigest()
        artifacts.append({"path":name,"sha256":digest,"size_bytes":file.stat().st_size});return digest
    report={"schema":aa.REPORT_VERSION,"candidate_digest":row.digest,"candidate_binary_hash":artifact("binary","candidate binary"),
            "operator":{"cases":20,"max_abs":0.,"max_relative_l2":0.,"bitwise_equal":True,"raw_hash":artifact("operator","operator raw")},
            "system":{"cases":40,"slo_hit_rate":.99,"failure_rate":0.,"batch_regression":True,"concurrency_regression":True,"rollback_regression":True,"raw_hash":artifact("system","system raw")}}
    if contract["numeric_semantics"]==APPROX:
        report["model"]={"samples":64,"baseline_accuracy":.98,"candidate_accuracy":.97,"mean_kl":.001,
             "baseline_ppl":12.,"candidate_ppl":12.1,"top1_agreement":.99,"raw_hash":artifact("model","model raw")}
    artifact("manifest","operator_manifest_hash");artifact("engine","engine_config_hash")
    rh=artifact("report",aa.dump(report))
    result={"status":"completed","is_real_execution":True,"module_type":"inference_flow","workload_hash":canonical_hash(workload),
            "job_input_sha256":job.request_sha256,"request_sha256":job.request_sha256,
            "hardware_fingerprint":{"vendor":"NVIDIA","device_sku":"fixture device","sdk_version":"12.0","driver_version":"1.0"},
            "baseline_metrics":{"ttft_p95_ms":10.},"candidate_metrics":{"ttft_p95_ms":9.},
            "repetitions":5,"quality_gates":{"correctness":True,"slo":True},"candidate_key":row.digest,
            "candidate_config":{"algorithm":contract["algorithm_config"],"execution":contract["execution_config"]},
            "algorithm_validation_report":report,"algorithm_report_hash":rh,"evidence_artifact_hash":rh,"verified_artifacts":artifacts}
    resolved={k:{"sha256":workload[hfield]} for k,hfield in (("source_model_artifact_id","model_artifact_hash"),("evaluation_dataset_artifact_id","dataset_hash"),("reference_artifact_id","baseline_implementation_hash"))}
    return row,campaign,job,request,result,resolved,contract,_worker_attest


def test_signed_approximation_audit_requires_independent_model_quality(db,tmp_path,monkeypatch):
    row,campaign,job,request,result,resolved,contract,sign=signed_fixture(db,tmp_path,monkeypatch)
    gate=aa.worker_validate(db,campaign,job,request,result,resolved,tmp_path)
    assert gate["model_gate"]=="passed"
    result["validated_algorithm_evidence"]=gate
    result=sign(result,job);job.result_json=json.dumps(result);job.status="completed";campaign.status="evaluated";db.flush()
    out=aa.audit(db,row.project_id,row.id)
    assert out["status"]=="quality_gates_passed_research_only" and not out["promotion_authorized"]
    result["algorithm_validation_report"]["model"]["mean_kl"]=.9
    job.result_json=json.dumps(result);db.flush()
    with pytest.raises(ValueError,match="untrusted"): aa.audit(db,row.project_id,row.id)


@pytest.mark.parametrize("change",["missing_model","bad_model","bad_operator","bad_system","fake_raw","wrong_config","wrong_input","tamper_report_file","wrong_job"])
def test_worker_gate_rejects_partial_or_bad_evidence(db,tmp_path,monkeypatch,change):
    row,campaign,job,req,result,resolved,contract,_=signed_fixture(db,tmp_path,monkeypatch)
    report=result["algorithm_validation_report"]
    if change=="missing_model":del report["model"]
    elif change=="bad_model":report["model"]["mean_kl"]=.5
    elif change=="bad_operator":report["operator"]["max_abs"]=.5
    elif change=="bad_system":report["system"]["batch_regression"]=False
    elif change=="fake_raw":report["model"]["raw_hash"]=report["operator"]["raw_hash"]
    elif change=="wrong_config":result["candidate_config"]["execution"]["tile"]=999
    elif change=="wrong_input":resolved["source_model_artifact_id"]["sha256"]=h("wrong")
    elif change=="tamper_report_file":(tmp_path/"report").write_text("{}")
    elif change=="wrong_job":campaign.hardware_job_id=None
    with pytest.raises(ValueError): aa.worker_validate(db,campaign,job,req,result,resolved,tmp_path)


def test_bitwise_gate(db,tmp_path,monkeypatch):
    row,campaign,job,req,result,resolved,contract,_=signed_fixture(db,tmp_path,monkeypatch,key="attention_online_exact",mode="bitwise")
    assert aa.worker_validate(db,campaign,job,req,result,resolved,tmp_path)["model_gate"]=="not_required_by_equivalence_policy"
    result["algorithm_validation_report"]["operator"]["bitwise_equal"]=False
    with pytest.raises(ValueError,match="bitwise"): aa.worker_validate(db,campaign,job,req,result,resolved,tmp_path)


def test_migration_from_previous(tmp_path,monkeypatch):
    from backend.app import db_migrations as migrations
    engine=create_engine(f"sqlite:///{tmp_path/'previous.db'}")
    Base.metadata.create_all(engine,tables=[t for t in Base.metadata.sorted_tables if t.name!="algorithm_candidates"])
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE schema_migrations (revision VARCHAR(128) PRIMARY KEY,checksum VARCHAR(64),applied_at TIMESTAMP)"))
        for r,c in [(migrations.REVISION,migrations.REVISION_CHECKSUM),(migrations.RSI_REVISION,migrations.RSI_CHECKSUM),(migrations.EXECUTION_ATOM_REVISION,migrations.EXECUTION_ATOM_CHECKSUM)]:
            conn.execute(text("INSERT INTO schema_migrations VALUES (:r,:c,CURRENT_TIMESTAMP)"),{"r":r,"c":c})
    monkeypatch.setattr(migrations,"engine",engine)
    with pytest.raises(RuntimeError,match="Algorithm"): migrations.assert_current()
    assert migrations.upgrade()["schema_version"]==migrations.SCHEMA_VERSION
    assert migrations.assert_current()["revision"]==migrations.FAILURE_REVISION
    assert "algorithm_candidates" in inspect(engine).get_table_names()
    assert migrations.upgrade()["status"]=="upgraded"
    engine.dispose()


def test_api_mcp_reference_and_catalog(monkeypatch):
    from app import main
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main,"_persist_audit_event",lambda *a:None)
    with TestClient(main.app) as client:
        r=client.get("/api/model-intelligence/algorithms")
        assert r.status_code==200 and r.json()["total"]==11
        args={"algorithm":"matmul_direct_exact","inputs":{"a":[[2]],"b":[[3]]}}
        r=client.post("/api/model-intelligence/algorithms/reference",json=args)
        assert r.status_code==200 and r.json()["output"]==[[6.]]
        assert client.post("/api/model-intelligence/algorithms/reference",json={"algorithm":"unknown"}).status_code==422
        names={t["name"] for t in client.get("/api/agent/mcp/tools").json()["tools"]}
        assert {"hforge_algorithm_atoms","hforge_algorithm_reference"}<=names
        r=client.post("/api/agent/mcp/tools/call",json={"name":"hforge_algorithm_atoms","arguments":{"action":"catalog"}})
        assert r.status_code==200 and r.json()["result"]["structuredContent"]["total"]==11


def test_registered_binding_cannot_be_stripped(db):
    body=search_body(db)
    digest=aa.search(db,body)["candidates"][0]["candidate_digest"]
    row=aa.prepare(db,{"search":body,"candidate_digest":digest})
    campaign=db.get(ModelFactoryOptimizationJob,row["campaign_id"])
    campaign.constraints_json="{}"
    db.flush()
    with pytest.raises(ValueError,match="intact binding"):
        aa.bound_campaign(db,campaign)
    with pytest.raises(ValueError,match="intact binding"):
        aa.audit(db,row["project_id"],row["id"])


def test_generic_optimizer_cannot_accept_unsigned_algorithm_gate(db,tmp_path,monkeypatch):
    from backend.app.services.model_factory_optimizer import validate_trial_result
    row,campaign,job,req,result,resolved,contract,_=signed_fixture(db,tmp_path,monkeypatch)
    gate=aa.worker_validate(db,campaign,job,req,result,resolved,tmp_path)
    with pytest.raises(ValueError,match="algorithm-specific"):
        validate_trial_result(campaign,result)
    result["validated_algorithm_evidence"]=gate
    validate_trial_result(campaign,result)


def test_api_joint_candidate_approval_and_scope(tmp_path,monkeypatch):
    from app import main, db as app_db
    from app.models import Project as P, Hardware as H, AlgorithmCandidate as C, HardwareExecutionJob as J
    from app.services.model_intelligence import seed_model_intelligence_catalog
    from sqlalchemy.orm import sessionmaker
    from fastapi.testclient import TestClient
    engine=create_engine(f"sqlite:///{tmp_path/'joint-api.db'}")
    app_db.Base.metadata.create_all(engine)
    sessions=sessionmaker(bind=engine)
    monkeypatch.setattr(main,"initialize_application",lambda:None)
    monkeypatch.setattr(main,"_persist_audit_event",lambda *a:None)
    monkeypatch.setattr(app_db,"SessionLocal",sessions)
    with sessions() as s:
        seed_model_intelligence_catalog(s)
        hw=H(name="API fixture device",vendor="NVIDIA",architecture="fixture",sdk_version="12.0",driver_version="1.0",memory_gb=16,is_demo=False,status="online")
        s.add(hw);s.flush()
        p=P(name="API fixture",target_hardware_id=hw.id);s.add(p);s.flush()
        pid,hid=p.id,hw.id
        s.commit()
    key="attention_topk_approx";a=aa._catalog()[key]
    body={"project_id":pid,"hardware_id":hid,"model_atom":"gqa","workload":work(),"numeric_mode":"approximate_allowed",
          "quality_policy":policy(),"limit":2,"supported":{key:{"algorithm":a["algorithm_axes"],"execution":a["execution_axes"]}}}
    base="/api/model-intelligence/algorithms"
    with TestClient(main.app) as client:
        r=client.post(base+"/search",json=body)
        assert r.status_code==200,r.text
        chosen=r.json()["candidates"][0]
        req={"search":body,"candidate_digest":chosen["candidate_digest"]}
        r=client.post(base+"/prepare",json=req)
        assert r.status_code==200,r.text
        candidate=r.json()
        assert client.post(base+"/prepare",json=req).json()==candidate
        assert client.get(base+f"/candidates/{candidate['id']}/audit",params={"project_id":pid+999}).status_code==422
        url=f"/api/model-factory/optimization/jobs/{candidate['campaign_id']}/dispatch"
        assert client.post(url,json={"approved":False,"approval_note":"test"}).status_code==409
        r=client.post(url,json={"approved":True,"approval_note":"test"})
        assert r.status_code==202,r.text
        assert client.post(url,json={"approved":True,"approval_note":"test"}).status_code==409
        audit=client.get(base+f"/candidates/{candidate['id']}/audit",params={"project_id":pid})
        assert audit.status_code==200 and audit.json()["hardware_job_status"]=="queued"
        mcp="/api/agent/mcp/tools/call"
        m={"name":"hforge_algorithm_atoms","project_id":pid,"arguments":{"action":"history"}}
        assert client.post(mcp,json=m).json()["result"]["structuredContent"]["candidates"][0]["id"]==candidate["id"]
        m["arguments"]["project_id"]=pid+999
        assert client.post(mcp,json=m).status_code==422
    with sessions() as s:
        assert s.query(C).count()==s.query(J).count()==1
        request=json.loads(s.query(J).one().request_json)
        assert request["source_model_artifact_id"]==body["workload"]["artifact_refs"]["source_model_artifact_id"]
        assert request["source_model_hash"]==body["workload"]["model_artifact_hash"]
        assert request["constraints"]["algorithm_candidate_digest"]==chosen["candidate_digest"]
    engine.dispose()
