import json
import hashlib
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.db import Base
from app.models import Project, Hardware, Kernel, KernelRSIEpisode, KernelRSITrial, ExecutionAtomEvidence
from app.services import execution_atoms as ea
from app.agent_kernel.pipeline_composer import compose_pipeline
from app.security.auth import Principal, authorize


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


def tensor(shape):
    return {"shape": shape, "dtype": "fp16", "layout": "contiguous"}


def node(id="m", op="MatMul", **extras):
    return {"id": id, "domain": "ai.onnx", "op_type": op, "opset_version": 21,
            "shape": [2, 4], "dtype": "fp16", "inputs": [tensor([2, 3]), tensor([3, 4])],
            "outputs": [tensor([2, 4])], "attributes": {},
            "precision_constraints": {"numeric_contract": "numerical_equivalent"}, **extras}


def seed(db):
    h = Hardware(name="test", vendor="test", is_demo=False)
    db.add(h); db.flush()
    p = Project(name="project", target_hardware_id=h.id)
    k = Kernel(name="source asset", operator="MatMul", source_code="fixture source", correctness="passed")
    stub = Kernel(name="registry stub", operator="MatMul", source_code="")
    db.add_all([p, k, stub]); db.commit()
    return p, h, k


def test_unknown_model_real_graph_and_candidate_not_promotion(db):
    p, h, k = seed(db)
    graph = {"nodes": [node("a"), node("b", domain="custom.model", op="MatMul"),
                       node("c", "TopK")], "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "c"}]}
    r = ea.plan(db, {"model_id": "unseen-model", "graph_document": graph, "project_id": p.id})
    assert r["coverage"] == {"total_nodes": 3, "mapped_nodes": 2, "unmapped_nodes": 1, "ratio": 2/3}
    assert r["status"] == "partial_mapping" and r["unmatched"][0]["node_id"] == "b"
    assert len(r["edges"]) == 2
    g = r["execution_groups"][0]
    assert g["tensor_contract_complete"] and g["kernel_candidates"][0]["kernel_id"] == k.id
    assert len(g["kernel_candidates"]) == 1 and not g["historical_evidence"]
    assert not r["execution_authorized"] and not r["runtime_compatibility_verified"]


def test_metadata_not_graph_and_exact_contract_identity(db):
    a = ea.plan(db, {"model_config":{"model_type":"unseen"}})
    assert a["coverage"]["ratio"] is None and a["status"] == "metadata_only"
    b = ea.plan(db, {"graph_document":{"nodes":[node("a"), node("b"), node("c", attributes={"transpose": True})]}})
    assert len(b["execution_groups"]) == 2
    assert b["execution_groups"][0]["node_count"] == 2
    dyn = ea.plan(db, {"graph_document":{"nodes":[node(dynamic=True)]}})
    assert not dyn["execution_groups"][0]["tensor_contract_complete"]


@pytest.mark.parametrize("graph", [
    {"nodes":[node(dtype="???")]},
    {"nodes":[node(dynamic="false")]},
    {"nodes":[node(shape=[True])]},
    {"nodes":[node("a"),node("a")]},
    {"nodes":[node("a"),node("b")],"edges":[{"source":"a","target":"b"},{"source":"b","target":"a"}]},
    {"nodes":[node(attributes=[]) ]},
])
def test_invalid_graphs_fail_closed(db, graph):
    with pytest.raises(ValueError):
        ea.plan(db, {"graph_document":graph})


def test_project_and_hardware_scope(db):
    p, h, _ = seed(db)
    other = Hardware(name="other", vendor="other", is_demo=False)
    db.add(other); db.commit()
    with pytest.raises(ValueError,match="project scope"):
        ea.plan(db, {"project_id": p.id+1}, project_scope=p.id)
    with pytest.raises(ValueError,match="project target"):
        ea.plan(db, {"project_id":p.id, "hardware_id":other.id})


def custom_proposal():
    return {"key":"new_state_op","domain":"custom.model","op_type":"UnseenState","name":"New state operator",
            "category":"state","source":"source revision fixture","implementation_patterns":["segmented state scan"],
            "tuning_axes":["chunk"],"correctness_checks":["state equality"],"kernel_operator_labels":["UnseenState"]}


def test_candidate_review_idempotent_persistent_and_retire(db):
    data = custom_proposal()
    p = ea.propose(db, data); db.commit()
    assert ea.propose(db, data)["duplicate"]
    assert not ea.catalogue(db, "new_state_op")["profiles"]
    with pytest.raises(ValueError):
        ea.propose(db, {**data,"key":"duplicate"})
    graph = {"nodes":[node(op="UnseenState",domain="custom.model")]}
    assert ea.plan(db, {"graph_document":graph})["coverage"]["mapped_nodes"] == 0
    ea.review(db,p["proposal_id"],"approve","verified source review","admin");db.commit()
    with Session(db.bind) as second:
        assert ea.plan(second, {"graph_document":graph})["coverage"]["mapped_nodes"] == 1
    ea.review(db,p["proposal_id"],"retire","superseded","admin");db.commit()
    assert ea.plan(db, {"graph_document":graph})["coverage"]["mapped_nodes"] == 0
    with pytest.raises(ValueError):
        ea.review(db,p["proposal_id"],"approve","invalid","admin")


def test_builtin_selector_cannot_be_shadowed(db):
    with pytest.raises(ValueError):
        ea.propose(db,{**custom_proposal(),"domain":"ai.onnx","op_type":"MatMul"})


def test_model_atom_conceptual_not_semantic_match(db):
    result=ea.model_associations(db, ["mla","csa","hca","mhc"])
    assert all(x["requires_graph_verification"] for x in result)
    assert {"mla","csa","hca","mhc"} == {x["model_atom"] for x in result}
    assert ea.plan(db,{"model_config":{"model_type":"mla"}})["execution_groups"] == []


def test_pipeline_integration(db):
    p,h,k=seed(db)
    for pipeline in ("inference_optimization","heterogeneous_migration"):
        r=compose_pipeline(pipeline,[],{"graph_document":{"nodes":[node()]}},db=db,project_scope=p.id)
        assert r["execution_atom_plan"]["coverage"]["mapped_nodes"] == 1
        assert next(n for n in r["nodes"] if n["id"]=="kernel")["execution_atom_input"]["status"] == "pattern_mapping_complete"
        assert r["composition_status"] == "needs_capability_binding"


def test_reject_forged_accepted_trial_and_wrong_workload(db):
    p,h,k=seed(db)
    contract=ea.normalize_contract(node())
    ep=KernelRSIEpisode(project_id=p.id,hardware_id=h.id,budget=1,contract_json=json.dumps({
        "workload_hash":ea.digest(contract),"numeric_contract":"numerical_equivalent","kernel_key":k.operator,
        "reference_hash":"a"*64,"test_manifest_hash":"b"*64}))
    db.add(ep);db.flush()
    t=KernelRSITrial(episode_id=ep.id,ordinal=1,fingerprint="c"*64,hypothesis_json="{}",status="accepted",
                     jobs_json="{}",report_json='{"optimization_accepted":true}')
    db.add(t);db.commit()
    with pytest.raises(ValueError,match="signed chain"):
        ea.learn(db,{"contract":contract,"kernel_id":k.id,"trial_id":t.id})
    assert db.query(ExecutionAtomEvidence).count()==0
    with pytest.raises(ValueError):
        ea.learn(db,{"contract":{**contract,"dynamic":True},"kernel_id":k.id,"trial_id":t.id})


def test_positive_history_control_flow_and_invalidation(db,monkeypatch):
    # Unit test of the integration boundary. The signed Worker verifier is stubbed
    # here, not real GPU evidence; the negative test runs the real audit.
    p,h,k=seed(db)
    contract=ea.normalize_contract(node()); workload=ea.digest(contract)
    c={"workload_hash":workload,"numeric_contract":"numerical_equivalent","kernel_key":k.operator,
       "reference_hash":"a"*64,"test_manifest_hash":"b"*64}
    ep=KernelRSIEpisode(project_id=p.id,hardware_id=h.id,budget=1,contract_json=json.dumps(c));db.add(ep);db.flush()
    jobs={"compile_kernel":1,"run_kernel":2,"capture_profile":3,"autotune_kernel":4,"benchmark_kernel":5}
    t=KernelRSITrial(episode_id=ep.id,ordinal=1,fingerprint="c"*64,hypothesis_json="{}",status="accepted",jobs_json=json.dumps(jobs));db.add(t);db.commit()
    monkeypatch.setattr(ea,"audit_kernel_evidence",lambda *args:{"optimization_accepted":True})
    monkeypatch.setattr(ea,"signed_result",lambda db,j,p,h,op:{"source_hash":hashlib.sha256(b"fixture source").hexdigest(),**c,
        "hardware_fingerprint":{"fixture":"test only"},"executed_artifact_hash":"e"*64})
    bound=ea.learn(db,{"contract":contract,"kernel_id":k.id,"trial_id":t.id});db.commit()
    assert ea.learn(db,{"contract":contract,"kernel_id":k.id,"trial_id":t.id})["duplicate"]
    request={"project_id":p.id,"graph_document":{"nodes":[node()],"control_flow":[{"kind":"branch"}]}}
    r=ea.plan(db,request)
    assert r["status"]=="partial_mapping" and r["execution_groups"][0]["historical_evidence"][0]["evidence_id"]==bound["evidence_id"]
    assert not r["execution_authorized"]
    k.source_code="changed";db.commit()
    assert not ea.plan(db,request)["execution_groups"][0]["historical_evidence"]


def test_admin_gate():
    path="/api/model-intelligence/execution-atoms/proposals/1/review"
    assert not authorize(Principal("operator","op","x"),"POST",path)
    assert authorize(Principal("admin","admin","x"),"POST",path)
    assert not authorize(Principal("operator","op","x"),"POST","/api/model-intelligence/execution-atoms/evidence")


def test_aten_matches_only_exact_overload_and_source_retrieval(db):
    p,h,k=seed(db)
    graph={"nodes":[node("a",domain="aten",op="mm.default"),node("b",domain="aten",op="mm.unknown")]}
    r=ea.plan(db,{"graph_document":graph})
    assert r["coverage"]["mapped_nodes"]==1
    asset=r["execution_groups"][0]["kernel_candidates"][0]
    assert ea.get_source_candidate(db,asset["kernel_id"],asset["source_hash"])["source_code"]=="fixture source"
    with pytest.raises(ValueError):
        ea.get_source_candidate(db,k.id,"0"*64)


def test_migration_upgrade_from_previous_and_idempotency(tmp_path, monkeypatch):
    from app import db_migrations as migrations
    from sqlalchemy import inspect, text
    engine=create_engine(f"sqlite:///{tmp_path/'upgrade.db'}")
    # Construct the pre-v1.0.14 schema (all previous tables except the new module).
    tables=[t for t in Base.metadata.sorted_tables if t.name not in {"execution_atom_proposals","execution_atom_evidence"}]
    Base.metadata.create_all(engine,tables=tables)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE schema_migrations (revision VARCHAR(128) PRIMARY KEY, checksum VARCHAR(64) NOT NULL, applied_at TIMESTAMP NOT NULL)"))
        for rev,checksum in [(migrations.REVISION,migrations.REVISION_CHECKSUM),(migrations.RSI_REVISION,migrations.RSI_CHECKSUM)]:
            conn.execute(text("INSERT INTO schema_migrations VALUES (:rev,:checksum,CURRENT_TIMESTAMP)"),{"rev":rev,"checksum":checksum})
        conn.execute(text("INSERT INTO projects (name,model_name,description,source_path,source_hash,source_manifest_json,model_profile_json,source_type,reference_hardware,status,created_at,updated_at) VALUES ('preserved','model','','','','{}','{}','none','NVIDIA','created',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"))
    monkeypatch.setattr(migrations,"engine",engine)
    with pytest.raises(RuntimeError):
        migrations.assert_current()
    assert migrations.upgrade()["schema_version"]==migrations.SCHEMA_VERSION
    assert migrations.upgrade()["status"]=="upgraded"
    assert migrations.assert_current()["revision"]==migrations.EVOLUTION_REVISION
    assert {"execution_atom_proposals","execution_atom_evidence"}.issubset(inspect(engine).get_table_names())
    with engine.connect() as conn:
        assert conn.execute(text("SELECT name FROM projects")).scalar_one()=="preserved"
    engine.dispose()


def test_api_and_mcp_read_only_surface(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import main, db as db_module
    from app.db import get_db
    from sqlalchemy.orm import sessionmaker
    engine=create_engine(f"sqlite:///{tmp_path/'api.db'}", connect_args={"check_same_thread":False})
    Base.metadata.create_all(engine)
    factory=sessionmaker(bind=engine)
    def dependency():
        with factory() as session:
            yield session
    monkeypatch.setattr(db_module,"SessionLocal",factory)
    monkeypatch.setattr(main,"SessionLocal",factory)
    main.app.dependency_overrides[get_db]=dependency
    try:
        client=TestClient(main.app)
        try:
            names={x["name"] for x in client.get("/api/agent/mcp/tools").json()["tools"]}
            assert {"hforge_list_atom_patterns","hforge_plan_atom_patterns","hforge_get_kernel_source_candidate"} <= names
            assert all("exec" not in x and "shell" not in x for x in names)
            assert client.get("/api/model-intelligence/execution-atoms").json()["total"]>=21
            payload={"graph_document":{"nodes":[node()]}}
            r=client.post("/api/model-intelligence/execution-plan",json=payload)
            assert r.status_code==200 and r.json()["coverage"]["mapped_nodes"]==1
            r=client.post("/api/agent/mcp/tools/call",json={"name":"hforge_plan_atom_patterns","arguments":payload})
            assert r.status_code==200 and r.json()["result"]["structuredContent"]["coverage"]["mapped_nodes"]==1
            assert client.post("/api/model-intelligence/execution-plan",json={"graph_document":{"nodes":[node(dtype="bad")]}}).status_code==422
        finally:
            client.close()
    finally:
        main.app.dependency_overrides.pop(get_db,None)
        engine.dispose()


def test_reviewed_alias_reuses_canonical_pattern(db):
    data={"key":"my_matmul_alias","name":"Custom matmul", "domain":"vendor.custom","op_type":"Matmul",
          "source":"reviewed schema fixture","alias_for":"dense_matmul"}
    p=ea.propose(db,data);db.commit()
    req={"graph_document":{"nodes":[node(domain="vendor.custom",op="Matmul")]}}
    assert ea.plan(db,req)["coverage"]["mapped_nodes"]==0
    ea.review(db,p["proposal_id"],"approve","schema verified","admin");db.commit()
    result=ea.plan(db,req)
    assert result["execution_groups"][0]["execution_atom"]=="dense_matmul"
    assert not any(x["key"]=="my_matmul_alias" for x in ea.catalogue(db)["profiles"])
    ea.review(db,p["proposal_id"],"retire","obsolete","admin");db.commit()
    assert ea.plan(db,req)["coverage"]["mapped_nodes"]==0


def test_rsi_opt_in_binding(db, monkeypatch):
    from app.services import kernel_rsi
    p,h,k=seed(db)
    contract=ea.normalize_contract(node());workload=ea.digest(contract)
    body={"project_id":p.id,"hardware_id":h.id,"kernel_key":k.operator,"reference_hash":"a"*64,
          "test_manifest_hash":"b"*64,"workload_hash":workload,
          "execution_atom_binding":{"contract":contract,"kernel_id":k.id}}
    episode=kernel_rsi.create_episode(db,body)
    assert json.loads(episode.contract_json)["execution_atom_binding"]["source_hash"]==hashlib.sha256(b"fixture source").hexdigest()
    with pytest.raises(ValueError):
        kernel_rsi.create_episode(db,{**body,"workload_hash":"0"*64})
    # Unit-level verification of automatic linkage at the acceptance boundary.
    t=KernelRSITrial(episode_id=episode.id,ordinal=1,fingerprint="d"*64,hypothesis_json="{}",status="running")
    db.add(t);db.commit()
    monkeypatch.setattr(kernel_rsi,"audit_kernel_evidence",lambda *args:{"optimization_accepted":True})
    called=[]
    monkeypatch.setattr(ea,"learn",lambda db,b:(called.append(b) or {"evidence_id":7,"execution_authorized":False}))
    report=kernel_rsi.evaluate(db,episode,t)
    assert t.status=="accepted" and report["execution_atom_learning"]["evidence_id"]==7 and called[0]["trial_id"]==t.id
