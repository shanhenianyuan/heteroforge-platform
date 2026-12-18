"""Treecode math, resource bounds, integration and fail-closed contracts."""
import math
import numpy as np
import pytest
from backend.app.services.treecode_attention import evaluate, _moments, _SLOT, ReferenceBusy
from backend.app.services.treecode_catalog import TREECODE_SEARCH

def payload(q=None, k=None, v=None, **params):
    return {"q": [[1.]] if q is None else q,
            "k": [[-1.],[1.],[0.]] if k is None else k,
            "v": [[-1.],[1.],[0.]] if v is None else v,
            "parameters":{"sink_tokens":0,"recent_tokens":1,"tau0":1.,"gamma":1.,
                          "microleaf_sweep_fraction":0.,**params}}

def test_all_exact_default_and_stability():
    req={"q":[[1e6]],"k":[[-1e6],[1e6]],"v":[[-2.],[3.]]}
    res=evaluate(req)
    assert res["tier_tokens"]["tier0"]==2 and res["output"]==[[3.]]
    assert res["quality_status"]=="not_requested" and not res["gpu_verified"]

def test_p0_multiplicity_and_budget_fallback():
    req=payload()
    r=evaluate(req)
    assert r["tier_tokens"]=={"tier0":1,"p2p":0,"p2":0,"p0":2}
    assert r["candidate_output"]==[[0.]]
    expected=(math.exp(1)-math.exp(-1))/(math.exp(1)+math.exp(-1)+1)
    assert r["output"][0][0]==pytest.approx(expected)
    r=evaluate({**req,"quality_budget":{"max_abs":0.01,"max_relative_l2":0.01}})
    assert r["quality_status"]=="failed" and r["output_kind"]=="exact_reference"
    r=evaluate({**req,"quality_budget":{"max_abs":2.,"max_relative_l2":2.}})
    assert r["quality_status"]=="passed" and r["output_kind"]=="approximate_reference"
    assert not r["execution_authorized"] and not r["deployment_authorized"]

def test_p2_math_and_svd():
    req=payload(gamma=.25)
    r=evaluate(req)
    assert r["tier_tokens"]["p2"]==2
    assert r["candidate_output"][0][0]==pytest.approx(2*math.exp(.5)/(2*math.exp(.5)+1))
    mu,vbar,u,lam,w=_moments(np.array([[-1.,0.],[1.,0.]]),np.array([[-2.,0.],[2.,0.]]),4)
    assert np.allclose(mu,[0.,0.]) and np.allclose(lam,[1.])
    assert np.allclose(u@np.diag(lam)@u.T,[[1,0],[0,0]])
    assert np.allclose(w@u.T,[[2,0],[0,0]])

def test_group_union_and_read_estimate():
    req=payload(q=[[1.],[-1.]],k=[[10.],[10.],[-10.],[-10.],[0.]],
                v=[[1.],[2.],[3.],[4.],[5.]],tau0=.75,leaf_capacity=2)
    r=evaluate(req)
    assert [x["tier"] for x in r["leaves"]]==["p2p","p2p"]
    assert np.allclose(r["candidate_output"],r["exact_output"])
    assert r["read_vector_estimate"]["ratio"]>1 # overhead included
    assert r["read_vector_estimate"]["raw_kv_retained"]

def test_identical_key_p0_exact_even_with_value_variation():
    req=payload(k=[[1.],[1.],[0.]],v=[[3.],[5.],[1.]])
    r=evaluate(req)
    assert np.allclose(r["candidate_output"],r["exact_output"])

def test_partition_conservation_and_microleaf_sweep():
    req=payload(k=[[float(i)] for i in range(31)],v=[[float(i)] for i in range(31)],microleaf_sweep_fraction=.04)
    r=evaluate({**req,"leaves":[[0],list(range(1,30))]})
    assert r["microleaf_swept_tokens"]==1 and r["tier0_indices"]==[0,30]
    covered=r["tier0_indices"]+[idx for leaf in r["leaves"] for idx in leaf["indices"]]
    assert sorted(covered)==list(range(31))

def test_metric_partition_and_causality():
    req=payload(k=[[0.],[10.],[.1],[10.1],[0.]],v=[[0.]]*5,cluster_radius=.2)
    r=evaluate({**req,"prefill_queries":[[[1.],[1.]]]})
    assert r["partition_method"]=="query_weighted_greedy_reference"
    assert [x["indices"] for x in r["leaves"]]==[[0,2],[1,3]]
    assert r["tier0_indices"]==[4]
    with pytest.raises(ValueError): evaluate(req)

@pytest.mark.parametrize("changes",[
    {"q":[[float("nan")]]}, {"q":[[True]]}, {"k":[[0.]]*1025},
    {"v":[[0.]]}, {"leaves":[[0],[0]]}, {"leaves":[[0]]}, {"leaves":[[0,2]]},
    {"quality_budget":{"max_abs":1}}, {"quality_budget":{"max_abs":-1,"max_relative_l2":1}},
    {"parameters":{"rank":9}}, {"parameters":{"recent_tokens":0}}, {"extra":42},
    {"q":[[1e7]]}, {"q":[[1.]*129]},
])
def test_reject_malformed(changes):
    with pytest.raises(ValueError): evaluate({**payload(),**changes})

def test_reference_concurrency_gate():
    assert _SLOT.acquire(blocking=False)
    try:
        with pytest.raises(ReferenceBusy): evaluate(payload())
    finally:
        _SLOT.release()
    assert evaluate(payload())["status"]=="cpu_reference_only"

def test_catalog_graph_and_no_native_inference():
    from backend.app.db import Base
    from backend.app.services.model_intelligence import seed_model_intelligence_catalog, get_atom, _extract_atoms, model_graph
    from backend.app.services.execution_atoms import catalogue, propose
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    engine=create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        seed_model_intelligence_catalog(db)
        assert seed_model_intelligence_catalog(db)["atoms"]==0
        atom=get_atom(db,"treecode_attention")
        assert atom["profile"]["model_lineage"]==[] and len(atom["execution_atom_associations"])==5
        assert atom["profile"]["performance_profile"]["status"]=="not_measured"
        assert "treecode_attention" not in _extract_atoms({"model_type":"qwen2","num_key_value_heads":4,"num_attention_heads":28})[0]
        assert "treecode_attention" in _extract_atoms({"attention_type":"treecode_attention"})[0]
        graph=model_graph(db,limit=1000)
        assert any(e["source"]=="atom:treecode_attention" and e["relation"]=="described_in" for e in graph["edges"])
        assert not any(e["target"]=="atom:treecode_attention" and e["relation"]=="uses_atom" for e in graph["edges"])
        rows=catalogue(db,model_atom="treecode_attention")["profiles"]
        assert len(rows)==5 and all(not x["selectors"] and not x["kernel_operator_labels"] for x in rows)
        with pytest.raises(ValueError):
            propose(db,{"key":"bad_alias","domain":"vendor.example","op_type":"Treecode","alias_for":"treecode_m2p"})
    engine.dispose()

def test_search_parameters_bounded_and_generic_learning_blocked():
    from backend.app.services.inference_search_space import execute_action, generate, SEED
    from backend.app.db import Base
    from backend.app.models import Project
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    assert SEED["treecode_attention"]==TREECODE_SEARCH
    _, rows=generate(TREECODE_SEARCH,TREECODE_SEARCH,8,42)
    for row in rows:
        evaluate({**payload(),"parameters":row["config"]})
    engine=create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        p=Project(name="reference-test");db.add(p);db.flush()
        with pytest.raises(ValueError,match="outside reference contract"):
            execute_action(db,{"action":"extend","project_id":p.id,"object":"treecode_attention","domain":{"rank":[99]}})
        with pytest.raises(ValueError,match="unsupported Treecode"):
            execute_action(db,{"action":"extend","project_id":p.id,"object":"treecode_attention","domain":{"backend":["arbitrary"]}})
        with pytest.raises(ValueError,match="approximation-specific"):
            execute_action(db,{"action":"learn","project_id":p.id,"object":"treecode_attention"})
    engine.dispose()

def test_rest_mcp_surface(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    monkeypatch.setattr(main,"_persist_audit_event",lambda *args:None)
    with TestClient(main.app) as client:
        endpoint="/api/model-intelligence/treecode-attention/reference"
        r=client.post(endpoint,json=payload())
        assert r.status_code==200 and r.json()["tier_tokens"]["p0"]==2
        assert client.post(endpoint,json={"q":[[0.]]}).status_code==422
        assert client.post(endpoint,content=b" "* (8*1024*1024+1)).status_code==413
        names={t["name"] for t in client.get("/api/agent/mcp/tools").json()["tools"]}
        assert "hforge_treecode_reference" in names
        r=client.post("/api/agent/mcp/tools/call",json={"name":"hforge_treecode_reference","arguments":payload()})
        assert r.status_code==200 and r.json()["result"]["structuredContent"]["status"]=="cpu_reference_only"
