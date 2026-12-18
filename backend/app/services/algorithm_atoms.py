"""Three-layer algorithm catalog, constrained joint search and evidence binding.

Search is purely advisory. A selected candidate can be persisted and bound to
an ordinary approval-gated Model Factory hardware campaign. Neither the CPU
reference nor any signed report authorizes deployment.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from sqlalchemy.exc import IntegrityError

from ..models import AlgorithmCandidate, Hardware, Project, ModelAtomProfile, ModelFactoryOptimizationJob, HardwareExecutionJob
from .algorithm_catalog import CATALOG_VERSION, EXACT, APPROX, builtin_algorithms, PATTERN_OPTIONS
from .execution_atoms import definitions, digest, dump, positive_id
from .inference_search_space import generate, validate_domain

MODES = {"bitwise", "numerical_equivalent", "approximate_allowed"}
HASH_FIELDS = ("model_artifact_hash", "dataset_hash", "operator_manifest_hash",
               "baseline_implementation_hash", "engine_config_hash")
DTYPE_BYTES = {"fp64":8, "fp32":4, "fp16":2, "bf16":2}
REPORT_VERSION = "heteroforge.algorithm-validation/v1"
MAX_CANDIDATES = 128
MAX_SEARCH_BYTES = 128 * 1024


def _obj(value, required=(), optional=(), name="object"):
    if not isinstance(value, dict) or set(required) - set(value) or set(value) - set(required) - set(optional):
        raise ValueError(f"invalid {name} fields")
    return value


def _number(value, low, high, name):
    if type(value) not in (int,float) or not low <= value <= high:
        raise ValueError(f"invalid {name}")
    return float(value)


def _int(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {name}")
    return value


def _hash(value, name):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"{name} requires lowercase SHA256")
    return value


def _catalog():
    rows = builtin_algorithms()
    for item in rows:
        item["definition_digest"] = digest(item)
    return {x["key"]: x for x in rows}


def model_algorithms(atom_key):
    return [{"model_atom": atom_key, "algorithm_atom": a["key"],
             "relation": "legacy_algorithm_reference" if atom_key=="treecode_attention" else "candidate_calculation_method",
             "numeric_semantics": a["numeric_semantics"], "definition_digest":a["definition_digest"],
             "requires_semantic_verification": True} for a in _catalog().values() if atom_key in a["model_atoms"]]


def catalogue(query="", model_atom=""):
    if not isinstance(query,str) or len(query)>160 or not isinstance(model_atom,str) or len(model_atom)>120:
        raise ValueError("invalid algorithm filter")
    rows = [x for x in _catalog().values() if (not model_atom or model_atom in x["model_atoms"])
            and (not query or query.casefold() in dump(x).casefold())]
    return {"catalog_version":CATALOG_VERSION,"total":len(rows),"profiles":rows,
            "execution_authorized":False,"deployment_authorized":False}


def pattern_options(pattern):
    rows = _catalog()
    return [{"algorithm_atom":key, "numeric_semantics":rows[key]["numeric_semantics"],
             "definition_digest":rows[key]["definition_digest"],
             "status":"requires_explicit_workload_contract"} for key in PATTERN_OPTIONS.get(pattern, [])]


def graph_links(db, atom_keys, nodes, links, limit):
    rows = _catalog()
    patterns = {r["key"]:r for r in definitions(db)}
    for atom in atom_keys:
        for edge in model_algorithms(atom):
            if len(links)>=limit: return
            key = edge["algorithm_atom"]
            aid = "algorithm_atom:"+key
            nodes.setdefault(aid, {"id":aid,"type":"algorithm_atom","key":key,"label":rows[key]["name"]})
            links.append({"source":"atom:"+atom,"target":aid,"relation":edge["relation"],"confidence":None,"evidence":edge})
            for pat in rows[key]["execution_atoms"]:
                eid = "execution_atom:"+pat
                if any(e["source"]==aid and e["target"]==eid for e in links): continue
                if len(links)>=limit: return
                if pat not in patterns: continue
                nodes.setdefault(eid, {"id":eid,"type":"execution_atom","key":pat,"label":patterns[pat]["name"]})
                links.append({"source":aid,"target":eid,"relation":"candidate_implementation_pattern","confidence":None,
                              "evidence":{"requires_target_validation":True,
                                          "definition_digest":patterns[pat]["definition_digest"]}})


def _workload(workload):
    common = ("semantic_family","dtype","artifact_refs",*HASH_FIELDS)
    if not isinstance(workload,dict): raise ValueError("workload must be an object")
    family = workload.get("semantic_family")
    if family in {"attention_decode","windowed_attention_decode"}:
        fields = ("context_tokens","query_heads","head_dim","query_tokens","kv_heads","mask","post_rope","raw_kv_retained")
        _obj(workload, common+fields+(("window_size",) if family=="windowed_attention_decode" else ()),name="attention workload")
        for key,maxval in (("context_tokens",2**22),("query_heads",128),("head_dim",1024)):
            _int(workload[key],1,maxval,key)
        if type(workload["query_tokens"]) is not int or workload["query_tokens"] != 1 or type(workload["kv_heads"]) is not int or workload["kv_heads"]!=1:
            raise ValueError("initial contract is single-token decode and one KV-head query group")
        if workload["post_rope"] is not True or workload["raw_kv_retained"] is not True:
            raise ValueError("post-RoPE Q/K and original causal KV required")
        expected = "native_causal_window" if family=="windowed_attention_decode" else "causal_prefix"
        if workload["mask"] != expected: raise ValueError("mask does not match semantic family")
        if family=="windowed_attention_decode": _int(workload["window_size"],1,workload["context_tokens"],"window_size")
    elif family=="matmul":
        _obj(workload,common+("m","n","k"),name="matmul workload")
        for key in ("m","n","k"): _int(workload[key],1,2**20,key)
    else: raise ValueError("unknown semantic family")
    if workload["dtype"] not in DTYPE_BYTES: raise ValueError("unsupported dtype contract")
    for key in HASH_FIELDS: _hash(workload[key],key)
    refs=_obj(workload["artifact_refs"],("source_model_artifact_id","evaluation_dataset_artifact_id","reference_artifact_id"),name="artifact references")
    for value in refs.values():
        if not isinstance(value,str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,240}",value):
            raise ValueError("invalid immutable artifact reference")
    return dict(workload)


def _policy(policy, mode):
    required = ("operator","system") + (("model",) if mode=="approximate_allowed" else ())
    _obj(policy,required,name="quality policy")
    op = _obj(policy["operator"],("max_abs","max_relative_l2","min_cases"),name="operator policy")
    _number(op["max_abs"],0,1e3,"max_abs");_number(op["max_relative_l2"],0,1,"max_relative_l2")
    _int(op["min_cases"],1,10**6,"min_cases")
    sys = _obj(policy["system"],("min_slo_hit_rate","min_cases","max_failure_rate"),name="system policy")
    _number(sys["min_slo_hit_rate"],0,1,"min_slo_hit_rate");_number(sys["max_failure_rate"],0,1,"max_failure_rate")
    _int(sys["min_cases"],1,10**8,"min_cases")
    if mode=="approximate_allowed":
        mod = _obj(policy["model"],("max_accuracy_drop","max_mean_kl","max_relative_ppl_increase",
                                    "min_top1_agreement","min_samples"),name="model quality policy")
        for key,hi in (("max_accuracy_drop",1),("max_mean_kl",100),("max_relative_ppl_increase",10),("min_top1_agreement",1)):
            _number(mod[key],0,hi,key)
        _int(mod["min_samples"],32,10**8,"min_samples")
    return policy


def _inventory(hw):
    # The fingerprint binds the *registered* device and software version, not
    # an assertion of measured capabilities. Verified Worker evidence is later.
    return {"id":hw.id,"vendor":hw.vendor,"device_sku":hw.name,"architecture":hw.architecture,
            "device_type":hw.device_type,"driver_version":hw.driver_version,"sdk_version":hw.sdk_version,
            "sdk_name":hw.sdk_name,"memory_gb":float(hw.memory_gb or 0),
            "capability_digest":digest(json.loads(hw.capabilities_json or "{}"))}


def _scope(db, pid, hid, scope=None):
    pid=positive_id(pid,"project_id");hid=positive_id(hid,"hardware_id")
    if scope is not None and pid!=scope: raise ValueError("project scope violation")
    project, hw = db.get(Project,pid),db.get(Hardware,hid)
    if not project or not hw or hw.is_demo: raise ValueError("real project and non-demo hardware inventory required")
    if project.target_hardware_id is not None and project.target_hardware_id!=hid:
        raise ValueError("hardware does not match project target")
    return project, hw


def _axis_allowed(key, value, work):
    n=work.get("context_tokens",0)
    if key=="algo_top_k": return value<n
    if key=="algo_rank":
        return value<min(n,work["head_dim"]) if n else value<min(work["k"],work["n"])
    if key=="algo_splits": return value<=work["k"]
    if key=="algo_block_size": return value<=n
    # conservative vector alignment policy: no implicit tail/padding support.
    if key=="run_vector_width": return (work["head_dim"]%value==0 if n else work["n"]%value==0 and work["k"]%value==0)
    return True


def _atom_digest(row):
    return digest({"key":row.atom_key,"fingerprint":row.fingerprint,"profile":json.loads(row.profile_json),
                   "sources":json.loads(row.source_refs_json),"status":row.status})


def _selected_patterns(algo, config):
    inactive=set()
    if config["fusion"]=="none": inactive.add("exec_fusion")
    if config["pipeline_stages"]==1: inactive.add("exec_pipeline")
    if config["vector_width"]==1: inactive.add("exec_vectorize")
    return [p for p in algo["execution_atoms"] if p not in inactive]


def search(db, body, project_scope=None):
    if not isinstance(body,dict) or len(dump(body).encode())>MAX_SEARCH_BYTES:
        raise ValueError("search body exceeds 128 KiB")
    _obj(body,("project_id","hardware_id","model_atom","workload","numeric_mode","quality_policy","supported"),
         ("limit","seed","objective"),"joint search")
    project,hw=_scope(db,body["project_id"],body["hardware_id"],project_scope)
    atom=body["model_atom"]
    if not isinstance(atom,str): raise ValueError("registered model atom required")
    model_row=db.query(ModelAtomProfile).filter_by(atom_key=atom,status="active").first()
    if not model_row: raise ValueError("registered model atom required")
    work=_workload(body["workload"]);mode=body["numeric_mode"]
    if not isinstance(mode,str) or mode not in MODES: raise ValueError("invalid numeric mode")
    policy=_policy(body["quality_policy"],mode)
    limit=_int(body.get("limit",16),1,MAX_CANDIDATES,"limit")
    seed=_int(body.get("seed",0),0,2**63-1,"seed")
    objective=body.get("objective","latency")
    if objective not in ("latency","throughput","memory","slo","quality"): raise ValueError("unsupported objective")
    supported=body["supported"]
    if not isinstance(supported,dict) or not 1<=len(supported)<=len(_catalog()):
        raise ValueError("explicit support choices for at least one known algorithm required")
    info=_inventory(hw)
    # A lower bound from resident tensor data; never a device memory estimate.
    if work["semantic_family"]=="matmul":
        elements=work["m"]*work["k"]+work["k"]*work["n"]+work["m"]*work["n"]
    else:
        elements=2*(work["context_tokens"]+work["query_heads"])*work["head_dim"]
    lower=elements*DTYPE_BYTES[work["dtype"]]
    if info["memory_gb"]>0 and lower>info["memory_gb"]*1024**3:
        raise ValueError("tensor lower bound exceeds registered device memory")
    patterns={p["key"]:p for p in definitions(db)}
    registered=json.loads(hw.capabilities_json or "{}")
    inventory_limits=registered.get("algorithm_search",{}) if isinstance(registered,dict) else {}
    if not isinstance(inventory_limits,dict): raise ValueError("malformed inventory algorithm_search")
    rows=_catalog(); pools=[]; rejected=[]; totals={}
    for key, choices in sorted(supported.items()):
        if key not in rows: raise ValueError("unknown algorithm atom: "+key)
        algo=rows[key]
        if atom not in algo["model_atoms"] or work["semantic_family"]!=algo["semantic_family"]:
            raise ValueError("algorithm does not match model atom and semantic family: "+key)
        if algo["numeric_semantics"]==APPROX and mode!="approximate_allowed":
            rejected.append({"algorithm":key,"reason":"approximation_not_authorized_by_policy"});continue
        _obj(choices,("algorithm","execution"),name="support choices")
        alg_axes={"algo_"+k:v for k,v in algo["algorithm_axes"].items()}
        run_axes={"run_"+k:v for k,v in algo["execution_axes"].items()}
        axis={**alg_axes,**run_axes}
        if not isinstance(choices["algorithm"],dict) or not isinstance(choices["execution"],dict):
            raise ValueError("support choices must be objects")
        offered={**{"algo_"+k:v for k,v in choices["algorithm"].items()},**{"run_"+k:v for k,v in choices["execution"].items()}}
        if set(offered)!=set(axis): raise ValueError("explicit supported choices required for every axis")
        validate_domain(offered)
        # Optionally constrain against registered restrictions, never interpret
        # their absence as a verified hardware capability.
        restrictions=inventory_limits.get(key,{})
        if not isinstance(restrictions,dict) or set(restrictions)-set(offered):
            raise ValueError("malformed inventory axis restrictions")
        if restrictions: validate_domain(restrictions)
        filtered={}
        for field, values in axis.items():
            allowed={digest(x) for x in offered[field]}
            if field in restrictions: allowed &= {digest(x) for x in restrictions[field]}
            filtered[field]=[v for v in values if digest(v) in allowed and _axis_allowed(field,v,work)]
        if any(not v for v in filtered.values()):
            rejected.append({"algorithm":key,"reason":"no_workload_and_inventory_compatible_choices"});continue
        # Encode the dependent pair as one axis: every possible valid sink /
        # recent pair remains searchable, invalid pairs are never sampled.
        if key=="attention_treecode_approx":
            n=work["context_tokens"]
            sinks,recents=filtered.pop("algo_sink_tokens"),filtered.pop("algo_recent_tokens")
            pairs=[f"{a}:{b}" for a in sinks for b in recents if a+b<n]
            if not pairs:
                rejected.append({"algorithm":key,"reason":"no_treecode_middle_tokens"});continue
            filtered["algo_partition_pair"]=pairs
        total,sampled=generate(filtered,filtered,limit,seed)
        totals[key]=total;pool=[]
        for sample in sampled:
            config=sample["config"]
            if "algo_partition_pair" in config:
                a,b=map(int,config.pop("algo_partition_pair").split(":"))
                config["algo_sink_tokens"],config["algo_recent_tokens"]=a,b
            execution_config={k[4:]:v for k,v in config.items() if k.startswith("run_")}
            contract={"catalog_version":CATALOG_VERSION,"project_id":project.id,"hardware":info,
                "model_atom":atom,"model_atom_digest":_atom_digest(model_row),"workload":work,"numeric_mode":mode,"quality_policy":policy,"objective":objective,
                "algorithm":key,"algorithm_digest":algo["definition_digest"],"numeric_semantics":algo["numeric_semantics"],
                "algorithm_config":{k[5:]:v for k,v in config.items() if k.startswith("algo_")},
                "execution_config":execution_config,
                "execution_atoms":[{"key":p,"definition_digest":patterns[p]["definition_digest"]} for p in _selected_patterns(algo,execution_config)]}
            pool.append({"candidate_digest":digest(contract),"contract":contract,
                         "required_gates":["operator_differential","system_regression","signed_real_worker","objective_comparison"]+
                         (["model_quality"] if algo["numeric_semantics"]==APPROX else []),
                         "execution_authorized":False,"deployment_authorized":False})
        pools.append(pool)
    # Fair round-robin across algorithms; no unmeasured performance ranking.
    candidates=[]
    for i in range(limit):
        for pool in pools:
            if i<len(pool) and len(candidates)<limit: candidates.append(pool[i])
        if len(candidates)>=limit: break
    return {"catalog_version":CATALOG_VERSION,"project_id":project.id,"hardware_id":hw.id,
            "hardware_inventory":info,"tensor_bytes_lower_bound":lower,"candidate_count":len(candidates),
            "eligible_cartesian_counts":totals,"rejected":rejected,"candidates":candidates,
            "capability_source":"caller_declared_intersect_registered_limits_unverified",
            "selection":"seeded_balanced_unmeasured","execution_authorized":False,"deployment_authorized":False}


def verify_contract(db, contract):
    project, hw = _scope(db,contract["project_id"],contract["hardware"]["id"])
    algo=_catalog().get(contract["algorithm"])
    if not algo or algo["definition_digest"]!=contract["algorithm_digest"] or algo["numeric_semantics"]!=contract["numeric_semantics"]:
        raise ValueError("algorithm definition changed; replan")
    if _inventory(hw)!=contract["hardware"]: raise ValueError("hardware inventory changed; replan")
    atom=db.query(ModelAtomProfile).filter_by(atom_key=contract["model_atom"],status="active").first()
    if not atom or _atom_digest(atom)!=contract["model_atom_digest"]: raise ValueError("model atom definition changed; replan")
    patterns={p["key"]:p for p in definitions(db)}
    if [{"key":p,"definition_digest":patterns[p]["definition_digest"]} for p in _selected_patterns(algo,contract["execution_config"])]!=contract["execution_atoms"]:
        raise ValueError("execution definitions changed; replan")
    if "runtime" in contract.get("evolution",{}):
        from .engine_synthesis import verify_profile
        verify_profile(db,contract["evolution"]["runtime"])
    return project,hw


def prepare(db, body):
    _obj(body,("search","candidate_digest"),name="prepare candidate")
    candidate_id=_hash(body["candidate_digest"],"candidate_digest")
    plan=search(db,body["search"])
    chosen=next((c for c in plan["candidates"] if c["candidate_digest"]==candidate_id),None)
    if not chosen: raise ValueError("candidate absent from deterministically recomputed search")
    return persist_choice(db,chosen["contract"])


def persist_choice(db, contract):
    candidate_id=digest(contract)
    project,hw=verify_contract(db,contract)
    previous=db.query(AlgorithmCandidate).filter_by(project_id=project.id,digest=candidate_id).first()
    if previous: return _candidate_view(previous)
    from .model_factory_optimizer import create_job
    try:
        with db.begin_nested():
            # A model-level inference campaign even for a MatMul approximation:
            # real model quality must be measured, not just a kernel microbench.
            campaign=create_job(db,project_id=project.id,hardware_id=hw.id,module_type="inference_flow",
                title="Algorithm validation: "+contract["algorithm"],objective=contract["objective"],
                workload=contract["workload"], constraints={"algorithm_validation_contract":contract,
                    "algorithm_candidate_digest":candidate_id,"objective_regression_tolerance_pct":0})
            row=AlgorithmCandidate(project_id=project.id,hardware_id=hw.id,digest=candidate_id,
                                   contract_json=dump(contract),campaign_id=campaign.id)
            db.add(row);db.flush()
    except IntegrityError:
        row=db.query(AlgorithmCandidate).filter_by(project_id=project.id,digest=candidate_id).first()
        if not row: raise ValueError("concurrent candidate conflict")
    return _candidate_view(row)


def _candidate_view(row):
    return {"id":row.id,"candidate_digest":row.digest,"contract":json.loads(row.contract_json),
            "project_id":row.project_id,"hardware_id":row.hardware_id,"campaign_id":row.campaign_id,
            "execution_authorized":False,"deployment_authorized":False}


def history(db, project_id, scope=None):
    project_id=positive_id(project_id,"project_id")
    if scope is not None and project_id!=scope or not db.get(Project,project_id): raise ValueError("invalid project scope")
    return {"candidates":[_candidate_view(x) for x in db.query(AlgorithmCandidate).filter_by(project_id=project_id)
                          .order_by(AlgorithmCandidate.id.desc()).limit(100).all()]}


def bound_campaign(db, campaign, request=None):
    """Reserved constraint cannot be used without a persisted candidate."""
    constraints=json.loads(campaign.constraints_json or "{}")
    signal={"algorithm_validation_contract","algorithm_candidate_digest"} & set(constraints)
    if request is not None:
        req_constraints=request.get("constraints",{})
        if not isinstance(req_constraints,dict): raise ValueError("invalid campaign constraints")
        signal |= {"algorithm_validation_contract","algorithm_candidate_digest"} & set(req_constraints)
    row=db.query(AlgorithmCandidate).filter_by(campaign_id=campaign.id).first()
    if not signal and row is None: return None
    if not signal or row is None: raise ValueError("algorithm campaign requires a registered joint candidate and intact binding")
    contract=json.loads(row.contract_json)
    if digest(contract)!=row.digest or constraints.get("algorithm_candidate_digest")!=row.digest or constraints.get("algorithm_validation_contract")!=contract:
        raise ValueError("algorithm candidate binding mismatch")
    project,hw=verify_contract(db,contract)
    if (row.project_id,row.hardware_id)!=(campaign.project_id,campaign.hardware_id) or (project.id,hw.id)!=(row.project_id,row.hardware_id):
        raise ValueError("algorithm campaign scope mismatch")
    if campaign.module_type!="inference_flow" or campaign.objective!=contract["objective"] or json.loads(campaign.workload_json)!=contract["workload"]:
        raise ValueError("algorithm campaign workload or objective mismatch")
    if request is not None:
        if request.get("model_factory_job_id")!=campaign.id or request.get("workload")!=contract["workload"] or request.get("constraints")!=constraints:
            raise ValueError("queued algorithm request differs from registered candidate")
        for k,v in dispatch_artifacts(contract).items():
            if request.get(k)!=v: raise ValueError("queued artifact identity mismatch")
    return row,contract


def dispatch_artifacts(contract):
    work=contract["workload"]
    return {**work["artifact_refs"], "source_model_hash":work["model_artifact_hash"],
            "evaluation_dataset_hash":work["dataset_hash"], "reference_hash":work["baseline_implementation_hash"]}


def _artifact_hashes(result):
    entries=result.get("verified_artifacts")
    if not isinstance(entries,list) or not 1<=len(entries)<=128: raise ValueError("Worker-verified artifact list required")
    if any(not isinstance(item,dict) for item in entries): raise ValueError("invalid verified artifact entries")
    return {_hash(item.get("sha256"),"verified artifact hash") for item in entries}


def validate_report(contract, candidate_digest, result):
    """Evaluate numerical, model and system metrics; never trust pass booleans.

    Called by the isolated Worker before signing and by read-time audit after
    signature verification. No CPU reference or generic inference trial passes.
    """
    if digest(contract)!=candidate_digest: raise ValueError("invalid candidate identity")
    approximate=contract["numeric_semantics"]==APPROX
    if approximate and contract["numeric_mode"]!="approximate_allowed": raise ValueError("approximation not allowed")
    evolution=contract.get("evolution")
    work=contract["workload"];policy=_policy(contract["quality_policy"],contract["numeric_mode"])
    if result.get("candidate_key")!=candidate_digest or result.get("candidate_config")!={"algorithm":contract["algorithm_config"],"execution":contract["execution_config"]}:
        raise ValueError("measured candidate/config mismatch")
    expected_inputs={"source_model_artifact_id":work["model_artifact_hash"],"evaluation_dataset_artifact_id":work["dataset_hash"],
                     "reference_artifact_id":work["baseline_implementation_hash"]}
    if result.get("algorithm_input_hashes")!=expected_inputs:
        raise ValueError("missing Worker-resolved model, evaluation dataset or exact baseline")
    report=_obj(result.get("algorithm_validation_report"),
                ("schema","candidate_digest","candidate_binary_hash","operator","system")+(("model",) if approximate or evolution else ()),
                name="algorithm validation report")
    if report["schema"]!=REPORT_VERSION or report["candidate_digest"]!=candidate_digest:
        raise ValueError("algorithm report identity mismatch")
    verified=_artifact_hashes(result)
    report_hash=_hash(result.get("algorithm_report_hash"),"algorithm_report_hash")
    output_hash=_hash(report["candidate_binary_hash"],"candidate binary hash")
    required={report_hash,output_hash,work["operator_manifest_hash"],work["engine_config_hash"]}
    if not required.issubset(verified): raise ValueError("report, candidate binary, probe manifest or engine config not Worker verified")
    op=_obj(report["operator"],("cases","max_abs","max_relative_l2","bitwise_equal","raw_hash"),name="operator report")
    sys=_obj(report["system"],("cases","slo_hit_rate","failure_rate","batch_regression","concurrency_regression","rollback_regression","raw_hash"),name="system report")
    raw=[_hash(op["raw_hash"],"operator evidence"),_hash(sys["raw_hash"],"system evidence")]
    op_policy=policy["operator"];sys_policy=policy["system"]
    if type(op["bitwise_equal"]) is not bool: raise ValueError("bitwise comparison evidence required")
    if _int(op["cases"],1,10**8,"operator cases")<op_policy["min_cases"] or _number(op["max_abs"],0,1e12,"max_abs")>op_policy["max_abs"] or _number(op["max_relative_l2"],0,1e12,"relative_l2")>op_policy["max_relative_l2"]:
        raise ValueError("operator differential quality gate failed")
    if contract["numeric_mode"]=="bitwise" and (op["bitwise_equal"] is not True or op["max_abs"]!=0 or op["max_relative_l2"]!=0):
        raise ValueError("bitwise equality gate failed")
    if (_int(sys["cases"],1,10**8,"system cases")<sys_policy["min_cases"]
            or _number(sys["slo_hit_rate"],0,1,"slo rate")<sys_policy["min_slo_hit_rate"]
            or _number(sys["failure_rate"],0,1,"failure rate")>sys_policy["max_failure_rate"]
            or any(sys[key] is not True for key in ("batch_regression","concurrency_regression","rollback_regression"))):
        raise ValueError("system regression quality gate failed")
    if evolution:
        from .algorithm_evolution import verify_measurement
        verify_measurement(contract,result,verified,report)
    if approximate or evolution:
        mod=_obj(report["model"],("samples","baseline_accuracy","candidate_accuracy","mean_kl","baseline_ppl","candidate_ppl","top1_agreement","raw_hash"),name="model report")
        raw.append(_hash(mod["raw_hash"],"model quality evidence"))
        mp=policy.get("model") or evolution["model_policy"]
        base=_number(mod["baseline_accuracy"],0,1,"baseline accuracy")
        cand=_number(mod["candidate_accuracy"],0,1,"candidate accuracy")
        b_ppl=_number(mod["baseline_ppl"],1,1e12,"baseline perplexity")
        c_ppl=_number(mod["candidate_ppl"],1,1e12,"candidate perplexity")
        if (_int(mod["samples"],1,10**8,"model samples")<mp["min_samples"]
                or base-cand>mp["max_accuracy_drop"]+1e-12
                or _number(mod["mean_kl"],0,1e12,"mean KL")>mp["max_mean_kl"]
                or c_ppl/b_ppl-1>mp["max_relative_ppl_increase"]+1e-12
                or _number(mod["top1_agreement"],0,1,"top1 agreement")<mp["min_top1_agreement"]):
            raise ValueError("model quality gate failed")
    if len(set(raw))!=len(raw) or set(raw)&required or not set(raw).issubset(verified):
        raise ValueError("independent raw operator/model/system evidence files required")
    return {"status":"quality_gates_passed_research_only","candidate_digest":candidate_digest,
            "numeric_semantics":contract["numeric_semantics"],"operator_gate":"passed",
            "model_gate":"passed" if approximate or evolution else "not_required_by_equivalence_policy",
            "system_gate":"passed","report_hash":report_hash,"deployment_authorized":False,"promotion_authorized":False}


def worker_validate(db, campaign, job, request, result, resolved_artifacts, output_dir):
    binding=bound_campaign(db,campaign,request)
    if binding is None: return None
    row,contract=binding
    if (job.project_id,job.hardware_id)!=(row.project_id,row.hardware_id) or job.operation!="optimize_inference" or campaign.hardware_job_id!=job.id or campaign.status not in {"queued","running"}:
        raise ValueError("algorithm Worker scope or approval binding mismatch")
    from .hardware_jobs import _validate_fingerprint_matches_hardware
    _validate_fingerprint_matches_hardware(result.get("hardware_fingerprint",{}),db.get(Hardware,row.hardware_id))
    result["algorithm_input_hashes"]={key:resolved_artifacts.get(key,{}).get("sha256")
                                     for key in contract["workload"]["artifact_refs"]}
    gate=validate_report(contract,row.digest,result)
    if contract.get("evolution"):
        from .algorithm_evolution import check_timings
        runtime=contract["evolution"].get("runtime")
        if runtime:
            from .algorithm_evolution import verify_lineage
            verify_lineage(db,contract)
            from .runtime_trace import describe
            item=resolved_artifacts["evaluation_dataset_artifact_id"]
            path=Path(item["path"])
            if path.stat().st_size>128*1024**2:
                raise ValueError("trace dataset exceeds 128 MiB")
            data=path.read_bytes()
            import hashlib
            if hashlib.sha256(data).hexdigest()!=contract["workload"]["dataset_hash"] or describe(json.loads(data)["requests"])!=runtime["trace"]:
                raise ValueError("runtime trace does not match dataset")
        check_timings(result,output_dir,runtime)
    # Inspect actual report bytes in the Worker output directory, not just a
    # claimed digest and a JSON echo from the plugin.
    matches=[x for x in result["verified_artifacts"] if x["sha256"]==gate["report_hash"]]
    if not matches: raise ValueError("algorithm report file missing")
    root=Path(output_dir).resolve(); file=(root/matches[0]["path"]).resolve()
    if root not in file.parents or not file.is_file() or file.stat().st_size>1024*1024:
        raise ValueError("invalid algorithm report artifact")
    import hashlib
    raw=file.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=gate["report_hash"] or dump(json.loads(raw))!=dump(result["algorithm_validation_report"]):
        raise ValueError("algorithm report content mismatch")
    return gate


def audit(db, project_id, candidate_id, scope=None):
    project_id=positive_id(project_id,"project_id")
    if scope is not None and scope!=project_id: raise ValueError("project scope violation")
    row=db.get(AlgorithmCandidate,positive_id(candidate_id,"candidate_id"))
    if not row or row.project_id!=project_id: raise ValueError("candidate not in project")
    campaign=db.get(ModelFactoryOptimizationJob,row.campaign_id)
    if not campaign: raise ValueError("campaign missing")
    # A missing or changed definition/device explicitly blocks fresh approval.
    _,contract=bound_campaign(db,campaign)
    job=db.get(HardwareExecutionJob,campaign.hardware_job_id) if campaign.hardware_job_id else None
    if not job or job.status!="completed":
        return {**_candidate_view(row),"status":"awaiting_signed_validation","campaign_status":campaign.status,
                "hardware_job_status":job.status if job else None,"promotion_authorized":False}
    if (job.project_id,job.hardware_id)!=(row.project_id,row.hardware_id) or job.operation!="optimize_inference":
        raise ValueError("job scope mismatch")
    from .hardware_jobs import canonical_hash, verify_worker_attestation, _validate_fingerprint_matches_hardware
    from .model_factory_optimizer import validate_trial_result
    request=json.loads(job.request_json);result=json.loads(job.result_json)
    sig=result.get("worker_attestation",{})
    if (canonical_hash(request)!=job.request_sha256 or sig.get("job_id")!=job.id or sig.get("operation")!=job.operation
            or sig.get("request_sha256")!=job.request_sha256 or not verify_worker_attestation(sig,evidence=result)):
        raise ValueError("untrusted algorithm Worker evidence")
    bound_campaign(db,campaign,request)
    _validate_fingerprint_matches_hardware(result.get("hardware_fingerprint",{}),db.get(Hardware,row.hardware_id))
    metrics=validate_trial_result(campaign,result)
    gate=validate_report(contract,row.digest,result)
    if result.get("validated_algorithm_evidence")!=gate: raise ValueError("Worker did not validate algorithm report")
    return {**_candidate_view(row),**gate,"signed_job_id":job.id,"metrics":metrics,"execution_authorized":False}


def read_action(db, args, project_scope=None):
    """Agent-only read surface. Campaign preparation and dispatch are separate."""
    if not isinstance(args,dict): raise ValueError("arguments must be object")
    action=args.get("action","catalog")
    if action=="catalog": return catalogue(args.get("query",""),args.get("model_atom",""))
    if project_scope is None: raise ValueError("project scope required for Agent algorithm planning")
    if action=="search":
        body={k:v for k,v in args.items() if k!="action"}
        body.setdefault("project_id",project_scope)
        return search(db,body,project_scope)
    if action=="history": return history(db,args.get("project_id",project_scope),project_scope)
    if action=="audit": return audit(db,args.get("project_id",project_scope),args.get("candidate_id"),project_scope)
    raise ValueError("unknown read-only algorithm action")
