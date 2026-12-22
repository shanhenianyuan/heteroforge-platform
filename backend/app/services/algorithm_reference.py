"""Bounded NumPy mathematical references. No model/GPU validation claims."""
from threading import BoundedSemaphore
import math
import numpy as np

from .algorithm_atoms import _catalog, _obj, _int, _number
from .treecode_attention import _matrix, evaluate as treecode_evaluate, ReferenceBusy

_SLOT=BoundedSemaphore(1)


def _softmax_values(logits, v):
    weights=np.exp(logits-logits.max(axis=1,keepdims=True))
    return (weights@v)/weights.sum(axis=1,keepdims=True)


def _online(q,k,v,block_size):
    """Streaming max, mass and value accumulator; no full score materialization."""
    maximum=np.full((len(q),1),-np.inf);mass=np.zeros((len(q),1));value=np.zeros((len(q),v.shape[1]))
    for start in range(0,len(k),block_size):
        scores=q@k[start:start+block_size].T
        new=np.maximum(maximum,scores.max(axis=1,keepdims=True))
        decay=np.exp(maximum-new);weights=np.exp(scores-new)
        value=value*decay+weights@v[start:start+block_size]
        mass=mass*decay+weights.sum(axis=1,keepdims=True);maximum=new
    return value/mass


def _reference(body):
    _obj(body,("algorithm","inputs"),("parameters","operator_budget"),"algorithm reference")
    key=body["algorithm"]
    if not isinstance(key,str) or key not in _catalog(): raise ValueError("unknown algorithm")
    algo=_catalog()[key];params=body.get("parameters",{})
    budget=body.get("operator_budget")
    if budget is not None:
        _obj(budget,("max_abs","max_relative_l2"),name="operator budget")
        _number(budget["max_abs"],0,1e12,"max_abs");_number(budget["max_relative_l2"],0,1e12,"max_relative_l2")
    data=body["inputs"]
    if algo["semantic_family"]=="depth_recurrence":
        from .recurrent_depth import evaluate as depth
        if not isinstance(params,dict) or not isinstance(data,dict):
            raise ValueError("depth parameters and tensors required")
        res=depth({"block":params,"inputs":data})["reference"]
        if params.get("kv_policy")=="shared": raise ValueError("cross-depth KV requires the dedicated differential probe")
        if (key=="depth_fixed") != (params["policy"]["kind"]=="fixed"):
            raise ValueError("depth policy does not match algorithm")
        candidate=np.asarray(res["output"])
        exact=np.asarray(res["full_output"])
        delta=candidate-exact
        errors=[{"row":i,"max_abs":float(np.max(np.abs(v))),"relative_l2":float(np.linalg.norm(v)/max(np.linalg.norm(exact[i]),1e-12))} for i,v in enumerate(delta)]
        ok=budget is not None and all(v["max_abs"]<=budget["max_abs"] and v["relative_l2"]<=budget["max_relative_l2"] for v in errors)
        return {"algorithm":key,"numeric_semantics":algo["numeric_semantics"],"errors":errors,
                "candidate_output":res["output"],"exact_output":res["full_output"],"trace":res["trace"],
                "output":res["output"] if ok else res["full_output"],"status":"cpu_reference_only",
                "operator_budget_status":"passed" if ok else "not_requested" if budget is None else "failed",
                "model_quality_validated":False,"gpu_verified":False,"execution_authorized":False,"deployment_authorized":False}
    if key=="attention_treecode_approx":
        _obj(data,("q","k","v"),("leaves","prefill_queries"),"Treecode inputs")
        result=treecode_evaluate({**data,"parameters":params,**({"quality_budget":budget} if budget is not None else {})})
        return {**result,"algorithm":key,"numeric_semantics":algo["numeric_semantics"],
                "model_quality_validated":False,"deployment_authorized":False}
    if algo["semantic_family"]=="matmul":
        _obj(data,("a","b"),name="matmul inputs")
        a=_matrix(data["a"],"a",256);b=_matrix(data["b"],"b",128)
        if a.shape[1]!=b.shape[0]: raise ValueError("matmul contraction dimension mismatch")
        exact=a@b
        if key=="matmul_direct_exact":
            _obj(params,name="parameters");candidate=exact.copy()
        elif key=="matmul_splitk_exact":
            _obj(params,("splits",),name="parameters")
            splits=_int(params["splits"],2,min(16,a.shape[1]),"splits")
            candidate=np.zeros_like(exact)
            for ids in np.array_split(np.arange(a.shape[1]),splits): candidate+=a[:,ids]@b[ids,:]
        else:
            _obj(params,("rank",),name="parameters")
            rank=_int(params["rank"],1,min(b.shape)-1,"rank")
            u,s,vh=np.linalg.svd(b,full_matrices=False)
            candidate=(a@(u[:,:rank]*s[:rank]))@vh[:rank]
    else:
        required=("q","k","v")+ (("window_size",) if key=="attention_window_exact" else ())
        _obj(data,required,name="attention inputs")
        q=_matrix(data["q"],"q",32);k=_matrix(data["k"],"k",1024,q.shape[1]);v=_matrix(data["v"],"v",1024,q.shape[1])
        if k.shape!=v.shape: raise ValueError("K/V shape mismatch")
        q=q/math.sqrt(q.shape[1])
        if key=="attention_window_exact":
            window=_int(data["window_size"],1,len(k),"native window size")
            k,v=k[-window:],v[-window:]
        logits=q@k.T
        exact=_softmax_values(logits,v)
        if key in {"attention_dense_exact","attention_window_exact"}:
            _obj(params,name="parameters");candidate=exact.copy()
        elif key=="attention_online_exact":
            _obj(params,("block_size",),name="parameters")
            candidate=_online(q,k,v,_int(params["block_size"],1,1024,"block_size"))
        elif key=="attention_topk_approx":
            _obj(params,("top_k",),name="parameters")
            top=_int(params["top_k"],1,len(k)-1,"top_k")
            # Stable ties preserve token position. Still compute dense scores.
            ids=np.argsort(-logits,axis=1,kind="stable")[:,:top]
            candidate=np.stack([_softmax_values(logits[g,ids[g]][None,:],v[ids[g]])[0] for g in range(len(q))])
        else:
            _obj(params,("rank",),name="parameters")
            rank=_int(params["rank"],1,min(k.shape)-1,"rank")
            u,s,vh=np.linalg.svd(k,full_matrices=False)
            candidate=_softmax_values((q@vh[:rank].T)@(u[:,:rank]*s[:rank]).T,v)
    if not np.isfinite(candidate).all() or not np.isfinite(exact).all(): raise ValueError("nonfinite reference output")
    delta=candidate-exact
    # Per-row maximum: avoid error dilution across heads/rows.
    metrics=[{"row":i,"max_abs":float(np.max(np.abs(d))),
              "relative_l2":float(np.linalg.norm(d)/max(np.linalg.norm(e),1e-12))}
             for i,(d,e) in enumerate(zip(delta,exact))]
    passed=budget is not None and all(x["max_abs"]<=budget["max_abs"] and x["relative_l2"]<=budget["max_relative_l2"] for x in metrics)
    return {"algorithm":key,"numeric_semantics":algo["numeric_semantics"],"reference_version":"heteroforge.algorithm-reference/v1",
            "status":"cpu_reference_only","operator_budget_status":"passed" if passed else "not_requested" if budget is None else "failed",
            "errors":metrics,"bitwise_equal_float64":candidate.tobytes()==exact.tobytes(),
            "candidate_output":candidate.tolist(),"exact_output":exact.tolist(),
            "output":(candidate if passed else exact).tolist(),
            "output_kind":"candidate_reference" if passed else "exact_reference",
            "gpu_verified":False,"model_quality_validated":False,"execution_authorized":False,"deployment_authorized":False}


def evaluate(body):
    if not _SLOT.acquire(blocking=False): raise ReferenceBusy("algorithm reference busy")
    try:
        try: return _reference(body)
        except np.linalg.LinAlgError as e: raise ValueError("reference decomposition failed") from e
    finally: _SLOT.release()
