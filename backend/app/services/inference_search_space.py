"""Bounded, versioned inference search. Suggestions are never execution evidence."""
import hashlib
import json
import random
import re
from ..models import InferenceStrategyRevision, Project, Hardware, ModelFactoryOptimizationJob, HardwareExecutionJob

from .treecode_catalog import TREECODE_SEARCH, validate_treecode_search_domain

SEED = {
 'treecode_attention': TREECODE_SEARCH,
 'attention': {'tile':[16,32,64,128], 'sparsity':[0,0.25,0.5], 'fusion':['none','qkv','attention']},
 'kv_cache': {'block_size':[16,32,64], 'quantization':['none','fp8','int8','int4'], 'eviction':['lru','lfu','none'], 'prefetch':[False,True]},
 'moe': {'expert_placement':['balanced','locality'], 'routing':['native','load_aware'], 'communication_pipeline':[False,True]},
 'speculative_decoding': {'draft_model':['none'], 'prediction_length':[1,2,4,8], 'acceptance':['exact','rejection_sampling']},
 'prefill': {'chunk_size':[128,256,512,1024], 'batch':[1,4,8,16], 'parallelism':['tensor','pipeline','data']},
 'decode': {'batch':[1,4,8,16,32], 'kv_allocation':['paged','static'], 'kernel':['native','custom']},
 'pd': {'resource_ratio':['1:1','1:2','2:1'], 'routing':['round_robin','load_aware'], 'kv_transfer':['rdma','tcp','shared_memory']},
 'compiler': {'passes':['default','fusion','layout','fusion+layout'], 'backend':['native','triton','tilelang']},
}

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def validate_domain(domain):
    if not isinstance(domain,dict) or not 1<=len(domain)<=32: raise ValueError('invalid domain')
    for key,values in domain.items():
        if not isinstance(key,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',key): raise ValueError('invalid parameter name')
        if not isinstance(values,list) or not 1<=len(values)<=64: raise ValueError('invalid parameter choices')
        for v in values:
            if type(v) not in (str,int,float,bool) or (isinstance(v,str) and (not v or len(v)>256)): raise ValueError('invalid scalar choice')
            digest(v)
        if len({digest(v) for v in values})!=len(values): raise ValueError('duplicate choices')
    return domain

def generate(space, supported, limit=16, seed=0):
    if type(limit) is not int or not 1<=limit<=128 or type(seed) is not int: raise ValueError('invalid search budget or seed')
    validate_domain(space); validate_domain(supported)
    keys=sorted(space)
    if set(keys)!=set(supported): raise ValueError('explicit capability choices required for every selected parameter')
    axes=[[v for v in space[k] if digest(v) in {digest(w) for w in supported[k]}] for k in keys]
    if any(not a for a in axes): raise ValueError('no compatible choices')
    import math
    total=math.prod(map(len,axes)); rng=random.Random(seed)
    # Sample integer indices without materializing Cartesian product (even huge spaces).
    chosen=set(); indices=[]
    for j in range(total-min(total,limit),total):
        t=rng.randrange(j+1); idx=j if t in chosen else t; chosen.add(idx); indices.append(idx)
    out=[]
    for idx in indices:
        config={}
        for k,axis in reversed(list(zip(keys,axes))):
            idx,r=divmod(idx,len(axis)); config[k]=axis[r]
        out.append({'candidate_digest':digest(config),'config':config})
    return total,out

def execute_action(db,args,project_scope=None):
    action=args.get('action','catalog')
    if action=='catalog': return {'seed_version':2,'objects':SEED,'status':'research_defaults_not_device_support'}
    pid=args.get('project_id',project_scope)
    if type(pid) is not int or (project_scope is not None and pid!=project_scope) or not db.get(Project,pid): raise ValueError('invalid project scope')
    if action=='history':
        rows=db.query(InferenceStrategyRevision).filter_by(project_id=pid).order_by(InferenceStrategyRevision.id.desc()).limit(100).all()
        return {'revisions':[{'id':r.id,'object':r.object_name,'domain':json.loads(r.domain_json),'digest':r.digest,'parent_id':r.parent_id,'evidence_job_id':r.evidence_job_id} for r in rows]}
    obj=args.get('object'); rid=args.get('revision_id'); row=None
    if rid is not None:
        row=db.get(InferenceStrategyRevision,rid)
        if not row or row.project_id!=pid or row.object_name!=obj: raise ValueError('revision out of scope')
    space=json.loads(row.domain_json) if row else SEED.get(obj)
    if action=='extend':
        domain=validate_domain(args.get('domain'))
        if obj=='treecode_attention': validate_treecode_search_domain(domain)
        key=digest({'object':obj,'domain':domain,'parent':rid})
        if not isinstance(obj,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',obj): raise ValueError('invalid object')
        existing=db.query(InferenceStrategyRevision).filter_by(project_id=pid,digest=key).first()
        if existing: return {'revision_id':existing.id,'digest':key,'status':'research_only'}
        row=InferenceStrategyRevision(project_id=pid,object_name=obj,domain_json=json.dumps(domain),digest=key,parent_id=rid)
        db.add(row);db.flush();return {'revision_id':row.id,'digest':key,'status':'research_only'}
    if not space: raise ValueError('unknown optimization object')
    if action=='generate':
        if obj=='treecode_attention': validate_treecode_search_domain(space)
        hw=db.get(Hardware,args.get('hardware_id'))
        if not hw or hw.is_demo: raise ValueError('real hardware inventory required')
        total,candidates=generate(space,args.get('supported'),args.get('limit',16),args.get('seed',0))
        return {'object':obj,'revision_id':rid,'space_digest':digest(space),'hardware_id':hw.id,'total':total,'candidates':candidates,'capability_source':'caller_declared_unverified','execution_authorized':False}
    if action=='learn':
        if obj=='treecode_attention':
            raise ValueError('Treecode learning requires an approximation-specific signed quality contract; generic inference evidence is insufficient')
        from .hardware_jobs import verify_worker_attestation, canonical_hash
        job=db.get(HardwareExecutionJob,args.get('job_id'))
        if not job or job.project_id!=pid or job.operation!='optimize_inference' or job.status!='completed': raise ValueError('completed scoped inference job required')
        result=json.loads(job.result_json); req=json.loads(job.request_json); sig=result.get('worker_attestation',{})
        if 'algorithm_candidate_digest' in req.get('constraints',{}) or 'algorithm_validation_contract' in req.get('constraints',{}): raise ValueError('joint algorithm evidence must use the algorithm candidate audit')
        if canonical_hash(req)!=job.request_sha256 or sig.get('job_id')!=job.id or sig.get('operation')!=job.operation or sig.get('request_sha256')!=job.request_sha256 or not verify_worker_attestation(sig,evidence=result): raise ValueError('untrusted evidence')
        campaign=db.get(ModelFactoryOptimizationJob,req.get('model_factory_job_id'))
        if not campaign or campaign.project_id!=pid or campaign.hardware_id!=job.hardware_id: raise ValueError('campaign mismatch')
        from .model_factory_optimizer import validate_trial_result
        metrics=validate_trial_result(campaign,result)
        config=result.get('candidate_config'); validate_domain({k:[v] for k,v in config.items()} if isinstance(config,dict) else None)
        if req.get('constraints',{}).get('search_object')!=obj: raise ValueError('search object not bound to request')
        if set(config)!=set(space) or any(digest(v) not in {digest(w) for w in space[k]} for k,v in config.items()): raise ValueError('candidate outside revision')
        if req.get('constraints',{}).get('search_space_digest')!=digest(space): raise ValueError('search revision mismatch')
        key=digest({'job':job.id,'space':digest(space)})
        existing=db.query(InferenceStrategyRevision).filter_by(project_id=pid,digest=key).first()
        if not existing:
            existing=InferenceStrategyRevision(project_id=pid,object_name=obj,domain_json=json.dumps({k:[v] for k,v in config.items()}),digest=key,parent_id=rid,evidence_job_id=job.id)
            db.add(existing);db.flush()
        return {'revision_id':existing.id,'metrics':metrics,'status':'measured_research_candidate','promotion_authorized':False}
    raise ValueError('unknown search action')
