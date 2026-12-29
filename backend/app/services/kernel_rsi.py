"""Persistent experiment ledger. Worker evidence is the only promotion authority."""
import json
import math
import struct
from sqlalchemy import update
from ..models import KernelRSIEpisode, KernelRSITrial, Project, Hardware, HardwareExecutionJob
from ..adapters.contracts import validate_artifact_hash, validate_profile_evidence
from .hardware_jobs import canonical_hash, verify_worker_attestation, enqueue_hardware_job
from .kernel_evidence import audit_kernel_evidence, STAGES


def signed_result(db, jid, project, hardware, operation):
    row = db.get(HardwareExecutionJob, jid)
    if not row or (row.project_id,row.hardware_id,row.operation,row.status)!=(project,hardware,operation,'completed'):
        raise ValueError('completed scoped Worker job required')
    result=json.loads(row.result_json); req=json.loads(row.request_json); sig=result.get('worker_attestation',{})
    if canonical_hash(req)!=row.request_sha256 or sig.get('job_id')!=jid or sig.get('operation')!=operation or sig.get('request_sha256')!=row.request_sha256 or not verify_worker_attestation(sig,evidence=result):
        raise ValueError('untrusted Worker evidence')
    return result


def diagnosis(result):
    validate_profile_evidence(result)
    # Only explicitly normalized counters; vendor adapters must supply these units.
    summary=result['profile_summary']; metrics={}
    for key in ('compute_utilization_ratio','memory_bandwidth_utilization_ratio','sync_stall_ratio','communication_stall_ratio'):
        v=summary.get(key)
        if type(v) in (int,float) and math.isfinite(v) and 0<=v<=1: metrics[key]=v
    directions=[]
    for key, label in [('compute_utilization_ratio','compute'),('memory_bandwidth_utilization_ratio','memory'),('sync_stall_ratio','synchronization'),('communication_stall_ratio','communication')]:
        if metrics.get(key,0)>=0.8: directions.append(label)
    return {'metrics':metrics,'hypothesis_directions':directions,'status':'hypotheses_only' if directions else 'insufficient_evidence','raw_artifact_hash':result['raw_artifact_hash']}


def create_episode(db, body):
    p,h,b=body.get('project_id'),body.get('hardware_id'),body.get('budget',8)
    if any(type(x) is not int or x<=0 for x in (p,h,b)) or b>64: raise ValueError('invalid scope or budget (1–64)')
    device=db.get(Hardware,h)
    if not db.get(Project,p) or not device or device.is_demo: raise ValueError('real registered hardware and project required')
    c={k:validate_artifact_hash(body.get(k),k) for k in ('reference_hash','test_manifest_hash','workload_hash')}
    c['kernel_key']=body.get('kernel_key')
    if not isinstance(c['kernel_key'],str) or not c['kernel_key'].strip() or len(c['kernel_key'])>240: raise ValueError('kernel_key required')
    c['numeric_contract']=body.get('numeric_contract','numerical_equivalent')
    if c['numeric_contract'] not in ('numerical_equivalent','deterministic','bitexact'): raise ValueError('unknown numerical contract')
    if "execution_atom_binding" in body:
        from .execution_atoms import prepare_rsi_binding
        c["execution_atom_binding"] = prepare_rsi_binding(db, body["execution_atom_binding"], c["workload_hash"], c["kernel_key"], c["numeric_contract"])
    row=KernelRSIEpisode(project_id=p,hardware_id=h,budget=b,contract_json=json.dumps(c)); db.add(row); db.flush(); return row


def lock_episode(db,e):
    changed=db.execute(update(KernelRSIEpisode).where(KernelRSIEpisode.id==e.id,KernelRSIEpisode.revision==e.revision).values(revision=e.revision+1))
    if changed.rowcount!=1: raise ValueError('concurrent update; retry')


def propose(db,e,body):
    source=validate_artifact_hash(body.get('source_hash'),'source_hash')
    level=body.get('level'); direction=body.get('direction'); hypothesis=body.get('hypothesis')
    if level not in ('L1','L2','L3') or not isinstance(direction,str) or not direction.strip() or not isinstance(hypothesis,str) or not hypothesis.strip() or len(hypothesis)>8000 or len(direction)>120: raise ValueError('level, direction and hypothesis required')
    fp=canonical_hash({'source_hash':source})
    lock_episode(db,e)
    old=db.query(KernelRSITrial).filter_by(episode_id=e.id,fingerprint=fp).first()
    if old: return old
    n=db.query(KernelRSITrial).filter_by(episode_id=e.id).count()
    if n>=e.budget: raise ValueError('episode budget exhausted')
    data={'source_hash':source,'level':level,'direction':direction.strip().lower(),'hypothesis':hypothesis}
    if body.get('profile_job_id'):
        profile=signed_result(db,body['profile_job_id'],e.project_id,e.hardware_id,'capture_profile')
        c=json.loads(e.contract_json)
        if any(profile.get(k)!=c[k] for k in ('kernel_key','workload_hash')): raise ValueError('profile workload mismatch')
        data['diagnosis']=diagnosis(profile)
    t=KernelRSITrial(episode_id=e.id,ordinal=n+1,fingerprint=fp,hypothesis_json=json.dumps(data)); db.add(t); db.flush(); return t


def dispatch(db,e,t,operation,request):
    if operation not in STAGES or not isinstance(request,dict): raise ValueError('invalid operation/request')
    lock_episode(db,e)
    db.refresh(t)
    if t.status in ('accepted','rejected','blocked'): raise ValueError('terminal trial')
    jobs=json.loads(t.jobs_json); c=json.loads(e.contract_json); h=json.loads(t.hypothesis_json)
    if operation in jobs:
        row=db.get(HardwareExecutionJob,jobs[operation])
        if canonical_hash(request)!=row.request_sha256: raise ValueError('stage already dispatched with different request')
        return row
    idx=STAGES.index(operation)
    if idx:
        report=audit_kernel_evidence(db,e.project_id,e.hardware_id,jobs)
        if len([s for s in report['stages'] if s['status']=='passed'])!=idx: raise ValueError('prior stages must pass')
    if request.get('source_hash')!=h['source_hash']: raise ValueError('candidate source mismatch')
    for k in ({'run_kernel':('reference_hash','test_manifest_hash'),'capture_profile':('kernel_key','workload_hash'),'autotune_kernel':('reference_hash','test_manifest_hash','kernel_key','workload_hash'),'benchmark_kernel':('kernel_key','workload_hash')}.get(operation,())):
        if request.get(k)!=c[k]: raise ValueError('contract mismatch: '+k)
    row=enqueue_hardware_job(db,project_id=e.project_id,hardware_id=e.hardware_id,operation=operation,request=request)
    jobs[operation]=row.id; t.jobs_json=json.dumps(jobs); t.status='running'; return row


def evaluate(db,e,t):
    lock_episode(db,e); db.refresh(t)
    if t.status in ('accepted','rejected','blocked'): return json.loads(t.report_json)
    jobs=json.loads(t.jobs_json); report=audit_kernel_evidence(db,e.project_id,e.hardware_id,jobs)
    c=json.loads(e.contract_json)
    report['numeric_contract']=c['numeric_contract']
    if report['optimization_accepted']:
        # Existing Worker contract only proves tolerance-based correctness.
        if c['numeric_contract']!='numerical_equivalent':
            report['optimization_accepted']=False; report['contract_blocker']='independent deterministic/bitexact Worker evidence not implemented'; t.status='blocked'
        else:
            t.status='accepted'
            # Explicit opt-in only. Historical knowledge is not a deployment
            # promotion or a new execution permission. Fail closed on stale binding.
            binding = c.get("execution_atom_binding")
            if binding:
                from .execution_atoms import prepare_rsi_binding, learn
                try:
                    current = prepare_rsi_binding(db, {"contract":binding["contract"],"kernel_id":binding["kernel_id"]},
                        c["workload_hash"], c["kernel_key"], c["numeric_contract"])
                    if current != binding:
                        raise ValueError("execution atom/source changed during trial")
                    db.flush()
                    report["execution_atom_learning"] = learn(db, {"contract":binding["contract"],"kernel_id":binding["kernel_id"],"trial_id":t.id})
                except ValueError as exc:
                    report["execution_atom_learning"] = {"status":"not_recorded","reason":str(exc),"execution_authorized":False}
    elif any(not db.get(HardwareExecutionJob,j) or db.get(HardwareExecutionJob,j).status in ('failed','cancelled','blocked') for j in jobs.values()): t.status='rejected'
    elif len(jobs)==len(STAGES) and all(db.get(HardwareExecutionJob,j).status=='completed' for j in jobs.values()): t.status='rejected'
    t.report_json=json.dumps(report); return report


def compare_outputs(reference,candidate,*,atol=0.0,rtol=0.0,contract='numerical_equivalent'):
    """Offline float64 comparator, never Worker attestation or native dtype BitExact proof."""
    if contract not in ('numerical_equivalent','bitexact'): raise ValueError('unsupported offline contract')
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<0 for x in (atol,rtol)): raise ValueError('invalid tolerance')
    if not isinstance(reference,list) or not isinstance(candidate,list) or not 0<len(reference)==len(candidate)<=100000: raise ValueError('equal nonempty bounded arrays required')
    failures=0; max_abs=0.0; bit_diffs=0
    for a,b in zip(reference,candidate):
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in (a,b)): raise ValueError('finite numeric values required')
        a,b=float(a),float(b); delta=abs(a-b)
        if not math.isfinite(delta): raise ValueError('difference overflow')
        threshold=atol+rtol*abs(a)
        if not math.isfinite(threshold): raise ValueError('tolerance overflow')
        max_abs=max(max_abs,delta); different=struct.pack('>d',a)!=struct.pack('>d',b); bit_diffs+=different
        failures+=bool(different if contract=='bitexact' else delta>threshold)
    return {'passed':failures==0,'failed_elements':failures,'max_abs_error':max_abs,'float64_bit_differences':bit_diffs,'evidence_mode':'offline_caller_arrays','promotion_authorized':False}


def execute_action(db,body,project_scope=None):
    action=body.get('action'); pid=body.get('project_id')
    if project_scope is not None and pid not in (None,project_scope): raise ValueError('project scope violation')
    if action=='feedback':
        project=project_scope or pid
        if type(project)!=int or project<1:raise ValueError('project required')
        rows=db.query(KernelRSIEpisode,KernelRSITrial).join(KernelRSITrial,KernelRSITrial.episode_id==KernelRSIEpisode.id).filter(KernelRSIEpisode.project_id==project)
        if body.get('episode_id') is not None:
            rows=rows.filter(KernelRSIEpisode.id==body['episode_id'])
        return [dict(episode=e.id,trial=t.id,status=t.status,kernel=json.loads(e.contract_json)['kernel_key'],
                feedback=json.loads(t.report_json).get('dense_feedback')) for e,t in rows.order_by(KernelRSITrial.id.desc()).limit(30)]
    if action=='abba':
        from .kernel_rsi_metrics import abba
        return abba(body.get('blocks'))
    if action=='native_bits':
        from .kernel_rsi_metrics import native_bits
        return native_bits(body.get('reference'),body.get('candidate'),body.get('dtype'))
    if action=='compare': return compare_outputs(body.get('reference'),body.get('candidate'),atol=body.get('atol',0),rtol=body.get('rtol',0),contract=body.get('contract','numerical_equivalent'))
    if action=='create':
        e=create_episode(db,{**body,'project_id':project_scope or pid}); return {'episode_id':e.id,'budget':e.budget}
    e=db.get(KernelRSIEpisode,body.get('episode_id'))
    if not e or e.project_id!=(project_scope or pid): raise ValueError('episode not found in project')
    if action=='get':
        return {'episode_id':e.id,'contract':json.loads(e.contract_json),'budget':e.budget,'trials':[{'id':t.id,'status':t.status,'hypothesis':json.loads(t.hypothesis_json),'jobs':json.loads(t.jobs_json),'report':json.loads(t.report_json)} for t in db.query(KernelRSITrial).filter_by(episode_id=e.id).order_by(KernelRSITrial.ordinal)]}
    if action=='submit':
        from .kernel_rsi_controller import submit
        return submit(db,e,body)
    if action=='propose':
        t=propose(db,e,body); return {'trial_id':t.id,'status':t.status}
    t=db.get(KernelRSITrial,body.get('trial_id'))
    if not t or t.episode_id!=e.id: raise ValueError('trial scope mismatch')
    if action=='advance':
        from .kernel_rsi_controller import advance
        return advance(db,e,t)
    if action=='dispatch':
        if json.loads(t.hypothesis_json).get('controller'): raise ValueError('managed trial requires advance')
        return {'job_id':dispatch(db,e,t,body.get('operation'),body.get('request')).id}
    if action=='evaluate': return evaluate(db,e,t)
    raise ValueError('unknown action')
