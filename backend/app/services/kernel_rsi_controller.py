"""Restart-safe, bounded reconciliation of an explicitly submitted experiment.
No model calls or GPU work inside the API transaction.
"""
import hashlib
import json
from .kernel_rsi import dispatch, evaluate, signed_result, propose
from .kernel_evidence import STAGES, audit_kernel_evidence
from .kernel_autotune import expand_search_space
from ..models import HardwareExecutionJob


def submit(db, episode, body):
    source = body.get('source_code')
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 500000:
        raise ValueError('bounded source_code required')
    digest = hashlib.sha256(source.encode()).hexdigest()
    if body.get('source_hash', digest) != digest:
        raise ValueError('source digest mismatch')
    options = body.get('options', {})
    if not isinstance(options, dict) or set(options) - {'architecture','optimization','framework_version','reference_artifact_id','search_space'}:
        raise ValueError('unsupported controller options')
    expand_search_space(options.get('search_space', {}))
    trial = propose(db, episode, {**body, 'source_hash': digest})
    hypothesis = json.loads(trial.hypothesis_json)
    spec = {'source_code':source,'options':options}
    if 'controller' in hypothesis and hypothesis['controller'] != spec:
        raise ValueError('candidate already has different execution options')
    if 'controller' not in hypothesis and json.loads(trial.jobs_json):
        raise ValueError('cannot attach controller to dispatched trial')
    hypothesis['controller'] = spec
    trial.hypothesis_json = json.dumps(hypothesis)
    return {'trial_id':trial.id,'status':trial.status}


def advance(db, episode, trial):
    """One durable transition per call; caller commits and may safely retry."""
    h = json.loads(trial.hypothesis_json)
    spec = h.get('controller')
    if not spec:
        raise ValueError('trial has no controller specification')
    jobs = json.loads(trial.jobs_json)
    if trial.status in ('accepted','rejected','blocked'):
        return {'state':trial.status,'report':json.loads(trial.report_json)}
    for op in STAGES:
        if op not in jobs:
            break
        row = db.get(HardwareExecutionJob, jobs[op])
        if not row or row.status in ('failed','cancelled','blocked'):
            report = evaluate(db, episode, trial)
            trial.status = 'blocked' if not row or row.status == 'blocked' else 'rejected'
            return {'state':trial.status,'report':report}
        if row.status != 'completed':
            return {'state':'waiting','operation':op,'job_id':row.id}
    else:
        report = evaluate(db, episode, trial)
        return {'state':trial.status,'report':report}
    if jobs:
        report = audit_kernel_evidence(db,episode.project_id,episode.hardware_id,jobs)
        if sum(s['status']=='passed' for s in report['stages']) != len(jobs):
            evaluate(db,episode,trial)
            trial.status='rejected'
            return {'state':'rejected','report':report}
    c=json.loads(episode.contract_json)
    opts=spec['options']
    request={k:v for k,v in opts.items() if k!='search_space'}
    request.update(source_hash=h['source_hash'], **{k:c[k] for k in ('reference_hash','test_manifest_hash','kernel_key','workload_hash')})
    if op=='compile_kernel':
        request['source_code']=spec['source_code']
    else:
        compiled=signed_result(db,jobs['compile_kernel'],episode.project_id,episode.hardware_id,'compile_kernel')
        request.update(compiled_artifact_id=compiled['artifact_id'],compiled_artifact_hash=compiled['artifact_hash'])
    if op=='autotune_kernel':
        request['search_space']=opts['search_space']
    if op=='benchmark_kernel':
        tuned=signed_result(db,jobs['autotune_kernel'],episode.project_id,episode.hardware_id,'autotune_kernel')
        request['candidate_config']=tuned['best']['config']
        if tuned['executed_artifact_hash']!=request['compiled_artifact_hash']:
            # Do not guess how a vendor exposes a newly compiled tuning artifact.
            report=evaluate(db,episode,trial); trial.status='blocked'
            report['controller_blocker']='tuned binary requires explicit artifact binding'
            trial.report_json=json.dumps(report)
            return {'state':'blocked','report':report}
    job=dispatch(db,episode,trial,op,request)
    result={'state':'dispatched','operation':op,'job_id':job.id}
    if jobs:
        result['dense_feedback']=report['dense_feedback']
        trial.report_json=json.dumps(report)
    return result
