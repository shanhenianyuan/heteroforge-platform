"""Read-only promotion audit using persisted, signed Worker results, not caller flags."""
import json
from ..models import HardwareExecutionJob, AgentKernelBenchmarkRecord, AgentKernelBenchmarkBaseline
from ..adapters.contracts import (validate_compile_evidence, validate_correctness_evidence,
    validate_profile_evidence, validate_kernel_benchmark_evidence, validate_fingerprint)
from .hardware_jobs import verify_worker_attestation, canonical_hash
from .model_hardware_profiles import evaluate_validation_state

STAGES = ('compile_kernel', 'run_kernel', 'capture_profile', 'autotune_kernel', 'benchmark_kernel')

def audit_kernel_evidence(db, project_id, hardware_id, job_ids):
    if type(project_id) is not int or project_id <= 0 or type(hardware_id) is not int or hardware_id <= 0:
        raise ValueError('positive project_id and hardware_id required')
    if not isinstance(job_ids, dict) or set(job_ids)-set(STAGES):
        raise ValueError('job_ids must map supported operation names to job IDs')
    flags = {}; reports = []; prior = {}; fingerprint = None
    for op in STAGES:
        jid = job_ids.get(op)
        try:
            if type(jid) is not int or jid <= 0: raise ValueError('missing job ID')
            row = db.get(HardwareExecutionJob, jid)
            if not row or (row.project_id,row.hardware_id,row.operation,row.status) != (project_id,hardware_id,op,'completed'):
                raise ValueError('job scope, operation or completion mismatch')
            result = json.loads(row.result_json); request = json.loads(row.request_json)
            sig = result.get('worker_attestation', {})
            if (canonical_hash(request) != row.request_sha256 or sig.get('job_id') != jid or
                sig.get('operation') != op or sig.get('request_sha256') != row.request_sha256 or
                not verify_worker_attestation(sig, evidence=result)):
                raise ValueError('invalid Worker evidence binding')
            fp = validate_fingerprint(result.get('hardware_fingerprint'))
            if fingerprint is not None and fp != fingerprint: raise ValueError('device/software fingerprint mismatch')
            fingerprint = fp
            if op == 'compile_kernel':
                validate_compile_evidence(result)
                if result['source_hash'] != request.get('source_hash'): raise ValueError('compile source mismatch')
                flags['compile_real'] = True
            else:
                if result.get('source_hash') != prior['compile_kernel']['source_hash']: raise ValueError('source mismatch')
                if op == 'run_kernel':
                    validate_correctness_evidence(result)
                    if result['executed_artifact_hash'] != prior['compile_kernel']['artifact_hash']: raise ValueError('compiled binary mismatch')
                    flags.update(execution_real=True, correctness_passed=True)
                elif op == 'capture_profile':
                    validate_profile_evidence(result)
                    if result['executed_artifact_hash'] != prior['run_kernel']['executed_artifact_hash']: raise ValueError('profile binary mismatch')
                    flags['profiler_attribution'] = True
                elif op == 'autotune_kernel':
                    validate_kernel_benchmark_evidence(result)
                    if result.get('status') != 'completed': raise ValueError('no valid tuning candidate')
                    correct = result.get('best', {}).get('correctness', {})
                    validate_correctness_evidence(correct)
                    for field in ('source_hash','reference_hash','test_manifest_hash'):
                        if correct.get(field) != prior['run_kernel'].get(field): raise ValueError('tuning correctness scope mismatch')
                    if correct['executed_artifact_hash'] != result['executed_artifact_hash'] or validate_fingerprint(correct['hardware_fingerprint']) != fp:
                        raise ValueError('tuning candidate mismatch')
                    if any(result.get(k) != prior['capture_profile'].get(k) for k in ('kernel_key','workload_hash')): raise ValueError('tuning workload mismatch')
                    flags['autotune_completed'] = True
                else:
                    validate_kernel_benchmark_evidence(result)
                    if any(result.get(k) != prior['autotune_kernel'].get(k) for k in ('kernel_key','workload_hash','executed_artifact_hash')): raise ValueError('benchmark candidate mismatch')
                    record = db.query(AgentKernelBenchmarkRecord).filter_by(job_id=jid,project_id=project_id,hardware_id=hardware_id).first()
                    baseline = db.get(AgentKernelBenchmarkBaseline, record.baseline_id) if record and record.baseline_id else None
                    if not baseline or baseline.status != 'approved' or baseline.project_id != project_id or baseline.hardware_id != hardware_id or record.gate_status != 'passed' or result.get('performance_regression',{}).get('gate_status') != 'passed':
                        raise ValueError('approved regression baseline required')
                    if baseline.kernel_key != result['kernel_key'] or baseline.workload_hash != result['workload_hash'] or baseline.fingerprint_key != canonical_hash(result['hardware_fingerprint']): raise ValueError('baseline scope mismatch')
                    if result['metrics']['p95_us'] >= baseline.p95_us: raise ValueError('no measured p95 improvement over baseline')
                    flags['regression_passed'] = True
            prior[op] = result
            reports.append({'operation':op,'job_id':jid,'status':'passed'})
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            reports.append({'operation':op,'job_id':jid,'status':'blocked','reason':str(exc)})
            break
    from .dense_feedback import worker
    return {"dense_feedback":worker(prior,reports),**evaluate_validation_state(flags),'evidence_mode':'persisted_worker_attestation','stages':reports,'project_id':project_id,'hardware_id':hardware_id}
