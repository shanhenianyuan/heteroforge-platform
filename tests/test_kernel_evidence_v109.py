import pytest
from app.services.kernel_evidence import audit_kernel_evidence
from app.services.kernel_autotune import expand_search_space
from app.adapters.contracts import validate_correctness_evidence, EvidenceContractError

def test_missing_job_blocks_gate():
    result = audit_kernel_evidence(None, 1, 1, {})
    assert result['optimization_accepted'] is False
    assert result['stages'][0]['status'] == 'blocked'

def test_invalid_scope():
    with pytest.raises(ValueError): audit_kernel_evidence(None, True, 1, {})

def test_search_bound_and_dedup():
    assert expand_search_space({'tile_m':[16,16]}) == [{'tile_m':16}]
    with pytest.raises(ValueError): expand_search_space({'tile_m':list(range(1,7)), 'tile_n':list(range(1,7))}, 1000)

@pytest.mark.parametrize('tol',[float('nan'),float('inf'),True,-1])
def test_invalid_tolerance(tol):
    fp = dict.fromkeys(('vendor','device_sku','driver_version','runtime_version','compiler_version','sdk_version','framework_version'),'verified')
    result = dict(status='passed',is_real_execution=True,hardware_fingerprint=fp,source_hash='a'*64,executed_artifact_hash='b'*64,reference_hash='c'*64,test_manifest_hash='d'*64,tested_cases=1,passed_cases=1,max_abs_error=0,max_rel_error=0,absolute_tolerance=tol,relative_tolerance=0)
    with pytest.raises(EvidenceContractError): validate_correctness_evidence(result)
