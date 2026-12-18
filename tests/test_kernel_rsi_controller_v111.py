from test_kernel_rsi_v110 import store
from app.services.kernel_rsi import execute_action
from app.models import HardwareExecutionJob
import pytest


def test_controller_restart_and_block(store):
    db,p,h=store
    e=execute_action(db,dict(action='create',project_id=p,hardware_id=h,kernel_key='add',reference_hash='a'*64,test_manifest_hash='b'*64,workload_hash='c'*64))['episode_id']
    base=dict(project_id=p,episode_id=e)
    proposal=dict(**base,action='submit',source_code='// test fixture',level='L1',direction='tile',hypothesis='reuse',options={'search_space':{'tile_m':[16]}})
    t=execute_action(db,proposal)['trial_id']; db.commit()
    assert execute_action(db,proposal)['trial_id']==t
    advance=dict(**base,action='advance',trial_id=t)
    j=execute_action(db,advance)['job_id']; db.commit(); db.expire_all()
    assert execute_action(db,advance)==dict(state='waiting',operation='compile_kernel',job_id=j)
    db.get(HardwareExecutionJob,j).status='blocked'; db.commit()
    assert execute_action(db,advance)['state']=='blocked'; db.commit()
    assert execute_action(db,advance)['state']=='blocked'


def test_controller_rejects_unbounded_options(store):
    db,p,h=store
    e=execute_action(db,dict(action='create',project_id=p,hardware_id=h,kernel_key='add',reference_hash='a'*64,test_manifest_hash='b'*64,workload_hash='c'*64))['episode_id']
    with pytest.raises(ValueError):
        execute_action(db,dict(action='submit',project_id=p,episode_id=e,source_code='x',level='L1',direction='tile',hypothesis='reuse',options={'command':'bad'}))


def test_offline_metrics():
    from app.services.kernel_rsi_metrics import abba,native_bits
    assert abba([[10,5,5,10]]*5)['positive_blocks']==5
    assert not abba([[10,5,5,10]]*5)['promotion_authorized']
    assert native_bits('0000','0080','bf16')['different_bits']==1
    assert not native_bits('0000','0080','bf16')['passed']
    with pytest.raises(ValueError): abba([[1,0,1,1]]*5)


def test_worker_tick_dispatches(store,monkeypatch):
    from app import kernel_rsi_worker
    from sqlalchemy.orm import sessionmaker
    db,p,h=store
    e=execute_action(db,dict(action='create',project_id=p,hardware_id=h,kernel_key='add',reference_hash='a'*64,test_manifest_hash='b'*64,workload_hash='c'*64))['episode_id']
    t=execute_action(db,dict(action='submit',project_id=p,episode_id=e,source_code='// fixture',level='L1',direction='tile',hypothesis='reuse',options={'search_space':{'tile_m':[16]}}))['trial_id']; db.commit()
    monkeypatch.setattr(kernel_rsi_worker,'SessionLocal',sessionmaker(bind=db.bind))
    kernel_rsi_worker.tick(); kernel_rsi_worker.tick(); db.expire_all()
    assert db.query(HardwareExecutionJob).count()==1
