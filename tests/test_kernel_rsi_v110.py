import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.db import Base
from app.models import Project, Hardware, KernelRSIEpisode, KernelRSITrial
from app.services.kernel_rsi import execute_action, compare_outputs

@pytest.fixture
def store():
    engine=create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        p=Project(name='test'); h=Hardware(vendor='NVIDIA',name='fixture',is_demo=False)
        db.add_all([p,h]); db.flush()
        yield db,p.id,h.id
    engine.dispose()

def test_episode_dispatch_resume_and_budget(store):
    db,p,h=store
    c={'project_id':p,'hardware_id':h,'kernel_key':'matmul','reference_hash':'a'*64,'test_manifest_hash':'b'*64,'workload_hash':'c'*64,'budget':1}
    e=execute_action(db,{'action':'create',**c})['episode_id']; db.commit()
    base={'project_id':p,'episode_id':e}
    proposal={**base,'action':'propose','source_hash':'d'*64,'level':'L1','direction':'tile','hypothesis':'increase reuse'}
    t=execute_action(db,proposal)['trial_id']; db.commit()
    assert execute_action(db,proposal)['trial_id']==t
    with pytest.raises(ValueError,match='budget'): execute_action(db,{**proposal,'source_hash':'e'*64})
    db.rollback()
    args={**base,'action':'dispatch','trial_id':t,'operation':'compile_kernel','request':{'source_hash':'d'*64}}
    j=execute_action(db,args)['job_id']; db.commit()
    assert execute_action(db,args)['job_id']==j
    with pytest.raises(ValueError,match='prior stages'): execute_action(db,{**args,'operation':'run_kernel'})
    db.rollback()
    assert execute_action(db,{**base,'action':'get'})['trials'][0]['jobs']['compile_kernel']==j
    assert not execute_action(db,{**base,'action':'evaluate','trial_id':t})['optimization_accepted']
    with pytest.raises(ValueError): execute_action(db,{**base,'action':'get','project_id':p+1})

def test_offline_numeric_contract():
    assert compare_outputs([1.0],[1.001],atol=.01)['passed']
    assert not compare_outputs([0.0],[-0.0],contract='bitexact')['passed']
    assert not compare_outputs([1],[1])['promotion_authorized']
    with pytest.raises(ValueError): compare_outputs([float('nan')],[1])
    with pytest.raises(ValueError): compare_outputs([1],[1],atol=-1)
