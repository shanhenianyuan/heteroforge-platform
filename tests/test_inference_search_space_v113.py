import pytest
from backend.app.services.inference_search_space import SEED,generate,execute_action
from backend.app.db import Base
from backend.app.models import Project,Hardware
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

def test_seed_and_bounded_search():
    assert {"attention","kv_cache","moe","speculative_decoding","prefill","decode","pd","compiler"} <= SEED.keys()
    space=SEED['attention']; n,rows=generate(space,space,5,42)
    assert n==36 and len(rows)==5 and len({r['candidate_digest'] for r in rows})==5
    assert generate(space,space,5,42)==(n,rows)

def test_constraints_and_large_space():
    with pytest.raises(ValueError): generate({'a':[1]},{'a':[True]})
    with pytest.raises(ValueError): generate({'a':[1]},{'a':[1]},129)
    space={f'a{i}':list(range(64)) for i in range(32)}
    assert len(generate(space,space,128)[1])==128

def test_revision_scope_and_persistence():
    engine=create_engine('sqlite://');Base.metadata.create_all(engine)
    with Session(engine) as db:
        p=Project(name='test'); h=Hardware(name='test',vendor='test',is_demo=False);db.add_all([p,h]);db.flush();pid=p.id;hid=h.id
        args={'action':'extend','project_id':pid,'object':'attention','domain':{'tile':[32,64]}}
        r=execute_action(db,args); assert execute_action(db,args)==r;db.commit()
    with Session(engine) as db:
        result=execute_action(db,{'action':'generate','project_id':pid,'object':'attention','revision_id':r['revision_id'],'hardware_id':hid,'supported':{'tile':[64]}})
        assert result['candidates'][0]['config']=={'tile':64} and not result['execution_authorized']
        with pytest.raises(ValueError): execute_action(db,args,project_scope=pid+1)
        with pytest.raises(ValueError): execute_action(db,{'action':'learn','project_id':pid,'object':'attention','job_id':999})
