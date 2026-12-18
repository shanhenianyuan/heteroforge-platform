import sys,time,uuid
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from app.trusted_evolution.controller import Controller,canonical,digest

@pytest.fixture
def setup(tmp_path):
    keys={r:Ed25519PrivateKey.generate() for r in ['administrator','proposer','verifier','observer','actuator']}
    policy={'required':['quality'],'max_ttl':600}
    trust={r:{'role':r,'assets':['a'],'key':k.public_key().public_bytes_raw().hex(),'policy':policy,'kinds':['quality']} for r,k in keys.items()}
    c=Controller(tmp_path/'tec.db',trust)
    def sign(role,action,**kw):
        p=dict(actor=role,role=role,asset='a',action=action,issued_at=time.time(),nonce=uuid.uuid4().hex,**kw)
        return {'payload':p,'signature':keys[role].sign(canonical(p)).hex()}
    g='a'*64; b='b'*64
    c.register(sign('administrator','register',genesis=g))
    contract=dict(parent=g,genesis=g,candidate=b,policy=digest(policy),required=['quality'],ttl=300)
    eid=c.propose(sign('proposer','propose',contract=contract))
    return c,sign,contract,eid

def test_lifecycle(setup):
    c,s,k,e=setup
    c.submit(s('verifier','evidence',evolution=e,contract=digest(k),candidate=k['candidate'],kind='quality',result='pass',artifact='c'*64))
    c.reconcile(); assert not c.snapshot()['commands']
    c.observe(s('observer','observe',actual=k['parent'],fence=0)); c.reconcile(); c.reconcile()
    cmd,=c.snapshot()['commands']; assert cmd['fence']==1
    with pytest.raises(ValueError): c.receipt(s('actuator','receipt',command=cmd['id'],fence=1,actual=k['candidate']))
    c.observe(s('observer','observe',actual=k['candidate'],fence=1)); c.receipt(s('actuator','receipt',command=cmd['id'],fence=1,actual=k['candidate']))
    assert c.snapshot()['assets'][0]['active']==k['candidate']
    c.rollback(s('administrator','rollback',evolution=e)); cmd,=c.snapshot()['commands']
    c.observe(s('observer','observe',actual=k['parent'],fence=2)); c.receipt(s('actuator','receipt',command=cmd['id'],fence=2,actual=k['parent']))
    assert c.snapshot()['evolutions'][0]['state']=='ROLLED_BACK'; assert c.audit()['count']>=8

def test_replay_and_tamper(setup):
    c,s,k,e=setup; msg=s('observer','observe',actual=k['parent'],fence=0); c.observe(msg)
    with pytest.raises(ValueError): c.observe(msg)
    msg=s('observer','observe',actual=k['parent'],fence=0); msg['payload']['actual']=k['candidate']
    with pytest.raises(ValueError): c.observe(msg)

def test_reject(setup):
    c,s,k,e=setup
    c.submit(s('verifier','evidence',evolution=e,contract=digest(k),candidate=k['candidate'],kind='quality',result='fail',artifact='c'*64)); c.reconcile()
    assert c.snapshot()['evolutions'][0]['state']=='REJECTED'
