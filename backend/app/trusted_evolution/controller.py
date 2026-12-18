"""Transactional reference controller. Separate SQLite store, signed external actors.
No business execution or self-issued verification evidence.
"""
import hashlib, json, sqlite3, time, uuid, re
from contextlib import contextmanager
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'invalid digest')
    return value


class Controller:
    def __init__(self, path, trust):
        self.path = str(path)
        self.trust = json.loads(canonical(trust))
        with self.tx() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS assets(id TEXT PRIMARY KEY, genesis TEXT NOT NULL, active TEXT NOT NULL, fence INTEGER NOT NULL DEFAULT 0, pending TEXT, observed TEXT);
            CREATE TABLE IF NOT EXISTS evolutions(id TEXT PRIMARY KEY, asset TEXT NOT NULL, contract TEXT NOT NULL, hash TEXT NOT NULL, state TEXT NOT NULL, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS evidence(evolution TEXT, kind TEXT, payload TEXT NOT NULL, PRIMARY KEY(evolution,kind));
            CREATE TABLE IF NOT EXISTS nonces(actor TEXT, nonce TEXT, PRIMARY KEY(actor,nonce));
            CREATE TABLE IF NOT EXISTS commands(id TEXT PRIMARY KEY, evolution TEXT NOT NULL, payload TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS ledger(seq INTEGER PRIMARY KEY, previous TEXT NOT NULL, body TEXT NOT NULL, hash TEXT NOT NULL);''')

    @contextmanager
    def tx(self):
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def event(self, db, kind, data):
        last = db.execute('SELECT hash FROM ledger ORDER BY seq DESC LIMIT 1').fetchone()
        prev = last[0] if last else '0'*64
        body = {'kind':kind,'data':data,'time':time.time()}
        db.execute('INSERT INTO ledger(previous,body,hash) VALUES(?,?,?)',(prev,canonical(body).decode(),digest([prev,body])))

    def signed(self, db, envelope, role, asset):
        p = envelope['payload']; actor = p['actor']; entry = self.trust.get(actor,{})
        require(entry.get('role') == role and asset in entry.get('assets',[]), 'untrusted actor or scope')
        require(p['asset']==asset and p['role']==role, 'scope mismatch')
        require(type(p['issued_at']) in (int,float) and abs(time.time()-p['issued_at']) <= 300, 'stale message')
        require(isinstance(p['nonce'],str) and 16 <= len(p['nonce']) <= 128, 'invalid nonce')
        try:
            Ed25519PublicKey.from_public_bytes(bytes.fromhex(entry['key'])).verify(bytes.fromhex(envelope['signature']),canonical(p))
        except Exception as exc:
            raise ValueError('invalid signature') from exc
        require(not db.execute('SELECT 1 FROM nonces WHERE actor=? AND nonce=?',(actor,p['nonce'])).fetchone(),'replay')
        db.execute('INSERT INTO nonces VALUES(?,?)',(actor,p['nonce']))
        return p

    def asset(self, db, asset):
        a=db.execute('SELECT * FROM assets WHERE id=?',(asset,)).fetchone(); require(a is not None,'unknown asset'); return a

    def evolution(self, db, eid):
        e=db.execute('SELECT * FROM evolutions WHERE id=?',(eid,)).fetchone(); require(e is not None,'unknown evolution'); return e,json.loads(e['contract'])

    def register(self, envelope):
        asset=envelope['payload']['asset']
        with self.tx() as db:
            p=self.signed(db,envelope,'administrator',asset); require(p['action']=='register','wrong action')
            g=fingerprint(p['genesis']); db.execute('INSERT INTO assets(id,genesis,active) VALUES(?,?,?)',(asset,g,g)); self.event(db,'registered',p)

    def propose(self, envelope):
        asset=envelope['payload']['asset']
        with self.tx() as db:
            p=self.signed(db,envelope,'proposer',asset); require(p['action']=='propose','wrong action'); a=self.asset(db,asset)
            c=p['contract']; require(c['parent']==a['active'] and c['genesis']==a['genesis'],'stale baseline')
            fingerprint(c['candidate']); fingerprint(c['policy']); require(c['candidate']!=c['parent'],'unchanged candidate')
            # Required evidence and maximum lifetime come from protected configuration, not proposer.
            policy=self.trust[p['actor']]['policy']; require(c['policy']==digest(policy),'policy mismatch')
            require(c['required']==policy['required'] and bool(c['required']),'evidence requirements mismatch')
            require(type(c['ttl']) is int and 0<c['ttl']<=policy['max_ttl'],'invalid lifetime')
            if policy.get("bind_artifacts") or "artifacts" in c:
                require(set(c.get("artifacts",{}))==set(c["required"]),"missing bound evidence")
                for artifact in c["artifacts"].values(): fingerprint(artifact)
            eid=uuid.uuid4().hex; h=digest(c)
            db.execute('INSERT INTO evolutions VALUES(?,?,?,?,?,?)',(eid,asset,canonical(c).decode(),h,'EVIDENCE_PENDING',time.time())); self.event(db,'proposed',{'id':eid,'contract':c,'actor':p['actor']}); return eid

    def submit(self, envelope):
        with self.tx() as db:
            eid=envelope['payload']['evolution']; e,c=self.evolution(db,eid); p=self.signed(db,envelope,'verifier',e['asset'])
            require(p['action']=='evidence' and e['state']=='EVIDENCE_PENDING','invalid evidence state')
            require(p['contract']==e['hash'] and p['candidate']==c['candidate'],'evidence mismatch')
            require(p['kind'] in c['required'] and p['kind'] in self.trust[p['actor']].get('kinds',[]),'invalid evidence kind')
            require(p['result'] in ('pass','fail'),'invalid result'); fingerprint(p['artifact'])
            if "artifacts" in c and p["result"]=="pass":
                require(p["artifact"]==c["artifacts"][p["kind"]],"artifact mismatch")
            db.execute('INSERT INTO evidence VALUES(?,?,?)',(eid,p['kind'],canonical(envelope).decode())); self.event(db,'evidence',envelope)

    def reconcile(self):
        with self.tx() as db:
            for e in db.execute("SELECT * FROM evolutions WHERE state='EVIDENCE_PENDING' ORDER BY created").fetchall():
                c=json.loads(e['contract']); a=self.asset(db,e['asset']); eid=e['id']
                proofs={r['kind']:json.loads(r['payload'])['payload']['result'] for r in db.execute('SELECT * FROM evidence WHERE evolution=?',(eid,))}
                if time.time()>e['created']+c['ttl'] or a['active']!=c['parent'] or 'fail' in proofs.values():
                    db.execute("UPDATE evolutions SET state='REJECTED' WHERE id=?",(eid,)); self.event(db,'rejected',{'id':eid}); continue
                if a['pending'] or a['observed']!=a['active'] or not all(proofs.get(k)=='pass' for k in c['required']): continue
                self.command(db,e,c['candidate'],'activate')

    def command(self,db,e,target,action):
        a=self.asset(db,e['asset']); require(not a['pending'],'command already pending'); cid=uuid.uuid4().hex
        p={'id':cid,'evolution':e['id'],'asset':e['asset'],'target':target,'fence':a['fence']+1,'action':action}
        db.execute('UPDATE assets SET pending=?,fence=? WHERE id=?',(cid,p['fence'],e['asset']))
        db.execute('INSERT INTO commands(id,evolution,payload) VALUES(?,?,?)',(cid,e['id'],canonical(p).decode()))
        db.execute('UPDATE evolutions SET state=? WHERE id=?',('ACTIVATING' if action=='activate' else 'ROLLBACK_PENDING',e['id'])); self.event(db,'command',p)

    def observe(self,envelope):
        asset=envelope['payload']['asset']
        with self.tx() as db:
            p=self.signed(db,envelope,'observer',asset); require(p['action']=='observe','wrong action'); a=self.asset(db,asset); fingerprint(p['actual'])
            require(p['fence']==a['fence'],'stale observation'); db.execute('UPDATE assets SET observed=? WHERE id=?',(p['actual'],asset)); self.event(db,'observation',envelope)

    def receipt(self,envelope):
        asset=envelope['payload']['asset']
        with self.tx() as db:
            p=self.signed(db,envelope,'actuator',asset); require(p['action']=='receipt','wrong action'); a=self.asset(db,asset)
            require(a['pending']==p['command'] and p['fence']==a['fence'],'stale receipt')
            row=db.execute('SELECT * FROM commands WHERE id=?',(p['command'],)).fetchone(); cmd=json.loads(row['payload']); require(p['actual']==cmd['target'] and a['observed']==cmd['target'],'target not independently observed')
            db.execute('UPDATE assets SET active=?,pending=NULL WHERE id=?',(cmd['target'],asset)); db.execute('UPDATE commands SET done=1 WHERE id=?',(cmd['id'],)); db.execute('UPDATE evolutions SET state=? WHERE id=?',('TRUSTED_ACTIVE' if cmd['action']=='activate' else 'ROLLED_BACK',cmd['evolution'])); self.event(db,'confirmed',envelope)

    def rollback(self,envelope):
        asset=envelope['payload']['asset']
        with self.tx() as db:
            p=self.signed(db,envelope,'administrator',asset); require(p['action']=='rollback','wrong action'); e,c=self.evolution(db,p['evolution']); a=self.asset(db,asset)
            require(e['asset']==asset and e['state']=='TRUSTED_ACTIVE' and a['active']==c['candidate'],'not active version'); self.command(db,e,c['parent'],'rollback')

    def snapshot(self):
        with self.tx() as db:
            return {'assets':[dict(r) for r in db.execute('SELECT * FROM assets')], 'evolutions':[dict(r) for r in db.execute('SELECT * FROM evolutions')], 'commands':[json.loads(r['payload']) for r in db.execute('SELECT * FROM commands WHERE done=0')]}

    def audit(self):
        with self.tx() as db:
            prev='0'*64; count=0
            for r in db.execute('SELECT * FROM ledger ORDER BY seq'):
                require(r['previous']==prev and r['hash']==digest([prev,json.loads(r['body'])]),'ledger integrity failure'); prev=r['hash']; count+=1
            return {'count':count,'head':prev}
