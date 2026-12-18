"""Optional CPU-side reconciler; GPU execution stays in Hardware Worker."""
import logging
import time
from .db import SessionLocal
from .models import KernelRSIEpisode, KernelRSITrial
from .services.kernel_rsi_controller import advance
import json

log=logging.getLogger(__name__)


def tick():
    with SessionLocal() as db:
        ids=[r[0] for r in db.query(KernelRSITrial.id).filter(KernelRSITrial.status.in_(['proposed','running'])).order_by(KernelRSITrial.id).all()]
    for tid in ids:
        with SessionLocal() as db:
            try:
                t=db.get(KernelRSITrial,tid)
                if not t or not json.loads(t.hypothesis_json).get('controller'): continue
                e=db.get(KernelRSIEpisode,t.episode_id)
                if e is None: continue
                advance(db,e,t); db.commit()
            except Exception:
                db.rollback(); log.exception('RSI reconciliation failed for trial %s',tid)


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    while True:
        tick(); time.sleep(5)
