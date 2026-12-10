"""Separate queue worker process. Run with: python -m app.worker"""
from __future__ import annotations
import logging
import os
import signal
import time
from .services.task_runner import claim_next_task, run_task, requeue_stale_tasks

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("heteroforge.worker")
STOP = False


def _stop(*_):
    global STOP
    STOP = True


def main():
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    poll = float(os.getenv("HETEROFORGE_WORKER_POLL_SECONDS", "1.0"))
    stale = requeue_stale_tasks(int(os.getenv("HETEROFORGE_WORKER_STALE_SECONDS", "1800")))
    log.info("HeteroForge worker started; requeued %s stale task(s); plan-only mode unless a vendor execution plugin is added", stale)
    while not STOP:
        task_id = claim_next_task()
        if task_id is None:
            time.sleep(poll)
            continue
        log.info("Claimed task %s", task_id)
        run_task(task_id)
    log.info("Worker stopped")


if __name__ == "__main__":
    main()
