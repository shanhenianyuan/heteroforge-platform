"""Dedicated low-priority oversight monitor; no model calls and no destructive actions."""
from __future__ import annotations
import logging, os, signal, time
from .services.oversight import review_active_runs

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")

def main():
    stop=False
    def halt(*_):
        nonlocal stop;stop=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    poll=max(1.0,float(os.getenv("HETEROFORGE_OVERSIGHT_POLL_SECONDS","3")))
    logging.info("SuperAgent oversight lane started")
    while not stop:
        result=review_active_runs(int(os.getenv("HETEROFORGE_OVERSIGHT_BATCH_SIZE","50")))
        if result.get("directives") or result.get("errors"):logging.info("Oversight batch: %s",result)
        time.sleep(poll)

if __name__ == "__main__":main()
