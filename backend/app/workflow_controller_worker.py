"""Dedicated declarative workflow controller process."""
from __future__ import annotations
import logging
import signal
import threading
import time
from .control_plane.controller import reconcile_once, discover_workflow_plugins

log = logging.getLogger("heteroforge.workflow-controller")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    stop = threading.Event()
    def halt(*_):
        stop.set()
    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    plugins = discover_workflow_plugins()
    poll = max(0.2, min(10.0, float(__import__("os").getenv("HETEROFORGE_WORKFLOW_CONTROLLER_POLL_SECONDS", "1.0"))))
    log.info("Workflow controller started; plugins=%s", sorted(plugins))
    while not stop.is_set():
        try:
            found = reconcile_once(plugins)
            if not found:
                stop.wait(poll)
        except Exception:
            log.exception("Workflow controller loop error")
            stop.wait(min(10.0, poll * 2))
    log.info("Workflow controller stopped")


if __name__ == "__main__":
    main()
