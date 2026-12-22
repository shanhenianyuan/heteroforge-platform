"""Dedicated process for asynchronous Agent Kernel turns."""
import logging
from . import models as _models  # Ensure mapped tables are registered before create_all.
from .agent_kernel.queue import run_worker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

if __name__ == "__main__":
    # Local dev may start the worker and API concurrently; ensure its queue table exists.
    from .agent_backends.registry import selected_backend_name
    if selected_backend_name() == "deepseek_harness":
        from .agent_backends.deepseek_harness import DeepSeekHarnessBackend
        health = DeepSeekHarnessBackend().health()
        if not health["available"]:
            raise SystemExit(f"Agent Worker preflight failed: {health['reason']}. Install backend/agent-requirements.txt using this interpreter with --no-deps")
        logging.info("SDK %s / runtime %s ready", health["sdk_version"], health["runtime_version"])
    run_worker()
