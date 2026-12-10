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
    run_worker()
