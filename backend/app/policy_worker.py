"""Dedicated low-priority worker for asynchronous UCB policy learning."""
import logging
import signal
from . import models as _models  # noqa: F401
from .agent_kernel.policy_learning import run_policy_worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

if __name__ == "__main__":
    run_policy_worker()
