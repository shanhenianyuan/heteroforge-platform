"""Dedicated process for vendor SDK and GPU execution. Deploy only on trusted GPU nodes."""
import logging
from . import models as _models
from .services.hardware_jobs import hardware_worker_loop

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s %(message)s")

if __name__ == "__main__":
    hardware_worker_loop()
