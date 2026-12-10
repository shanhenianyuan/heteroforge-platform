"""Dedicated low-priority rsi worker process."""
from . import models as _models  # register all tables before the worker starts
from .services.rsi_lane import main

if __name__ == "__main__":
    main()
