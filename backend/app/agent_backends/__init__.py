"""Pluggable Agent Runtime backends for HeteroForge.

The Model Factory and Agent Server depend on the small backend contract only;
individual Agent runtimes are adapters behind this package.
"""

__all__ = ["registry"]
