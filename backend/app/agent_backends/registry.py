from __future__ import annotations

import importlib.metadata
import inspect
import os
from functools import lru_cache
from typing import Any

from .contracts import AgentBackendUnavailable


SUPPORTED_BACKENDS = ("deepseek_harness", "legacy_kernel")
DEFAULT_BACKEND = "deepseek_harness"
ENTRY_POINT_GROUP = "heteroforge.agent_backends"


def selected_backend_name() -> str:
    return (os.getenv("HETEROFORGE_AGENT_BACKEND", DEFAULT_BACKEND).strip().lower() or DEFAULT_BACKEND)


def _external_entry_points():
    try:
        return list(importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))
    except TypeError:  # Python 3.10 compatibility
        discovered = importlib.metadata.entry_points()
        if hasattr(discovered, "select"):
            return list(discovered.select(group=ENTRY_POINT_GROUP))
        return list(discovered.get(ENTRY_POINT_GROUP, []))


def available_backend_names() -> list[str]:
    names = set(SUPPORTED_BACKENDS)
    try:
        names.update(str(item.name).strip().lower() for item in _external_entry_points() if str(item.name).strip())
    except Exception:
        # Discovery diagnostics are surfaced when a plugin is explicitly selected.
        pass
    return sorted(names)


def _load_external_backend(backend_name: str):
    try:
        matches = [item for item in _external_entry_points()
                   if str(item.name).strip().lower() == backend_name]
    except Exception as exc:
        raise AgentBackendUnavailable(
            f"Could not discover Agent Backend entry points ({ENTRY_POINT_GROUP}): {type(exc).__name__}: {exc}"
        ) from exc
    if not matches:
        raise AgentBackendUnavailable(
            f"Unknown HETEROFORGE_AGENT_BACKEND={backend_name!r}; built-ins: {', '.join(SUPPORTED_BACKENDS)}; "
            f"external entry-point group: {ENTRY_POINT_GROUP}"
        )
    if len(matches) != 1:
        raise AgentBackendUnavailable(
            f"Agent Backend {backend_name!r} is ambiguous: {len(matches)} entry points use that name"
        )
    try:
        exported: Any = matches[0].load()
        if inspect.isclass(exported) or inspect.isfunction(exported):
            backend = exported()
        else:
            backend = exported
    except Exception as exc:
        raise AgentBackendUnavailable(
            f"Could not load Agent Backend plugin {backend_name!r}: {type(exc).__name__}: {exc}"
        ) from exc

    required = ("health", "run_turn")
    missing = [name for name in required if not callable(getattr(backend, name, None))]
    if missing:
        raise AgentBackendUnavailable(
            f"Agent Backend plugin {backend_name!r} does not implement required methods: {', '.join(missing)}"
        )
    try:
        inspect.signature(backend.health).bind()
        inspect.signature(backend.run_turn).bind(object(), lambda _event: None)
    except (TypeError, ValueError) as exc:
        raise AgentBackendUnavailable(
            f"Agent Backend plugin {backend_name!r} does not implement health() and "
            "run_turn(AgentTurnRequest, emit_event) signatures"
        ) from exc
    declared_id = str(getattr(backend, "backend_id", "") or "").strip().lower()
    if declared_id != backend_name:
        raise AgentBackendUnavailable(
            f"Agent Backend plugin identity mismatch: selected {backend_name!r}, backend declares {declared_id!r}"
        )
    return backend


@lru_cache(maxsize=16)
def get_agent_backend(name: str | None = None):
    backend_name = (name or selected_backend_name()).strip().lower()
    if backend_name == "deepseek_harness":
        from .deepseek_harness import DeepSeekHarnessBackend
        return DeepSeekHarnessBackend()
    if backend_name == "legacy_kernel":
        from .legacy import LegacyKernelBackend
        return LegacyKernelBackend()
    return _load_external_backend(backend_name)


def get_agent_backend_health(name: str | None = None) -> dict:
    backend_name = (name or selected_backend_name()).strip().lower()
    try:
        result = get_agent_backend(backend_name).health()
        result.setdefault("backend", backend_name)
        result.setdefault("available", True)
        return result
    except Exception as exc:
        return {
            "backend": backend_name,
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}"[:1000],
        }


def clear_backend_cache() -> None:
    get_agent_backend.cache_clear()
