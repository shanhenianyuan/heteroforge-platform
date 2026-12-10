"""Typed lifecycle hooks retained for the explicit legacy HForge Agent backend.

Hooks are registered by trusted Python components, not model-authored shell or JS.
Pre-hooks fail closed; telemetry hooks are best-effort and cannot change tool results.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
import json

HOOK_EVENTS = {"before_model", "after_model", "before_tool", "after_tool", "tool_error",
               "before_compaction", "after_compaction", "before_memory_write", "after_memory_write"}

@dataclass
class Hook:
    name: str
    event: str
    handler: Callable[[dict[str, Any]], Any]
    priority: int = 100
    fail_closed: bool = True

class HookVeto(Exception):
    pass

class HookBus:
    def __init__(self):
        self._hooks: dict[str, list[Hook]] = {event: [] for event in HOOK_EVENTS}

    def register(self, hook: Hook) -> None:
        if hook.event not in HOOK_EVENTS:
            raise ValueError(f"unsupported hook event: {hook.event}")
        if any(x.name == hook.name for x in self._hooks[hook.event]):
            raise ValueError(f"duplicate hook: {hook.name}")
        self._hooks[hook.event].append(hook)
        self._hooks[hook.event].sort(key=lambda x: (x.priority, x.name))

    def emit(self, event: str, payload: dict[str, Any]) -> list[Any]:
        if event not in HOOK_EVENTS:
            raise ValueError(f"unsupported hook event: {event}")
        results = []
        for hook in self._hooks[event]:
            try:
                result = hook.handler(payload)
                results.append(result)
                if event.startswith("before_") and isinstance(result, dict) and result.get("decision") == "deny":
                    raise HookVeto(str(result.get("reason") or f"blocked by hook {hook.name}"))
            except HookVeto:
                raise
            except Exception as exc:
                if hook.fail_closed and event.startswith("before_"):
                    raise HookVeto(f"hook {hook.name} failed closed: {type(exc).__name__}") from exc
                results.append({"hook_error": hook.name, "error": type(exc).__name__})
        return results


def default_hook_bus() -> HookBus:
    bus = HookBus()
    def bounded_tool(payload):
        args = payload.get("arguments", {})
        encoded = json.dumps(args, ensure_ascii=False, default=str)
        tool_name = payload.get("tool")
        # Structured code patches are the only large tool payloads. They are still
        # tightly bounded by the workspace service (20 files / 2 MiB total).
        payload_limit = {"propose_file_change": 300_000,
                         "propose_file_change_batch": 2_200_000}.get(tool_name, 32_000)
        if len(encoded) > payload_limit:
            return {"decision": "deny", "reason": f"tool argument payload exceeds {payload_limit} byte policy"}
        if payload.get("tool") in {"run_shell", "execute_command", "python_exec"}:
            return {"decision": "deny", "reason": "generic shell/python execution is not a registered Agent Kernel capability"}
        return {"decision": "allow"}
    bus.register(Hook("bounded_tool_input", "before_tool", bounded_tool, priority=10, fail_closed=True))
    def require_evidence(payload):
        if payload.get("memory_type") == "procedural" and not payload.get("evidence_ids"):
            return {"decision": "deny", "reason": "procedural memory requires execution evidence"}
        return {"decision": "allow"}
    bus.register(Hook("memory_evidence_gate", "before_memory_write", require_evidence, priority=10, fail_closed=True))
    return bus
