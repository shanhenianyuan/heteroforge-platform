from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], Any], dict[str, Any]]
    side_effect: bool = False
    approval_required: bool = False

class ToolRegistry:
    def __init__(self): self._tools: dict[str, Tool] = {}
    def register(self, tool: Tool):
        if tool.name in self._tools: raise ValueError(f"duplicate tool: {tool.name}")
        self._tools[tool.name] = tool
    def get(self, name: str) -> Tool | None: return self._tools.get(name)
    def all(self): return list(self._tools.values())
    def schemas(self):
        return [{"type":"function","function":{"name":t.name,"description":t.description,"parameters":t.parameters}} for t in self._tools.values()]
