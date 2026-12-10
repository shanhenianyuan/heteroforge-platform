from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


class AgentBackendError(RuntimeError):
    """Base error raised when an Agent backend cannot accept or finish a turn."""


class AgentBackendUnavailable(AgentBackendError):
    """The selected Agent runtime is missing or not configured."""


class AgentBackendProtocolError(AgentBackendError):
    """The backend violated the HeteroForge Agent Server contract."""


@dataclass(frozen=True, slots=True)
class AgentTurnRequest:
    """Stable, ORM-free input contract passed from Agent Server to any Agent backend."""

    run_id: int
    session_id: int
    project_id: int | None
    user_message: str
    session_context: dict[str, Any] = field(default_factory=dict)
    model_route: dict[str, Any] = field(default_factory=dict)
    workspace_path: str = ""
    source_hash: str = ""


@dataclass(slots=True)
class AgentTurnResult:
    """Backend result; Agent Server alone persists messages, events and Run state."""

    reply: str
    backend: str
    provider: str = ""
    model: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    session_state: dict[str, Any] = field(default_factory=dict)


class AgentEventEmitter(Protocol):
    def __call__(self, event: dict[str, Any]) -> None: ...


class AgentBackend(Protocol):
    backend_id: str

    def health(self) -> dict[str, Any]: ...

    def run_turn(self, request: AgentTurnRequest, emit_event: AgentEventEmitter) -> AgentTurnResult: ...
