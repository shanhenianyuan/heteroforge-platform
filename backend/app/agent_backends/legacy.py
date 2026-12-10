from __future__ import annotations

from .contracts import AgentTurnRequest, AgentTurnResult


class LegacyKernelBackend:
    """Explicit compatibility adapter for the previous HeteroForge Agent Kernel.

    It is no longer the default runtime. Select it only with
    HETEROFORGE_AGENT_BACKEND=legacy_kernel during a controlled rollback.
    """

    backend_id = "legacy_kernel"

    def health(self) -> dict:
        return {"available": True, "backend": self.backend_id, "mode": "compatibility"}

    def run_turn(self, request: AgentTurnRequest, emit_event) -> AgentTurnResult:
        # The old runtime remains isolated behind the adapter. It receives its
        # own short-lived DB session; the Agent Server queue remains the owner of
        # the canonical response/Run commit.
        from ..db import SessionLocal
        from ..models import AgentRun, AgentSession
        from ..agent_kernel.runtime import run_turn

        db = SessionLocal()
        try:
            run = db.get(AgentRun, request.run_id)
            session = db.get(AgentSession, request.session_id)
            if not run or not session:
                raise RuntimeError("Legacy Agent session or Run disappeared before execution")
            result = run_turn(db, session.id, request.user_message, run_id=run.id)
            tool_events = list(result.get("tool_events") or [])
            for item in tool_events:
                if isinstance(item, dict):
                    emit_event({"name": "legacy_tool_event", "event_type": "tool", "status": item.get("status", "ok"), "details": item})
            return AgentTurnResult(
                reply=str(result.get("reply") or ""),
                backend=self.backend_id,
                provider=str(result.get("provider") or "legacy"),
                events=tool_events,
                metadata={"legacy_runtime": True},
            )
        finally:
            db.close()
