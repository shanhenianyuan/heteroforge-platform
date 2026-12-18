"""Regression tests for the full Agent response -> persistence -> API -> ForgeShell contract."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1] / "backend"
import sys
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.agent_kernel import runtime


def test_provider_text_blocks_are_normalized_to_plain_string():
    value = [
        {"type": "text", "text": "第一段"},
        {"type": "image", "source": {"type": "base64", "data": "ignored"}},
        {"type": "output_text", "text": "第二段"},
        "第三段",
    ]
    assert runtime._content_to_text(value) == "第一段\n第二段\n第三段"
    assert runtime._content_to_text({"content": [{"type": "text", "text": "嵌套正文"}]}) == "嵌套正文"
    assert runtime._content_to_text(None) == ""


def test_openai_compatible_response_normalizes_text_and_structured_tool_args(monkeypatch):
    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
        def read(self):
            return json.dumps({"choices": [{"message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "模型回答正文"}],
                "tool_calls": [{"id": "call-1", "type": "function", "function": {
                    "name": "list_sessions", "arguments": {"limit": 5}
                }}],
            }}]}, ensure_ascii=False).encode()

    monkeypatch.setattr(runtime.urllib.request, "urlopen", lambda *a, **k: FakeResponse())
    message, provider = runtime._llm_single(
        [{"role": "user", "content": "请回答"}], [],
        {"provider": "openai_compatible", "base_url": "http://model.test/v1", "model": "test-model"},
    )
    assert provider.startswith("test-model")
    assert message["content"] == "模型回答正文"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"limit": 5}


def test_openai_compatible_empty_or_malformed_response_is_not_fake_success(monkeypatch):
    class FakeResponse:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def read(self): return b'{"choices": []}'

    monkeypatch.setattr(runtime.urllib.request, "urlopen", lambda *a, **k: FakeResponse())
    message, detail = runtime._llm_single(
        [{"role": "user", "content": "hello"}], [],
        {"provider": "openai_compatible", "base_url": "http://model.test/v1", "model": "test-model"},
    )
    assert message is None
    assert "llm_invalid_response" in detail


def test_agent_run_api_and_session_snapshot_expose_same_persisted_reply(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db import Base
    from app.models import AgentSession, AgentRun, AgentMessage, AgentTraceEvent
    from app.main import get_agent_run, get_agent_session

    db_path = tmp_path / "conversation.sqlite"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    LocalSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = LocalSession()
    try:
        session = AgentSession(title="conversation contract test", status="active")
        db.add(session)
        db.flush()
        run = AgentRun(session_id=session.id, user_message="请回复", status="running",
                       result_json=json.dumps({"reply": "这是模型生成的完整回答", "provider": "contract-test"}))
        db.add(run)
        db.flush()
        db.add(AgentMessage(session_id=session.id, run_id=run.id, role="user", content="请回复",
                            metadata_json='{"status":"completed"}'))
        db.add(AgentMessage(session_id=session.id, run_id=run.id, role="assistant", content="这是模型生成的完整回答",
                            metadata_json=json.dumps({"provider": "contract-test", "status": "completed"})))
        db.add(AgentTraceEvent(session_id=session.id, run_id=run.id, event_type="run",
                               name="agent_turn_completed", status="ok", details_json="{}"))
        db.commit()

        run_payload = get_agent_run(run.id, db)
        session_payload = get_agent_session(session.id, db)
        assert run_payload["status"] == "running"  # body is available before queue finalization
        assert run_payload["assistant_message"]["content"] == "这是模型生成的完整回答"
        assert run_payload["result"]["reply"] == "这是模型生成的完整回答"
        assistant = [m for m in session_payload["messages"] if m["role"] == "assistant"]
        assert len(assistant) == 1
        assert assistant[0]["content"] == run_payload["assistant_message"]["content"]
        assert session_payload["runs"][-1]["result"]["reply"] == assistant[0]["content"]
    finally:
        db.close()
        engine.dispose()


def test_hforge_cli_uses_first_party_native_shell_and_managed_agent_web_runtime():
    root = Path(__file__).resolve().parents[1]
    source = (root / "cli/hforge/main.py").read_text(encoding="utf-8")
    shell = (root / "cli/hforge/tui.mjs").read_text(encoding="utf-8")
    assert 'Path(__file__).with_name("tui.mjs")' in source
    assert '"--profile", "web"' in source
    assert '"--patch", str(patch)' in source
    assert '"--public-url"' in source and '"--trusted-host"' in source
    assert "@gblelis/dsh-tui" not in source
    assert "HETEROFORGE" in shell
    assert not (root / "cli/tui").exists()


def test_hforge_mcp_tools_are_exposed_through_server_owned_api_bridge():
    root = Path(__file__).resolve().parents[1]
    main = (root / "backend/app/main.py").read_text(encoding="utf-8")
    proxy = (root / "cli/hforge/mcp_proxy.py").read_text(encoding="utf-8")
    assert "@app.get(\"/api/agent/mcp/tools\")" in main
    assert "@app.post(\"/api/agent/mcp/tools/call\")" in main
    assert "Authorization" in proxy
    assert "hforge_compose_model_factory_pipeline" in (root / "backend/app/agent_backends/mcp_server.py").read_text(encoding="utf-8")


def test_assistant_message_upsert_is_idempotent_for_each_run(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db import Base
    from app.models import AgentSession, AgentRun, AgentMessage

    engine = create_engine(f"sqlite:///{tmp_path / 'assistant-upsert.sqlite'}")
    Base.metadata.create_all(engine)
    LocalSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = LocalSession()
    try:
        session = AgentSession(title="upsert", status="active")
        db.add(session); db.flush()
        run = AgentRun(session_id=session.id, user_message="question", status="running")
        db.add(run); db.flush()
        first = runtime._save_assistant_message(db, session.id, run.id, "partial answer", {"provider": "test"})
        db.commit()
        second = runtime._save_assistant_message(db, session.id, run.id, "final answer", {"provider": "test"})
        db.commit()
        rows = db.query(AgentMessage).filter(AgentMessage.run_id == run.id, AgentMessage.role == "assistant").all()
        assert len(rows) == 1
        assert first.id == second.id == rows[0].id
        assert rows[0].content == "final answer"
        assert json.loads(rows[0].metadata_json)["status"] == "completed"
    finally:
        db.close(); engine.dispose()


def test_run_retry_returns_persisted_answer_before_strategy_assignment(tmp_path, monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db import Base
    from app.models import AgentSession, AgentRun, AgentMessage

    engine = create_engine(f"sqlite:///{tmp_path / 'retry-answer.sqlite'}")
    Base.metadata.create_all(engine)
    LocalSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = LocalSession()
    try:
        session = AgentSession(title="retry", status="running")
        db.add(session); db.flush()
        run = AgentRun(session_id=session.id, user_message="question", status="running")
        db.add(run); db.flush()
        db.add(AgentMessage(session_id=session.id, run_id=run.id, role="assistant",
                            content="already committed model answer",
                            metadata_json=json.dumps({"provider": "test", "tool_events": []})))
        db.commit()

        def forbidden_strategy_assignment(*_args, **_kwargs):
            raise AssertionError("recovery must short-circuit before optional strategy assignment")

        monkeypatch.setattr("app.agent_kernel.strategy.assign_strategy", forbidden_strategy_assignment)
        result = runtime.run_turn(db, session.id, "question", run_id=run.id)
        assert result["reply"] == "already committed model answer"
        assert result["provider"] == "test"
    finally:
        db.close(); engine.dispose()
