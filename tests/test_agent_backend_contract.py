from __future__ import annotations

import os
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.agent_backends.contracts import AgentBackendUnavailable, AgentTurnRequest, AgentTurnResult
from app.agent_backends.registry import selected_backend_name, get_agent_backend, clear_backend_cache
from app.agent_backends.deepseek_harness import DeepSeekHarnessBackend, _RuntimeEntry, _build_profile_patch
from app.agent_backends import mcp_server


class AgentBackendContractTests(unittest.TestCase):
    def test_default_backend_is_deepseek_harness_and_legacy_is_explicit(self):
        with patch.dict(os.environ, {"HETEROFORGE_AGENT_BACKEND": "deepseek_harness"}):
            self.assertEqual("deepseek_harness", selected_backend_name())
        with patch.dict(os.environ, {"HETEROFORGE_AGENT_BACKEND": "legacy_kernel"}):
            self.assertEqual("legacy_kernel", selected_backend_name())

    def test_external_backend_entry_point_is_loaded_through_stable_contract(self):
        class ExternalBackend:
            backend_id = "example_external"
            def health(self):
                return {"available": True, "backend": self.backend_id}
            def run_turn(self, request, emit_event):
                return AgentTurnResult(reply="ok", backend=self.backend_id)

        fake_entry = types.SimpleNamespace(name="example_external", load=lambda: ExternalBackend)
        with patch("app.agent_backends.registry._external_entry_points", return_value=[fake_entry]):
            clear_backend_cache()
            backend = get_agent_backend("example_external")
            self.assertEqual("example_external", backend.backend_id)
            self.assertTrue(backend.health()["available"])
        clear_backend_cache()

    def test_external_backend_with_legacy_orm_signature_is_rejected(self):
        class ORMBoundBackend:
            backend_id = "orm_bound_agent"
            def health(self):
                return {"available": True}
            def run_turn(self, db, run, session):
                return AgentTurnResult(reply="must not load", backend=self.backend_id)

        fake_entry = types.SimpleNamespace(name="orm_bound_agent", load=lambda: ORMBoundBackend)
        with patch("app.agent_backends.registry._external_entry_points", return_value=[fake_entry]):
            clear_backend_cache()
            with self.assertRaises(AgentBackendUnavailable):
                get_agent_backend("orm_bound_agent")
        clear_backend_cache()

    def test_external_backend_plugin_must_match_entry_point_identity(self):
        class WrongBackend:
            backend_id = "wrong_name"
            def health(self):
                return {"available": True}
            def run_turn(self, request, emit_event):
                return AgentTurnResult(reply="ok", backend=self.backend_id)

        fake_entry = types.SimpleNamespace(name="example_external", load=lambda: WrongBackend)
        with patch("app.agent_backends.registry._external_entry_points", return_value=[fake_entry]):
            clear_backend_cache()
            with self.assertRaises(AgentBackendUnavailable):
                get_agent_backend("example_external")
        clear_backend_cache()

    def test_health_rejects_pydantic_below_the_official_sdk_minimum(self):
        class SDK:
            @staticmethod
            def start_session(*args, **kwargs): pass
            @staticmethod
            def resume_session(*args, **kwargs): pass
            @staticmethod
            def close(*args, **kwargs): pass
        versions = {
            "deepseek-harness-sdk": "0.2.3a3",
            "deepseek-harness-runtime-bin": "0.2.3a3",
            "pydantic": "2.11.4",
        }
        with patch.dict(os.environ, {"HETEROFORGE_DSH_PROFILE": "sdk"}), \
             patch.dict("sys.modules", {"deepseek_harness": types.SimpleNamespace(DeepSeekHarness=SDK)}), \
             patch("importlib.metadata.version", side_effect=lambda name: versions[name]), \
             patch("app.agent_backends.deepseek_harness.shutil.which", return_value="/usr/bin/dsh"):
            health = DeepSeekHarnessBackend().health()
        self.assertFalse(health["available"])
        self.assertIn("pydantic>=2.12", health["reason"])

    def test_health_accepts_matching_dsh_sdk_runtime_and_pydantic_versions(self):
        class SDK:
            @staticmethod
            def start_session(*args, **kwargs): pass
            @staticmethod
            def resume_session(*args, **kwargs): pass
            @staticmethod
            def close(*args, **kwargs): pass
        versions = {
            "deepseek-harness-sdk": "0.2.3a3",
            "deepseek-harness-runtime-bin": "0.2.3a3",
            "pydantic": "2.14.4",
        }
        with patch.dict(os.environ, {"HETEROFORGE_DSH_PROFILE": "sdk"}), \
             patch.dict("sys.modules", {"deepseek_harness": types.SimpleNamespace(DeepSeekHarness=SDK)}), \
             patch("importlib.metadata.version", side_effect=lambda name: versions[name]), \
             patch("app.agent_backends.deepseek_harness.shutil.which", return_value="/usr/bin/dsh"):
            health = DeepSeekHarnessBackend().health()
        self.assertTrue(health["available"], health)
        self.assertEqual("2.14.4", health["pydantic_version"])

    def test_backend_contract_is_orm_free_and_has_streaming_event_callback(self):
        import inspect
        from app.agent_backends.contracts import AgentBackend
        from app.agent_backends.contracts import AgentTurnRequest

        parameters = list(inspect.signature(AgentBackend.run_turn).parameters)
        self.assertEqual(["self", "request", "emit_event"], parameters)
        request = AgentTurnRequest(run_id=1, session_id=2, project_id=3, user_message="hello",
                                   session_context={"x": 1}, model_route={"model": "test"},
                                   workspace_path="/tmp/workspace", source_hash="abc")
        self.assertEqual(1, request.run_id)
        self.assertEqual("hello", request.user_message)
        self.assertFalse(hasattr(request, "db"))

    def test_profile_patch_uses_full_sdk_mcp_and_external_model_adapter(self):
        patch_text = _build_profile_patch(
            route="hforge-7-team", model="deepseek-chat", base_url="https://api.deepseek.com/v1",
            api_key_env="HETEROFORGE_MODEL_KEY_TEAM", provider="openai_compatible",
            context_window=64000, max_tokens=8192, project_id=7,
        )
        self.assertIn("id: llm-pi-ai", patch_text)
        self.assertIn("hforge-7-team", patch_text)
        self.assertNotIn("hforge_7_team", patch_text)
        self.assertIn("name: '@deepseek-ai/dsh-llm-pi-ai'", patch_text)
        self.assertIn("@deepseek-ai/dsh-mcp-client", patch_text)
        self.assertNotIn("profile:", patch_text)  # profile selection is SDK constructor configuration
        self.assertIn("HFORGE_DSH_PROJECT_ID", patch_text)
        expected_app_root = str(Path(__file__).resolve().parents[1] / "backend")
        self.assertIn(f"cwd: {json.dumps(expected_app_root)}", patch_text)
        self.assertIn("id: agent-team", patch_text)
        self.assertIn("defaultEnabled: true", patch_text)

    def test_sdk_turn_returns_backend_neutral_result_without_owning_agent_server_messages(self):
        events = [{"type": "tool.called", "data": {"tool": "hforge_match_atomic_capabilities"}}]

        class FakeSession:
            def run(self, prompt, on_notification=None):
                self.prompt = prompt
                return types.SimpleNamespace(final_response="来自 DeepSeek Harness 的真实契约测试回复", events=events,
                                              finish_reason="stop")

        class FakeHarness:
            def __init__(self):
                self.created_session_id = None
            def start_session(self, session_id):
                self.created_session_id = session_id
                return FakeSession()

        fake_harness = FakeHarness()
        entry = _RuntimeEntry(fake_harness)
        backend = DeepSeekHarnessBackend()
        route = {"endpoint_id": None, "project_id": None, "provider": "openai_compatible",
                 "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat",
                 "api_key_env": "", "context_window": 32000, "max_output_tokens": 4096}
        request = AgentTurnRequest(run_id=52, session_id=31, project_id=None,
                                   user_message="测试问题", session_context={}, model_route=route)
        emitted = []
        with tempfile.TemporaryDirectory() as workspace, \
             patch.object(backend, "_workspace", return_value=Path(workspace)), \
             patch.object(backend, "_runtime", return_value=entry):
            result = backend.run_turn(request, emitted.append)

        self.assertIsInstance(result, AgentTurnResult)
        self.assertEqual("deepseek_harness", result.backend)
        self.assertEqual("来自 DeepSeek Harness 的真实契约测试回复", result.reply)
        self.assertEqual("hforge-session-31", fake_harness.created_session_id)
        self.assertEqual("hforge-session-31", result.session_state["deepseek_harness"]["session_id"])
        self.assertEqual("deepseek_harness_session_initialized", emitted[0]["name"])
        self.assertEqual("sdk", result.metadata["profile"])

    def test_sdk_notification_dataclass_is_serialized_into_trace_payload(self):
        from dataclasses import dataclass
        from app.agent_backends.deepseek_harness import _notification_dict, _extract_event, _status_for_event

        @dataclass(slots=True)
        class Notice:
            method: str
            payload: dict

        notice = Notice("session.event", {
            "sessionId": "dsh-1",
            "event": {"type": "tool/call", "data": {"tool": "hforge_list_atomic_capabilities"}},
        })
        payload = _notification_dict(notice)
        name, data = _extract_event(payload)
        self.assertEqual("tool/call", name)
        self.assertEqual("hforge_list_atomic_capabilities", data["tool"])
        self.assertEqual("running", _status_for_event(name))

    def test_workspace_is_per_session_and_source_version_is_pinned(self):
        from app.agent_backends import deepseek_harness as dsh_module
        backend = DeepSeekHarnessBackend()
        with tempfile.TemporaryDirectory() as temp:
            data_root = Path(temp) / "data"
            source_root = Path(temp) / "project-source"
            source_root.mkdir()
            (source_root / "model.py").write_text("base", encoding="utf-8")
            from app.agent_backends.contracts import AgentTurnRequest
            request_a = AgentTurnRequest(run_id=1, session_id=101, project_id=7, user_message="edit",
                                         workspace_path=str(source_root), source_hash="source-v1")
            request_b = AgentTurnRequest(run_id=2, session_id=102, project_id=7, user_message="inspect",
                                         workspace_path=str(source_root), source_hash="source-v1")
            with patch.object(dsh_module, "DATA_DIR", data_root), \
                 patch.dict(os.environ, {"HETEROFORGE_DSH_PROJECT_WORKSPACE_ENABLED": "true"}):
                workspace_a = backend._workspace(request_a)
                workspace_b = backend._workspace(request_b)
                self.assertNotEqual(workspace_a, workspace_b)
                self.assertEqual("base", (workspace_a / "model.py").read_text(encoding="utf-8"))
                (workspace_a / "model.py").write_text("changed in A", encoding="utf-8")
                self.assertEqual("base", (workspace_b / "model.py").read_text(encoding="utf-8"))
                self.assertEqual(workspace_a, backend._workspace(request_a))
                request_a_new_version = AgentTurnRequest(run_id=3, session_id=101, project_id=7,
                                                         user_message="inspect", workspace_path=str(source_root),
                                                         source_hash="source-v2")
                with self.assertRaises(AgentBackendUnavailable):
                    backend._workspace(request_a_new_version)
                self.assertEqual("changed in A", (workspace_a / "model.py").read_text(encoding="utf-8"))

    def test_mcp_initialize_and_tool_listing_are_json_rpc(self):
        init = mcp_server._dispatch({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                    "params": {"protocolVersion": "2024-11-05"}})
        self.assertEqual("2024-11-05", init["result"]["protocolVersion"])
        newer = mcp_server._dispatch({"jsonrpc": "2.0", "id": 3, "method": "initialize",
                                      "params": {"protocolVersion": "2099-01-01"}})
        self.assertEqual("2025-06-18", newer["result"]["protocolVersion"])
        listing = mcp_server._dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = [item["name"] for item in listing["result"]["tools"]]
        self.assertIn("hforge_list_atomic_capabilities", names)
        self.assertIn("hforge_match_atomic_capabilities", names)
        self.assertIn("hforge_compose_model_factory_pipeline", names)
        self.assertIn("hforge_search_hardware_profiles", names)
        self.assertIn("hforge_inspect_model_artifacts", names)
        self.assertIn("hforge_build_model_ir", names)
        self.assertIn("hforge_build_kernel_validation_plan", names)

    def test_mcp_pipeline_tool_returns_plan_without_claiming_execution(self):
        fake_registry = MagicMock()
        fake_registry.catalog.return_value = []
        with patch.object(mcp_server, "_registry", return_value=fake_registry):
            result = mcp_server._call_tool("hforge_compose_model_factory_pipeline",
                                           {"pipeline_id": "inference_optimization", "hardware": {"vendor": "nvidia"}})
        self.assertEqual("inference_optimization", result["pipeline_id"])
        self.assertEqual("needs_capability_binding", result["composition_status"])
        self.assertIn("not evidence", result["execution_note"])

    def test_unknown_rpc_method_returns_json_rpc_error(self):
        result = mcp_server._dispatch({"jsonrpc": "2.0", "id": 9, "method": "unknown/method"})
        self.assertEqual(-32601, result["error"]["code"])


if __name__ == "__main__":
    unittest.main()
