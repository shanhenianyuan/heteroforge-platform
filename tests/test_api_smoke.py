"""End-to-end API smoke tests using an isolated temporary SQLite data directory."""
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
import uuid
from pathlib import Path
from unittest.mock import patch

TEST_DATA = tempfile.mkdtemp(prefix="heteroforge-test-")
os.environ["HETEROFORGE_DATA_DIR"] = TEST_DATA
os.environ["HETEROFORGE_AGENT_BACKEND"] = "legacy_kernel"  # explicit compatibility runtime for legacy regression tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from fastapi.testclient import TestClient
from app.main import app, initialize_application
from app.db import engine
from app.services.task_runner import claim_next_task, run_task


class ApiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        engine.dispose()

    def set_agent_worker_online(self):
        from datetime import datetime, timezone
        from app.db import SessionLocal
        from app.models import AgentPolicyWorkerState
        db = SessionLocal()
        try:
            payload = {"status": "idle", "heartbeat_at": datetime.now(timezone.utc).isoformat(),
                       "pid": 4321, "hostname": "api-smoke-test", "current_run_id": None,
                       "agent_backend": {"backend": "legacy_kernel", "selected": "legacy_kernel", "available": True},
                       "model_runtime": {"environment_default_ready": False, "ready_project_ids": [],
                                         "mode": "not_configured"}}
            row = db.query(AgentPolicyWorkerState).filter_by(state_key="agent_worker_heartbeat").first()
            if row is None:
                db.add(AgentPolicyWorkerState(state_key="agent_worker_heartbeat", state_value=json.dumps(payload)))
            else:
                row.state_value = json.dumps(payload)
            db.commit()
        finally:
            db.close()

    def setUp(self):
        # API smoke tests must also pass with a completely fresh data directory;
        # do not rely on tables left by a previous test process or local database.
        initialize_application()
        # API smoke tests share one temporary database for app startup cost.
        # Reset only unfinished queue fixtures between tests to make each test
        # independent of unittest discovery order.
        from datetime import datetime, timezone
        from app.db import SessionLocal
        from app.models import AgentRun, AgentSession, AgentPolicyWorkerState
        db = SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            db.query(AgentRun).filter(AgentRun.status.in_(["queued", "running"])).update(
                {AgentRun.status: "cancelled", AgentRun.finished_at: now},
                synchronize_session=False,
            )
            db.query(AgentSession).filter(AgentSession.status == "running").update(
                {AgentSession.status: "active"}, synchronize_session=False
            )
            heartbeat = db.query(AgentPolicyWorkerState).filter_by(state_key="agent_worker_heartbeat").first()
            heartbeat_payload = {"status": "stopped", "heartbeat_at": now.isoformat(), "pid": None, "hostname": "test",
                                 "agent_backend": {"backend": "legacy_kernel", "selected": "legacy_kernel", "available": True},
                                 "model_runtime": {"environment_default_ready": False, "ready_project_ids": []}}
            if heartbeat is None:
                db.add(AgentPolicyWorkerState(state_key="agent_worker_heartbeat", state_value=json.dumps(heartbeat_payload)))
            else:
                heartbeat.state_value = json.dumps(heartbeat_payload)
                heartbeat.updated_at = now
            db.commit()
        finally:
            db.close()

    def test_agent_turn_is_rejected_when_agent_worker_is_offline(self):
        c = self.client
        session = c.post("/api/agent/sessions", json={"title": "worker offline guard"}).json()
        response = c.post(f"/api/agent/sessions/{session['id']}/turn", json={"message": "这条消息不应进入无人消费的队列"})
        self.assertEqual(503, response.status_code, response.text)
        self.assertIn("Agent Worker is not online", response.json()["detail"])
        snapshot = c.get(f"/api/agent/sessions/{session['id']}").json()
        self.assertEqual([], snapshot["messages"])
        self.assertEqual([], snapshot["runs"])

    def test_turn_fails_closed_when_selected_deepseek_harness_is_unavailable(self):
        from datetime import datetime, timezone
        from app.db import SessionLocal
        from app.models import AgentPolicyWorkerState
        session = self.client.post("/api/agent/sessions", json={"title": "DSH unavailable guard"}).json()
        db = SessionLocal()
        try:
            payload = {"status": "idle", "heartbeat_at": datetime.now(timezone.utc).isoformat(),
                       "agent_backend": {"backend": "deepseek_harness", "selected": "deepseek_harness",
                                         "available": False, "reason": "SDK missing in Worker"},
                       "model_runtime": {"environment_default_ready": True, "ready_project_ids": []}}
            row = db.query(AgentPolicyWorkerState).filter_by(state_key="agent_worker_heartbeat").first()
            row.state_value = json.dumps(payload, ensure_ascii=False)
            db.commit()
        finally:
            db.close()
        response = self.client.post(f"/api/agent/sessions/{session['id']}/turn", json={"message": "no fallback"})
        self.assertEqual(503, response.status_code, response.text)
        self.assertEqual("agent_backend_unavailable", response.json()["detail"]["code"])
        snapshot = self.client.get(f"/api/agent/sessions/{session['id']}").json()
        self.assertEqual([], snapshot["runs"])
        self.assertEqual([], snapshot["messages"])

    def test_agent_worker_process_executes_real_queued_turn_and_persists_output(self):
        """Exercise the dedicated Worker process, not a direct queue helper call."""
        import subprocess
        import time
        from pathlib import Path

        c = self.client
        session = c.post("/api/agent/sessions", json={"title": "worker process e2e"}).json()
        repo_root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root / "backend")
        # Some neighboring test modules override HETEROFORGE_DATA_DIR while
        # importing fixtures. Pin the child to the exact database URL used by
        # the already-initialized API engine, not the current process env.
        from app.config import DATA_DIR
        env["HETEROFORGE_DATA_DIR"] = str(DATA_DIR)
        env["HETEROFORGE_DATABASE_URL"] = str(engine.url)
        env["HETEROFORGE_AGENT_WORKER_POLL_SECONDS"] = "0.1"
        env["HETEROFORGE_AGENT_WORKER_HEARTBEAT_SECONDS"] = "2"
        env["HETEROFORGE_LLM_MODEL"] = ""
        env["HETEROFORGE_AGENT_BACKEND"] = "legacy_kernel"  # this test validates the compatibility backend, not DSH
        env["HETEROFORGE_AGENT_MEMORY_REFLECTION_ENABLED"] = "false"
        worker = subprocess.Popen(
            [sys.executable, "-m", "app.agent_worker"], cwd=repo_root, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            deadline = time.monotonic() + 12
            worker_status = None
            while time.monotonic() < deadline:
                if worker.poll() is not None:
                    log_output = worker.communicate(timeout=2)[0]
                    self.fail(f"Agent Worker exited during startup with code {worker.returncode}:\n{log_output[-6000:]}")
                worker_status = c.get("/api/agent/worker/status").json()
                if worker_status.get("available"):
                    break
                time.sleep(0.1)
            self.assertTrue(worker_status and worker_status.get("available"), worker_status)
            self.assertFalse(worker_status["model_runtime"]["ready"], worker_status)
            self.assertEqual("not_configured", worker_status["model_runtime"]["mode"])

            accepted = c.post(
                f"/api/agent/sessions/{session['id']}/turn",
                json={"message": "请返回一段可验证的 Agent Worker 执行结果"},
            )
            self.assertEqual(202, accepted.status_code, accepted.text)
            run_id = accepted.json()["run_id"]

            deadline = time.monotonic() + 20
            run = None
            while time.monotonic() < deadline:
                if worker.poll() is not None:
                    log_output = worker.communicate(timeout=2)[0]
                    self.fail(f"Agent Worker exited while processing Run #{run_id}:\n{log_output[-6000:]}")
                run_response = c.get(f"/api/agent/runs/{run_id}")
                self.assertEqual(200, run_response.status_code, run_response.text)
                run = run_response.json()
                if run["status"] in {"completed", "failed", "cancelled"}:
                    break
                time.sleep(0.15)

            self.assertIsNotNone(run)
            self.assertEqual("completed", run["status"], run)
            self.assertIn("已接收任务", run["result"].get("reply", ""))
            self.assertEqual("rule_based_fallback", run["result"].get("provider"))
            # A single Run response must carry enough data to render the
            # assistant answer and execution timeline without optional feeds.
            self.assertEqual("1.1", run.get("contract_version"))
            self.assertEqual(run["result"]["reply"], run["assistant_message"]["content"])
            self.assertTrue(run["trace_events"])

            events = c.get(f"/api/agent/runs/{run_id}/events").json()
            names = [event["name"] for event in events]
            for required in (
                "run_queued", "agent_worker_claimed", "agent_turn_started",
                "model_call_started", "model_call_failed", "rule_based_fallback_started",
                "rule_based_fallback_completed", "agent_turn_completed",
            ):
                self.assertIn(required, names, {"events": events, "run": run})
            self.assertLess(names.index("agent_worker_claimed"), names.index("agent_turn_started"))
            self.assertLess(names.index("model_call_started"), names.index("model_call_failed"))

            snapshot = c.get(f"/api/agent/sessions/{session['id']}").json()
            self.assertEqual(["user", "assistant"], [message["role"] for message in snapshot["messages"]])
            self.assertEqual(run_id, snapshot["messages"][-1]["run_id"])
            self.assertIn(run["result"]["reply"], snapshot["messages"][-1]["content"])
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=3)

    def test_agent_runtime_persists_live_model_and_tool_stages_and_final_reply(self):
        """A deterministic model/tool exchange must leave a complete visible Run trace."""
        from unittest.mock import patch
        from app.agent_kernel.queue import claim_next_agent_run, process_agent_run

        c = self.client
        session = c.post("/api/agent/sessions", json={"title": "runtime execution trace"}).json()
        self.set_agent_worker_online()
        accepted = c.post(f"/api/agent/sessions/{session['id']}/turn", json={"message": "列出平台已登记的算力设备，并总结结果"})
        self.assertEqual(202, accepted.status_code, accepted.text)
        run_id = accepted.json()["run_id"]
        self.assertEqual(run_id, claim_next_agent_run())

        responses = [
            ({"role": "assistant", "content": "", "tool_calls": [{
                "id": "call-list-hardware", "type": "function",
                "function": {"name": "list_hardware", "arguments": "{}"},
            }]}, "deterministic-test-model"),
            ({"role": "assistant", "content": "平台设备清单已读取并完成汇总。", "tool_calls": []}, "deterministic-test-model"),
        ]
        def fake_llm(*_args, **_kwargs):
            if not responses:
                raise AssertionError("Agent Runtime made an unexpected extra model request")
            return responses.pop(0)

        with patch("app.agent_kernel.runtime._llm", side_effect=fake_llm), \
             patch("app.agent_kernel.runtime.record_episode", side_effect=RuntimeError("optional memory store unavailable")), \
             patch("app.agent_kernel.strategy.record_strategy_outcome", side_effect=RuntimeError("optional strategy metrics unavailable")):
            process_agent_run(run_id)

        run = c.get(f"/api/agent/runs/{run_id}").json()
        self.assertEqual("completed", run["status"], run)
        self.assertEqual("平台设备清单已读取并完成汇总。", run["result"]["reply"])
        self.assertEqual(run["result"]["reply"], run["assistant_message"]["content"])
        self.assertTrue(any(event["name"] == "model_call_started" for event in run["trace_events"]))
        events = c.get(f"/api/agent/runs/{run_id}/events").json()
        names = [event["name"] for event in events]
        for required in (
            "agent_worker_claimed", "agent_turn_started", "model_call_started",
            "model_call_completed", "tool_call_started", "tool_call_completed",
            "assistant_message_persisted", "agent_turn_completed",
        ):
            self.assertIn(required, names, {"events": events, "run": run})
        self.assertLess(names.index("model_call_started"), names.index("model_call_completed"))
        self.assertLess(names.index("tool_call_started"), names.index("tool_call_completed"))
        self.assertLess(names.index("tool_call_completed"), names.index("agent_turn_completed"))
        tool_started = next(event for event in events if event["name"] == "tool_call_started")
        tool_finished = next(event for event in events if event["name"] == "tool_call_completed")
        self.assertEqual("list_hardware", tool_started["details"]["tool"])
        self.assertEqual("list_hardware", tool_finished["details"]["tool"])

        snapshot = c.get(f"/api/agent/sessions/{session['id']}").json()
        assistant = next(message for message in snapshot["messages"] if message["role"] == "assistant")
        self.assertEqual(run_id, assistant["run_id"])
        self.assertEqual(run["result"]["reply"], assistant["content"])
        self.assertEqual("list_hardware", assistant["metadata"]["tool_events"][0]["tool"])

    def test_external_agent_backend_uses_server_owned_messages_and_events(self):
        """An installed Agent adapter returns DTOs; Agent Server persists canonical chat state."""
        from datetime import datetime, timezone
        from unittest.mock import patch
        from app.db import SessionLocal
        from app.models import AgentMessage, AgentRun, AgentSession, AgentTraceEvent
        from app.agent_backends.contracts import AgentTurnResult
        from app.agent_kernel.queue import process_agent_run

        db = SessionLocal()
        try:
            session = AgentSession(title="external-backend-contract", status="running")
            db.add(session); db.flush()
            run = AgentRun(session_id=session.id, user_message="请返回一段验证内容", status="running",
                           attempts=1, started_at=datetime.now(timezone.utc))
            db.add(run); db.commit(); db.refresh(run)
            run_id, session_id = run.id, session.id
        finally:
            db.close()

        class ExternalAgent:
            backend_id = "test_external_agent"
            def run_turn(self, request, emit_event):
                self.request = request
                emit_event({"event_type": "assistant", "name": "external_agent_started",
                            "status": "running", "details": {"run_id": request.run_id}})
                emit_event({"event_type": "tool", "name": "external_tool_completed",
                            "status": "completed", "details": {"tool": "lookup", "result": "ok"}})
                return AgentTurnResult(
                    reply="这是外部 Agent 返回的正文。",
                    backend=self.backend_id,
                    provider="external-provider",
                    model="external-model",
                    events=[{"type": "tool.completed", "tool": "lookup"}],
                    metadata={"adapter_version": "test"},
                    session_state={"external_agent": {"session_key": "session-123"}},
                )

        backend = ExternalAgent()
        with patch("app.agent_backends.registry.get_agent_backend", return_value=backend):
            process_agent_run(run_id)

        db = SessionLocal()
        try:
            run = db.get(AgentRun, run_id)
            session = db.get(AgentSession, session_id)
            messages = db.query(AgentMessage).filter(
                AgentMessage.run_id == run_id, AgentMessage.role == "assistant").all()
            names = [row.name for row in db.query(AgentTraceEvent).filter(AgentTraceEvent.run_id == run_id).all()]
            self.assertEqual("completed", run.status)
            self.assertEqual("这是外部 Agent 返回的正文。", json.loads(run.result_json)["reply"])
            self.assertEqual(1, len(messages))
            self.assertEqual("这是外部 Agent 返回的正文。", messages[0].content)
            self.assertEqual("external-provider", json.loads(messages[0].metadata_json)["provider"])
            self.assertIn("external_agent_started", names)
            self.assertIn("external_tool_completed", names)
            self.assertEqual("session-123", json.loads(session.context_json)["external_agent"]["session_key"])
        finally:
            db.close()

    def test_agent_tool_event_contract_is_renderer_neutral_and_bounded(self):
        from app.agent_kernel.runtime import _tool_event_record
        event = _tool_event_record({"id": "call-1"}, "compile_kernel", {"target": "nvidia"},
                                   {"error": "compile_failed", "log": "x" * 20000}, 0.0)
        self.assertEqual("call-1", event["call_id"])
        self.assertEqual("compile_kernel", event["tool"])
        self.assertEqual("failed", event["status"])
        self.assertTrue(event["result"]["truncated"])
        self.assertLessEqual(len(event["result"]["preview"]), 9500)
        self.assertGreaterEqual(event["duration_ms"], 0)

    def test_dsh_native_tui_mcp_bridge_exposes_only_model_factory_tools(self):
        tools = self.client.get("/api/agent/mcp/tools")
        self.assertEqual(200, tools.status_code, tools.text)
        names = {item["name"] for item in tools.json()["tools"]}
        self.assertTrue({
            "hforge_get_project_context", "hforge_list_atomic_capabilities",
            "hforge_match_atomic_capabilities", "hforge_compose_model_factory_pipeline",
            "hforge_search_hardware_profiles", "hforge_get_hardware_profile",
            "hforge_search_model_profiles", "hforge_get_model_profile", "hforge_inspect_model_artifacts", "hforge_build_model_ir",
            "hforge_evaluate_model_hardware_compatibility", "hforge_recommend_kernel_level",
            "hforge_evaluate_kernel_validation_gate", "hforge_build_kernel_validation_plan",
        }.issubset(names))
        # This endpoint is a planning/catalog surface. It must not expose
        # arbitrary plugin execution or a generic shell capability.
        self.assertFalse(any("shell" in name or "exec" in name for name in names))

        result = self.client.post("/api/agent/mcp/tools/call", json={
            "name": "hforge_compose_model_factory_pipeline",
            "arguments": {"pipeline_id": "inference_optimization"},
        })
        self.assertEqual(200, result.status_code, result.text)
        payload = result.json()["result"]["structuredContent"]
        self.assertEqual("inference_optimization", payload["pipeline_id"])
        self.assertIn("nodes", payload)

        hardware_profiles = self.client.post("/api/agent/mcp/tools/call", json={
            "name": "hforge_search_hardware_profiles", "arguments": {"query": "nvidia"},
        })
        self.assertEqual(200, hardware_profiles.status_code, hardware_profiles.text)
        self.assertIn("nvidia", {x["id"] for x in hardware_profiles.json()["result"]["structuredContent"]["profiles"]})
        model_profile = self.client.post("/api/agent/mcp/tools/call", json={
            "name": "hforge_get_model_profile", "arguments": {"model_id": "deepseek-v4-pro"},
        })
        self.assertEqual(200, model_profile.status_code, model_profile.text)
        self.assertEqual("public", model_profile.json()["result"]["structuredContent"]["weights"]["status"])
        excluded_model = self.client.get("/api/profiles/models/glm-5-4")
        self.assertEqual(404, excluded_model.status_code)
        inspected = self.client.post("/api/agent/mcp/tools/call", json={
            "name":"hforge_inspect_model_artifacts", "arguments":{"model_config":{"model_type":"llama","hidden_size":4096}}
        })
        self.assertEqual(200, inspected.status_code, inspected.text)
        self.assertEqual("inspected_user_supplied_artifacts", inspected.json()["result"]["structuredContent"]["profile_status"])

        rejected = self.client.post("/api/agent/mcp/tools/call", json={
            "name": "run_shell_command", "arguments": {"command": "id"},
        })
        self.assertEqual(404, rejected.status_code)


    def test_cross_model_hardware_profile_and_kernel_decision_apis(self):
        c = self.client
        hardware = c.get("/api/profiles/hardware")
        self.assertEqual(200, hardware.status_code, hardware.text)
        self.assertEqual(20, hardware.json()["hardware_backend_count"])
        ids = {x["id"] for x in hardware.json()["profiles"]}
        self.assertTrue({"nvidia", "ascend", "metax", "cambricon", "cpu", "tileir"}.issubset(ids))
        tileir = c.get("/api/profiles/hardware/tileir")
        self.assertEqual("compiler_variant", tileir.json()["profile_type"])
        models = c.get("/api/profiles/models")
        self.assertEqual(200, models.status_code, models.text)
        model_ids = {x["id"] for x in models.json()["profiles"]}
        self.assertTrue({"deepseek-v4-pro", "deepseek-v4-flash", "deepseek-v4.1-flash-1017", "qwen3-235b-a22b-instruct-2507",
                         "qwen3.8-flash-next", "qwen4-35b-a3b", "kimi-k3.1-pro", "minimax-m3.1-flash", "amazon-ergo"}.issubset(model_ids))
        self.assertNotIn("glm-5-4", model_ids)
        ir = c.post("/api/profiles/model-ir", json={"model_id": "demo", "model_config": {"model_type": "llama"}})
        self.assertEqual(200, ir.status_code, ir.text)
        self.assertEqual("metadata_only", ir.json()["graph_status"])
        compat = c.post("/api/profiles/compatibility", json={"model_id": "deepseek-v4-pro", "backend_id": "nvidia"})
        self.assertEqual(200, compat.status_code, compat.text)
        self.assertFalse(compat.json()["device_ready"])
        kernel = c.post("/api/profiles/kernel-strategy", json={"backend_id": "nvidia", "operator": "FlashAttention", "dtype": "bf16"})
        self.assertEqual("L2", kernel.json()["recommended_level"])
        gate = c.post("/api/profiles/validation-gate", json={"evidence": {"compile_real": True}})
        self.assertEqual("compile_success", gate.json()["state"])
        self.assertFalse(gate.json()["adaptation_accepted"])
        inspected = c.post("/api/profiles/models/inspect", json={"repository_id":"test/model","revision":"a"*40,
            "model_config":{"model_type":"qwen_moe","hidden_size":4096,"max_position_embeddings":65536},
            "weight_manifest":[{"filename":"weights-00001.safetensors","size_bytes":1234}]})
        self.assertEqual(200, inspected.status_code, inspected.text)
        self.assertEqual(65536, inspected.json()["model"]["context_tokens"])
        self.assertEqual("manifest_declared", inspected.json()["weights"]["availability_status"])
        invalid = c.post("/api/profiles/models/inspect", json={"model_config":{},
            "weight_manifest":[{"filename":"../unsafe.bin"}]})
        self.assertEqual(422, invalid.status_code)

    def test_kernel_validation_plan_requires_consistent_project_and_hardware_scope(self):
        c = self.client
        project = c.post("/api/projects", json={"name":"profile-plan-project","model_name":"Test Model"})
        self.assertEqual(200, project.status_code, project.text)
        hw = c.post("/api/hardware", json={"vendor":"NVIDIA","name":"Profile Test GPU","is_demo":True})
        self.assertEqual(200, hw.status_code, hw.text)
        base = {"project_id":project.json()["id"], "hardware_id":hw.json()["id"], "backend_id":"nvidia",
                "kernel_key":"rmsnorm-test", "source_hash":"a"*64, "reference_hash":"b"*64,
                "test_manifest_hash":"c"*64, "workload_hash":"d"*64,
                "search_space":{"num_warps":[4,8]}}
        plan = c.post("/api/profiles/kernel-validation-plan", json=base)
        self.assertEqual(200, plan.status_code, plan.text)
        self.assertEqual("blocked", plan.json()["execution_readiness"])
        self.assertEqual("plan_only; each operation must be explicitly submitted to POST /api/hardware/jobs",
                         plan.json()["dispatch_policy"])
        mismatch = c.post("/api/profiles/kernel-validation-plan", json={**base,"backend_id":"ascend"})
        self.assertEqual(409, mismatch.status_code, mismatch.text)
        mismatch_profile = c.get(f"/api/profiles/hardware/ascend?hardware_id={hw.json()['id']}")
        self.assertEqual(409, mismatch_profile.status_code, mismatch_profile.text)
        mismatch_compat = c.post("/api/profiles/compatibility", json={"model_id":"deepseek-v4-pro", "backend_id":"ascend",
                                                                       "hardware_id":hw.json()["id"]})
        self.assertEqual(409, mismatch_compat.status_code, mismatch_compat.text)

    def test_super_agent_parallel_lanes_and_model_factory_campaign_api(self):
        c = self.client
        health = c.get("/api/health")
        self.assertEqual(200, health.status_code)
        self.assertEqual((Path(__file__).resolve().parents[1] / "VERSION").read_text().strip(), health.json()["version"])
        version = c.get("/api/version")
        self.assertEqual(200, version.status_code)
        self.assertEqual((Path(__file__).resolve().parents[1] / "VERSION").read_text().strip(), version.json()["version"])
        from app.db_migrations import SCHEMA_VERSION
        self.assertEqual(SCHEMA_VERSION, version.json()["schema_version"])
        capability_catalog = c.get("/api/agent/capabilities/catalog")
        self.assertEqual(200, capability_catalog.status_code, capability_catalog.text)
        self.assertEqual("heteroforge.io/v1", capability_catalog.json()["api_version"])
        self.assertEqual("signed_manifest_only", capability_catalog.json()["execution_policy"]["discovery"])
        self.assertIn("compilation", {item["id"] for item in capability_catalog.json()["domains"]})
        self.assertIn("profiler_attribution", {item["id"] for item in capability_catalog.json()["domains"]})
        match = c.post("/api/agent/capabilities/match", json={
            "task_type": "heterogeneous_migration",
            "hardware": {"vendor": "muxi", "model": "mtt-s4000"},
            "framework": {"name": "pytorch", "version": "2.5.1"},
            "required_evidence": ["compile_log", "binary_artifact"],
        })
        self.assertEqual(200, match.status_code, match.text)
        self.assertEqual("hard_compatibility_filter_then_evidence_aware_ranking", match.json()["selection_policy"])
        pipelines = c.get("/api/agent/capabilities/pipelines")
        self.assertEqual(200, pipelines.status_code)
        self.assertEqual({"training_optimization", "inference_optimization", "model_lightening", "heterogeneous_migration"},
                         {item["id"] for item in pipelines.json()["pipelines"]})
        composed = c.post("/api/agent/capabilities/pipelines/heterogeneous_migration/compose", json={
            "task_type": "heterogeneous_migration", "hardware": {"vendor": "muxi"},
            "framework": {"name": "pytorch", "version": "2.5.1"},
        })
        self.assertEqual(200, composed.status_code, composed.text)
        self.assertEqual("needs_capability_binding", composed.json()["composition_status"])
        self.assertTrue(composed.json()["unresolved_stages"])

        project = c.post("/api/projects", json={"name": "super-agent-api", "model_name": "Test model"}).json()
        session = c.post("/api/agent/sessions", json={"project_id": project["id"], "title": "parallel lanes"}).json()
        self.set_agent_worker_online()
        turn = c.post(f"/api/agent/sessions/{session['id']}/turn", json={
            "message": "请分析模型适配、算子优化、通信与上下文管理、推理流程和任务调度。"
        })
        self.assertEqual(202, turn.status_code, turn.text)
        self.assertEqual(["runtime", "oversight", "rsi", "coevolution"], turn.json()["parallel_lanes"])

        control = c.get(f"/api/super-agent/runs/{turn.json()['run_id']}")
        self.assertEqual(200, control.status_code, control.text)
        self.assertEqual({"runtime", "oversight", "rsi", "coevolution"}, set(control.json()["lanes"]))
        overview = c.get(f"/api/super-agent/overview?project_id={project['id']}")
        self.assertEqual(200, overview.status_code, overview.text)
        self.assertEqual(1, len(overview.json()["runs"]))

        caps = c.get("/api/model-factory/optimization/capabilities")
        self.assertEqual(200, caps.status_code)
        self.assertEqual({"operator", "communication_context", "inference_flow", "task_scheduling"},
                         {x["key"] for x in caps.json()["modules"]})
        self.assertTrue(all(x.get("strategies") and x.get("supported_objectives") for x in caps.json()["modules"]))
        campaign = c.post("/api/model-factory/optimization/jobs", json={
            "project_id": project["id"], "module_type": "communication_context",
            "title": "KV Cache and topology optimization", "objective": "latency",
            "workload": {"requests_per_second": 20, "shared_prefix_ratio": 0.7},
            "constraints": {"quality_regression_allowed": 0.0}
        })
        self.assertEqual(201, campaign.status_code, campaign.text)
        self.assertEqual("proposed", campaign.json()["status"])
        self.assertTrue(campaign.json()["plan"]["execution_contract"]["is_real_execution_required"])
        detail = c.get(f"/api/model-factory/optimization/jobs/{campaign.json()['id']}")
        self.assertEqual(200, detail.status_code, detail.text)

        # This API test validates enqueue/control-plane creation but deliberately
        # does not execute the AgentRun. Mark the fixture Run terminal so it cannot
        # leak into later queue-claim tests sharing this TestClient database.
        from datetime import datetime, timezone
        from app.db import SessionLocal
        from app.models import AgentRun
        db = SessionLocal()
        try:
            queued_run = db.get(AgentRun, turn.json()["run_id"])
            self.assertIsNotNone(queued_run)
            queued_run.status = "cancelled"
            queued_run.finished_at = datetime.now(timezone.utc)
            db.commit()
        finally:
            db.close()

    def test_model_probe_api_queues_work_without_resolving_secrets_in_api(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "probe-api", "model_name": "Probe model"}).json()
        created = c.post("/api/agent/models", json={
            "project_id": project["id"], "name": "worker-probe", "provider": "openai_compatible",
            "base_url": "http://127.0.0.1:9000/v1", "model": "probe-model",
            "api_key_env": "HETEROFORGE_MODEL_KEY_API_TEST", "task_types": ["*"], "capabilities": {}
        })
        self.assertEqual(200, created.status_code, created.text)
        self.assertTrue(created.json()["worker_secret_reference_present"])
        self.assertIsNone(created.json()["api_key_configured"])
        queued = c.post(f"/api/agent/models/{created.json()['id']}/probe")
        self.assertEqual(202, queued.status_code, queued.text)
        self.assertEqual("queued", queued.json()["status"])
        status = c.get(f"/api/agent/model-probes/{queued.json()['probe_id']}")
        self.assertEqual("queued", status.json()["status"])

    def test_multifile_code_change_requires_one_approval_and_only_updates_disposable_workspace(self):
        from unittest.mock import patch
        from app.db import SessionLocal
        from app.models import Project
        from app.agent_kernel.workspace import propose_file_change_batch, read_workspace_file, ensure_workspace
        from pathlib import Path
        import hashlib

        c = self.client
        project = c.post("/api/projects", json={"name": "multi-file-approval", "model_name": "Code harness test"}).json()
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, "w") as archive:
            archive.writestr("src/a.py", "def alpha():\n    return 1\n")
            archive.writestr("src/b.py", "def beta():\n    return 2\n")
            archive.writestr("src/settings.py", 'API_KEY = "sk-abcdefghijklmnopqrstuvwx"\n')
            archive.writestr(".env", "MODEL_SECRET=do-not-export\n")
        uploaded = c.post(f"/api/projects/{project['id']}/upload", files={"file": ("source.zip", bundle.getvalue(), "application/zip")})
        self.assertEqual(200, uploaded.status_code, uploaded.text)
        session = c.post("/api/agent/sessions", json={"project_id": project["id"], "title": "batch edit approval"}).json()

        db = SessionLocal()
        try:
            project_row = db.get(Project, project["id"])
            root = ensure_workspace(project_row)
            edits = []
            for relative, new_content in [
                ("src/a.py", "def alpha():\n    return 10\n"),
                ("src/b.py", "def beta():\n    return 20\n"),
            ]:
                old = (root / relative).read_text(encoding="utf-8")
                edits.append({"file_path": relative, "new_content": new_content,
                              "expected_sha256": hashlib.sha256(old.encode()).hexdigest()})
            proposal = propose_file_change_batch(db, project_row, session["id"], None, edits)
            original_root = Path(project_row.source_path)
            original_a = (original_root / "src/a.py").read_text(encoding="utf-8")
            original_b = (original_root / "src/b.py").read_text(encoding="utf-8")
        finally:
            db.close()

        self.assertEqual("pending_approval", proposal["status"])
        self.assertEqual(2, proposal["file_count"])
        decision = c.post(f"/api/agent/approvals/{proposal['approval_id']}/decision", json={"decision": "approve", "note": "reviewed complete diff"})
        self.assertEqual(200, decision.status_code, decision.text)
        self.assertEqual(2, decision.json()["code_change"]["file_count"])

        db = SessionLocal()
        try:
            project_row = db.get(Project, project["id"])
            a = read_workspace_file(project_row, "src/a.py")["content"]
            b = read_workspace_file(project_row, "src/b.py")["content"]
            self.assertIn("return 10", a)
            self.assertIn("return 20", b)
            self.assertEqual(original_a, (Path(project_row.source_path) / "src/a.py").read_text(encoding="utf-8"))
            self.assertEqual(original_b, (Path(project_row.source_path) / "src/b.py").read_text(encoding="utf-8"))
        finally:
            db.close()
        with patch.dict(os.environ, {"HETEROFORGE_AGENT_CODE_WORKSPACE_ENABLED": "true"}):
            exported = c.get(f"/api/projects/{project['id']}/agent/workspace/export")
        self.assertEqual(200, exported.status_code, exported.text[:500])
        self.assertIn("application/zip", exported.headers.get("content-type", ""))
        with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
            self.assertIn("return 10", archive.read("src/a.py").decode("utf-8"))
            self.assertIn("return 20", archive.read("src/b.py").decode("utf-8"))
            self.assertIn("heteroforge-export-manifest.json", archive.namelist())
            self.assertNotIn(".env", archive.namelist())
            settings = archive.read("src/settings.py").decode("utf-8")
            self.assertNotIn("sk-abcdefghijklmnopqrstuvwx", settings)
            self.assertIn("[REDACTED]", settings)
            manifest = json.loads(archive.read("heteroforge-export-manifest.json"))
            self.assertGreaterEqual(manifest["redacted_file_count"], 1)

    def test_project_upload_diagnose_plan_and_profiler_flow(self):
        c = self.client
        self.assertEqual(200, c.get("/api/health").status_code)
        self.assertEqual(200, c.get("/api/docs").status_code)
        self.assertEqual(200, c.get("/api/openapi.json").status_code)
        created = c.post("/api/projects", json={"name": "smoke", "model_name": "Llama smoke"})
        self.assertEqual(200, created.status_code, created.text)
        project_id = created.json()["id"]

        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, "w") as archive:
            archive.writestr("config.json", json.dumps({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32}))
            archive.writestr("modeling.py", "import torch\\ntorch.cuda.synchronize()\\n")
        uploaded = c.post(f"/api/projects/{project_id}/upload", files={"file": ("model.zip", bundle.getvalue(), "application/zip")})
        self.assertEqual(200, uploaded.status_code, uploaded.text)
        self.assertEqual("llama", uploaded.json()["model_profile"]["architecture"]["model_type"])

        diagnosed = c.post(f"/api/projects/{project_id}/diagnose")
        self.assertEqual(200, diagnosed.status_code, diagnosed.text)
        self.assertGreaterEqual(diagnosed.json()["finding_count"], 1)
        plan = c.post(f"/api/projects/{project_id}/adaptation-plan")
        self.assertEqual(200, plan.status_code, plan.text)
        self.assertFalse(plan.json()["is_real_measurement"])

        csv_data = "kernel_name,duration_ns\\nattention,1500\\n".replace("\\n", "\n")
        imported = c.post(f"/api/profiler/import?vendor=NVIDIA&project_id={project_id}", files={"file": ("trace.csv", csv_data, "text/csv")})
        self.assertEqual(200, imported.status_code, imported.text)
        self.assertEqual(1.5, imported.json()["normalized"]["kernel_summary"][0]["duration_us"])

    def test_source_upload_rejects_zip_path_traversal(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "zip-slip", "model_name": "Security test"}).json()
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, "w") as archive:
            archive.writestr("../escaped-heteroforge-test.py", "print('must not be extracted')")
        response = c.post(
            f"/api/projects/{project['id']}/upload",
            files={"file": ("malicious.zip", bundle.getvalue(), "application/zip")},
        )
        self.assertEqual(400, response.status_code, response.text)
        self.assertFalse((Path(TEST_DATA) / "uploads" / "escaped-heteroforge-test.py").exists())

    def test_worker_completes_plan_without_fabricating_measurements(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "worker-smoke", "model_name": "Demo"}).json()
        created = c.post("/api/tasks", json={"task_type": "benchmark", "project_id": project["id"], "inputs": {"workload_profile": {"type": "RAG", "input_tokens_p95": 8192, "output_tokens_p95": 512, "concurrency": 4}}})
        self.assertEqual(200, created.status_code, created.text)
        task_id = created.json()["id"]
        claimed = claim_next_task()
        self.assertEqual(task_id, claimed)
        run_task(claimed, simulate_delay=False)
        result = c.get(f"/api/tasks/{task_id}").json()
        self.assertEqual("completed", result["status"])
        self.assertFalse(result["result"]["is_real_measurement"])
        self.assertIsNone(result["result"]["measurements"])

    def test_agent_run_stale_recovery_is_bounded(self):
        from datetime import datetime, timedelta, timezone
        from app.db import SessionLocal
        from app.models import AgentRun, AgentSession, AgentPolicyWorkerState
        from app.agent_kernel.queue import requeue_stale_agent_runs
        db = SessionLocal()
        try:
            session = AgentSession(title="stale-run-test", status="running")
            db.add(session); db.flush()
            now = datetime.now(timezone.utc)
            retryable = AgentRun(session_id=session.id, user_message="retry me", status="running", attempts=1, started_at=now-timedelta(hours=1))
            exhausted = AgentRun(session_id=session.id, user_message="do not retry", status="running", attempts=2, started_at=now-timedelta(hours=1))
            healthy = AgentRun(session_id=session.id, user_message="recent heartbeat", status="running", attempts=1, started_at=now-timedelta(hours=1), heartbeat_at=now)
            db.add_all([retryable, exhausted, healthy]); db.commit(); db.refresh(retryable); db.refresh(exhausted); db.refresh(healthy)
            retryable_id, exhausted_id, healthy_id = retryable.id, exhausted.id, healthy.id
        finally:
            db.close()
        recovered = requeue_stale_agent_runs(stale_seconds=30, max_attempts=2)
        self.assertEqual(1, recovered["requeued"])
        self.assertEqual(1, recovered["failed"])
        db = SessionLocal()
        try:
            self.assertEqual("queued", db.get(AgentRun, retryable_id).status)
            self.assertEqual("failed", db.get(AgentRun, exhausted_id).status)
            self.assertEqual("running", db.get(AgentRun, healthy_id).status, "a fresh heartbeat must protect an old but active run")
            row = db.get(AgentRun, retryable_id)
            row.status = "failed"  # Avoid leaving test work in the shared queue.
            row.finished_at = datetime.now(timezone.utc)
            session = db.get(AgentSession, row.session_id)
            session.status = "active"
            fresh = db.get(AgentRun, healthy_id)
            fresh.status = "failed"
            fresh.finished_at = datetime.now(timezone.utc)
            db.commit()
        finally:
            db.close()

    def test_agent_run_execution_exception_retries_then_persists_failure(self):
        from unittest.mock import patch
        from app.db import SessionLocal
        from app.models import AgentMessage, AgentRun, AgentSession
        from app.agent_kernel.queue import process_agent_run
        from datetime import datetime, timezone

        db = SessionLocal()
        try:
            session = AgentSession(title="retry-exception-test", status="running")
            db.add(session); db.flush()
            run = AgentRun(session_id=session.id, user_message="retry safely", status="running", attempts=1, started_at=datetime.now(timezone.utc))
            db.add(run); db.commit(); db.refresh(run)
            run_id, session_id = run.id, session.id
        finally:
            db.close()

        with patch("app.agent_kernel.runtime.run_turn", side_effect=RuntimeError("simulated transient failure")):
            process_agent_run(run_id)
            db = SessionLocal()
            try:
                row = db.get(AgentRun, run_id)
                self.assertEqual("queued", row.status)
                self.assertIn("retry queued", row.error)
                self.assertEqual("running", db.get(AgentSession, session_id).status)
                self.assertEqual(0, db.query(AgentMessage).filter(AgentMessage.run_id == run_id).count())
                row.status = "running"
                row.attempts = 2
                db.commit()
            finally:
                db.close()
            process_agent_run(run_id)

        db = SessionLocal()
        try:
            row = db.get(AgentRun, run_id)
            self.assertEqual("failed", row.status)
            self.assertIn("Retry limit reached", row.error)
            messages = db.query(AgentMessage).filter(AgentMessage.run_id == run_id, AgentMessage.role == "assistant").all()
            self.assertEqual(1, len(messages))
            self.assertIn("simulated transient failure", messages[0].content)
            self.assertEqual("active", db.get(AgentSession, session_id).status)
        finally:
            db.close()

    def test_agent_memory_governance_observability_and_lightening_api(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "memory-lightening", "model_name": "Qwen-Lightening"}).json()
        session = c.post("/api/agent/sessions", json={"project_id": project["id"], "title": "Memory governance"}).json()
        created = c.post("/api/agent/memory", json={
            "scope": "project", "project_id": project["id"], "session_id": session["id"],
            "memory_type": "semantic", "key": "target.runtime", "content": "目标设备 Runtime 必须与驱动及模型算子库版本匹配。",
            "tags": ["runtime", "compatibility"], "confidence": 0.8, "importance": 0.9,
        })
        self.assertEqual(200, created.status_code, created.text)
        memory_id = created.json()["id"]
        self.assertEqual("candidate", created.json()["status"])
        reviewed = c.post(f"/api/agent/memory/{memory_id}/decision", json={"decision": "approve", "note": "api smoke review"})
        self.assertEqual(200, reviewed.status_code, reviewed.text)
        self.assertEqual("active", reviewed.json()["status"])
        memories = c.get(f"/api/agent/memory?project_id={project['id']}")
        self.assertEqual(200, memories.status_code, memories.text)
        self.assertTrue(any(x["id"] == memory_id for x in memories.json()))
        overview = c.get("/api/agent/observability/overview?hours=24")
        self.assertEqual(200, overview.status_code, overview.text)
        self.assertIn("context", overview.json())
        snapshots = c.get("/api/agent/context/snapshots?session_id=" + str(session["id"]))
        self.assertEqual(200, snapshots.status_code, snapshots.text)

        hardware = c.post("/api/hardware", json={"vendor": "NVIDIA", "name": "Test GPU", "architecture": "Ada", "sdk_name": "CUDA", "sdk_version": "12.x", "memory_gb": 80, "is_demo": True}).json()
        created_task = c.post("/api/tasks", json={"task_type": "lighten", "title": "Unified model lightening", "project_id": project["id"], "hardware_id": hardware["id"], "inputs": {"methods": ["quantization", "pruning", "distillation"], "quality_constraints": {"min_task_accuracy": 0.98}}})
        self.assertEqual(200, created_task.status_code, created_task.text)
        task_id = created_task.json()["id"]
        from app.db import SessionLocal
        from app.models import Task
        db = SessionLocal()
        try:
            task = db.get(Task, task_id)
            task.status = "running"
            db.commit()
        finally:
            db.close()
        run_task(task_id, simulate_delay=False)
        result = c.get(f"/api/tasks/{task_id}")
        self.assertEqual(200, result.status_code, result.text)
        self.assertEqual("completed", result.json()["status"])
        self.assertEqual("hardware_aware_model_lightening", result.json()["result"]["plan_type"])
        self.assertFalse(result.json()["result"]["is_real_execution"])

    def test_agent_checkpoint_resumes_after_partial_tool_batch(self):
        """A completed tool in a multi-tool batch must not be repeated after Worker retry."""
        from datetime import datetime, timezone
        from unittest.mock import patch
        from app.db import SessionLocal
        from app.models import AgentRun, AgentSession, AgentPolicyWorkerState
        from app.agent_kernel.contracts import Tool, ToolRegistry
        from app.agent_kernel.queue import process_agent_run

        db = SessionLocal()
        try:
            session = AgentSession(title="checkpoint-resume-test", status="running")
            db.add(session); db.flush()
            run = AgentRun(session_id=session.id, user_message="run two safe tools", status="running", attempts=1, started_at=datetime.now(timezone.utc))
            db.add(run); db.commit(); db.refresh(run)
            run_id = run.id
        finally:
            db.close()

        calls = {"first": 0, "second": 0, "llm": 0}
        registry = ToolRegistry()
        schema = {"type": "object", "properties": {"step": {"type": "integer"}}, "required": ["step"], "additionalProperties": False}
        def handler(args, _db):
            if args["step"] == 1:
                calls["first"] += 1
                return {"ok": True, "step": 1}
            calls["second"] += 1
            if calls["second"] == 1:
                raise RuntimeError("transient second-tool failure")
            return {"ok": True, "step": 2}
        registry.register(Tool("list_hardware", "test read-only tool", schema, handler))

        def fake_llm(_messages, _schemas):
            calls["llm"] += 1
            if calls["llm"] == 1:
                return ({"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call-1", "type": "function", "function": {"name": "list_hardware", "arguments": '{"step":1}'}},
                    {"id": "call-2", "type": "function", "function": {"name": "list_hardware", "arguments": '{"step":2}'}},
                ]}, "mock-provider")
            return ({"role": "assistant", "content": "两项检查已完成。", "tool_calls": []}, "mock-provider")

        with patch("app.agent_kernel.runtime.build_registry", return_value=registry), patch("app.agent_kernel.runtime._llm", side_effect=fake_llm), patch("app.agent_kernel.runtime._reflect_and_store_memories", return_value={"created": 0, "skipped": "test"}):
            process_agent_run(run_id)
            db = SessionLocal()
            try:
                row = db.get(AgentRun, run_id)
                self.assertEqual("queued", row.status)
                checkpoint = json.loads(row.checkpoint_json)
                self.assertEqual(1, checkpoint["pending_index"])
                self.assertEqual(1, len(checkpoint["tool_events"]))
                row.status = "running"
                row.attempts = 2
                row.started_at = datetime.now(timezone.utc)
                db.commit()
            finally:
                db.close()
            process_agent_run(run_id)

        self.assertEqual(1, calls["first"], "the first successful tool must not execute twice")
        self.assertEqual(2, calls["second"], "only the failed tool should be retried")
        self.assertEqual(2, calls["llm"], "the model's first tool batch must not be requested again")
        db = SessionLocal()
        try:
            row = db.get(AgentRun, run_id)
            self.assertEqual("completed", row.status)
            self.assertEqual("两项检查已完成。", json.loads(row.result_json)["reply"])
            checkpoint = json.loads(row.checkpoint_json)
            self.assertEqual([], checkpoint["pending_calls"])
            self.assertEqual(0, checkpoint["pending_index"])
            self.assertEqual(2, checkpoint["round_index"])
        finally:
            db.close()

    def test_agent_kernel_session_tool_context_and_approval_bridge(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "agent-project", "model_name": "Qwen Agent Test"}).json()
        from app.config import UPLOAD_DIR
        from app.db import SessionLocal
        from app.models import Project
        source_root = UPLOAD_DIR / str(project["id"]) / "source"
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / "modeling.py").write_text('import torch\ntorch.cuda.synchronize()\nAPI_KEY = "sk-1234567890abcdefghijklmnop"\n', encoding="utf-8")
        (source_root / ".env").write_text('SOURCE_ENV_SECRET=do-not-read-this', encoding="utf-8")
        (source_root / "config.json").write_text('{"HF_TOKEN": "hf_123456789012345678901234"}', encoding="utf-8")
        source_db = SessionLocal()
        try:
            source_db.get(Project, project["id"]).source_path = str(source_root)
            source_db.commit()
        finally:
            source_db.close()
        caps = c.get("/api/agent/capabilities")
        self.assertEqual(200, caps.status_code)
        self.assertIn("hforge_list_atomic_capabilities", caps.json()["mcp_tools"])
        self.assertIn("hforge_match_atomic_capabilities", caps.json()["mcp_tools"])
        self.assertIn("hforge_compose_model_factory_pipeline", caps.json()["mcp_tools"])
        self.assertEqual("HeteroForge Agent Server", caps.json()["kernel"])
        self.assertEqual("legacy_kernel", caps.json()["agent_backend"]["selected"])
        self.assertFalse(caps.json()["agent_backend"]["worker_ready"])
        self.assertIn("HeteroForge owns the stable Agent Server", " ".join(caps.json()["architecture"]))
        self.assertIn("nvidia", [x["id"] for x in caps.json()["vendor_knowledge"]["vendors"]])
        self.assertIn("ascend", [x["id"] for x in caps.json()["vendor_knowledge"]["vendors"]])
        session = c.post("/api/agent/sessions", json={"project_id": project["id"], "title": "Agent smoke"})
        self.assertEqual(200, session.status_code, session.text)
        sid = session.json()["id"]
        self.set_agent_worker_online()
        turn = c.post(f"/api/agent/sessions/{sid}/turn", json={"message": "分析这个模型的适配风险"})
        self.assertEqual(202, turn.status_code, turn.text)
        run_id = turn.json()["run_id"]
        self.assertEqual("queued", turn.json()["status"])
        # The user's message and queued event must be visible before any worker
        # claims the Run; otherwise a live API with a dead worker looks like a
        # silently broken chat client.
        queued_snapshot = c.get(f"/api/agent/sessions/{sid}").json()
        self.assertEqual(["user"], [m["role"] for m in queued_snapshot["messages"]])
        self.assertEqual("分析这个模型的适配风险", queued_snapshot["messages"][0]["content"])
        self.assertTrue(any(e["name"] == "run_queued" and e["status"] == "queued"
                            for e in queued_snapshot["trace_events"]))
        worker_status = c.get("/api/agent/worker/status")
        self.assertEqual(200, worker_status.status_code, worker_status.text)
        self.assertIn("available", worker_status.json())
        duplicate_turn = c.post(f"/api/agent/sessions/{sid}/turn", json={"message": "不应并发执行"})
        self.assertEqual(409, duplicate_turn.status_code)
        from app.agent_kernel.queue import claim_next_agent_run, process_agent_run
        claimed_run = claim_next_agent_run()
        self.assertEqual(run_id, claimed_run)
        claimed_events = c.get(f"/api/agent/runs/{run_id}/events").json()
        self.assertTrue(any(e["name"] == "agent_worker_claimed" and e["status"] == "running"
                            for e in claimed_events))
        process_agent_run(claimed_run)
        # Simulate a worker crash after message commit but before queue finalization.
        from app.db import SessionLocal
        from app.models import AgentRun
        replay_db = SessionLocal()
        try:
            replay_db.get(AgentRun, run_id).status = "running"
            replay_db.commit()
        finally:
            replay_db.close()
        process_agent_run(run_id)
        run_status = c.get(f"/api/agent/runs/{run_id}").json()
        self.assertEqual("completed", run_status["status"])
        self.assertIn("reply", run_status["result"])
        detail = c.get(f"/api/agent/sessions/{sid}").json()
        self.assertEqual(["user", "assistant"], [m["role"] for m in detail["messages"]])
        self.assertTrue(any(e["event_type"] == "run" for e in detail["trace_events"]))
        self.assertIn("runs", detail)
        self.assertEqual(run_id, detail["runs"][-1]["id"])
        self.assertIn("code_changes", detail)
        self.assertIn("approvals", detail)
        self.assertEqual("1.0", detail["contract_version"])
        self.assertGreaterEqual(detail["event_cursor"], 1)
        session_events = c.get(f"/api/agent/sessions/{sid}/events?after_id=0&limit=1000")
        self.assertEqual(200, session_events.status_code, session_events.text)
        self.assertEqual("1.0", session_events.json()["contract_version"])
        self.assertTrue(session_events.json()["events"])
        cursor = session_events.json()["next_cursor"]
        incremental = c.get(f"/api/agent/sessions/{sid}/events?after_id={cursor}")
        self.assertEqual([], incremental.json()["events"])
        self.assertEqual(cursor, incremental.json()["next_cursor"])
        missing_session_events = c.get("/api/agent/sessions/999999/events")
        self.assertEqual(404, missing_session_events.status_code)
        run_events = c.get(f"/api/agent/runs/{run_id}/events")
        self.assertEqual(200, run_events.status_code)
        self.assertTrue(any(e["event_type"] == "model_call" for e in run_events.json()))
        self.assertTrue(any(e["name"] == "model_call_started" and e["status"] == "running" for e in run_events.json()))
        self.assertTrue(any(e["name"] in {"model_call_completed", "model_call_failed"} for e in run_events.json()))
        self.assertEqual(200, c.get("/api/agent/knowledge/vendors").status_code)
        ascend_knowledge = c.get("/api/agent/knowledge/vendors/昇腾")
        self.assertEqual(200, ascend_knowledge.status_code)
        self.assertTrue(any(x["id"] == "cannbot_dsl" for x in ascend_knowledge.json()["software_stack"]))
        self.assertEqual(2, len(detail["messages"]), "replaying a completed run must not duplicate persisted conversation messages")
        persisted_tool_events = detail["messages"][-1]["metadata"].get("tool_events", [])
        self.assertIsInstance(persisted_tool_events, list)
        if persisted_tool_events:
            self.assertTrue(all("status" in event and "duration_ms" in event for event in persisted_tool_events))
            self.assertTrue(all(event["duration_ms"] >= 0 for event in persisted_tool_events))

        from app.agent_kernel.tools import build_registry
        from app.db import SessionLocal
        db_tools = SessionLocal()
        try:
            registry = build_registry(db_tools, sid, project["id"], run_id=run_id)
            self.assertIsNotNone(registry.get("create_model_factory_campaign"))
            self.assertIsNotNone(registry.get("get_model_factory_campaign"))
            campaign = registry.get("create_model_factory_campaign").handler({
                "module_type":"operator", "title":"Agent-linked operator campaign", "objective":"latency",
                "workload":{"operator":"attention","shape":[1,128,4096]},
                "constraints":{"quality_regression_allowed":0.0}
            }, db_tools)
            self.assertEqual("plan_created_only", campaign["execution"])
            self.assertEqual(run_id, db_tools.query(__import__("app.models", fromlist=["ModelFactoryOptimizationJob"]).ModelFactoryOptimizationJob).filter_by(id=campaign["campaign_id"]).one().created_by_run_id)
            self.assertTrue(campaign["plan"]["execution_contract"]["is_real_execution_required"])
            db_tools.commit()
            linked_snapshot = c.get(f"/api/agent/sessions/{sid}").json()
            self.assertEqual(campaign["campaign_id"], linked_snapshot["factory_campaigns"][0]["id"])
            self.assertEqual(run_id, linked_snapshot["factory_campaigns"][0]["run_id"])
            from unittest.mock import patch
            with patch.dict(os.environ, {"HETEROFORGE_AGENT_SOURCE_ACCESS_ENABLED":"false"}):
                disabled_source = registry.get("search_project_source").handler({"query":"torch.cuda.synchronize"}, None)
                self.assertEqual("source_access_disabled", disabled_source["error"])
            with patch.dict(os.environ, {"HETEROFORGE_AGENT_SOURCE_ACCESS_ENABLED":"true"}):
                source_matches = registry.get("search_project_source").handler({"query":"torch.cuda.synchronize"}, None)
                self.assertGreaterEqual(source_matches["match_count"], 1)
                source_excerpt = registry.get("read_project_source_file").handler({"file_path":"modeling.py","start_line":1,"end_line":3}, None)
                self.assertEqual("source_file_not_readable", registry.get("read_project_source_file").handler({"file_path":".env"}, None)["error"])
                json_excerpt = registry.get("read_project_source_file").handler({"file_path":"config.json"}, None)
                self.assertTrue(source_excerpt["is_untrusted_data"])
                self.assertIn("[REDACTED]", source_excerpt["content"])
                self.assertNotIn("sk-1234567890abcdefghijklmnop", source_excerpt["content"])
                self.assertEqual("unsafe_source_path", registry.get("read_project_source_file").handler({"file_path":"../outside.py"}, None)["error"])
                self.assertIn("[REDACTED]", json_excerpt["content"])
                self.assertNotIn("hf_123456789012345678901234", json_excerpt["content"])
            skill = registry.get("load_skill").handler({"skill":"kernel_engineering.md"}, None)
            self.assertIn("Kernel Engineering Skill", skill["content"])
            muxi_skill = registry.get("load_skill").handler({"skill":"muxi_engineering.md"}, None)
            self.assertIn("mcTracer", muxi_skill["content"])
            vendor_search = registry.get("search_vendor_knowledge").handler({"vendor":"沐曦","query":"mcProfiler"}, None)
            self.assertTrue(any(x["id"] == "mc_profiler" for x in vendor_search["matches"]))
            engineering_plan = registry.get("plan_engineering_workflow").handler({"task_type":"kernel","vendor":"Ascend"}, None)
            self.assertEqual("ascend", engineering_plan["vendor"])
            team = registry.get("run_specialist_team").handler({"objective":"test","task_type":"kernel","project_id":project["id"]}, None)
            self.assertEqual("parallel_bounded_specialists", team["mode"])
            specialist = registry.get("delegate_specialist").handler({"specialist":"hardware_analyst", "objective":"评估当前设备证据"}, None)
            self.assertEqual("hardware_analyst", specialist["specialist"])
            proposal = registry.get("create_workflow").handler({"task_type":"benchmark", "project_id":project["id"], "vendor":"沐曦"}, None)
            self.assertEqual("pending_approval", proposal["status"])
            self.assertEqual("muxi", proposal["proposal"]["engineering_plan"]["vendor"])
            self.assertGreater(proposal["proposal"]["engineering_plan"]["step_count"], 1)
            db_tools.info["agent_run_id"] = run_id
            first_run_proposal = registry.get("create_workflow").handler({"task_type":"benchmark", "project_id":project["id"]}, None)
            replayed_proposal = registry.get("create_workflow").handler({"task_type":"benchmark", "project_id":project["id"]}, None)
            self.assertEqual(first_run_proposal["approval_id"], replayed_proposal["approval_id"])
            self.assertTrue(replayed_proposal["idempotent_replay"])
            db_tools.info.pop("agent_run_id", None)
            cross_scope = registry.get("create_workflow").handler({"task_type":"benchmark", "project_id":project["id"]+999}, None)
            self.assertEqual("project_scope_violation", cross_scope["error"])
            for tool_name, args in [
                ("get_project_context", {"project_id":project["id"]+999}),
                ("get_findings", {"project_id":project["id"]+999}),
                ("get_profiler_summary", {"project_id":project["id"]+999}),
                ("delegate_specialist", {"specialist":"hardware_analyst", "objective":"scope test", "project_id":project["id"]+999}),
            ]:
                self.assertEqual("project_scope_violation", registry.get(tool_name).handler(args, None)["error"], tool_name)
            # A session bound to one project must not inspect tasks belonging to another project.
            other_project = c.post("/api/projects", json={"name":"outside-agent-scope", "model_name":"Other"}).json()
            other_task = c.post("/api/tasks", json={"task_type":"benchmark", "project_id":other_project["id"]}).json()
            c.post(f"/api/tasks/{other_task['id']}/cancel", json={"reason":"scope isolation test cleanup"})
            hidden_task = registry.get("get_task_status").handler({"task_id":other_task["id"]}, None)
            self.assertEqual("task_not_found_or_out_of_scope", hidden_task["error"])
        finally:
            db_tools.close()

        from app.models import AgentApproval
        from app.db import SessionLocal
        db = SessionLocal()
        try:
            approval = AgentApproval(session_id=sid, action_type="create_workflow", title="Create benchmark", payload_json=json.dumps({"task_type":"benchmark", "title":"Agent approved benchmark", "project_id":project["id"], "inputs":{"workload_profile":{"type":"Chat"}}, "engineering_plan":{"plan_version":"test","step_count":1,"steps":[{"id":"workload","name":"Build workload manifest"}]}}), status="pending")
            db.add(approval); db.commit(); db.refresh(approval); approval_id = approval.id
        finally:
            db.close()
        # Invalid approval payloads must not consume the one-time approval state.
        from app.db import SessionLocal
        from app.models import AgentApproval
        db_bad = SessionLocal()
        try:
            bad = AgentApproval(session_id=sid, action_type="create_workflow", title="Bad proposal", payload_json=json.dumps({"task_type":"unsupported", "project_id":project["id"], "inputs":{}}), status="pending")
            db_bad.add(bad); db_bad.commit(); db_bad.refresh(bad); bad_id = bad.id
        finally:
            db_bad.close()
        bad_decision = c.post(f"/api/agent/approvals/{bad_id}/decision", json={"decision":"approve"})
        self.assertEqual(400, bad_decision.status_code)
        approvals_after_invalid = c.get(f"/api/agent/sessions/{sid}").json()["approvals"]
        self.assertEqual("pending", next(a["status"] for a in approvals_after_invalid if a["id"] == bad_id))

        decision = c.post(f"/api/agent/approvals/{approval_id}/decision", json={"decision":"approve", "note":"test approval"})
        self.assertEqual(200, decision.status_code, decision.text)
        self.assertEqual("queued", decision.json()["task"]["status"])
        approved_task_id = decision.json()["task"]["id"]
        claimed_approved = claim_next_task()
        self.assertEqual(approved_task_id, claimed_approved)
        run_task(claimed_approved, simulate_delay=False)
        approved_result = c.get(f"/api/tasks/{approved_task_id}").json()["result"]
        self.assertEqual("test", approved_result["agentic_workflow"]["plan_version"], "the reviewed DAG must flow into the Task Worker result")
        duplicate = c.post(f"/api/agent/approvals/{approval_id}/decision", json={"decision":"approve"})
        self.assertEqual(409, duplicate.status_code)


    def test_agent_replay_suite_rejects_ungrounded_cases_and_skill_requires_cross_model_replay(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "replay-governance", "model_name": "Replay test"}).json()
        suite = c.post("/api/agent/evaluation/suites", json={
            "project_id": project["id"], "name": "kernel-regression", "task_category": "kernel_engineering"
        })
        self.assertEqual(201, suite.status_code, suite.text)
        suite_id = suite.json()["id"]
        invalid = c.post("/api/agent/evaluation/cases", json={
            "suite_id": suite_id, "case_key": "case-empty", "prompt": "Explain a safe kernel validation flow", "assertions": {}
        })
        self.assertEqual(400, invalid.status_code)
        case = c.post("/api/agent/evaluation/cases", json={
            "suite_id": suite_id, "case_key": "kernel-contract", "prompt": "Explain a safe kernel validation flow",
            "assertions": {"must_contain": ["correctness"]}, "weight": 2.0
        })
        self.assertEqual(201, case.status_code, case.text)
        duplicate = c.post("/api/agent/evaluation/cases", json={
            "suite_id": suite_id, "case_key": "kernel-contract", "prompt": "duplicate",
            "assertions": {"must_contain": ["correctness"]}
        })
        self.assertEqual(409, duplicate.status_code)

        endpoints = []
        for name in ("model-a", "model-b"):
            response = c.post("/api/agent/models", json={
                "project_id": project["id"], "name": name, "provider": "openai_compatible",
                "base_url": "http://localhost:9000/v1", "model": name, "task_types": ["kernel_engineering"]
            })
            self.assertEqual(200, response.status_code, response.text)
            endpoints.append(response.json()["id"])
        benchmark = c.post("/api/agent/evaluation/runs", json={"suite_id": suite_id, "endpoint_ids": [endpoints[0]]})
        self.assertEqual(202, benchmark.status_code, benchmark.text)
        self.assertEqual(1, benchmark.json()["snapshot"]["case_count"])
        # Cases added after enqueue do not leak into a previously queued benchmark.
        for key in ("kernel-contract-2", "kernel-contract-3"):
            added = c.post("/api/agent/evaluation/cases", json={
                "suite_id": suite_id, "case_key": key, "prompt": "Describe correctness and profiler checks",
                "assertions": {"must_contain": ["correctness"]}
            })
            self.assertEqual(201, added.status_code, added.text)
        frozen = c.get(f"/api/agent/evaluation/runs/{benchmark.json()['id']}")
        self.assertEqual(1, frozen.json()["snapshot"]["case_count"])
        self.assertEqual(3, len(c.get(f"/api/agent/evaluation/suites/{suite_id}/cases").json()["cases"]))
        skill = c.post("/api/agent/skills/candidates", json={
            "project_id": project["id"], "name": "kernel-validation-v1", "version": "0.1.0",
            "description": "A test-only skill candidate",
            "content": "Use correctness checks before accepting a kernel candidate. " * 3
        })
        self.assertEqual(201, skill.status_code, skill.text)
        candidate_id = skill.json()["id"]
        one_model = c.post(f"/api/agent/skills/candidates/{candidate_id}/verify?suite_id={suite_id}&endpoint_ids={endpoints[0]}")
        self.assertEqual(400, one_model.status_code)
        verify = c.post(f"/api/agent/skills/candidates/{candidate_id}/verify?suite_id={suite_id}&endpoint_ids={endpoints[0]},{endpoints[1]}")
        self.assertEqual(202, verify.status_code, verify.text)
        self.assertEqual("queued", verify.json()["status"])
        premature = c.post(f"/api/agent/skills/candidates/{candidate_id}/promote")
        self.assertEqual(409, premature.status_code)

    def test_hardware_job_api_verifies_ed25519_signature_with_public_key_only(self):
        import base64
        from unittest.mock import patch
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption
        from app.db import SessionLocal
        from app.models import HardwareExecutionJob
        from app.services.hardware_jobs import _worker_attest
        c = self.client
        project = c.post("/api/projects", json={"name": "hardware-attestation", "model_name": "Attested model"}).json()
        hardware = c.post("/api/hardware", json={
            "vendor": "NVIDIA", "name": "attest-gpu", "device_type": "GPU", "architecture": "sm-test",
            "sdk_name": "CUDA", "sdk_version": "cuda-test", "driver_version": "driver-test", "memory_gb": 24, "is_demo": False
        }).json()
        queued = c.post("/api/hardware/jobs", json={"project_id": project["id"], "hardware_id": hardware["id"],
            "operation": "compile_kernel", "request": {"source_code": "kernel"}}).json()
        private = Ed25519PrivateKey.generate()
        private_raw = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        public_raw = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        private_b64 = base64.b64encode(private_raw).decode()
        public_b64 = base64.b64encode(public_raw).decode()
        db = SessionLocal()
        try:
            row = db.get(HardwareExecutionJob, queued["job_id"])
            row.status = "completed"
            row.worker_id = "hardware-worker-test"
            result = {"status": "completed", "is_real_execution": True,
                      "hardware_fingerprint": {"vendor": "NVIDIA"}, "artifact_hash": "a" * 64}
            with patch.dict(os.environ, {
                "HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64": private_b64,
                "HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64": public_b64,
            }, clear=False):
                signed = _worker_attest(result, row)
            row.result_json = json.dumps(signed)
            db.commit()
        finally:
            db.close()
        with patch.dict(os.environ, {"HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64": public_b64}, clear=False):
            detail = c.get(f"/api/hardware/jobs/{queued['job_id']}")
        self.assertEqual(200, detail.status_code)
        self.assertTrue(detail.json()["trusted_attestation_valid"])
        self.assertEqual("Ed25519", detail.json()["result"]["worker_attestation"]["algorithm"])

    def test_registered_hardware_api_probe_never_promotes_device_state(self):
        c = self.client
        hardware = c.post("/api/hardware", json={
            "vendor": "NVIDIA", "name": "api-scope-test", "device_type": "GPU", "architecture": "test",
            "sdk_name": "CUDA", "sdk_version": "cuda-test", "driver_version": "driver-test", "memory_gb": 24, "is_demo": True
        })
        self.assertEqual(200, hardware.status_code, hardware.text)
        hardware_id = hardware.json()["id"]
        result = c.post(f"/api/hardware/{hardware_id}/probe")
        self.assertEqual(200, result.status_code, result.text)
        self.assertEqual("api_container_only", result.json()["probe_scope"])
        self.assertFalse(result.json()["hardware_state_updated"])
        after = next(x for x in c.get("/api/hardware").json() if x["id"] == hardware_id)
        self.assertTrue(after["is_demo"])
        self.assertNotEqual("online", after["status"])

    def test_strategy_experiment_has_conservative_activation_and_results(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "strategy-ab", "model_name": "AB test"}).json()
        first = c.post("/api/agent/strategy-experiments", json={
            "project_id": project["id"], "name": "kernel-strategy-a", "task_category": "kernel_engineering",
            "baseline_config": {"max_rounds": 6}, "candidate_config": {"max_rounds": 8}, "candidate_pct": 30
        })
        self.assertEqual(201, first.status_code, first.text)
        second = c.post("/api/agent/strategy-experiments", json={
            "project_id": project["id"], "name": "kernel-strategy-b", "task_category": "kernel_engineering",
            "baseline_config": {}, "candidate_config": {"max_rounds": 7}
        })
        self.assertEqual(201, second.status_code, second.text)
        activated = c.patch(f"/api/agent/strategy-experiments/{first.json()['id']}", json={"status": "active"})
        self.assertEqual(200, activated.status_code, activated.text)
        conflict = c.patch(f"/api/agent/strategy-experiments/{second.json()['id']}", json={"status": "active"})
        self.assertEqual(409, conflict.status_code)
        listing = c.get(f"/api/agent/strategy-experiments?project_id={project['id']}")
        self.assertEqual(200, listing.status_code)
        result = next(x for x in listing.json()["experiments"] if x["id"] == first.json()["id"])
        self.assertFalse(result["auto_promotion"])
        self.assertEqual("insufficient_sample", result["recommendation"])

    def test_hardware_queue_rejects_nested_shell_fields_and_accepts_structured_jobs(self):
        c = self.client
        project = c.post("/api/projects", json={"name": "hardware-queue-guard", "model_name": "Hardware test"}).json()
        hardware = c.post("/api/hardware", json={
            "vendor": "NVIDIA", "name": "test-gpu", "device_type": "GPU", "architecture": "test",
            "sdk_name": "CUDA", "sdk_version": "test", "driver_version": "test", "memory_gb": 24, "is_demo": True
        })
        self.assertEqual(200, hardware.status_code, hardware.text)
        hardware_id = hardware.json()["id"]
        nested_attack = c.post("/api/hardware/jobs", json={
            "project_id": project["id"], "hardware_id": hardware_id, "operation": "compile_kernel",
            "request": {"build": {"options": {"cmd": "rm -rf /"}}}
        })
        self.assertEqual(400, nested_attack.status_code)
        queued = c.post("/api/hardware/jobs", json={
            "project_id": project["id"], "hardware_id": hardware_id, "operation": "compile_kernel",
            "request": {"kernel_id": 12, "source_hash": "a" * 64, "build_profile": "release"}
        })
        self.assertEqual(202, queued.status_code, queued.text)
        self.assertEqual("queued", queued.json()["status"])
        detail = c.get(f"/api/hardware/jobs/{queued.json()['job_id']}")
        self.assertEqual(200, detail.status_code)
        self.assertFalse(detail.json()["trusted_attestation_valid"])
        probe = c.post("/api/hardware/jobs", json={
            "project_id": project["id"], "hardware_id": hardware_id, "operation": "probe_device", "request": {}
        })
        self.assertEqual(202, probe.status_code, probe.text)
        self.assertEqual("probe_device", probe.json()["operation"])



    def test_model_atom_engine_operator_catalog_and_evidence_graph(self):
        c = self.client
        overview = c.get("/api/model-intelligence/overview")
        self.assertEqual(200, overview.status_code, overview.text)
        self.assertGreaterEqual(overview.json()["atoms"], 12)
        self.assertEqual(8, overview.json()["engines"])
        self.assertGreater(overview.json()["relations"], 0)

        atoms = c.get("/api/model-intelligence/atoms")
        self.assertEqual(200, atoms.status_code, atoms.text)
        atom_rows = {row["key"]: row for row in atoms.json()["profiles"]}
        self.assertTrue({"mla", "csa", "hca", "csa2", "mhc", "ced", "dsa", "lightning_indexer",
                         "hierarchical_sparse_indexer", "swa_bounded_replay", "dspark_speculative_decoding",
                         "single_pass_mhc", "engram_memory"}.issubset(atom_rows))
        self.assertNotIn("ecd", atom_rows)
        self.assertTrue(all(row["sources"] for row in atom_rows.values()))
        self.assertEqual("residual_information_flow", atom_rows["mhc"]["category"])
        self.assertIn("not a KV cache mechanism", atom_rows["mhc"]["profile"]["state_contract"]["cache"])

        v4 = c.get("/api/model-intelligence/graph?model_id=deepseek-v4-pro")
        self.assertEqual(200, v4.status_code, v4.text)
        v4_atoms = {edge["target"].split(":", 1)[1] for edge in v4.json()["edges"]
                    if edge["source"] == "model:deepseek-v4-pro" and edge["relation"] == "uses_atom"}
        self.assertTrue({"csa", "hca", "mhc"}.issubset(v4_atoms))
        self.assertNotIn("mla", v4_atoms)

        engine = c.get("/api/model-intelligence/engines/vllm")
        self.assertEqual(200, engine.status_code, engine.text)
        self.assertEqual("not_probed", engine.json()["profile"]["install_status"])
        self.assertIn("paged_kv_cache", {x["key"] for x in engine.json()["operators"]})
        lmdeploy = c.get("/api/model-intelligence/engines/lmdeploy")
        self.assertEqual(200, lmdeploy.status_code, lmdeploy.text)
        self.assertIn("dynamic_split_fuse", {x["key"] for x in lmdeploy.json()["operators"]})
        llama = c.get("/api/model-intelligence/engines/llama_cpp")
        self.assertEqual(200, llama.status_code, llama.text)
        self.assertIn("gguf_quantization", {x["key"] for x in llama.json()["operators"]})
        tgi = c.get("/api/model-intelligence/engines/tgi")
        self.assertEqual("maintenance_mode", tgi.json()["profile"]["lifecycle_status"])
        self.assertEqual("no_local_measurements", tgi.json()["profile"]["benchmark_status"])
        operators = c.get("/api/model-intelligence/operators?engine=sglang")
        self.assertEqual(200, operators.status_code, operators.text)
        self.assertGreater(operators.json()["total"], 0)

        plan = c.post("/api/model-intelligence/plan", json={"model_id":"deepseek-v4-pro","backend_id":"nvidia"})
        self.assertEqual(200, plan.status_code, plan.text)
        self.assertEqual("candidate_ranking_only", plan.json()["decision"])
        self.assertTrue(all(item["performance_evidence"] == "none" for item in plan.json()["engines"]))

        tools = c.get("/api/agent/mcp/tools")
        self.assertEqual(200, tools.status_code)
        tool_names = {x["name"] for x in tools.json()["tools"]}
        self.assertTrue({"hforge_search_model_atoms", "hforge_get_model_atom_profile", "hforge_search_inference_engines",
                         "hforge_get_inference_engine_profile", "hforge_search_inference_operators",
                         "hforge_get_model_knowledge_graph", "hforge_analyze_model_engine_hardware_path",
                         "hforge_ingest_model_architecture_snapshot", "hforge_discover_and_ingest_model_architecture"}.issubset(tool_names))
        mcp_call = c.post("/api/agent/mcp/tools/call", json={"name":"hforge_get_model_atom_profile","arguments":{"atom_key":"csa"}})
        self.assertEqual(200, mcp_call.status_code, mcp_call.text)
        self.assertEqual("csa", mcp_call.json()["result"]["structuredContent"]["key"])

    def test_model_snapshot_ingest_is_pinned_idempotent_and_review_gated(self):
        c = self.client
        nonce = uuid.uuid4().hex[:10]
        revision = uuid.uuid4().hex
        unknown_layer = f"custom_sparse_unit_{nonce}"
        canonical_key = f"novel_sparse_unit_{nonce}"
        canonical_name = f"Novel Sparse Unit {nonce}"
        body = {
            "repository_id":"deepseek-ai/DeepSeek-V4-Pro", "revision":revision,
            "model_id":"deepseek-v4-pro", "model_name":"DeepSeek-V4 Pro",
            "model_config":{"model_type":"deepseek_v4","architectures":["DeepseekV4ForCausalLM"],
                            "num_hidden_layers":64,"num_attention_heads":128,"layer_types":["csa","hca",unknown_layer]},
        }
        first = c.post("/api/model-intelligence/snapshots/ingest", json=body)
        self.assertEqual(200, first.status_code, first.text)
        self.assertFalse(first.json()["duplicate"])
        self.assertTrue({"csa","hca","mhc"}.issubset(set(first.json()["matched_atoms"])))
        self.assertEqual([{"name":unknown_layer,"reason":"unknown_layer_type_requires_review"}], first.json()["candidate_atoms"])
        candidates = c.get("/api/model-intelligence/atoms?include_candidates=true")
        self.assertEqual(200, candidates.status_code, candidates.text)
        candidate_row = next(x for x in candidates.json()["profiles"] if x["name"] == unknown_layer and x["status"] == "candidate")
        self.assertGreaterEqual(c.get("/api/model-intelligence/overview").json()["pending_atoms"], 1)
        reviewed = c.post(f"/api/model-intelligence/atoms/{candidate_row['key']}/review", json={
            "decision":"approve", "canonical_key":canonical_key, "canonical_name":canonical_name,
            "category":"attention_sparse", "aliases":[canonical_name.lower()],
            "profile":{"summary":f"Verified sparse architecture unit {nonce} for this test fixture.",
                       "mechanism":f"A curated mechanism description {nonce} tied to the reviewed source revision.",
                       "inputs":["query"],"outputs":["sparse_result"]}
        })
        self.assertEqual(200, reviewed.status_code, reviewed.text)
        self.assertEqual("human_reviewed", reviewed.json().get("verification_status"), reviewed.json())
        self.assertEqual("active", c.get(f"/api/model-intelligence/atoms/{canonical_key}").json()["status"])

        # A future model using a spelling alias resolves to the reviewed atom, not a new candidate.
        alias_import = c.post("/api/model-intelligence/snapshots/ingest", json={
            "repository_id":f"org/second-model-{nonce}", "revision":uuid.uuid4().hex,
            "model_config":{"model_type":"custom_architecture", "layer_types":[canonical_name.replace(" ", "-")]}
        })
        self.assertEqual(200, alias_import.status_code, alias_import.text)
        self.assertIn(canonical_key, alias_import.json()["matched_atoms"])
        self.assertEqual([], alias_import.json()["candidate_atoms"])

        second = c.post("/api/model-intelligence/snapshots/ingest", json=body)
        self.assertEqual(200, second.status_code, second.text)
        self.assertTrue(second.json()["duplicate"])
        self.assertEqual(first.json()["snapshot_id"], second.json()["snapshot_id"])

        mutable = c.post("/api/model-intelligence/snapshots/ingest", json={**body,"revision":"main"})
        self.assertEqual(422, mutable.status_code)
        excluded = c.post("/api/model-intelligence/snapshots/ingest", json={**body,"repository_id":"zai-org/GLM-5.4"})
        self.assertEqual(422, excluded.status_code)
        excluded_name = c.post("/api/model-intelligence/snapshots/ingest", json={**body,"repository_id":"misc/model","model_name":"GLM-5.4"})
        self.assertEqual(422, excluded_name.status_code)

    def test_public_hub_discovery_fetches_only_pinned_config_and_persists_idempotently(self):
        from app.services import model_intelligence as mi
        revision = uuid.uuid4().hex
        config = {"model_type":"deepseek_v4", "architectures":["DeepseekV4ForCausalLM"],
                  "layer_types":["csa", "hca", "novel_sparse_layer"]}
        payload = json.dumps(config).encode("utf-8")
        class FakeResponse:
            headers = {"Content-Length":str(len(payload))}
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def geturl(self): return f"https://huggingface.co/org/new-model/resolve/{revision}/config.json"
            def read(self, limit): return payload[:limit]
        class FakeOpener:
            def open(self, request, timeout):
                self.request = request
                self.timeout = timeout
                return FakeResponse()
        fake_opener = FakeOpener()
        with patch.object(mi.urllib.request, "build_opener", return_value=fake_opener):
            body = {"repository_id":"org/new-model", "revision":revision,
                    "model_id":"new-model", "model_name":"New Model", "include_source_scan":False}
            first = self.client.post("/api/model-intelligence/snapshots/discover", json=body)
            self.assertEqual(200, first.status_code, first.text)
            self.assertFalse(first.json()["duplicate"])
            self.assertTrue(first.json()["discovery"]["config_fetched"])
            self.assertFalse(first.json()["discovery"]["remote_code_executed"])
            self.assertFalse(first.json()["discovery"]["weights_downloaded"])
            self.assertIn(f"/resolve/{revision}/config.json", fake_opener.request.full_url)
            self.assertEqual(15.0, fake_opener.timeout)
            second = self.client.post("/api/model-intelligence/snapshots/discover", json=body)
            self.assertEqual(200, second.status_code, second.text)
            self.assertTrue(second.json()["duplicate"])
            self.assertEqual(first.json()["snapshot_id"], second.json()["snapshot_id"])

        mutable = self.client.post("/api/model-intelligence/snapshots/discover", json={**body,"revision":"main"})
        self.assertEqual(422, mutable.status_code)

    def test_pinned_model_architecture_source_is_scanned_with_ast_only(self):
        from app.services import model_intelligence as mi
        revision = uuid.uuid4().hex
        config = {"model_type":"deepseek_v4", "architectures":["DeepseekV4ForCausalLM"]}
        config_bytes = json.dumps(config).encode("utf-8")
        tree = [{"type":"file", "path":"modeling_deepseek_v4.py", "size":320}]
        tree_bytes = json.dumps(tree).encode("utf-8")
        source = ("class DeepseekV4CompressedSparseAttention:\n    pass\n"
                  "class DeepseekV4HeavilyCompressedAttention:\n    pass\n"
                  "class FutureLongContextMemory:\n    pass\n"
                  "class DeepseekV4ForCausalLM:\n    pass\n").encode("utf-8")

        class FakeResponse:
            def __init__(self, body, url):
                self.body=body; self.url=url; self.headers={"Content-Length":str(len(body))}
            def __enter__(self): return self
            def __exit__(self, *_): return False
            def geturl(self): return self.url
            def read(self, limit): return self.body[:limit]
        class FakeOpener:
            def __init__(self): self.requests=[]
            def open(self, request, timeout):
                url=request.full_url; self.requests.append(url)
                if url.endswith("/config.json"):
                    return FakeResponse(config_bytes, f"https://huggingface.co/org/new-ast-model/resolve/{revision}/config.json")
                if "/tree/" in url:
                    return FakeResponse(tree_bytes, url)
                if url.endswith("/modeling_deepseek_v4.py"):
                    return FakeResponse(source, f"https://huggingface.co/org/new-ast-model/resolve/{revision}/modeling_deepseek_v4.py")
                raise AssertionError(f"Unexpected URL: {url}")
        fake = FakeOpener()
        intake = self.client.post("/api/model-intelligence/snapshots/ingest", json={
            "repository_id":"org/new-ast-model", "revision":revision, "model_id":"new-ast-model",
            "model_config":config, "source_url":f"https://huggingface.co/org/new-ast-model/resolve/{revision}/config.json"})
        self.assertEqual(200, intake.status_code, intake.text)
        with patch.object(mi.urllib.request, "build_opener", return_value=fake):
            response = self.client.post("/api/model-intelligence/snapshots/discover", json={
                "repository_id":"org/new-ast-model", "revision":revision,
                "model_id":"new-ast-model", "include_source_scan":True})
        self.assertEqual(200, response.status_code, response.text)
        result=response.json()
        self.assertTrue(result["duplicate"])
        self.assertIn("csa", result["matched_atoms"], result)
        self.assertIn("hca", result["matched_atoms"])
        self.assertEqual("scanned", result["source_scan"]["status"])
        self.assertFalse(result["source_scan"]["remote_code_executed"])
        self.assertFalse(result["source_scan"]["weights_downloaded"])
        self.assertIn("FutureLongContextMemory", [x["name"] for x in result["candidate_atoms"]])
        self.assertEqual(3, len(fake.requests))
        self.assertTrue(all(revision in url for url in fake.requests))

    def test_agent_kernel_registers_model_intelligence_tools(self):
        from app.db import SessionLocal
        from app.agent_kernel.tools import build_registry
        db = SessionLocal()
        try:
            registry = build_registry(db, session_id=9901, project_id=None)
            expected = {"search_model_atoms", "get_model_atom_profile", "search_inference_engines", "get_inference_engine_profile",
                        "search_inference_operators", "get_model_knowledge_graph", "analyze_model_engine_hardware_path",
                        "ingest_model_architecture_snapshot", "discover_and_ingest_model_architecture"}
            self.assertTrue(expected.issubset({tool.name for tool in registry.all()}))
            result = registry.get("get_model_atom_profile").handler({"atom_key":"mla"}, None)
            self.assertEqual("mla", result["key"])
            engine = registry.get("get_inference_engine_profile").handler({"engine_key":"sglang"}, None)
            self.assertEqual("sglang", engine["key"])
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
