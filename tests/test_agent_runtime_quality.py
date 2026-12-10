"""Memory, context, loop, observability and hardware-aware lightening regression tests."""
import json
import time
import unittest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.db import Base
from backend.app.models import AgentMemory, AgentRun, AgentSession, Project, Task
from backend.app.agent_kernel.memory import create_memory, recall_memories, decide_memory, forget_memory, record_episode, consolidate_episodes
from backend.app.agent_kernel.context_manager import compress_history
from backend.app.agent_kernel.loop_controller import LoopGuard
from backend.app.agent_kernel.redaction import redact_text, redact_payload
from backend.app.services.model_lightening import build_lightening_plan, select_pareto_candidates
from backend.app.agent_kernel.observability import start_span, end_span, observability_overview


class AgentRuntimeQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(cls.engine)
        cls.Session = sessionmaker(bind=cls.engine, autoflush=False, autocommit=False)

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        self.db = self.Session()
        self.project = Project(name="memory-test", model_name="Qwen-Test")
        self.db.add(self.project)
        self.db.flush()
        self.session = AgentSession(project_id=self.project.id, title="memory-session")
        self.db.add(self.session)
        self.db.flush()
        self.run = AgentRun(session_id=self.session.id, user_message="test run", status="completed")
        self.db.add(self.run)
        self.db.commit()
        self.db.refresh(self.project); self.db.refresh(self.session); self.db.refresh(self.run)

    def tearDown(self):
        self.db.close()

    def test_candidate_memory_requires_review_and_versioning_is_safe(self):
        first = create_memory(self.db, scope="project", scope_id=self.project.id, project_id=self.project.id,
            session_id=self.session.id, memory_type="semantic", key="runtime.version",
            content="项目当前使用 MXMACA 3.10.1，需要保持驱动和 Runtime 版本匹配。", status="candidate")
        self.db.commit()
        self.assertEqual([], recall_memories(self.db, "MXMACA Runtime version", session_id=self.session.id, project_id=self.project.id))
        decide_memory(self.db, first.id, "approve", "verified by admin")
        self.db.commit()
        recalled = recall_memories(self.db, "MXMACA Runtime version", session_id=self.session.id, project_id=self.project.id)
        self.assertTrue(recalled)
        self.assertEqual(first.id, recalled[0]["id"])
        second = create_memory(self.db, scope="project", scope_id=self.project.id, project_id=self.project.id,
            session_id=self.session.id, memory_type="semantic", key="runtime.version",
            content="项目当前使用 MXMACA 3.11.0，需要保持驱动和 Runtime 版本匹配。", status="candidate")
        self.db.commit()
        self.assertEqual("active", self.db.get(AgentMemory, first.id).status)
        decide_memory(self.db, second.id, "approve")
        self.db.commit()
        self.assertEqual("superseded", self.db.get(AgentMemory, first.id).status)
        self.assertEqual("active", self.db.get(AgentMemory, second.id).status)

    def test_working_memory_is_session_scoped_rolling_and_expires(self):
        from datetime import datetime, timedelta, timezone
        from backend.app.agent_kernel.memory import record_working_memory
        first = record_working_memory(self.db, self.session.id, self.run.id, "先检查 MXMACA Runtime 版本", self.project.id, ttl_hours=12)
        self.db.commit()
        second = record_working_memory(self.db, self.session.id, self.run.id, "再检查模型算子覆盖", self.project.id, ttl_hours=12)
        self.db.commit()
        self.assertEqual("superseded", self.db.get(AgentMemory, first.id).status)
        self.assertEqual("active", self.db.get(AgentMemory, second.id).status)
        self.assertTrue(recall_memories(self.db, "模型算子覆盖", session_id=self.session.id, project_id=self.project.id))
        second.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        self.db.commit()
        recalled = recall_memories(self.db, "模型算子覆盖", session_id=self.session.id, project_id=self.project.id)
        self.assertFalse(any(x["id"] == second.id for x in recalled))

    def test_workspace_memory_is_recalled_within_project_but_not_promoted_automatically(self):
        row = create_memory(self.db, scope="workspace", scope_id=1, project_id=None, session_id=None,
            memory_type="procedural", key="release.gates", content="所有模型轻量化候选必须通过正确性、质量和目标 Runtime 回归门禁。", status="active")
        self.db.commit()
        recalled = recall_memories(self.db, "模型轻量化正确性 Runtime 门禁", session_id=self.session.id, project_id=self.project.id)
        self.assertTrue(any(x["id"] == row.id for x in recalled))

    def test_episode_redacts_credentials_and_consolidates_repeated_tool_experience(self):
        for index in range(3):
            run = AgentRun(session_id=self.session.id, user_message=f"synthetic run {index}", status="completed")
            self.db.add(run); self.db.flush()
            row = record_episode(self.db, self.session.id, run.id, f"适配任务 {index}",
                "通过：完成了项目分析与性能计划。token=hf_123456789012345678901234",
                [{"tool": "search_vendor_knowledge", "result": {"status": "ok"}},
                 {"tool": "plan_engineering_workflow", "result": {"status": "ok"}}], "mock-provider")
        self.db.commit()
        self.assertNotIn("hf_123456789012345678901234", row.content)
        result = consolidate_episodes(self.db, project_id=self.project.id)
        self.db.commit()
        self.assertEqual(1, result["created"])
        candidate = self.db.get(AgentMemory, result["memory_id"])
        self.assertEqual("candidate", candidate.status)
        self.assertEqual("procedural", candidate.memory_type)

    def test_forget_soft_deletes_and_excludes_memory_from_recall(self):
        row = create_memory(self.db, scope="project", scope_id=self.project.id, project_id=self.project.id,
            session_id=self.session.id, memory_type="semantic", key="forget.me", content="该记忆需要被安全地移出后续 Agent 检索。", status="active")
        self.db.commit()
        forget_memory(self.db, row.id); self.db.commit()
        self.assertEqual("forgotten", self.db.get(AgentMemory, row.id).status)
        self.assertEqual([], recall_memories(self.db, "安全检索", session_id=self.session.id, project_id=self.project.id))

    def test_context_compression_preserves_latest_turn_and_raw_history(self):
        history = [{"role": "system", "content": "system rules"}]
        for i in range(12):
            history.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"第 {i} 次研发目标。CUDA API 错误定位证据：{i}. " + ("重要日志与验证事实。" * 100)})
        raw = json.dumps(history, ensure_ascii=False)
        compact, meta = compress_history(history, max_tokens=700, recent_messages=3)
        self.assertIsNotNone(meta)
        self.assertEqual(raw, json.dumps(history, ensure_ascii=False), "compression must not mutate archived input history")
        self.assertLess(meta["compressed_tokens"], meta["original_tokens"])
        self.assertIn("第 11 次研发目标", compact[-1]["content"])
        self.assertIn("CUDA API 错误定位证据", compact[0]["content"])

    def test_loop_guard_persists_phase_budget_and_stops_repeat_calls(self):
        guard = LoopGuard(5, 10, 300, repeat_limit=3)
        guard.set_phase("plan")
        self.assertTrue(guard.before_tool("read_file", {"path": "x"})[0])
        self.assertTrue(guard.before_tool("read_file", {"path": "x"})[0])
        self.assertFalse(guard.before_tool("read_file", {"path": "x"})[0])
        time.sleep(0.02)
        state = guard.snapshot()
        resumed = LoopGuard(5, 10, 300, repeat_limit=3)
        resumed.restore(state)
        self.assertEqual("plan", resumed.phase)
        self.assertEqual(2, resumed.calls)
        self.assertGreaterEqual(resumed.snapshot()["elapsed_seconds"], 0.02)

    def test_hardware_aware_lightening_profiles_do_not_overclaim_vendor_support(self):
        nvidia = build_lightening_plan({"methods": ["quantization", "pruning", "distillation"]}, "NVIDIA", None, None)
        self.assertIn("NVIDIA Model Optimizer", nvidia["backend_profile"]["backend"])
        self.assertIn("distillation", nvidia["selected_methods"])
        ascend = build_lightening_plan({"methods": ["quantization"]}, "Ascend", None, None)
        self.assertIn("msModelSlim", ascend["backend_profile"]["backend"])
        muxi = build_lightening_plan({"methods": ["quantization"]}, "沐曦", None, None)
        self.assertIn("not yet supplied", muxi["backend_profile"]["backend"])
        self.assertTrue(any("未据此推断" in x for x in muxi["support_caveats"]))
        self.assertFalse(nvidia["is_real_execution"])

    def test_pareto_selector_requires_real_device_fingerprinted_quality_gated_measurements(self):
        fingerprint = {"vendor":"NVIDIA","sku":"A100","driver":"550.54","runtime":"CUDA 12.4","engine":"vLLM x.y"}
        candidates = [
            {"candidate_id":"fast", "is_real_measurement":True, "hardware_fingerprint":fingerprint,
             "metrics":{"task_accuracy":0.986,"perplexity_regression":0.01,"throughput_tokens_per_sec":1200,"ttft_p99_ms":90,"peak_memory_gb":45}},
            {"candidate_id":"low-latency", "is_real_measurement":True, "hardware_fingerprint":fingerprint,
             "metrics":{"task_accuracy":0.985,"perplexity_regression":0.02,"throughput_tokens_per_sec":1100,"ttft_p99_ms":70,"peak_memory_gb":40}},
            {"candidate_id":"dominated", "is_real_measurement":True, "hardware_fingerprint":fingerprint,
             "metrics":{"task_accuracy":0.985,"perplexity_regression":0.02,"throughput_tokens_per_sec":1000,"ttft_p99_ms":100,"peak_memory_gb":50}},
            {"candidate_id":"quality-failed", "is_real_measurement":True, "hardware_fingerprint":fingerprint,
             "metrics":{"task_accuracy":0.90,"perplexity_regression":0.02,"throughput_tokens_per_sec":2000,"ttft_p99_ms":40,"peak_memory_gb":20}},
            {"candidate_id":"simulated", "is_real_measurement":False, "hardware_fingerprint":fingerprint,
             "metrics":{"task_accuracy":0.99,"perplexity_regression":0.01,"throughput_tokens_per_sec":3000,"ttft_p99_ms":30,"peak_memory_gb":10}},
        ]
        result = select_pareto_candidates(candidates, objective_metrics=["throughput_tokens_per_sec","ttft_p99_ms","peak_memory_gb"])
        self.assertEqual("frontier_ready", result["status"])
        self.assertEqual({"fast","low-latency"}, {x["candidate_id"] for x in result["frontier"]})
        self.assertIn("dominated", result["dominated"])
        rejected = {x["candidate_id"]:x["reason"] for x in result["rejected"]}
        self.assertEqual("task_accuracy_below_quality_floor", rejected["quality-failed"])
        self.assertEqual("real_device_measurement_required", rejected["simulated"])

    def test_pareto_selector_rejects_missing_objective_measurements(self):
        candidate = {"candidate_id":"incomplete", "is_real_measurement":True, "hardware_fingerprint":{"sku":"test"},
            "metrics":{"task_accuracy":0.99,"perplexity_regression":0.01,"throughput_tokens_per_sec":100}}
        result = select_pareto_candidates([candidate], objective_metrics=["throughput_tokens_per_sec","ttft_p99_ms"])
        self.assertEqual("no_eligible_candidates", result["status"])
        self.assertIn("missing_objective_metric:ttft_p99_ms", result["rejected"][0]["reason"])

    def test_task_runner_never_trusts_client_supplied_lightening_measurements(self):
        from backend.app.services.task_runner import build_result
        task = Task(project_id=self.project.id, task_type="lighten", title="untrusted metrics",
                    input_json=json.dumps({"methods":["quantization"], "candidate_measurements":[
                        {"candidate_id":"forged", "is_real_measurement":True, "hardware_fingerprint":{"sku":"imaginary"},
                         "metrics":{"task_accuracy":1.0,"perplexity_regression":0.0,"ttft_p99_ms":1,"tpot_p99_ms":1,"peak_memory_gb":1}}
                    ]}))
        self.db.add(task); self.db.flush()
        result = build_result("lighten", task, json.loads(task.input_json), self.db)
        self.assertEqual("awaiting_trusted_adapter_measurements", result["candidate_selection"]["status"])
        self.assertFalse(result["execution_adapter"]["capabilities"]["model_lightening"])

    def test_vendor_adapter_does_not_claim_unimplemented_model_lightening(self):
        from backend.app.adapters.vendor import VendorAdapter
        from backend.app.adapters.errors import AdapterCapabilityUnavailable
        adapter = VendorAdapter("沐曦 MACA")
        manifest = adapter.manifest()
        self.assertFalse(manifest["capabilities"]["model_lightening"])
        with self.assertRaises(AdapterCapabilityUnavailable):
            adapter.quantize_model({"model":"test"})
        with self.assertRaises(AdapterCapabilityUnavailable):
            adapter.prune_model({"model":"test"})
        with self.assertRaises(AdapterCapabilityUnavailable):
            adapter.distill_model({"model":"test"})

    def test_redaction_covers_known_tokens_and_sensitive_fields(self):
        value = redact_payload({"api_key": "not-to-leak", "note": "Authorization: Bearer abcdefghijklmnop"})
        self.assertEqual("[REDACTED]", value["api_key"])
        self.assertNotIn("abcdefghijklmnop", value["note"])
        self.assertNotIn("hf_123456789012345678901234", redact_text("HF_TOKEN=hf_123456789012345678901234"))

    def test_expired_memory_transitions_out_of_active_lifecycle(self):
        from datetime import datetime, timedelta, timezone
        row = create_memory(self.db, scope="session", scope_id=self.session.id, project_id=self.project.id,
            session_id=self.session.id, memory_type="working", key="expiry.test", content="短期上下文需要按 TTL 自动过期。",
            status="active", expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
        self.db.commit()
        recall_memories(self.db, "短期上下文 TTL", session_id=self.session.id, project_id=self.project.id)
        self.db.commit()
        self.assertEqual("expired", self.db.get(AgentMemory, row.id).status)

    def test_reflection_memory_candidates_require_exact_source_quotes(self):
        from backend.app.agent_kernel.runtime import extract_evidence_backed_memory_candidates
        events = [
            {"tool":"search_vendor_knowledge", "result":{"capability":"MXMACA compiler docs"}},
            {"tool":"get_project_context", "result":{"sdk":"MXMACA 3.1"}},
        ]
        valid = {"memories":[{"memory_type":"semantic", "key":"mxmaca.compiler", "content":"MXMACA 编译工具链版本必须与项目环境清单绑定。",
            "evidence":[{"tool":"search_vendor_knowledge", "quote":"MXMACA compiler docs"}]}]}
        candidates = extract_evidence_backed_memory_candidates(json.dumps(valid, ensure_ascii=False), events)
        self.assertEqual(1, len(candidates))
        invalid = {"memories":[{"memory_type":"semantic", "key":"invented.fact", "content":"这个事实没有来源证据支持。",
            "evidence":[{"tool":"search_vendor_knowledge", "quote":"官方确认所有型号都支持"}]}]}
        self.assertEqual([], extract_evidence_backed_memory_candidates(json.dumps(invalid, ensure_ascii=False), events))

    def test_procedural_reflection_requires_two_distinct_tools(self):
        from backend.app.agent_kernel.runtime import extract_evidence_backed_memory_candidates
        events = [{"tool":"tool_a", "result":{"evidence":"build passed"}}]
        payload = {"memories":[{"memory_type":"procedural", "key":"build.method", "content":"先检查依赖再执行编译构建。",
            "evidence":[{"tool":"tool_a", "quote":"build passed"}]}]}
        self.assertEqual([], extract_evidence_backed_memory_candidates(json.dumps(payload), events))

    def test_context_compaction_carries_forward_previous_summary(self):
        first_history = [{"role":"system","content":"system"}] + [
            {"role":"user" if i % 2 == 0 else "assistant", "content":f"历史阶段{i}：CUDA API 版本错误与验证记录。" + ("详细证据。" * 90)}
            for i in range(10)
        ]
        compact1, meta1 = compress_history(first_history, max_tokens=600, recent_messages=3)
        compact2, meta2 = compress_history(compact1 + [{"role":"user","content":"追加目标：确认当前版本兼容性。"}], max_tokens=500, recent_messages=3)
        self.assertIsNotNone(meta1); self.assertIsNotNone(meta2)
        self.assertIn("CUDA API", compact2[0]["content"])
        self.assertIn("追加目标", compact2[-1]["content"])

    def test_span_duration_handles_sqlite_naive_datetimes_and_overview(self):
        span_id = start_span(self.db, self.session.id, self.run.id, "test.model", "model", input_summary="safe input")
        end_span(self.db, span_id, "ok", "safe output", tokens_input=10, tokens_output=4, export=False)
        overview = observability_overview(self.db, 24)
        self.assertGreaterEqual(overview["execution"]["model_calls"], 1)
        self.assertGreaterEqual(overview["execution"]["input_tokens_estimated"], 10)


if __name__ == "__main__":
    unittest.main()
