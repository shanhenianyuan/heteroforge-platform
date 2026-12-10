import json
import os
import sys
import tempfile
import unittest
import hashlib
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.db import Base
from app.models import Project, AgentSession, AgentModelEndpoint, AgentModelProbe
from app.agent_kernel.model_router import rank_model_endpoints, apply_human_quality_feedback, validate_endpoint_url, classify_task
from app.agent_kernel.skill_registry import discover_skills, load_skill
from app.agent_kernel.hooks import default_hook_bus, HookVeto
from app.agent_kernel.workspace import ensure_workspace, list_workspace_files, read_workspace_file, propose_file_change, apply_file_change, propose_file_change_batch, apply_file_change_batch
from app.adapters.contracts import validate_fingerprint, validate_benchmark_evidence, EvidenceContractError
from app.agent_kernel.workflow_planner import build_engineering_plan


class AgentDeepeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(cls.engine)
        cls.Session = sessionmaker(bind=cls.engine, autoflush=False, autocommit=False)

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hf-agent-deepening-")
        self.root = Path(self.tmp.name)
        self.uploads = self.root / "uploads"
        self.data = self.root / "data"
        self.uploads.mkdir()
        self.data.mkdir()
        self.db = self.Session()
        source = self.uploads / "p1" / "source"
        source.mkdir(parents=True)
        (source / "main.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        (source / ".env").write_text("TOP_SECRET=secret-value\n", encoding="utf-8")
        (source / "id_rsa").write_text("-----BEGIN PRIVATE KEY-----\nsecret\n", encoding="utf-8")
        (source / "weights.safetensors").write_bytes(b"fakeweights")
        (source / ".npmrc").write_text("//registry.example/:_authToken=secret-token\n", encoding="utf-8")
        (source / ".aws").mkdir()
        (source / ".aws" / "credentials").write_text("aws_access_key_id=secret\n", encoding="utf-8")
        (source / ".kube").mkdir()
        (source / ".kube" / "config").write_text("token: secret\n", encoding="utf-8")
        self.project = Project(name="test-project", model_name="test-model", source_path=str(source),
                               source_hash=hashlib.sha256(b"source-v1").hexdigest())
        self.db.add(self.project)
        self.db.flush()
        self.session = AgentSession(project_id=self.project.id, title="agent-test")
        self.db.add(self.session)
        self.db.commit()

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_skills_are_discovered_as_metadata_then_loaded_on_demand(self):
        cards = discover_skills("codex code engineering", 5)
        self.assertTrue(any(x["name"] == "codex_claude_code_engineering.md" for x in cards))
        self.assertTrue(all("content" not in x for x in cards))
        full = load_skill("codex_claude_code_engineering.md")
        self.assertIn("Diff", full["content"])
        self.assertEqual("progressive_disclosure", full["loading_strategy"])

    def test_hooks_fail_closed_for_unbounded_or_generic_execution(self):
        bus = default_hook_bus()
        with self.assertRaises(HookVeto):
            bus.emit("before_tool", {"tool": "run_shell", "arguments": {}})
        with self.assertRaises(HookVeto):
            bus.emit("before_tool", {"tool": "read_workspace_file", "arguments": {"payload": "x" * 33000}})

    def test_code_patch_tool_has_larger_but_still_bounded_hook_budget(self):
        bus = default_hook_bus()
        allowed = bus.emit("before_tool", {"tool": "propose_file_change_batch", "arguments": {"edits": [{"new_content": "x" * 40000}]}})
        self.assertEqual("allow", allowed[0]["decision"])
        with self.assertRaises(HookVeto):
            bus.emit("before_tool", {"tool": "propose_file_change_batch", "arguments": {"edits": [{"new_content": "x" * 2300000}]}})

    def test_model_router_prefers_verified_evidence_and_feedback_updates_quality(self):
        good = AgentModelEndpoint(project_id=self.project.id, name="verified", provider="openai_compatible",
            base_url="https://api.openai.com/v1", model="model-a", api_key_env="HETEROFORGE_MODEL_KEY_A",
            context_window=32000, task_types_json='["*"]', capabilities_json='{"code_generation":true}',
            verified_capabilities_json='{"code_generation":{"status":"passed"}}',
            stats_json='{"success_count":8,"failure_count":1,"quality_ema":0.9}')
        declared = AgentModelEndpoint(project_id=self.project.id, name="declared", provider="openai_compatible",
            base_url="https://api.openai.com/v1", model="model-b", api_key_env="HETEROFORGE_MODEL_KEY_B",
            context_window=32000, task_types_json='["*"]', capabilities_json='{"code_generation":true}',
            verified_capabilities_json='{}', stats_json='{"success_count":1,"failure_count":5,"quality_ema":0.3}')
        self.db.add_all([good, declared]); self.db.commit()
        ranked = rank_model_endpoints(self.db, self.project.id, "请修复代码并实现单测", estimated_tokens=2000)
        self.assertEqual("verified", ranked[0]["name"])
        self.assertNotIn("api_key", ranked[0])
        self.assertEqual("code_engineering", classify_task("请修复代码并实现单测"))
        before = json.loads(good.stats_json)["quality_ema"]
        apply_human_quality_feedback(self.db, good.id, 0.0, "correctness")
        self.db.commit()
        self.assertLess(json.loads(self.db.get(AgentModelEndpoint, good.id).stats_json)["quality_ema"], before)
        self.assertEqual("HETEROFORGE_MODEL_KEY_A", self.db.get(AgentModelEndpoint, good.id).api_key_env)

    def test_model_endpoint_url_blocks_private_hosts_and_allows_development_loopback(self):
        with self.assertRaises(ValueError):
            validate_endpoint_url("http://10.0.0.8:8000/v1", app_env="production", allowlist=[])
        self.assertEqual("http://127.0.0.1:9000/v1", validate_endpoint_url("http://127.0.0.1:9000/v1", app_env="development", allowlist=[]))
        self.assertEqual("https://models.example.com/v1", validate_endpoint_url("https://models.example.com/v1", app_env="production", allowlist=["models.example.com"]))
        with patch.dict(os.environ, {"HETEROFORGE_MODEL_ENDPOINT_ALLOWLIST": "api.openai.com,api.anthropic.com,api.deepseek.com"}):
            self.assertEqual("https://api.deepseek.com/v1", validate_endpoint_url("https://api.deepseek.com/v1", app_env="production"))

    def test_workspace_is_disposable_and_excludes_secret_and_weight_files(self):
        import app.agent_kernel.workspace as workspace
        with patch.object(workspace, "UPLOAD_DIR", self.uploads), patch.object(workspace, "DATA_DIR", self.data):
            root = ensure_workspace(self.project)
            self.assertTrue((root / "main.py").is_file())
            self.assertFalse((root / ".env").exists())
            self.assertFalse((root / "id_rsa").exists())
            self.assertFalse((root / "weights.safetensors").exists())
            self.assertFalse((root / ".npmrc").exists())
            self.assertFalse((root / ".aws" / "credentials").exists())
            self.assertFalse((root / ".kube" / "config").exists())
            with self.assertRaises(ValueError):
                read_workspace_file(self.project, ".kube/config")
            listing = list_workspace_files(self.project)
            self.assertTrue(any(x["path"] == "main.py" for x in listing["files"]))
            content = read_workspace_file(self.project, "main.py")
            self.assertIn("return a + b", content["content"])
            with self.assertRaises(ValueError):
                read_workspace_file(self.project, "../.env")
            self.assertIn("TOP_SECRET", (Path(self.project.source_path) / ".env").read_text())

    def test_file_change_requires_approval_and_changes_only_disposable_workspace(self):
        import app.agent_kernel.workspace as workspace
        with patch.object(workspace, "UPLOAD_DIR", self.uploads), patch.object(workspace, "DATA_DIR", self.data):
            original = Path(self.project.source_path) / "main.py"
            before = original.read_text(encoding="utf-8")
            root = ensure_workspace(self.project)
            current = (root / "main.py").read_text(encoding="utf-8")
            digest = hashlib.sha256(current.encode()).hexdigest()
            proposed = propose_file_change(self.db, self.project, self.session.id, None, "main.py",
                "def add(a, b):\n    return a + b + 1\n", digest)
            self.assertEqual("pending_approval", proposed["status"])
            self.assertEqual(before, original.read_text(encoding="utf-8"))
            self.assertEqual(current, (root / "main.py").read_text(encoding="utf-8"))
            applied = apply_file_change(self.db, proposed["change_id"])
            self.db.commit()
            self.assertEqual("applied", applied["status"])
            self.assertNotEqual(before, (root / "main.py").read_text(encoding="utf-8"))
            self.assertEqual(before, original.read_text(encoding="utf-8"))

    def test_multi_file_code_change_batch_applies_after_single_atomic_approval(self):
        import app.agent_kernel.workspace as workspace
        source = Path(self.project.source_path)
        (source / "utils.py").write_text("def sub(a, b):\n    return a - b\n", encoding="utf-8")
        with patch.object(workspace, "UPLOAD_DIR", self.uploads), patch.object(workspace, "DATA_DIR", self.data):
            root = ensure_workspace(self.project)
            edits = []
            for filename, new_content in [
                ("main.py", "def add(a, b):\n    return a + b + 1\n"),
                ("utils.py", "def sub(a, b):\n    return a - b - 1\n"),
            ]:
                current = (root / filename).read_text(encoding="utf-8")
                edits.append({"file_path": filename, "new_content": new_content,
                              "expected_sha256": hashlib.sha256(current.encode()).hexdigest()})
            proposal = propose_file_change_batch(self.db, self.project, self.session.id, None, edits)
            self.assertEqual(2, proposal["file_count"])
            self.assertEqual("pending_approval", proposal["status"])
            result = apply_file_change_batch(self.db, proposal["change_ids"])
            self.db.commit()
            self.assertEqual("applied", result["status"])
            self.assertEqual(2, result["file_count"])
            self.assertIn("+ 1", (root / "main.py").read_text(encoding="utf-8"))
            self.assertIn("- 1", (root / "utils.py").read_text(encoding="utf-8"))
            self.assertNotIn("+ 1", (source / "main.py").read_text(encoding="utf-8"))

    def test_multi_file_batch_conflict_aborts_before_any_file_is_changed(self):
        import app.agent_kernel.workspace as workspace
        source = Path(self.project.source_path)
        (source / "utils.py").write_text("def sub(a, b):\n    return a - b\n", encoding="utf-8")
        with patch.object(workspace, "UPLOAD_DIR", self.uploads), patch.object(workspace, "DATA_DIR", self.data):
            root = ensure_workspace(self.project)
            edits = []
            for filename in ("main.py", "utils.py"):
                current = (root / filename).read_text(encoding="utf-8")
                edits.append({"file_path": filename, "new_content": current + "# approved\n",
                              "expected_sha256": hashlib.sha256(current.encode()).hexdigest()})
            proposal = propose_file_change_batch(self.db, self.project, self.session.id, None, edits)
            (root / "utils.py").write_text("# concurrent edit\n", encoding="utf-8")
            first_before = (root / "main.py").read_text(encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "workspace_conflict"):
                apply_file_change_batch(self.db, proposal["change_ids"])
            self.assertEqual(first_before, (root / "main.py").read_text(encoding="utf-8"))

    def test_workspace_rejects_stale_hash_and_path_escape(self):
        import app.agent_kernel.workspace as workspace
        with patch.object(workspace, "UPLOAD_DIR", self.uploads), patch.object(workspace, "DATA_DIR", self.data):
            ensure_workspace(self.project)
            with self.assertRaises(ValueError):
                propose_file_change(self.db, self.project, self.session.id, None, "main.py", "print('bad')", "0" * 64)
            with self.assertRaises(ValueError):
                propose_file_change(self.db, self.project, self.session.id, None, "../escape.py", "print('bad')", "")

    def test_disabled_sandbox_never_falls_back_to_local_code_execution(self):
        from app.services.sandbox_executor import run_validation
        with patch.dict(os.environ, {"HETEROFORGE_CODE_SANDBOX_ENABLED": "false"}):
            result = run_validation(self.project, "python_ast")
        self.assertEqual("sandbox_disabled", result["status"])
        self.assertFalse(result["is_real_execution"])

    def test_vendor_execution_evidence_requires_complete_fingerprint_and_repetitions(self):
        fingerprint = {"vendor":"NVIDIA", "device_sku":"H100", "driver_version":"550", "runtime_version":"12.4",
            "compiler_version":"nvcc-12.4", "sdk_version":"CUDA-12.4", "framework_version":"torch-2.5"}
        self.assertEqual("H100", validate_fingerprint(fingerprint)["device_sku"])
        evidence = {"is_real_measurement":True, "hardware_fingerprint":fingerprint, "repetitions":5,
            "metrics":{"latency_p50_us":15.0,"throughput_items_s":1200},
            "raw_artifact_hash":"a"*64,"workload_hash":"b"*64}
        self.assertIs(validate_benchmark_evidence(evidence), evidence)
        evidence["repetitions"] = 1
        with self.assertRaises(EvidenceContractError):
            validate_benchmark_evidence(evidence)

    def test_kernel_dag_parallelizes_discovery_but_gates_compile_correctness_and_measurement(self):
        plan = build_engineering_plan("kernel", vendor="nvidia", project={"id":1,"name":"p"})
        steps = {x["id"]:x for x in plan["steps"]}
        self.assertEqual([], steps["semantic_contract"]["depends_on"])
        self.assertEqual([], steps["target_fingerprint"]["depends_on"])
        self.assertEqual({"library_reuse","bottleneck"}, set(steps["implementation_select"]["depends_on"]))
        self.assertEqual(["codegen"], steps["compile"]["depends_on"])
        self.assertEqual(["compile"], steps["correctness"]["depends_on"])
        self.assertEqual(["correctness","profile"], steps["benchmark"]["depends_on"])
        self.assertTrue(plan["execution_contract"]["source_and_artifact_hashes_required"])

    def test_model_probe_is_queued_and_only_worker_resolves_secret(self):
        endpoint = AgentModelEndpoint(project_id=self.project.id, name="probe-target", provider="openai_compatible",
            base_url="https://api.openai.com/v1", model="probe-model", api_key_env="HETEROFORGE_MODEL_KEY_TEST",
            context_window=4096, task_types_json='["*"]', capabilities_json="{}", verified_capabilities_json="{}", stats_json="{}")
        self.db.add(endpoint); self.db.commit(); self.db.refresh(endpoint)
        job = AgentModelProbe(project_id=self.project.id, endpoint_id=endpoint.id, status="queued")
        self.db.add(job); self.db.commit(); self.db.refresh(job)
        from app.agent_kernel import queue
        with patch.object(queue, "SessionLocal", self.Session), patch.dict(os.environ, {"HETEROFORGE_MODEL_KEY_TEST":"worker-secret"}), \
             patch("app.agent_kernel.runtime._llm_single", return_value=({"content":"HETEROFORGE_PROBE_OK"}, "probe-model")):
            probe_id = queue.claim_next_model_probe()
            self.assertEqual(job.id, probe_id)
            queue.process_model_probe(probe_id)
        self.db.expire_all()
        persisted = self.db.get(AgentModelProbe, job.id)
        self.assertEqual("completed", persisted.status)
        endpoint = self.db.get(AgentModelEndpoint, endpoint.id)
        self.assertIn('"status": "passed"', endpoint.verified_capabilities_json)
        self.assertNotIn("worker-secret", endpoint.api_key_env)


if __name__ == "__main__":
    unittest.main()
