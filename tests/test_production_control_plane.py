from __future__ import annotations
import base64
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.db import Base
from app.models import Project, Task, WorkflowDefinition, WorkflowNodeRun, WorkflowRun
from app.security import auth
from app.control_plane import plugin_registry
from app.control_plane.workflows import WorkflowValidationError, validate_workflow_spec
from app.control_plane.controller import create_run, reconcile_run, reconcile_definition_once


def make_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)(), engine


class TestProductionAuth:
    def test_role_matrix_and_dangerous_operations(self, monkeypatch):
        viewer = auth.Principal("viewer", "env:viewer", "v" * 12)
        operator = auth.Principal("operator", "env:operator", "o" * 12)
        admin = auth.Principal("admin", "env:admin", "a" * 12)
        assert auth.authorize(viewer, "GET", "/api/projects")
        assert auth.authorize(viewer, "POST", "/api/agent/mcp/tools/call")
        assert not auth.authorize(viewer, "POST", "/api/projects")
        assert not auth.authorize(viewer, "POST", "/api/agent/mcp/tools/execute")
        assert auth.authorize(operator, "POST", "/api/workflows")
        assert not auth.authorize(operator, "POST", "/api/workflow-runs/1/nodes/approval/approve")
        assert auth.authorize(admin, "POST", "/api/workflow-runs/1/nodes/approval/approve")
        assert not auth.authorize(operator, "DELETE", "/api/projects/1")
        assert auth.authorize(viewer, "OPTIONS", "/api/workflows")

    def test_random_token_minimum_and_distinctness(self, monkeypatch):
        for role in ("ADMIN", "OPERATOR", "VIEWER"):
            monkeypatch.setenv(f"HETEROFORGE_{role}_TOKEN", (role.lower() + "x") * 16)
        monkeypatch.setenv("HETEROFORGE_ENV", "production")
        monkeypatch.setenv("HETEROFORGE_AUTH_ENABLED", "true")
        mapping = auth._token_map()
        assert len(mapping) == 3
        monkeypatch.setenv("HETEROFORGE_VIEWER_TOKEN", os.getenv("HETEROFORGE_ADMIN_TOKEN", ""))
        with pytest.raises(RuntimeError, match="distinct"):
            auth._token_map()

    def test_production_auth_cannot_be_disabled_or_left_unconfigured(self, monkeypatch):
        for role in ("ADMIN", "OPERATOR", "VIEWER"):
            monkeypatch.delenv(f"HETEROFORGE_{role}_TOKEN", raising=False)
        monkeypatch.setenv("HETEROFORGE_ENV", "production")
        monkeypatch.setenv("HETEROFORGE_AUTH_ENABLED", "true")
        with pytest.raises(RuntimeError, match="no role tokens"):
            auth._token_map()
        monkeypatch.setenv("HETEROFORGE_AUTH_ENABLED", "false")
        with pytest.raises(RuntimeError, match="forbidden"):
            auth._token_map()

    def test_token_authentication_and_rate_limit(self, monkeypatch):
        token = "z" * 64
        digest = hashlib.sha256(token.encode()).hexdigest()
        monkeypatch.setattr(auth, "AUTH_ENABLED", True)
        monkeypatch.setattr(auth, "TOKENS", {digest: ("operator", "env:operator")})
        principal = auth.authenticate_header("Bearer " + token)
        assert principal and principal.role == "operator"
        assert auth.authenticate_header("Bearer bad") is None
        limiter = auth.ProcessRateLimiter(2)
        assert limiter.allow(principal.token_fingerprint)[0]
        assert limiter.allow(principal.token_fingerprint)[0]
        allowed, retry = limiter.allow(principal.token_fingerprint)
        assert not allowed and retry >= 1


class TestWorkflowControlPlane:
    def setup_method(self):
        self.db, self.engine = make_db()

    def teardown_method(self):
        self.db.close()
        self.engine.dispose()

    def test_dag_validation_rejects_cycle_and_untrusted_plugin(self):
        cyclic = {"nodes": [
            {"id": "a", "type": "approval", "depends_on": ["b"], "config": {}},
            {"id": "b", "type": "approval", "depends_on": ["a"], "config": {}},
        ]}
        with pytest.raises(WorkflowValidationError, match="cycle"):
            validate_workflow_spec(cyclic)
        with pytest.raises(WorkflowValidationError, match="unsupported node type"):
            validate_workflow_spec({"nodes": [{"id": "x", "type": "plugin:unsafe.run", "config": {}}]})

    def test_create_run_pins_workflow_generation_and_child_task_is_idempotent(self):
        project = Project(name="workflow-test", model_name="demo")
        self.db.add(project)
        self.db.flush()
        spec = validate_workflow_spec({"project_id": project.id, "nodes": [
            {"id": "adapt", "type": "task", "retry_limit": 0,
             "config": {"task_type": "adapt", "project_id": project.id, "title": "Adapt"}}
        ]})
        workflow = WorkflowDefinition(namespace="default", name="adapt-demo", project_id=project.id,
            spec_json=json.dumps(spec), generation=3, resource_version=5, desired_state="present")
        self.db.add(workflow)
        self.db.flush()
        run = create_run(self.db, workflow)
        self.db.commit()
        assert run.workflow_generation == 3
        run_id = run.id
        run = self.db.get(type(run), run_id)
        assert reconcile_run(self.db, run, {}) == "running"
        self.db.commit()
        state = self.db.query(WorkflowNodeRun).filter_by(workflow_run_id=run_id, node_id="adapt").one()
        first_child = state.child_task_id
        assert first_child is not None
        assert self.db.query(Task).filter_by(project_id=project.id).count() == 1
        # Reconcile while child task is queued; it must not create a second Task.
        assert reconcile_run(self.db, self.db.get(type(run), run_id), {}) == "running"
        self.db.commit()
        assert self.db.query(Task).filter_by(project_id=project.id).count() == 1
        child = self.db.get(Task, first_child)
        child.status = "completed"
        child.result_json = json.dumps({"verified": True})
        self.db.commit()
        assert reconcile_run(self.db, self.db.get(type(run), run_id), {}) == "succeeded"

    def test_approval_node_pauses_then_allows_next_task(self):
        project = Project(name="approval-test", model_name="demo")
        self.db.add(project)
        self.db.flush()
        spec = validate_workflow_spec({"project_id": project.id, "nodes": [
            {"id": "approve", "type": "approval", "config": {"message": "Go?"}},
            {"id": "adapt", "type": "task", "depends_on": ["approve"], "config": {
                "task_type": "adapt", "project_id": project.id, "title": "Adapt"}},
        ]})
        workflow = WorkflowDefinition(namespace="default", name="approval-demo", project_id=project.id,
            spec_json=json.dumps(spec), generation=1, desired_state="present")
        self.db.add(workflow)
        self.db.flush()
        run = create_run(self.db, workflow)
        self.db.commit()
        run_id = run.id
        assert reconcile_run(self.db, self.db.get(type(run), run_id), {}) == "waiting_approval"
        self.db.commit()
        approval = self.db.query(WorkflowNodeRun).filter_by(workflow_run_id=run_id, node_id="approve").one()
        assert approval.status == "waiting_approval"
        approval.status = "succeeded"
        run = self.db.get(type(run), run_id)
        run.status = "queued"
        self.db.commit()
        assert reconcile_run(self.db, run, {}) == "running"
        self.db.commit()
        next_node = self.db.query(WorkflowNodeRun).filter_by(workflow_run_id=run_id, node_id="adapt").one()
        assert next_node.child_task_id is not None

    def test_graceful_delete_waits_for_active_runs_without_hot_loop(self):
        workflow = WorkflowDefinition(namespace="default", name="delete-demo", spec_json=json.dumps({"nodes": [
            {"id": "approve", "type": "approval", "config": {}}
        ]}), generation=2, observed_generation=2, resource_version=4,
            desired_state="absent", status="reconciling")
        self.db.add(workflow)
        self.db.flush()
        run = WorkflowRun(workflow_id=workflow.id, workflow_generation=2, namespace="default",
            status="running", spec_snapshot_json=json.dumps({"spec": {"nodes": []}}), context_json="{}")
        self.db.add(run)
        self.db.commit()

        assert reconcile_definition_once(self.db, {}) is True
        self.db.commit()
        self.db.refresh(workflow)
        assert workflow.status == "deleting"
        assert workflow.observed_generation == workflow.generation
        assert any(x.get("type") == "Terminating" for x in json.loads(workflow.conditions_json))

        # No further reconcile work while the active Run exists: controller may sleep.
        assert reconcile_definition_once(self.db, {}) is False
        run.status = "succeeded"
        self.db.commit()
        assert reconcile_definition_once(self.db, {}) is True
        self.db.commit()
        self.db.refresh(workflow)
        assert workflow.status == "deleted"
        assert workflow.desired_state == "absent"

    def test_continue_independent_finishes_with_errors_instead_of_sticking_running(self):
        project = Project(name="partial-workflow", model_name="demo")
        self.db.add(project)
        self.db.flush()
        spec = validate_workflow_spec({"project_id": project.id, "on_failure": "continue_independent", "nodes": [
            {"id": "bad-plugin", "type": "plugin:demo.fail", "retry_limit": 0, "config": {}},
            {"id": "independent", "type": "task", "retry_limit": 0, "config": {
                "task_type": "adapt", "project_id": project.id, "title": "Independent task"}},
        ]}, allowed_plugin_steps={"demo.fail"})
        workflow = WorkflowDefinition(namespace="default", name="partial-demo", project_id=project.id,
            spec_json=json.dumps(spec), generation=1, observed_generation=1, status="active")
        self.db.add(workflow)
        self.db.flush()
        run = create_run(self.db, workflow)
        self.db.commit()
        run_id = run.id

        class FailingPlugin:
            def execute(self, payload):
                raise RuntimeError("deterministic plugin failure")

        plugins = {"demo.fail": FailingPlugin()}
        assert reconcile_run(self.db, self.db.get(WorkflowRun, run_id), plugins) == "running"
        self.db.commit()
        assert reconcile_run(self.db, self.db.get(WorkflowRun, run_id), plugins) == "running"
        self.db.commit()
        child_state = self.db.query(WorkflowNodeRun).filter_by(workflow_run_id=run_id, node_id="independent").one()
        child = self.db.get(Task, child_state.child_task_id)
        child.status = "completed"
        child.result_json = json.dumps({"ok": True})
        self.db.commit()

        status = reconcile_run(self.db, self.db.get(WorkflowRun, run_id), plugins)
        self.db.commit()
        run = self.db.get(WorkflowRun, run_id)
        assert status == "completed_with_errors"
        assert run.finished_at is not None
        assert "bad-plugin" in run.error


class TestSignedWorkflowPlugins:
    def _make_distribution(self, tmp_path, monkeypatch):
        private = Ed25519PrivateKey.generate()
        public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        encoded_public = base64.b64encode(public).decode()
        code = b"def create_plugin():\n    return object()\n"
        (tmp_path / "plugin.py").write_bytes(code)
        unsigned = {
            "schema_version": 1, "plugin_id": "demo_plugin", "version": "1.2.3",
            "entry_point": "demo_plugin", "api_version": "1",
            "step_types": ["demo_plugin.inspect"], "key_id": "test-key",
            "files": {"plugin.py": hashlib.sha256(code).hexdigest()},
        }
        signature = base64.b64encode(private.sign(plugin_registry._canonical(unsigned))).decode()
        (tmp_path / "heteroforge_plugin.json").write_text(
            json.dumps({**unsigned, "signature": signature}), encoding="utf-8")
        monkeypatch.setenv("HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS", json.dumps({"test-key": encoded_public}))

        class Dist:
            version = "1.2.3"
            files = [Path("heteroforge_plugin.json")]
            def locate_file(self, item):
                return tmp_path / str(item)

        class Entry:
            name = "demo_plugin"
            dist = Dist()

        return Entry(), private

    def test_signed_manifest_verified_before_plugin_import(self, tmp_path, monkeypatch):
        entry, _ = self._make_distribution(tmp_path, monkeypatch)
        manifest = plugin_registry.verify_distribution(entry)
        assert manifest["plugin_id"] == "demo_plugin"
        assert manifest["step_types"] == ["demo_plugin.inspect"]

    def test_plugin_code_tampering_is_rejected(self, tmp_path, monkeypatch):
        entry, _ = self._make_distribution(tmp_path, monkeypatch)
        (tmp_path / "plugin.py").write_text("# tampered", encoding="utf-8")
        with pytest.raises(plugin_registry.PluginTrustError, match="digest mismatch"):
            plugin_registry.verify_distribution(entry)

    def test_untrusted_manifest_signing_key_is_rejected(self, tmp_path, monkeypatch):
        entry, _ = self._make_distribution(tmp_path, monkeypatch)
        monkeypatch.setenv("HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS", "{}")
        with pytest.raises(plugin_registry.PluginTrustError, match="not trusted"):
            plugin_registry.verify_distribution(entry)
