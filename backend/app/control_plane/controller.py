from __future__ import annotations

import json
import logging
import os
import socket
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import and_, or_, update
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import Task, WorkflowControllerState, WorkflowDefinition, WorkflowNodeRun, WorkflowRun
from .plugin_registry import discover_workflow_plugins
from .workflows import WorkflowValidationError, validate_workflow_spec

log = logging.getLogger("heteroforge.workflow-controller")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def json_load(value: str | None, default: Any):
    try:
        return json.loads(value) if value else default
    except (TypeError, json.JSONDecodeError):
        return default


def _worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def _append_condition(row: WorkflowDefinition, *, condition_type: str, status: str, reason: str, message: str):
    conditions = json_load(row.conditions_json, [])
    now = utc_now().isoformat()
    existing = next((x for x in conditions if x.get("type") == condition_type), None)
    item = {"type": condition_type, "status": status, "reason": reason, "message": message[:1000],
            "observed_generation": row.generation, "last_transition_time": now}
    if existing:
        # Preserve transition time if the condition has not materially changed.
        if (existing.get("status"), existing.get("reason"), existing.get("message")) == (status, reason, message[:1000]):
            item["last_transition_time"] = existing.get("last_transition_time", now)
        conditions[conditions.index(existing)] = item
    else:
        conditions.append(item)
    row.conditions_json = json.dumps(conditions[-30:], ensure_ascii=False)


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _task_output(task: Task) -> dict[str, Any]:
    return {"task_id": task.id, "status": task.status, "progress": task.progress,
            "stage": task.stage, "result": json_load(task.result_json, {}), "error": task.error}


def _resolve_project(spec: dict[str, Any], config: dict[str, Any]) -> int | None:
    return config.get("project_id", spec.get("project_id"))


def create_run(db: Session, workflow: WorkflowDefinition) -> WorkflowRun:
    spec = json_load(workflow.spec_json, {})
    snapshot = {"workflow_id": workflow.id, "workflow_generation": workflow.generation, "spec": spec}
    row = WorkflowRun(workflow_id=workflow.id, workflow_generation=workflow.generation,
                     namespace=workflow.namespace, status="queued",
                     spec_snapshot_json=json.dumps(snapshot, ensure_ascii=False), context_json="{}")
    db.add(row)
    db.flush()
    for node in spec.get("nodes", []):
        node_id = node["id"]
        db.add(WorkflowNodeRun(workflow_run_id=row.id, node_id=node_id, node_type=node["type"],
                               status="pending", idempotency_key=f"workflow-run:{row.id}:node:{node_id}"))
    db.flush()
    return row


def _deps_satisfied(db: Session, run_id: int, deps: list[str]) -> tuple[bool, bool]:
    if not deps:
        return True, False
    rows = {x.node_id: x.status for x in db.query(WorkflowNodeRun).filter(
        WorkflowNodeRun.workflow_run_id == run_id, WorkflowNodeRun.node_id.in_(deps)).all()}
    failed = any(rows.get(dep) in {"failed", "skipped", "cancelled"} for dep in deps)
    ready = all(rows.get(dep) == "succeeded" for dep in deps)
    return ready, failed


def _create_child_task(db: Session, workflow_run: WorkflowRun, spec: dict[str, Any], node: dict[str, Any], state: WorkflowNodeRun):
    config = node.get("config", {})
    project_id = _resolve_project(spec, config)
    hardware_id = config.get("hardware_id")
    inputs = config.get("inputs", {})
    # Child task creation and NodeRun linkage occur in the same DB transaction.
    task = Task(project_id=project_id, hardware_id=hardware_id, task_type=config["task_type"],
                title=config.get("title", node["id"]), status="queued", progress=0,
                stage="Queued by Workflow Controller", logs_json="[]",
                input_json=json.dumps({**inputs, "workflow_run_id": workflow_run.id,
                                       "workflow_node_id": node["id"],
                                       "workflow_idempotency_key": state.idempotency_key}, ensure_ascii=False),
                result_json="{}", checkpoint_json="{}")
    db.add(task)
    db.flush()
    state.child_task_id = task.id
    state.status = "running"
    state.attempts += 1
    state.error = ""
    state.lease_owner = _worker_id()
    state.lease_expires_at = utc_now() + timedelta(seconds=max(120, int(os.getenv("HETEROFORGE_WORKFLOW_NODE_LEASE_SECONDS", "900"))))
    state.updated_at = utc_now()


def reconcile_run(db: Session, run: WorkflowRun, plugins: dict[str, Any]) -> str:
    if run.status in {"succeeded", "failed", "cancelled", "completed_with_errors", "waiting_approval"}:
        return run.status
    snapshot = json_load(run.spec_snapshot_json, {})
    spec = snapshot.get("spec", {})
    nodes = spec.get("nodes", [])
    if not nodes:
        run.status = "failed"
        run.error = "workflow spec snapshot is empty"
        run.finished_at = utc_now()
        return run.status
    run.status = "running"
    run.heartbeat_at = utc_now()
    run.controller_owner = _worker_id()
    run.started_at = run.started_at or utc_now()
    context = json_load(run.context_json, {})
    on_failure = spec.get("on_failure", "stop")

    for node in nodes:
        state = db.query(WorkflowNodeRun).filter_by(workflow_run_id=run.id, node_id=node["id"]).with_for_update().one_or_none()
        if state is None:
            state = WorkflowNodeRun(workflow_run_id=run.id, node_id=node["id"], node_type=node["type"],
                                    status="pending", idempotency_key=f"workflow-run:{run.id}:node:{node['id']}")
            db.add(state)
            db.flush()
        if state.status == "succeeded":
            context[node["id"]] = json_load(state.output_json, {})
            continue
        if state.status in {"skipped", "cancelled"}:
            continue
        deps_ready, deps_failed = _deps_satisfied(db, run.id, node.get("depends_on", []))
        if deps_failed:
            if on_failure == "stop":
                state.status = "skipped"
                state.error = "dependency failed"
                continue
            state.status = "skipped"
            state.error = "dependency failed; continue_independent policy"
            continue
        if not deps_ready:
            continue

        if node["type"] == "approval":
            state.status = "waiting_approval"
            state.updated_at = utc_now()
            run.status = "waiting_approval"
            run.heartbeat_at = utc_now()
            db.flush()
            return run.status

        if node["type"] == "task":
            if state.status == "running" and state.child_task_id:
                child = db.get(Task, state.child_task_id)
                if child is None:
                    state.status = "pending"
                    state.error = "child task row missing; safe to recreate"
                    state.child_task_id = None
                elif child.status == "completed":
                    state.status = "succeeded"
                    state.output_json = json.dumps(_task_output(child), ensure_ascii=False)
                    state.updated_at = utc_now()
                    context[node["id"]] = json_load(state.output_json, {})
                    continue
                elif child.status in {"failed", "cancelled"}:
                    retries = int(node.get("retry_limit", 0))
                    if state.attempts <= retries:
                        state.status = "pending"
                        state.error = child.error or f"child task {child.status}"
                        state.child_task_id = None
                    else:
                        state.status = "failed"
                        state.error = child.error or f"child task {child.status}"
                        state.updated_at = utc_now()
                        if on_failure == "stop":
                            run.status = "failed"
                            run.error = f"node {node['id']} failed: {state.error}"
                            run.finished_at = utc_now()
                            return run.status
                        continue
                else:
                    # Running/queued child task remains owned by the task worker.
                    continue
            if state.status == "pending":
                _create_child_task(db, run, spec, node, state)
                run.heartbeat_at = utc_now()
                db.flush()
                return "running"

        elif node["type"].startswith("plugin:"):
            step_type = node["type"][7:]
            plugin = plugins.get(step_type)
            if plugin is None:
                state.status = "failed"
                state.error = f"trusted workflow plugin step is not installed: {step_type}"
                state.updated_at = utc_now()
                if on_failure == "stop":
                    run.status = "failed"
                    run.error = state.error
                    run.finished_at = utc_now()
                    return run.status
                continue
            if state.status == "running" and state.lease_expires_at and state.lease_expires_at > utc_now():
                continue
            if state.status == "running" and (not state.lease_expires_at or state.lease_expires_at <= utc_now()):
                state.status = "pending"  # at-least-once recovery; plugin must honor stable idempotency_key
            if state.status == "pending":
                # Persist claim before executing plugin. Plugin contract MUST honor idempotency_key.
                state.status = "running"
                state.attempts += 1
                state.lease_owner = _worker_id()
                state.lease_expires_at = utc_now() + timedelta(seconds=max(30, min(3600, int(node.get("timeout_seconds", 300)))))
                state.updated_at = utc_now()
                db.commit()
                try:
                    result = plugin.execute({"step_type": step_type, "config": node.get("config", {}),
                                             "workflow_run_id": run.id, "workflow_id": run.workflow_id,
                                             "node_id": node["id"], "idempotency_key": state.idempotency_key,
                                             "context": context})
                    if not isinstance(result, dict) or _json_size(result) > 64 * 1024:
                        raise ValueError("workflow plugin must return a JSON object <= 64 KiB")
                    state.status = "succeeded"
                    state.output_json = json.dumps(result, ensure_ascii=False)
                    state.error = ""
                    state.lease_expires_at = None
                    state.updated_at = utc_now()
                    context[node["id"]] = result
                    run.context_json = json.dumps(context, ensure_ascii=False)
                except Exception as exc:
                    state.status = "failed"
                    state.error = f"{type(exc).__name__}: {exc}"[:2000]
                    state.lease_expires_at = None
                    state.updated_at = utc_now()
                    retries = int(node.get("retry_limit", 0))
                    if state.attempts <= retries:
                        state.status = "pending"
                    elif on_failure == "stop":
                        run.status = "failed"
                        run.error = f"plugin node {node['id']} failed: {state.error}"
                        run.finished_at = utc_now()
                        return run.status
                run.heartbeat_at = utc_now()
                db.flush()
                return "running"

    db.flush()
    statuses = {x.node_id: x.status for x in db.query(WorkflowNodeRun).filter(WorkflowNodeRun.workflow_run_id == run.id).all()}
    terminal_states = {"succeeded", "failed", "skipped", "cancelled"}
    failed_nodes = [node_id for node_id, status in statuses.items() if status == "failed"]
    if all(statuses.get(node["id"]) == "succeeded" for node in nodes):
        run.status = "succeeded"
        run.result_json = json.dumps({"nodes": context, "workflow_generation": run.workflow_generation}, ensure_ascii=False)
        run.finished_at = utc_now()
    elif all(statuses.get(node["id"]) in terminal_states for node in nodes):
        if failed_nodes and on_failure == "continue_independent":
            run.status = "completed_with_errors"
            run.error = "completed independent branches; failed nodes: " + ", ".join(failed_nodes[:20])
            run.result_json = json.dumps({"nodes": context, "workflow_generation": run.workflow_generation,
                                          "failed_nodes": failed_nodes}, ensure_ascii=False)
        else:
            run.status = "failed"
            run.error = run.error or "workflow contains failed or skipped nodes"
        run.finished_at = utc_now()
    else:
        run.status = "running"
    run.context_json = json.dumps(context, ensure_ascii=False)
    run.heartbeat_at = utc_now()
    return run.status


def reconcile_definition_once(db: Session, plugins: dict[str, Any]) -> bool:
    """Reconcile one desired-state Workflow resource, Kubernetes-controller style."""
    active_run_exists = db.query(WorkflowRun.id).filter(
        WorkflowRun.workflow_id == WorkflowDefinition.id,
        WorkflowRun.status.in_(["queued", "running", "waiting_approval"]),
    ).exists()
    # A deleting resource with active Runs is intentionally not selected again.
    # It is revisited as soon as the final active Run becomes terminal; this avoids
    # a hot reconciliation loop while preserving Kubernetes-style finalizer behavior.
    row = db.query(WorkflowDefinition).filter(
        or_(
            WorkflowDefinition.observed_generation != WorkflowDefinition.generation,
            WorkflowDefinition.status == "reconciling",
            and_(WorkflowDefinition.status == "deleting", WorkflowDefinition.desired_state == "absent", ~active_run_exists),
        )
    ).order_by(WorkflowDefinition.updated_at.asc(), WorkflowDefinition.id.asc()).with_for_update(skip_locked=True).first()
    if row is None:
        return False
    old_status = row.status
    old_observed = row.observed_generation
    old_conditions = row.conditions_json
    if row.desired_state == "absent":
        active = db.query(WorkflowRun.id).filter(
            WorkflowRun.workflow_id == row.id,
            WorkflowRun.status.in_(["queued", "running", "waiting_approval"])
        ).first()
        if active:
            row.status = "deleting"
            row.observed_generation = row.generation
            _append_condition(row, condition_type="Terminating", status="True", reason="ActiveRuns",
                              message="Waiting for active workflow runs to reach a terminal state")
        else:
            row.status = "deleted"
            row.observed_generation = row.generation
            _append_condition(row, condition_type="Ready", status="False", reason="Deleted",
                              message="Workflow definition is tombstoned; historical runs are retained")
    else:
        try:
            validate_workflow_spec(json_load(row.spec_json, {}), allowed_plugin_steps=set(plugins))
            row.status = "active"
            row.observed_generation = row.generation
            _append_condition(row, condition_type="Ready", status="True", reason="Reconciled",
                              message=f"Workflow generation {row.generation} has been observed by controller")
        except WorkflowValidationError as exc:
            row.status = "degraded"
            row.observed_generation = row.generation
            _append_condition(row, condition_type="Ready", status="False", reason="InvalidSpec", message=str(exc))
    if (old_status, old_observed, old_conditions) != (row.status, row.observed_generation, row.conditions_json):
        row.resource_version += 1
        row.updated_at = utc_now()
    return True


def reconcile_once(plugins: dict[str, Any] | None = None) -> bool:
    plugins = plugins or {}
    db: Session = SessionLocal()
    worker_id = _worker_id()
    try:
        if reconcile_definition_once(db, plugins):
            db.commit()
            _heartbeat(db, worker_id, "ready", processed=True, failed=False)
            db.commit()
            return True
        cutoff = utc_now() - timedelta(seconds=max(0.2, float(os.getenv("HETEROFORGE_WORKFLOW_RECONCILE_GRACE_SECONDS", "0.8"))))
        candidate = db.query(WorkflowRun.id).filter(or_(
            WorkflowRun.status == "queued",
            and_(WorkflowRun.status == "running", or_(WorkflowRun.heartbeat_at.is_(None), WorkflowRun.heartbeat_at < cutoff))
        )).order_by(WorkflowRun.created_at.asc(), WorkflowRun.id.asc()).first()
        if not candidate:
            _heartbeat(db, worker_id, "idle", processed=False, failed=False)
            db.commit()
            return False
        run_id = candidate[0]
        claimed = db.execute(update(WorkflowRun).where(
            WorkflowRun.id == run_id,
            or_(WorkflowRun.status == "queued",
                and_(WorkflowRun.status == "running", or_(WorkflowRun.heartbeat_at.is_(None), WorkflowRun.heartbeat_at < cutoff)))
        ).values(status="running", controller_owner=worker_id, heartbeat_at=utc_now(), attempts=WorkflowRun.attempts + 1))
        if claimed.rowcount != 1:
            db.rollback()
            return False
        db.commit()
        run = db.get(WorkflowRun, run_id)
        try:
            reconcile_run(db, run, plugins)
            if run.status in {"succeeded", "failed", "cancelled"}:
                run.finished_at = run.finished_at or utc_now()
            db.commit()
            _heartbeat(db, worker_id, "ready", processed=True, failed=run.status == "failed")
            db.commit()
        except Exception as exc:
            db.rollback()
            run = db.get(WorkflowRun, run_id)
            if run:
                run.status = "failed"
                run.error = f"Controller reconcile failed: {type(exc).__name__}: {exc}"[:4000]
                run.finished_at = utc_now()
                run.heartbeat_at = utc_now()
                db.commit()
            _heartbeat(db, worker_id, "degraded", processed=True, failed=True)
            db.commit()
            log.exception("Workflow run %s reconciliation failed", run_id)
        return True
    finally:
        db.close()


def _heartbeat(db: Session, worker_id: str, status: str, *, processed: bool, failed: bool):
    row = db.query(WorkflowControllerState).filter_by(controller_name="workflow-controller").one_or_none()
    if row is None:
        row = WorkflowControllerState(controller_name="workflow-controller")
        db.add(row)
    row.instance_id = worker_id
    row.status = status
    row.heartbeat_at = utc_now()
    row.last_reconcile_at = utc_now() if processed else row.last_reconcile_at
    row.processed_total += int(processed)
    row.error_total += int(failed)
    row.details_json = json.dumps({"plugin_step_count": len(os.getenv("HETEROFORGE_TRUSTED_WORKFLOW_STEP_TYPES", "").split(",")) if os.getenv("HETEROFORGE_TRUSTED_WORKFLOW_STEP_TYPES") else 0}, ensure_ascii=False)


def run_controller_loop():
    logging_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(level=getattr(logging, logging_level, logging.INFO), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    plugins = discover_workflow_plugins()
    log.info("Workflow controller started; trusted plugin step types=%s", sorted({k for k in plugins}))
    poll = max(0.2, float(os.getenv("HETEROFORGE_WORKFLOW_CONTROLLER_POLL_SECONDS", "1.0")))
    idle_sleep = min(5.0, poll)
    while True:
        found = reconcile_once(plugins)
        if not found:
            time.sleep(idle_sleep)
