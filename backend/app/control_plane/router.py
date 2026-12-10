from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import desc, update
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import (Project, Task, WorkflowControllerState, WorkflowDefinition,
                      WorkflowNodeRun, WorkflowRun)
from .controller import create_run, json_load, utc_now
from .workflows import WorkflowValidationError, allowed_plugin_step_ids, validate_workflow_spec

router = APIRouter(prefix="/api", tags=["Declarative Control Plane"])


class WorkflowCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
    namespace: str = Field(default="default", min_length=1, max_length=96)
    display_name: str = Field(default="", max_length=240)
    project_id: int | None = Field(default=None, ge=1)
    spec: dict[str, Any]
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)


class WorkflowUpdate(BaseModel):
    expected_resource_version: int = Field(ge=1)
    display_name: str | None = Field(default=None, max_length=240)
    spec: dict[str, Any] | None = None
    labels: dict[str, str] | None = None
    annotations: dict[str, str] | None = None


class WorkflowApproval(BaseModel):
    note: str = Field(default="", max_length=2000)


def _workflow_out(row: WorkflowDefinition) -> dict[str, Any]:
    return {"id": row.id, "name": row.name, "namespace": row.namespace, "display_name": row.display_name,
            "project_id": row.project_id, "generation": row.generation, "resource_version": row.resource_version,
            "desired_state": row.desired_state, "status": row.status, "observed_generation": row.observed_generation,
            "spec": json_load(row.spec_json, {}), "conditions": json_load(row.conditions_json, []),
            "labels": json_load(row.labels_json, {}), "annotations": json_load(row.annotations_json, {}),
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None}


def _node_out(row: WorkflowNodeRun) -> dict[str, Any]:
    return {"id": row.node_id, "type": row.node_type, "status": row.status, "attempts": row.attempts,
            "child_task_id": row.child_task_id, "output": json_load(row.output_json, {}),
            "error": row.error, "idempotency_key": row.idempotency_key,
            "lease_owner": row.lease_owner, "lease_expires_at": row.lease_expires_at.isoformat() if row.lease_expires_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None}


def _run_out(db: Session, row: WorkflowRun) -> dict[str, Any]:
    nodes = db.query(WorkflowNodeRun).filter_by(workflow_run_id=row.id).order_by(WorkflowNodeRun.id.asc()).all()
    return {"id": row.id, "workflow_id": row.workflow_id, "workflow_generation": row.workflow_generation,
            "namespace": row.namespace, "status": row.status, "spec_snapshot": json_load(row.spec_snapshot_json, {}),
            "context": json_load(row.context_json, {}), "result": json_load(row.result_json, {}),
            "error": row.error, "controller_owner": row.controller_owner, "heartbeat_at": row.heartbeat_at.isoformat() if row.heartbeat_at else None,
            "attempts": row.attempts, "nodes": [_node_out(x) for x in nodes],
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "started_at": row.started_at.isoformat() if row.started_at else None,
            "finished_at": row.finished_at.isoformat() if row.finished_at else None}


@router.get("/workflows/catalog")
def workflow_catalog():
    return {"api_version": "heteroforge.io/v1alpha1", "builtin_step_types": [
        {"type": "task", "description": "Create and await a platform Task", "side_effects": "task_queue"},
        {"type": "approval", "description": "Pause workflow for human approval", "side_effects": "none"}],
        "plugin_step_types": sorted(allowed_plugin_step_ids()),
        "semantics": {"execution": "at_least_once", "plugin_idempotency_required": True,
                      "spec_immutable_per_run": True, "optimistic_concurrency": True}}


@router.get("/workflows")
def list_workflows(namespace: str = Query(default="default", max_length=96),
                   project_id: int | None = Query(default=None, ge=1),
                   limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)):
    q = db.query(WorkflowDefinition).filter(WorkflowDefinition.namespace == namespace)
    if project_id is not None:
        q = q.filter(WorkflowDefinition.project_id == project_id)
    rows = q.order_by(desc(WorkflowDefinition.updated_at)).limit(limit).all()
    return {"items": [_workflow_out(x) for x in rows]}


@router.post("/workflows", status_code=201)
def create_workflow(body: WorkflowCreate, db: Session = Depends(get_db)):
    if body.project_id and not db.get(Project, body.project_id):
        raise HTTPException(404, "Project not found")
    try:
        spec = validate_workflow_spec(body.spec, allowed_plugin_steps=allowed_plugin_step_ids())
    except WorkflowValidationError as exc:
        raise HTTPException(422, str(exc))
    if body.project_id and spec.get("project_id") not in (None, body.project_id):
        raise HTTPException(422, "spec.project_id must match workflow project_id")
    if db.query(WorkflowDefinition).filter_by(namespace=body.namespace, name=body.name).first():
        raise HTTPException(409, "Workflow name already exists in namespace")
    row = WorkflowDefinition(namespace=body.namespace, name=body.name, display_name=body.display_name,
        project_id=body.project_id, spec_json=json.dumps(spec, ensure_ascii=False), generation=1,
        resource_version=1, observed_generation=0, status="reconciling",
        labels_json=json.dumps(body.labels, ensure_ascii=False), annotations_json=json.dumps(body.annotations, ensure_ascii=False))
    db.add(row)
    db.commit()
    db.refresh(row)
    return _workflow_out(row)


@router.get("/workflows/{workflow_id}")
def get_workflow(workflow_id: int, db: Session = Depends(get_db)):
    row = db.get(WorkflowDefinition, workflow_id)
    if not row:
        raise HTTPException(404, "Workflow not found")
    return _workflow_out(row)


@router.patch("/workflows/{workflow_id}")
def update_workflow(workflow_id: int, body: WorkflowUpdate, db: Session = Depends(get_db)):
    row = db.get(WorkflowDefinition, workflow_id)
    if not row:
        raise HTTPException(404, "Workflow not found")
    if row.desired_state != "present" or row.status in {"deleting", "deleted"}:
        raise HTTPException(409, "Workflow is terminating or deleted and cannot be modified")
    if row.resource_version != body.expected_resource_version:
        raise HTTPException(409, detail={"message": "resourceVersion conflict", "current_resource_version": row.resource_version})
    values: dict[str, Any] = {"resource_version": WorkflowDefinition.resource_version + 1, "updated_at": utc_now()}
    if body.display_name is not None:
        values["display_name"] = body.display_name
    if body.labels is not None:
        values["labels_json"] = json.dumps(body.labels, ensure_ascii=False)
    if body.annotations is not None:
        values["annotations_json"] = json.dumps(body.annotations, ensure_ascii=False)
    if body.spec is not None:
        try:
            spec = validate_workflow_spec(body.spec, allowed_plugin_steps=allowed_plugin_step_ids())
        except WorkflowValidationError as exc:
            raise HTTPException(422, str(exc))
        if row.project_id and spec.get("project_id") not in (None, row.project_id):
            raise HTTPException(422, "spec.project_id must match workflow project_id")
        values["spec_json"] = json.dumps(spec, ensure_ascii=False)
        values["generation"] = WorkflowDefinition.generation + 1
        values["status"] = "reconciling"
    changed = db.execute(update(WorkflowDefinition).where(
        WorkflowDefinition.id == workflow_id,
        WorkflowDefinition.resource_version == body.expected_resource_version
    ).values(**values))
    if changed.rowcount != 1:
        db.rollback()
        raise HTTPException(409, "Workflow was concurrently updated")
    db.commit()
    row = db.get(WorkflowDefinition, workflow_id)
    return _workflow_out(row)


@router.delete("/workflows/{workflow_id}", status_code=202)
def delete_workflow(workflow_id: int, db: Session = Depends(get_db)):
    row = db.get(WorkflowDefinition, workflow_id)
    if not row:
        raise HTTPException(404, "Workflow not found")
    if row.desired_state == "absent" or row.status in {"deleting", "deleted"}:
        return {"id": row.id, "status": row.status, "message": "Workflow deletion is already requested"}
    # Deletion is graceful: block new Runs immediately, retain current Runs and let
    # the controller finalize the tombstone after active Runs become terminal.
    row.desired_state = "absent"
    row.status = "reconciling"
    row.resource_version += 1
    row.updated_at = utc_now()
    db.commit()
    return {"id": row.id, "status": row.status, "message": "Workflow marked absent; historical runs are retained"}


@router.post("/workflows/{workflow_id}/runs", status_code=202)
def submit_workflow_run(workflow_id: int, db: Session = Depends(get_db)):
    workflow = db.get(WorkflowDefinition, workflow_id)
    if not workflow or workflow.desired_state != "present":
        raise HTTPException(404, "Active workflow not found")
    if workflow.status != "active" or workflow.observed_generation != workflow.generation:
        raise HTTPException(409, "Workflow has not been reconciled to its desired generation yet")
    try:
        snapshot = validate_workflow_spec(json_load(workflow.spec_json, {}), allowed_plugin_steps=allowed_plugin_step_ids())
    except WorkflowValidationError as exc:
        raise HTTPException(409, f"Stored workflow spec is invalid: {exc}")
    # Re-normalize only if validation has not changed the persisted definition.
    if json.dumps(snapshot, sort_keys=True, ensure_ascii=False) != json.dumps(json_load(workflow.spec_json, {}), sort_keys=True, ensure_ascii=False):
        # spec_sha256 is a calculated field, so store validated snapshot per run without mutating the definition.
        pass
    row = create_run(db, workflow)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "workflow_id": row.workflow_id, "workflow_generation": row.workflow_generation,
            "status": row.status, "created_at": row.created_at.isoformat()}


@router.get("/workflow-runs")
def list_workflow_runs(workflow_id: int | None = Query(default=None, ge=1),
                       status: str | None = Query(default=None, max_length=24),
                       limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)):
    q = db.query(WorkflowRun)
    if workflow_id is not None: q = q.filter(WorkflowRun.workflow_id == workflow_id)
    if status: q = q.filter(WorkflowRun.status == status)
    rows = q.order_by(desc(WorkflowRun.created_at)).limit(limit).all()
    return {"items": [_run_out(db, x) for x in rows]}


@router.get("/workflow-runs/{run_id}")
def get_workflow_run(run_id: int, db: Session = Depends(get_db)):
    row = db.get(WorkflowRun, run_id)
    if not row:
        raise HTTPException(404, "Workflow run not found")
    return _run_out(db, row)


@router.post("/workflow-runs/{run_id}/nodes/{node_id}/approve")
def approve_workflow_node(run_id: int, node_id: str, body: WorkflowApproval, db: Session = Depends(get_db)):
    run = db.get(WorkflowRun, run_id)
    if not run:
        raise HTTPException(404, "Workflow run not found")
    if run.status != "waiting_approval":
        raise HTTPException(409, "Workflow run is not waiting for approval")
    node = db.query(WorkflowNodeRun).filter_by(workflow_run_id=run_id, node_id=node_id).one_or_none()
    if not node or node.node_type != "approval" or node.status != "waiting_approval":
        raise HTTPException(404, "Approval node not found or already decided")
    node.status = "succeeded"
    node.output_json = json.dumps({"approved": True, "note": body.note, "decided_at": utc_now().isoformat()}, ensure_ascii=False)
    node.updated_at = utc_now()
    node.lease_expires_at = None
    run.status = "queued"
    run.heartbeat_at = None
    run.error = ""
    db.commit()
    return {"run_id": run_id, "node_id": node_id, "status": "approved", "workflow_status": run.status}


@router.post("/workflow-runs/{run_id}/cancel")
def cancel_workflow_run(run_id: int, db: Session = Depends(get_db)):
    run = db.get(WorkflowRun, run_id)
    if not run:
        raise HTTPException(404, "Workflow run not found")
    if run.status in {"succeeded", "failed", "cancelled", "completed_with_errors"}:
        raise HTTPException(409, "Workflow run is already terminal")
    nodes = db.query(WorkflowNodeRun).filter_by(workflow_run_id=run_id).all()
    for node in nodes:
        if node.child_task_id:
            task = db.get(Task, node.child_task_id)
            if task and task.status in {"queued", "running"}:
                task.status = "cancelled"
                task.error = "Cancelled by parent workflow"
                task.finished_at = utc_now()
        if node.status not in {"succeeded", "failed", "skipped"}:
            node.status = "cancelled"
            node.updated_at = utc_now()
    run.status = "cancelled"
    run.finished_at = utc_now()
    run.heartbeat_at = utc_now()
    db.commit()
    return {"id": run.id, "status": run.status}


@router.get("/workflow-controller/status")
def workflow_controller_status(db: Session = Depends(get_db)):
    row = db.query(WorkflowControllerState).filter_by(controller_name="workflow-controller").one_or_none()
    if not row:
        return {"status": "not_started", "heartbeat_at": None, "processed_total": 0, "error_total": 0}
    now = utc_now()
    heartbeat = row.heartbeat_at
    if heartbeat and heartbeat.tzinfo is None:
        heartbeat = heartbeat.replace(tzinfo=timezone.utc)
    is_stale = not heartbeat or (now - heartbeat).total_seconds() > max(15, int(__import__("os").getenv("HETEROFORGE_WORKFLOW_CONTROLLER_STALE_SECONDS", "30")))
    return {"status": "stale" if is_stale else row.status, "instance_id": row.instance_id,
            "heartbeat_at": row.heartbeat_at.isoformat() if row.heartbeat_at else None,
            "last_reconcile_at": row.last_reconcile_at.isoformat() if row.last_reconcile_at else None,
            "processed_total": row.processed_total, "error_total": row.error_total,
            "details": json_load(row.details_json, {})}
