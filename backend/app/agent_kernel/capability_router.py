from __future__ import annotations

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from ..db import get_db

from .atomic_capabilities import ATOMIC_DOMAINS, get_atomic_capability_registry
from .capability_matcher import match_capabilities
from .pipeline_composer import PIPELINES, compose_pipeline

router = APIRouter(prefix="/api/agent/capabilities", tags=["Atomic Capabilities"])


def _catalog():
    registry = get_atomic_capability_registry()
    registry.discover(load_code=False)
    return registry.catalog()


@router.get("/catalog")
def atomic_capability_catalog():
    """Metadata-only catalog. This API process never imports third-party plugin code."""
    registry = get_atomic_capability_registry()
    capabilities = registry.discover(load_code=False)
    return {
        "api_version": "heteroforge.io/v1", "plugin_group": "heteroforge.atomic_capabilities",
        "domains": ATOMIC_DOMAINS, "capabilities": capabilities,
        "rejected_plugins": registry.rejected(),
        "execution_policy": {"discovery": "signed_manifest_only", "code_loading": "dedicated_agent_worker_only",
                             "direct_agent_tools": "loaded_capabilities_only",
                             "compatibility": "declared_metadata_is_not_runtime_proof"},
    }


@router.post("/match")
def match_atomic_capabilities(body: dict):
    """Match capabilities against task, accelerator, framework and evidence context."""
    if not isinstance(body, dict):
        raise HTTPException(422, "request body must be an object")
    limit = body.get("limit", 10)
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 50:
        raise HTTPException(422, "limit must be an integer between 1 and 50")
    return match_capabilities(_catalog(), body, limit=limit)


@router.get("/pipelines")
def pipeline_catalog():
    return {"api_version": "heteroforge.io/v1", "pipelines": [
        {"id": key, "name": value["name"], "description": value["description"],
         "stages": [{"id": stage[0], "domain": stage[1], "action": stage[2], "required_evidence": stage[3]}
                    for stage in value["stages"]]}
        for key, value in PIPELINES.items()]}


@router.post("/pipelines/{pipeline_id}/compose")
def compose_atomic_pipeline(pipeline_id: str, body: dict, db: Session = Depends(get_db)):
    """Build a deterministic DAG composition from matching atomic capability implementations."""
    if not isinstance(body, dict):
        raise HTTPException(422, "request body must be an object")
    try:
        return compose_pipeline(pipeline_id, _catalog(), body, db=db)
    except ValueError as exc:
        raise HTTPException(404, str(exc))
