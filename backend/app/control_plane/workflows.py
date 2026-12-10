from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict, deque
from typing import Any

TASK_TYPES = {"adapt", "profile", "benchmark", "inference_tune", "quantize", "distill", "lighten", "kernel", "code_validate"}
NODE_TYPES = {"task", "approval"}
NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
NODE_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?$")
MAX_NODES = 50
MAX_SPEC_BYTES = 256 * 1024


class WorkflowValidationError(ValueError):
    pass


def _json_size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _reject_private_keys(value: Any, path: str = "config") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).startswith("_"):
                raise WorkflowValidationError(f"{path}.{key}: reserved keys are not allowed")
            _reject_private_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_private_keys(child, f"{path}[{index}]")


def validate_workflow_spec(spec: dict[str, Any], *, allowed_plugin_steps: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise WorkflowValidationError("spec must be an object")
    if _json_size(spec) > MAX_SPEC_BYTES:
        raise WorkflowValidationError(f"workflow spec exceeds {MAX_SPEC_BYTES} bytes")
    nodes = spec.get("nodes")
    if not isinstance(nodes, list) or not nodes or len(nodes) > MAX_NODES:
        raise WorkflowValidationError(f"spec.nodes must contain 1..{MAX_NODES} nodes")
    project_id = spec.get("project_id")
    if project_id is not None and (not isinstance(project_id, int) or project_id < 1):
        raise WorkflowValidationError("spec.project_id must be a positive integer")
    on_failure = spec.get("on_failure", "stop")
    if on_failure not in {"stop", "continue_independent"}:
        raise WorkflowValidationError("spec.on_failure must be stop or continue_independent")

    by_id: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise WorkflowValidationError("each workflow node must be an object")
        node_id = str(node.get("id", ""))
        if not NODE_ID_RE.fullmatch(node_id):
            raise WorkflowValidationError(f"invalid node id: {node_id!r}")
        if node_id in by_id:
            raise WorkflowValidationError(f"duplicate node id: {node_id}")
        node_type = str(node.get("type", ""))
        if node_type not in NODE_TYPES and not (node_type.startswith("plugin:") and node_type[7:] in (allowed_plugin_steps or set())):
            raise WorkflowValidationError(f"unsupported node type: {node_type}")
        deps = node.get("depends_on", [])
        if not isinstance(deps, list) or any(not isinstance(x, str) for x in deps) or len(set(deps)) != len(deps):
            raise WorkflowValidationError(f"node {node_id}: depends_on must be a unique string list")
        config = node.get("config", {})
        if not isinstance(config, dict):
            raise WorkflowValidationError(f"node {node_id}: config must be an object")
        _reject_private_keys(config, f"nodes.{node_id}.config")
        retry_limit = node.get("retry_limit", 0)
        if not isinstance(retry_limit, int) or retry_limit < 0 or retry_limit > 5:
            raise WorkflowValidationError(f"node {node_id}: retry_limit must be between 0 and 5")
        if node_type == "task":
            task_type = config.get("task_type")
            if task_type not in TASK_TYPES:
                raise WorkflowValidationError(f"node {node_id}: unsupported task_type")
            title = config.get("title", node_id)
            if not isinstance(title, str) or not title.strip() or len(title) > 240:
                raise WorkflowValidationError(f"node {node_id}: title must be 1..240 characters")
            inputs = config.get("inputs", {})
            if not isinstance(inputs, dict) or _json_size(inputs) > 64 * 1024:
                raise WorkflowValidationError(f"node {node_id}: inputs must be an object <= 64 KiB")
            if config.get("project_id") is not None and (not isinstance(config["project_id"], int) or config["project_id"] < 1):
                raise WorkflowValidationError(f"node {node_id}: project_id must be a positive integer")
            if config.get("hardware_id") is not None and (not isinstance(config["hardware_id"], int) or config["hardware_id"] < 1):
                raise WorkflowValidationError(f"node {node_id}: hardware_id must be a positive integer")
        elif node_type == "approval":
            message = config.get("message", "Approval required")
            if not isinstance(message, str) or not message.strip() or len(message) > 1000:
                raise WorkflowValidationError(f"node {node_id}: approval message must be 1..1000 characters")
        by_id[node_id] = {**node, "id": node_id, "type": node_type, "depends_on": deps, "config": config, "retry_limit": retry_limit}

    for node_id, node in by_id.items():
        for dep in node["depends_on"]:
            if dep not in by_id:
                raise WorkflowValidationError(f"node {node_id}: dependency {dep!r} does not exist")
            if dep == node_id:
                raise WorkflowValidationError(f"node {node_id}: cannot depend on itself")

    indegree = {node_id: len(node["depends_on"]) for node_id, node in by_id.items()}
    children: dict[str, list[str]] = defaultdict(list)
    for node_id, node in by_id.items():
        for dep in node["depends_on"]:
            children[dep].append(node_id)
    queue = deque(sorted(x for x, degree in indegree.items() if degree == 0))
    ordered = []
    while queue:
        current = queue.popleft()
        ordered.append(by_id[current])
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(ordered) != len(by_id):
        raise WorkflowValidationError("workflow graph contains a cycle")
    normalized = {"project_id": project_id, "on_failure": on_failure, "nodes": ordered}
    normalized["spec_sha256"] = hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return normalized


def allowed_plugin_step_ids() -> set[str]:
    import os
    return {item.strip() for item in os.getenv("HETEROFORGE_TRUSTED_WORKFLOW_STEP_TYPES", "").split(",") if item.strip()}
