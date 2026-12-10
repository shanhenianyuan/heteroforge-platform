from __future__ import annotations

import json
import os
from typing import Any

from .contracts import AgentBackendUnavailable, AgentTurnRequest


def _session_context(raw: str | None) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _resolve_model_route(db, session, user_message: str, *, required: bool) -> dict[str, Any]:
    from ..models import AgentModelEndpoint
    from ..agent_kernel.model_router import rank_model_endpoints

    candidates = rank_model_endpoints(db, session.project_id, user_message)
    if candidates:
        endpoint = db.get(AgentModelEndpoint, int(candidates[0]["id"]))
        if endpoint:
            api_key_env = str(endpoint.api_key_env or "").strip()
            if api_key_env and not os.getenv(api_key_env):
                raise AgentBackendUnavailable(
                    f"模型端点 {endpoint.name} 缺少密钥环境变量 {api_key_env}；Agent 未调用模型。"
                )
            return {
                "endpoint_id": endpoint.id,
                "project_id": endpoint.project_id,
                "name": endpoint.name,
                "provider": endpoint.provider or "openai_compatible",
                "base_url": endpoint.base_url,
                "model": endpoint.model,
                "api_key_env": api_key_env,
                "context_window": endpoint.context_window,
                "max_output_tokens": endpoint.max_output_tokens,
            }

    # A project-bound session must never escape to an unrelated global endpoint.
    if session.project_id:
        if required:
            raise AgentBackendUnavailable(
                f"项目 {session.project_id} 没有适用于本任务的活动模型端点；请先配置项目模型路由。"
            )
        return {}

    provider = os.getenv("HETEROFORGE_LLM_PROVIDER", "openai_compatible")
    base_url = os.getenv("HETEROFORGE_LLM_BASE_URL", "").strip()
    if not base_url and provider.lower() in {"openai_compatible", "openai"}:
        base_url = "https://api.openai.com/v1"
    if not base_url and provider.lower() in {"anthropic", "claude"}:
        base_url = "https://api.anthropic.com/v1"
    model = os.getenv("HETEROFORGE_LLM_MODEL", "").strip()
    key = os.getenv("HETEROFORGE_LLM_API_KEY", "")
    if not base_url or not model:
        if required:
            raise AgentBackendUnavailable(
                "未配置可用模型端点：请配置 HETEROFORGE_LLM_BASE_URL、HETEROFORGE_LLM_MODEL，"
                "或为项目添加 Agent Model Endpoint。DeepSeek Harness 不会静默回退到旧 Agent Kernel。"
            )
        return {}
    if not key and provider.lower() not in {"local", "ollama", "vllm_no_auth"}:
        if required:
            raise AgentBackendUnavailable("全局模型端点未配置 HETEROFORGE_LLM_API_KEY。")
        return {}
    return {
        "endpoint_id": None,
        "project_id": None,
        "name": "HeteroForge environment default",
        "provider": provider,
        "base_url": base_url,
        "model": model,
        "api_key_env": "HETEROFORGE_LLM_API_KEY" if key else "",
        "context_window": int(os.getenv("HETEROFORGE_LLM_CONTEXT_WINDOW", "32000")),
        "max_output_tokens": int(os.getenv("HETEROFORGE_LLM_MAX_OUTPUT_TOKENS", "8192")),
    }


def build_agent_turn_request(db, run, session, *, require_model_route: bool) -> AgentTurnRequest:
    """Build the immutable backend input; keep ORM/session ownership inside the server."""
    route = _resolve_model_route(db, session, run.user_message, required=require_model_route)
    workspace_path = ""
    source_hash = ""
    project = None
    if session.project_id:
        from ..models import Project
        project = db.get(Project, session.project_id)
        source_hash = str(getattr(project, "source_hash", "") or "") if project else ""
        if project and project.source_path and source_hash:
            try:
                from ..agent_kernel.workspace import ensure_workspace
                workspace_path = str(ensure_workspace(project))
            except Exception:
                # Backend can still work on a project with no source package; it
                # receives project context separately through the MCP capability.
                if require_model_route:
                    raise
    return AgentTurnRequest(
        run_id=int(run.id),
        session_id=int(session.id),
        project_id=int(session.project_id) if session.project_id is not None else None,
        user_message=str(run.user_message or ""),
        session_context=_session_context(session.context_json),
        model_route=route,
        workspace_path=workspace_path,
        source_hash=source_hash,
    )
