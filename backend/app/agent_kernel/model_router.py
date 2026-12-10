"""Evidence-aware, project-scoped model routing for the HeteroForge Agent Server and pluggable Agent backends.

The router deliberately does not infer intelligence from model names. It combines
explicit task support, verified probe records, human run feedback and operational
reliability. Secrets are resolved from worker environment variables and never stored
in the database.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlsplit
from typing import Any


TASK_CAPABILITY = {
    "code_engineering": "code_generation",
    "kernel_engineering": "code_generation",
    "model_lightening": "technical_reasoning",
    "hardware_analysis": "technical_reasoning",
    "inference_optimization": "technical_reasoning",
    "general": "general_reasoning",
}


def classify_task(text: str) -> str:
    value = (text or "").lower()
    groups = [
        ("kernel_engineering", ("kernel", "算子", "triton", "cuda", "ascendc", "mxmaca", "编译")),
        ("code_engineering", ("代码", "重构", "bug", "patch", "diff", "实现", "开发", "pytest", "单测")),
        ("model_lightening", ("量化", "剪枝", "蒸馏", "轻量化", "modelopt", "msmodelslim")),
        ("inference_optimization", ("推理", "ttft", "tpot", "吞吐", "vllm", "sglang", "kv cache")),
        ("hardware_analysis", ("gpu", "nvidia", "沐曦", "昇腾", "硬件", "驱动", "runtime", "profiler")),
    ]
    for task, keywords in groups:
        if any(k in value for k in keywords):
            return task
    return "general"


def validate_endpoint_url(base_url: str, *, allowlist: list[str] | None = None, app_env: str | None = None) -> str:
    value = (base_url or "").strip().rstrip("/")
    parts = urlsplit(value)
    if parts.scheme not in {"https", "http"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("模型端点必须是无凭据的 HTTP(S) URL")
    if parts.query or parts.fragment:
        raise ValueError("模型端点 URL 不允许携带 query 或 fragment")
    host = parts.hostname.lower().rstrip(".")
    environment = (app_env or os.getenv("HETEROFORGE_ENV", "development")).lower()
    allowed = {x.strip().lower().rstrip(".") for x in (allowlist if allowlist is not None else os.getenv("HETEROFORGE_MODEL_ENDPOINT_ALLOWLIST", "api.openai.com,api.anthropic.com,api.deepseek.com").split(",")) if x.strip()}
    local_dev = environment in {"development", "dev", "test"} and host in {"localhost", "127.0.0.1", "::1"}
    try:
        ip = ipaddress.ip_address(host)
        is_private = ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        is_private = host.endswith((".local", ".internal", ".lan"))
    if is_private and not local_dev and host not in allowed:
        raise ValueError("私网/本地域名模型端点必须显式加入 HETEROFORGE_MODEL_ENDPOINT_ALLOWLIST")
    if not local_dev and host not in allowed:
        raise ValueError("模型端点主机不在 HETEROFORGE_MODEL_ENDPOINT_ALLOWLIST 白名单中")
    if parts.scheme == "http" and not local_dev:
        raise ValueError("非本地模型端点必须使用 HTTPS")
    return value


def validate_secret_env_name(name: str | None) -> str:
    value = (name or "").strip()
    if not value:
        return ""
    if not re.fullmatch(r"HETEROFORGE_MODEL_KEY_[A-Z0-9_]{2,80}", value):
        raise ValueError("密钥环境变量名必须符合 HETEROFORGE_MODEL_KEY_* 命名规范")
    return value


def _json(value: str | None, fallback: Any):
    try:
        obj = json.loads(value or "")
        return obj if isinstance(obj, type(fallback)) else fallback
    except Exception:
        return fallback


def rank_model_endpoints(db, project_id: int | None, task_text: str, estimated_tokens: int = 0) -> list[dict[str, Any]]:
    """Return ranked, secret-free endpoint descriptors for one task."""
    from ..models import AgentModelEndpoint

    category = classify_task(task_text)
    query = db.query(AgentModelEndpoint).filter(AgentModelEndpoint.status == "active")
    rows = query.filter(AgentModelEndpoint.project_id == project_id).order_by(AgentModelEndpoint.priority.desc(), AgentModelEndpoint.id.asc()).all() if project_id else []
    candidates = []
    required = TASK_CAPABILITY.get(category, "general_reasoning")
    for row in rows:
        task_types = _json(row.task_types_json, [])
        if task_types and category not in task_types and "*" not in task_types:
            continue
        if int(row.context_window or 0) and estimated_tokens > int(row.context_window * 0.92):
            continue
        verified = _json(row.verified_capabilities_json, {})
        capabilities = _json(row.capabilities_json, {})
        evidence = verified.get(required) if isinstance(verified, dict) else None
        # Task-specific replay profiles outrank name/declared capabilities. Confidence
        # ramps with real sample count; a one-case score cannot dominate routing.
        profile = None
        try:
            from ..models import AgentModelCapabilityProfile
            profile = db.query(AgentModelCapabilityProfile).filter_by(endpoint_id=row.id, task_category=category).first()
        except Exception:
            profile = None
        profile_samples = int(profile.sample_count or 0) if profile else 0
        profile_confidence = min(1.0, profile_samples / 10.0) if profile else 0.0
        profile_score = float(profile.score or 0.0) if profile else 0.0
        verified_score = 0.22 if isinstance(evidence, dict) and evidence.get("status") == "passed" else 0.0
        verified_score += profile_score * 0.28 * profile_confidence
        if capabilities.get(required) is True and not evidence:
            verified_score = 0.04  # declaration is a weak signal, not a benchmark
        # A smoke probe verifies only that an endpoint can generate text. It is a
        # small availability signal, never a substitute for task-specific evidence.
        text_probe = verified.get("text_generation") if isinstance(verified, dict) else None
        if isinstance(text_probe, dict) and text_probe.get("status") == "passed":
            verified_score += 0.035
        elif isinstance(text_probe, dict) and text_probe.get("status") == "failed":
            verified_score -= 0.18
        stats = _json(row.stats_json, {})
        success = max(0, int(stats.get("success_count", 0)))
        failures = max(0, int(stats.get("failure_count", 0)))
        attempts = success + failures
        reliability = (success + 1) / (attempts + 2)
        quality = min(1.0, max(0.0, float(stats.get("quality_ema", 0.5))))
        avg_latency = max(0.0, float(stats.get("avg_latency_ms", 0.0)))
        latency_bonus = 0.08 if not avg_latency else max(-0.08, 0.08 - avg_latency / 30000)
        priority_bonus = max(-0.05, min(0.05, int(row.priority or 0) * 0.005))
        score = verified_score + reliability * 0.35 + quality * 0.35 + latency_bonus + priority_bonus
        candidates.append({
            "id": row.id, "name": row.name, "provider": row.provider, "base_url": row.base_url,
            "model": row.model, "api_key_env": row.api_key_env, "context_window": row.context_window,
            "max_output_tokens": row.max_output_tokens, "task_category": category,
            "required_capability": required, "verified_capability": evidence,
            "routing_score": round(score, 6), "reliability": round(reliability, 4),
            "quality_score": round(quality, 4), "avg_latency_ms": round(avg_latency, 2),
            "benchmark_profile": ({"score": round(profile_score,4), "sample_count": profile_samples,
                "success_rate": round(float(profile.success_rate or 0),4), "confidence_level": profile.confidence_level} if profile else None),
        })
    candidates.sort(key=lambda x: (-x["routing_score"], x["id"]))
    return candidates


def record_route_result(db, endpoint_id: int | None, *, success: bool, duration_ms: float, run_id: int | None = None,
                        task_category: str = "general", quality_score: float | None = None) -> None:
    if not endpoint_id:
        return
    from ..models import AgentModelEndpoint, AgentRun
    row = db.get(AgentModelEndpoint, endpoint_id)
    if not row:
        return
    stats = _json(row.stats_json, {})
    key = "success_count" if success else "failure_count"
    stats[key] = max(0, int(stats.get(key, 0))) + 1
    previous = max(0.0, float(stats.get("avg_latency_ms", 0.0)))
    stats["avg_latency_ms"] = round(duration_ms if not previous else previous * 0.8 + duration_ms * 0.2, 2)
    if quality_score is not None:
        score = min(1.0, max(0.0, float(quality_score)))
        current = float(stats.get("quality_ema", 0.5))
        stats["quality_ema"] = round(current * 0.75 + score * 0.25, 4)
    row.stats_json = json.dumps(stats, ensure_ascii=False)
    row.last_used_at = datetime.now(timezone.utc)
    if run_id:
        try:
            from .strategy import record_strategy_route
            record_strategy_route(db, run_id, endpoint_id)
        except Exception:
            pass
        run = db.get(AgentRun, run_id)
        if run and success and not run.model_endpoint_id:
            # Bind human run feedback to the first endpoint that actually returned a usable response.
            # Failed primary candidates must not receive credit for a fallback-generated answer.
            run.model_endpoint_id = endpoint_id
            run.model_task_category = task_category
    db.flush()


def apply_human_quality_feedback(db, endpoint_id: int | None, score: float, dimension: str) -> None:
    if not endpoint_id:
        return
    from ..models import AgentModelEndpoint
    row = db.get(AgentModelEndpoint, endpoint_id)
    if not row:
        return
    stats = _json(row.stats_json, {})
    quality = min(1.0, max(0.0, float(stats.get("quality_ema", 0.5))))
    # Human quality feedback moves the EMA gradually; a single vote cannot dominate.
    stats["quality_ema"] = round(quality * 0.8 + float(score) * 0.2, 4)
    dimensions = stats.setdefault("feedback", {})
    values = dimensions.setdefault(dimension, {"count": 0, "mean": 0.0})
    count = int(values.get("count", 0)) + 1
    values["mean"] = round((float(values.get("mean", 0.0)) * (count - 1) + float(score)) / count, 4)
    values["count"] = count
    stats["last_feedback_at"] = datetime.now(timezone.utc).isoformat()
    row.stats_json = json.dumps(stats, ensure_ascii=False)
    db.flush()
