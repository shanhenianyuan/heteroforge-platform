"""Task difficulty assessment and evidence-preserving failure triage scheduling."""
from __future__ import annotations
import hashlib, json, re
from datetime import datetime, timedelta, timezone
from typing import Any
from sqlalchemy.orm import Session
from ..models import (AgentRun, AgentSession, AgentTaskAssessment, AgentFailureCluster,
    AgentFailureCase, AgentReplaySuite, AgentReplayCase, AgentBenchmarkRun, AgentModelEndpoint)
from .model_router import classify_task

STOP = {"the", "and", "for", "with", "from", "this", "that", "have", "will", "need", "任务", "平台", "进行", "需要", "通过", "能力", "实现"}

def utc_now(): return datetime.now(timezone.utc)

def assess_task(text: str, category: str | None = None) -> dict[str, Any]:
    raw = str(text or "")
    lower = raw.lower()
    tokens = re.findall(r"[a-z][a-z0-9_+-]{1,}|[\u4e00-\u9fff]{2,}", lower)
    unique = {x for x in tokens if x not in STOP}
    signals = {
        "length": min(1.0, len(raw) / 2400),
        "breadth": min(1.0, len(unique) / 45),
        "multi_stage": min(1.0, len(re.findall(r"然后|并且|同时|之后|闭环|全链路|pipeline|workflow|end.to.end|以及", lower)) / 4),
        "code_or_hardware": 1.0 if any(x in lower for x in ("kernel", "cuda", "mxmaca", "cann", "编译", "算子", "gpu", "源码")) else 0.0,
        "optimization": 1.0 if any(x in lower for x in ("优化", "tune", "量化", "剪枝", "蒸馏", "性能", "profil", "调优")) else 0.0,
        "cross_component": 1.0 if any(x in lower for x in ("跨模型", "多智能体", "异构", "端到端", "协同", "多阶段")) else 0.0,
        "verification": 1.0 if any(x in lower for x in ("验证", "测试", "正确性", "回归", "benchmark", "评测", "验收")) else 0.0,
    }
    score = min(100.0, 8 + 22*signals["length"] + 16*signals["breadth"] + 14*signals["multi_stage"] + 12*signals["code_or_hardware"] + 12*signals["optimization"] + 10*signals["cross_component"] + 6*signals["verification"])
    difficulty = "routine" if score < 24 else "standard" if score < 46 else "complex" if score < 70 else "expert"
    return {"task_category": category or classify_task(raw), "difficulty": difficulty,
            "difficulty_score": round(score, 2), "features": signals,
            "explanation": "规则化难度画像用于调度，不作为任务正确性评价；最终策略效果由可回放评测与用户反馈决定。"}

def persist_assessment(db: Session, run_id: int, project_id: int | None, text: str, category: str | None = None):
    prior = db.query(AgentTaskAssessment).filter_by(run_id=run_id).first()
    if prior: return prior
    data = assess_task(text, category)
    row = AgentTaskAssessment(run_id=run_id, project_id=project_id, task_category=data["task_category"],
        difficulty=data["difficulty"], difficulty_score=data["difficulty_score"],
        features_json=json.dumps(data["features"], ensure_ascii=False))
    db.add(row); db.flush(); return row

def _tokens(text: str) -> set[str]:
    vals = re.findall(r"[a-z][a-z0-9_+-]{1,}|[\u4e00-\u9fff]{2,}", (text or "").lower())
    return {x for x in vals if x not in STOP}

def _error_family(detail: str) -> str:
    text = (detail or "").lower()
    rules = [("timeout", ("timeout", "timed out", "heartbeat expired")),
             ("provider_error", ("provider", "429", "rate limit", "connectionerror", "httpx")),
             ("tool_error", ("tool_not_found", "tool_arguments", "tool execution", "policy_or_argument_error")),
             ("validation_error", ("validationerror", "assertion", "correctness", "evidence")),
             ("resource_error", ("out of memory", "oom", "cuda out of memory", "memoryerror")),
             ("adapter_error", ("adapter", "compiler", "kernel execution"))]
    for name, markers in rules:
        if any(x in text for x in markers): return name
    return "runtime_error"

def record_failure_case(db: Session, run: AgentRun, detail: str) -> dict[str, Any]:
    if db.query(AgentFailureCase).filter_by(run_id=run.id).first(): return {"recorded": False, "reason": "already_recorded"}
    session = db.get(AgentSession, run.session_id) if run else None
    project_id = session.project_id if session else None
    assessment = persist_assessment(db, run.id, project_id, run.user_message)
    family = _error_family(detail)
    signature = re.sub(r"\b\d+\b", "#", re.sub(r"0x[0-9a-f]+", "0xADDR", (detail or "").lower()))
    signature = re.sub(r"\s+", " ", signature)[:1200]
    tokens = _tokens(signature)
    candidates = db.query(AgentFailureCluster).filter(AgentFailureCluster.project_id == project_id,
        AgentFailureCluster.task_category == assessment.task_category, AgentFailureCluster.error_family == family,
        AgentFailureCluster.status == "open").order_by(AgentFailureCluster.updated_at.desc()).limit(30).all()
    cluster = None
    for item in candidates:
        other = _tokens(item.signature_text)
        similarity = len(tokens & other) / max(1, len(tokens | other))
        if similarity >= 0.45:
            cluster = item; break
    if cluster is None:
        fp = hashlib.sha256(f"{project_id}:{assessment.task_category}:{family}:{signature}".encode()).hexdigest()
        cluster = AgentFailureCluster(project_id=project_id, task_category=assessment.task_category,
            difficulty=assessment.difficulty, error_family=family, fingerprint=fp, signature_text=signature, sample_count=0)
        db.add(cluster); db.flush()
    tool_events = []
    try:
        result = json.loads(run.result_json or "{}")
        tool_events = result.get("tool_events", []) if isinstance(result, dict) else []
    except Exception: pass
    digest = hashlib.sha256(json.dumps(tool_events, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    db.add(AgentFailureCase(cluster_id=cluster.id, run_id=run.id, error_text=(detail or "")[:8000],
        tool_events_json=json.dumps(tool_events[:40], ensure_ascii=False, default=str), trace_digest=digest))
    cluster.sample_count += 1; cluster.updated_at = utc_now(); db.flush()
    scheduled = schedule_failure_replay(db, cluster)
    return {"recorded": True, "cluster_id": cluster.id, "sample_count": cluster.sample_count, "replay": scheduled}

def schedule_failure_replay(db: Session, cluster: AgentFailureCluster) -> dict[str, Any]:
    threshold = max(3, int(__import__("os").getenv("HETEROFORGE_FAILURE_REPLAY_THRESHOLD", "3")))
    cooldown = max(3600, int(__import__("os").getenv("HETEROFORGE_FAILURE_REPLAY_COOLDOWN_SECONDS", "86400")))
    if cluster.sample_count < threshold: return {"scheduled": False, "reason": "below_cluster_threshold"}
    if cluster.last_replay_at and (utc_now() - cluster.last_replay_at).total_seconds() < cooldown:
        return {"scheduled": False, "reason": "cooldown"}
    if cluster.project_id is None: return {"scheduled": False, "reason": "no_project_scope"}
    suite = db.query(AgentReplaySuite).filter_by(project_id=cluster.project_id,
        task_category=cluster.task_category, name="自动失败诊断回放").first()
    if not suite:
        suite = AgentReplaySuite(project_id=cluster.project_id, name="自动失败诊断回放",
            task_category=cluster.task_category, description="自动聚类触发的诊断性重试；不是能力评分集。")
        db.add(suite); db.flush()
    key = "failure_" + cluster.fingerprint[:16]
    case = db.query(AgentReplayCase).filter_by(suite_id=suite.id, case_key=key).first()
    if not case:
        examples = db.query(AgentFailureCase).filter_by(cluster_id=cluster.id).order_by(AgentFailureCase.created_at.desc()).limit(3).all()
        run_ids = [x.run_id for x in examples]
        failed_runs = db.query(AgentRun).filter(AgentRun.id.in_(run_ids)).all() if run_ids else []
        original_prompt = next((x.user_message for x in failed_runs if x.user_message), "请诊断当前重复失败，明确证据和不确定性。")
        prompt = (original_prompt[:5000] + "\n\n[自动失败诊断上下文]\n"
            + f"重复失败类别：{cluster.error_family}；任务难度：{cluster.difficulty}。\n"
            + f"归一化失败签名：{cluster.signature_text[:1000]}\n"
            + "请先定位最可能根因并区分已证实事实与假设；给出最小复现、需要收集的工具证据、"
            "安全修复步骤和回归验证标准。不得声称已执行真实设备操作，不得把本次诊断结果计入能力分。")
        case = AgentReplayCase(suite_id=suite.id, case_key=key, prompt=prompt,
            assertions_json=json.dumps({"min_response_chars": 80}, ensure_ascii=False),
            tags_json=json.dumps(["automatic_failure_triage", cluster.error_family, cluster.difficulty], ensure_ascii=False), weight=0.2)
        db.add(case); db.flush()
    endpoints = db.query(AgentModelEndpoint).filter_by(project_id=cluster.project_id, status="active").order_by(AgentModelEndpoint.priority.desc()).limit(2).all()
    if not endpoints: return {"scheduled": False, "reason": "no_active_model_endpoints", "case_id": case.id}
    snapshot = {"evaluation_mode": "triage", "suite_version": suite.version, "task_category": suite.task_category,
        "cases": [{"id": case.id, "case_key": case.case_key, "prompt": case.prompt,
                   "assertions_json": case.assertions_json, "tags_json": case.tags_json, "weight": case.weight}],
        "failure_cluster_id": cluster.id, "note": "triage results are excluded from model capability profiles and Skill promotion"}
    benchmark = AgentBenchmarkRun(suite_id=suite.id, project_id=cluster.project_id,
        endpoint_ids_json=json.dumps([x.id for x in endpoints]), snapshot_json=json.dumps(snapshot, ensure_ascii=False),
        evaluation_mode="triage", status="queued")
    db.add(benchmark); db.flush()
    cluster.last_replay_at = utc_now(); cluster.replay_count += 1
    return {"scheduled": True, "benchmark_run_id": benchmark.id, "endpoint_ids": [x.id for x in endpoints], "mode": "triage"}
