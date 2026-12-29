from __future__ import annotations
from .release import RELEASE_VERSION
from .db_migrations import SCHEMA_VERSION
import csv
import io
import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
from typing import Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Query, Request
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTasks
import hashlib
import logging
import re
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session
from sqlalchemy import desc, inspect, text, update, or_

from .db import Base, engine, get_db, SessionLocal
from .models import (Project, Hardware, Finding, Task, Kernel, Experiment, AgentSession, AgentMessage, AgentApproval,
    AgentRun, AgentTraceEvent, AgentMemory, AgentSpan, AgentContextSnapshot, AgentEvaluation, AgentModelEndpoint,
    AgentCodeChange, AgentModelProbe, AgentReplaySuite, AgentReplayCase, AgentBenchmarkRun, AgentBenchmarkResult,
    AgentModelCapabilityProfile, AgentStrategyExperiment, AgentStrategyAssignment, AgentSkillCandidate, HardwareExecutionJob,
    AgentTaskAssessment, AgentFailureCluster, AgentFailureCase, AgentSkillDeployment, AgentSkillDeploymentAssignment,
    AgentTransferExperience, AgentTransferUsage, AgentKernelBenchmarkBaseline, AgentKernelBenchmarkRecord,
    AgentControlPlaneRun, AgentOversightRecord, AgentRuntimeDirective, AgentRSIProposal, AgentCoEvolutionTransfer,
    ModelFactoryOptimizationJob, ModelFactoryOptimizationTrial, WorkflowDefinition, WorkflowRun, WorkflowNodeRun,
    WorkflowControllerState, AuditEvent, AgentPolicyWorkerState)
from .schemas import (ProjectCreate, HardwareCreate, TaskCreate, KernelCreate, FindingStatusUpdate, ProjectTargetUpdate,
    TaskCancelRequest, AgentReplaySuiteCreate, AgentReplayCaseCreate, AgentBenchmarkRunCreate,
    AgentSkillCandidateCreate, AgentStrategyExperimentCreate, AgentStrategyExperimentStatus, HardwareExecutionCreate,
    SkillDeploymentCreate, SkillDeploymentRollout, RollbackRequest, AgentRSIValidation, AgentRSIDecision,
    ModelFactoryOptimizationCreate, ModelFactoryOptimizationDispatch)
from .config import UPLOAD_DIR, ARTIFACT_DIR, CORS_ORIGINS, APP_ENV
from .security.auth import AUTH_ENABLED, ProcessRateLimiter, authenticate_header, authorize
from .db_migrations import upgrade as upgrade_database, assert_current as assert_schema_current
from .services.diagnostics import scan_files, extract_python_files
from .services.model_profiler import build_source_profile
from .services.profiler import normalize_profiler_payload
from .services.adaptation_planner import build_adaptation_plan
from .services.agent_review import llm_review, rule_based_review
from .adapters.registry import get_adapter, list_adapters
from .main_helpers import finding_dicts_for_project
from .services.treecode_catalog import TREECODE_INPUT_SCHEMA

def initialize_application() -> None:
    auto_migrate = os.getenv("HETEROFORGE_AUTO_MIGRATE", "true" if APP_ENV != "production" else "false").lower() in {"1", "true", "yes", "on"}
    if auto_migrate:
        upgrade_database()
    else:
        assert_schema_current()
    seed()
    from .services.model_intelligence import seed_model_intelligence_catalog
    db = SessionLocal()
    try:
        seed_model_intelligence_catalog(db)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(application: FastAPI):
    initialize_application()
    yield


app = FastAPI(
    title="HeteroForge API",
    version=RELEASE_VERSION,
    description="AI-native heterogeneous GPU model adaptation and optimization workbench",
    openapi_url="/api/openapi.json" if APP_ENV != "production" else None,
    docs_url="/api/docs" if APP_ENV != "production" else None,
    redoc_url="/api/redoc" if APP_ENV != "production" else None,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID", "If-Match", "Idempotency-Key"],
    expose_headers=["X-Request-ID", "Retry-After"]
)

log = logging.getLogger("heteroforge.api")
_rate_limiter = ProcessRateLimiter(int(os.getenv("HETEROFORGE_API_RATE_LIMIT_RPM", "0")))
_PUBLIC_PATHS = {"/api/health", "/api/health/live", "/api/health/ready", "/api/version"}


@app.middleware("http")
async def request_security_and_audit(request: Request, call_next):
    request_id = request.headers.get("x-request-id", "")
    if not re.fullmatch(r"[A-Za-z0-9._:-]{8,64}", request_id or ""):
        request_id = uuid.uuid4().hex
    request.state.request_id = request_id
    path = request.url.path
    principal = None
    if request.method != "OPTIONS" and path.startswith("/api/") and path not in _PUBLIC_PATHS:
        principal = authenticate_header(request.headers.get("authorization"))
        if principal is None:
            response = JSONResponse({"detail": "Authentication required", "request_id": request_id}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
            response.headers["X-Request-ID"] = request_id
            return response
        allowed, retry_after = _rate_limiter.allow(principal.token_fingerprint)
        if not allowed:
            response = JSONResponse({"detail": "API rate limit exceeded", "request_id": request_id}, status_code=429,
                                    headers={"Retry-After": str(retry_after)})
            response.headers["X-Request-ID"] = request_id
            return response
        if not authorize(principal, request.method, path):
            response = JSONResponse({"detail": "Insufficient role for this operation", "request_id": request_id}, status_code=403)
            response.headers["X-Request-ID"] = request_id
            return response
    request.state.principal = principal
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Cache-Control", "no-store")
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and path.startswith("/api/") and response.status_code < 500:
        # Audit persistence runs after the response and in Starlette's background threadpool.
        # It never blocks the API event loop and never records bodies, query strings or credentials.
        remote = request.client.host if request.client else "unknown"
        actor = getattr(request.state, "principal", None)
        tasks = BackgroundTasks()
        if response.background is not None:
            tasks.add_task(response.background)
        tasks.add_task(_persist_audit_event, request_id, actor.role if actor else "anonymous",
                       actor.token_fingerprint if actor else "", request.method, path,
                       response.status_code, remote)
        response.background = tasks
    return response


def _persist_audit_event(request_id: str, actor_role: str, actor_fingerprint: str,
                         method: str, path: str, status_code: int, remote: str) -> None:
    try:
        salt = os.getenv("HETEROFORGE_AUDIT_HASH_SALT", "")
        if APP_ENV == "production" and len(salt) < 32:
            raise RuntimeError("HETEROFORGE_AUDIT_HASH_SALT must be at least 32 characters in production")
        remote_hash = hashlib.sha256((salt + remote).encode()).hexdigest()
        db = SessionLocal()
        try:
            db.add(AuditEvent(request_id=request_id, actor_role=actor_role,
                actor_fingerprint=actor_fingerprint, method=method, path=path[:500],
                status_code=status_code, action_class="delete" if method == "DELETE" else "write",
                remote_addr_hash=remote_hash))
            db.commit()
        finally:
            db.close()
    except Exception:
        log.exception("Could not persist API audit event request_id=%s", request_id)

MAX_SOURCE_UPLOAD = int(os.getenv("HETEROFORGE_MAX_SOURCE_UPLOAD", str(100 * 1024 * 1024)))
MAX_PROFILER_UPLOAD = int(os.getenv("HETEROFORGE_MAX_PROFILER_UPLOAD", str(50 * 1024 * 1024)))
MAX_ARCHIVE_EXPANDED = int(os.getenv("HETEROFORGE_MAX_ARCHIVE_EXPANDED", str(500 * 1024 * 1024)))


def utc_now():
    return datetime.now(timezone.utc)


def dt(value):
    return value.isoformat() if value else None


def json_load(value: str | None, default: Any):
    try:
        return json.loads(value) if value else default
    except (TypeError, json.JSONDecodeError):
        return default


def project_out(p: Project):
    return {
        "id": p.id, "name": p.name, "model_name": p.model_name, "description": p.description,
        "source_type": p.source_type, "source_hash": p.source_hash,
        "source_manifest": json_load(p.source_manifest_json, {}),
        "model_profile": json_load(p.model_profile_json, {}),
        "reference_hardware": p.reference_hardware, "target_hardware_id": p.target_hardware_id,
        "status": p.status, "last_diagnosed_at": dt(p.last_diagnosed_at),
        "created_at": dt(p.created_at), "updated_at": dt(p.updated_at),
    }


def hardware_out(h: Hardware):
    return {
        "id": h.id, "vendor": h.vendor, "name": h.name, "device_type": h.device_type,
        "architecture": h.architecture, "sdk_name": h.sdk_name, "sdk_version": h.sdk_version,
        "driver_version": h.driver_version, "memory_gb": h.memory_gb, "status": h.status,
        "is_demo": h.is_demo, "capabilities": json_load(h.capabilities_json, {}),
    }


def finding_out(f: Finding):
    return {
        "id": f.id, "project_id": f.project_id, "code": f.code, "severity": f.severity,
        "category": f.category, "title": f.title, "detail": f.detail, "file_path": f.file_path,
        "line_number": f.line_number, "recommendation": f.recommendation, "status": f.status,
        "evidence": json_load(f.evidence_json, {}), "created_at": dt(f.created_at),
    }


def task_out(t: Task):
    return {
        "id": t.id, "project_id": t.project_id, "hardware_id": t.hardware_id,
        "task_type": t.task_type, "title": t.title, "status": t.status,
        "progress": t.progress, "stage": t.stage, "logs": json_load(t.logs_json, []),
        "inputs": json_load(t.input_json, {}), "result": json_load(t.result_json, {}),
        "error": t.error, "created_at": dt(t.created_at), "started_at": dt(t.started_at),
        "finished_at": dt(t.finished_at),
    }


def kernel_out(k: Kernel, include_source: bool = False):
    data = {
        "id": k.id, "name": k.name, "operator": k.operator, "vendor": k.vendor,
        "hardware": k.hardware, "language": k.language, "dtype": k.dtype,
        "shape_profile": k.shape_profile, "correctness": k.correctness,
        "latency_us": k.latency_us, "version": k.version, "created_at": dt(k.created_at),
    }
    if include_source:
        data["source_code"] = k.source_code
    return data


def experiment_out(e: Experiment):
    return {
        "id": e.id, "project_id": e.project_id, "task_id": e.task_id,
        "category": e.category, "name": e.name,
        "config": json_load(e.config_json, {}), "metrics": json_load(e.metrics_json, {}),
        "created_at": dt(e.created_at),
    }


def seed():
    db = SessionLocal()
    try:
        if db.query(Hardware).count() == 0:
            devices = [
                Hardware(vendor="NVIDIA", name="NVIDIA Reference GPU (sample record)", architecture="Ampere / Hopper family", sdk_name="CUDA", sdk_version="Configure installed version", driver_version="Configure installed version", memory_gb=80, status="reference", is_demo=True, capabilities_json=json.dumps({"dtypes": [], "profiler": "Nsight Systems / Nsight Compute", "runtime": "CUDA", "source": "sample_record_not_device_probe"})),
                Hardware(vendor="Ascend", name="Ascend Accelerator (adapter scaffold)", architecture="Ascend", sdk_name="CANN", sdk_version="Configure installed version", memory_gb=64, status="adapter_scaffold", is_demo=True, capabilities_json=json.dumps({"profiler": "msProf / MindStudio Insight", "runtime": "CANN", "requires_vendor_sdk": True})),
                Hardware(vendor="沐曦", name="MetaX Accelerator (adapter scaffold)", architecture="MetaX", sdk_name="MXMACA", sdk_version="Configure installed version", memory_gb=64, status="adapter_scaffold", is_demo=True, capabilities_json=json.dumps({"runtime": "MXMACA", "requires_vendor_sdk": True})),
                Hardware(vendor="摩尔线程", name="MUSA Accelerator (adapter scaffold)", architecture="MUSA", sdk_name="MUSA", sdk_version="Configure installed version", memory_gb=64, status="adapter_scaffold", is_demo=True, capabilities_json=json.dumps({"runtime": "MUSA", "requires_vendor_sdk": True})),
            ]
            db.add_all(devices)
            db.commit()
        if db.query(Project).count() == 0:
            db.add(Project(name="MoE 模型国产化适配示例", model_name="MoE-LLM Demo", description="用于体验模型源码兼容诊断、适配工作流和性能分析。示例数据不代表真实芯片结果。", reference_hardware="NVIDIA", status="created"))
            db.commit()
        if db.query(Kernel).count() == 0:
            db.add_all([
                Kernel(name="RMSNorm portable candidate", operator="RMSNorm", vendor="Portable", hardware="Any", language="PyTorch", dtype="FP16/BF16", correctness="unverified", shape_profile="hidden_size: 4096/8192"),
                Kernel(name="Grouped GEMM registry candidate", operator="GroupedGEMM", vendor="Vendor native preferred", hardware="Target-specific", language="Native / TileLang", dtype="FP16/BF16", correctness="unverified", shape_profile="MoE expert groups"),
                Kernel(name="Paged Attention registry candidate", operator="PagedAttention", vendor="Vendor native preferred", hardware="Target-specific", language="Native / DSL", dtype="FP16/BF16", correctness="unverified", shape_profile="context and batch dependent"),
            ])
            db.commit()
    finally:
        db.close()


@app.get("/api/health")
@app.get("/api/health/live")
def health():
    return {"status": "ok", "service": "heteroforge-api", "version": RELEASE_VERSION, "time": utc_now().isoformat(), "probe": "liveness"}


@app.get("/api/health/ready")
def readiness():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        schema = assert_schema_current()
        return {"status": "ready", "service": "heteroforge-api", "version": RELEASE_VERSION, "database": "ready", "schema": schema}
    except Exception as exc:
        return JSONResponse({"status": "not_ready", "reason": type(exc).__name__}, status_code=503)


@app.get("/api/version")
def version_info():
    return {"name": "HeteroForge", "version": RELEASE_VERSION, "api_version": "v1", "schema_version": SCHEMA_VERSION, "auth_enabled": AUTH_ENABLED}


@app.get("/api/dashboard")
def dashboard(db: Session = Depends(get_db)):
    return {
        "projects": db.query(Project).count(), "hardware": db.query(Hardware).count(),
        "tasks_running": db.query(Task).filter(Task.status == "running").count(),
        "tasks_queued": db.query(Task).filter(Task.status == "queued").count(),
        "tasks_total": db.query(Task).count(), "findings_open": db.query(Finding).filter(Finding.status == "open").count(),
        "kernels": db.query(Kernel).count(),
        "recent_tasks": [task_out(t) for t in db.query(Task).order_by(desc(Task.created_at)).limit(6).all()],
        "recent_projects": [project_out(p) for p in db.query(Project).order_by(desc(Project.updated_at)).limit(5).all()],
        "execution_notice": "Worker 仅完成计划和编排。只有实现并启用真实厂商执行能力的 Adapter 才能产生实测结果。",
    }


@app.get("/api/projects")
def list_projects(db: Session = Depends(get_db)):
    return [project_out(p) for p in db.query(Project).order_by(desc(Project.updated_at)).all()]


@app.post("/api/projects")
def create_project(body: ProjectCreate, db: Session = Depends(get_db)):
    if body.target_hardware_id and not db.get(Hardware, body.target_hardware_id):
        raise HTTPException(404, "Target hardware not found")
    p = Project(**body.model_dump())
    db.add(p)
    db.commit()
    db.refresh(p)
    return project_out(p)


@app.get("/api/projects/{project_id}")
def get_project(project_id: int, db: Session = Depends(get_db)):
    p = db.get(Project, project_id)
    if not p:
        raise HTTPException(404, "Project not found")
    data = project_out(p)
    data["findings"] = [finding_out(f) for f in db.query(Finding).filter(Finding.project_id == project_id).order_by(desc(Finding.created_at)).all()]
    data["tasks"] = [task_out(t) for t in db.query(Task).filter(Task.project_id == project_id).order_by(desc(Task.created_at)).limit(20).all()]
    return data


@app.patch("/api/projects/{project_id}/target")
def update_project_target(project_id: int, body: ProjectTargetUpdate, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if body.target_hardware_id is not None and not db.get(Hardware, body.target_hardware_id):
        raise HTTPException(404, "Target hardware not found")
    if "target_hardware_id" in body.model_fields_set:
        project.target_hardware_id = body.target_hardware_id
    if body.reference_hardware is not None:
        project.reference_hardware = body.reference_hardware
    project.updated_at = utc_now()
    db.commit()
    db.refresh(project)
    return project_out(project)


async def _save_upload(upload: UploadFile, destination: Path, max_bytes: int):
    size = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as stream:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                stream.close()
                destination.unlink(missing_ok=True)
                raise HTTPException(413, f"Upload exceeds {max_bytes // (1024 * 1024)} MB limit")
            stream.write(chunk)
    return size


def _safe_extract_zip(archive_path: Path, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path) as zf:
            members = zf.infolist()
            if len(members) > 10000:
                raise HTTPException(413, "Archive contains too many entries")
            total = 0
            seen = set()
            for member in members:
                raw_name = member.filename.replace("\\", "/")
                pure = PurePosixPath(raw_name)
                if not raw_name or pure.is_absolute() or any(part in {"..", ""} for part in pure.parts) or (pure.parts and ":" in pure.parts[0]):
                    raise HTTPException(400, "Unsafe archive path detected")
                normalized = pure.as_posix()
                if normalized in seen:
                    raise HTTPException(400, "Duplicate archive path detected")
                seen.add(normalized)
                mode = (member.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise HTTPException(400, "Symlinks are not allowed in uploaded archives")
                total += member.file_size
                if member.file_size > 100 * 1024 * 1024:
                    raise HTTPException(413, "An archive member exceeds 100 MB")
                if total > MAX_ARCHIVE_EXPANDED:
                    raise HTTPException(413, "Archive expands beyond configured limit")
            for member in members:
                raw_name = member.filename.replace("\\", "/")
                pure = PurePosixPath(raw_name)
                target = destination.joinpath(*pure.parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
    except zipfile.BadZipFile:
        raise HTTPException(400, "Invalid ZIP archive")


@app.post("/api/projects/{project_id}/upload")
async def upload_source(project_id: int, file: UploadFile = File(...), db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    filename = Path(file.filename or "source").name
    suffix = filename.lower()
    if not (suffix.endswith(".zip") or suffix.endswith(".py")):
        raise HTTPException(400, "Only .zip and .py source uploads are supported")

    project_root = UPLOAD_DIR / str(project_id)
    staging = UPLOAD_DIR / str(project_id) / f".staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=True)
    raw_path = staging / ("upload.zip" if suffix.endswith(".zip") else filename)
    try:
        upload_size = await _save_upload(file, raw_path, MAX_SOURCE_UPLOAD)
        source_root = staging / "source"
        if suffix.endswith(".zip"):
            _safe_extract_zip(raw_path, source_root)
            raw_path.unlink(missing_ok=True)
            source_type = "zip"
        else:
            source_root.mkdir(parents=True, exist_ok=True)
            shutil.move(str(raw_path), str(source_root / filename))
            source_type = "python"
        if not any(source_root.rglob("*")):
            raise HTTPException(400, "Uploaded source package is empty")

        manifest, profile, digest = build_source_profile(source_root)
        final = project_root / "source"
        backup = project_root / f".backup-{uuid.uuid4().hex}"
        if final.exists():
            os.replace(final, backup)
        try:
            os.replace(source_root, final)
            shutil.rmtree(backup, ignore_errors=True)
        except Exception:
            if backup.exists() and not final.exists():
                os.replace(backup, final)
            raise

        project.source_path = str(final)
        project.source_type = source_type
        project.source_hash = digest
        project.source_manifest_json = json.dumps(manifest, ensure_ascii=False)
        project.model_profile_json = json.dumps(profile, ensure_ascii=False)
        project.status = "source_uploaded"
        project.updated_at = utc_now()
        db.commit()
        return {"project": project_out(project), "upload_bytes": upload_size, "files_scanned": manifest.get("file_count", 0), "model_profile": profile, "message": "Source safely stored and profiled. Uploaded code was not imported or executed."}
    finally:
        await file.close()
        shutil.rmtree(staging, ignore_errors=True)


@app.get("/api/projects/{project_id}/profile")
def get_model_profile(project_id: int, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    return {"project_id": project_id, "source_manifest": json_load(project.source_manifest_json, {}), "model_profile": json_load(project.model_profile_json, {}), "source_hash": project.source_hash}


@app.post("/api/projects/{project_id}/profile/refresh")
def refresh_model_profile(project_id: int, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if not project.source_path or not Path(project.source_path).exists():
        raise HTTPException(400, "Upload source before refreshing model profile")
    manifest, profile, digest = build_source_profile(Path(project.source_path))
    project.source_manifest_json = json.dumps(manifest, ensure_ascii=False)
    project.model_profile_json = json.dumps(profile, ensure_ascii=False)
    project.source_hash = digest
    project.updated_at = utc_now()
    db.commit()
    return {"project_id": project_id, "source_manifest": manifest, "model_profile": profile, "source_hash": digest}


@app.post("/api/projects/{project_id}/diagnose")
def diagnose(project_id: int, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    if not project.source_path or not Path(project.source_path).exists():
        raise HTTPException(400, "Upload a .zip or .py source package before running source diagnostics")
    vendor = "Unknown"
    if project.target_hardware_id:
        hardware = db.get(Hardware, project.target_hardware_id)
        if hardware:
            vendor = hardware.vendor
    files = extract_python_files(Path(project.source_path))
    detected = scan_files(files, target_vendor=vendor)
    db.query(Finding).filter(Finding.project_id == project_id).delete()
    for finding in detected:
        db.add(Finding(
            project_id=project_id, code=finding["code"], severity=finding["severity"],
            category=finding["category"], title=finding["title"], detail=finding["detail"],
            file_path=finding["file_path"], line_number=finding["line_number"],
            recommendation=finding["recommendation"], evidence_json=json.dumps(finding.get("evidence", {}), ensure_ascii=False)
        ))
    project.status = "diagnosed"
    project.last_diagnosed_at = utc_now()
    project.updated_at = utc_now()
    db.commit()
    findings = db.query(Finding).filter(Finding.project_id == project_id).order_by(desc(Finding.created_at)).all()
    return {
        "project": project_out(project), "files_scanned": len(files),
        "finding_count": len(findings), "findings": [finding_out(f) for f in findings],
        "scope": "Static source analysis only. It does not prove runtime incompatibility or execute model code.",
        "risk_summary": {"high": sum(f.severity == "high" for f in findings), "medium": sum(f.severity == "medium" for f in findings), "low": sum(f.severity == "low" for f in findings)},
    }


@app.get("/api/projects/{project_id}/findings")
def project_findings(project_id: int, db: Session = Depends(get_db)):
    if not db.get(Project, project_id):
        raise HTTPException(404, "Project not found")
    return [finding_out(f) for f in db.query(Finding).filter(Finding.project_id == project_id).order_by(desc(Finding.created_at)).all()]


@app.post("/api/projects/{project_id}/adaptation-plan")
def adaptation_plan(project_id: int, body: dict[str, Any] | None = None, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    hardware = db.get(Hardware, project.target_hardware_id) if project.target_hardware_id else None
    plan = build_adaptation_plan(
        {"id": project.id, "name": project.name, "model_name": project.model_name, "source_hash": project.source_hash},
        hardware_out(hardware) if hardware else None,
        finding_dicts_for_project(db, project_id),
        json_load(project.source_manifest_json, {}),
        json_load(project.model_profile_json, {}),
    )
    if body is not None:
        from .services.execution_atoms import plan as execution_plan
        try:
            plan["execution_atom_plan"] = execution_plan(db, {**body, "project_id": project.id}, project_scope=project.id)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    experiment = Experiment(project_id=project_id, category="adaptation_plan", name=f"Adaptation Plan · {project.model_name}", config_json=json.dumps({"source_hash": project.source_hash}, ensure_ascii=False), metrics_json=json.dumps(plan, ensure_ascii=False))
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    plan["experiment_id"] = experiment.id
    return plan


@app.post("/api/projects/{project_id}/agent-review")
def agent_review(project_id: int, db: Session = Depends(get_db)):
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    hardware = db.get(Hardware, project.target_hardware_id) if project.target_hardware_id else None
    findings = [finding_out(f) for f in db.query(Finding).filter(Finding.project_id == project_id).order_by(desc(Finding.created_at)).all()]
    review = llm_review(project_out(project), hardware_out(hardware) if hardware else None, findings)
    if review is None:
        review = rule_based_review(project_out(project), hardware_out(hardware) if hardware else None, findings)
    experiment = Experiment(project_id=project_id, category="agent_review", name=f"Compatibility Agent Review · {project.model_name}", config_json=json.dumps({"project_id": project_id, "findings": len(findings)}, ensure_ascii=False), metrics_json=json.dumps(review, ensure_ascii=False))
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    review["experiment_id"] = experiment.id
    return review


@app.patch("/api/findings/{finding_id}")
def update_finding(finding_id: int, body: FindingStatusUpdate, db: Session = Depends(get_db)):
    finding = db.get(Finding, finding_id)
    if not finding:
        raise HTTPException(404, "Finding not found")
    if body.status not in {"open", "accepted", "resolved", "ignored"}:
        raise HTTPException(400, "Invalid finding status")
    finding.status = body.status
    db.commit()
    db.refresh(finding)
    return finding_out(finding)



# Cross-model / cross-compiler / cross-hardware profile registry. These endpoints
# expose documented compiler targets separately from device-probed facts.
@app.get("/api/profiles/hardware")
def list_hardware_capability_profiles(q: str = Query(default="", max_length=120),
                                     kind: str = Query(default="", max_length=40),
                                     include_compiler_variants: bool = True):
    from .services.model_hardware_profiles import list_hardware_profiles
    return list_hardware_profiles(q, kind, include_compiler_variants)


@app.get("/api/profiles/hardware/{backend_id}")
def get_hardware_capability_profile(backend_id: str, hardware_id: int | None = Query(default=None, ge=1),
                                   db: Session = Depends(get_db)):
    from .services.model_hardware_profiles import get_hardware_profile, enrich_hardware_profile_from_inventory
    profile = get_hardware_profile(backend_id)
    if profile is None:
        raise HTTPException(404, "Hardware backend profile not found")
    if hardware_id is not None:
        row = db.get(Hardware, hardware_id)
        if not row:
            raise HTTPException(404, "Hardware inventory record not found")
        from .services.model_hardware_profiles import resolve_backend_id
        inventory_backend = resolve_backend_id(row.vendor)
        if inventory_backend != backend_id:
            raise HTTPException(409, "Hardware inventory vendor does not match requested FlagTree backend")
        enriched = enrich_hardware_profile_from_inventory(db, row)
        if enriched:
            profile = enriched
    return profile


@app.get("/api/profiles/models")
def list_model_capability_profiles(q: str = Query(default="", max_length=120),
                                  weights_status: str = Query(default="", max_length=40)):
    from .services.model_hardware_profiles import list_model_profiles
    return list_model_profiles(q, weights_status)


@app.post("/api/profiles/models/inspect")
def inspect_model_artifact_profile(body: dict[str, Any]):
    from .services.model_hardware_profiles import inspect_model_artifact_manifest
    try:
        return inspect_model_artifact_manifest(body.get("model_config", {}),
            repository_id=body.get("repository_id"), revision=body.get("revision"),
            tokenizer_config=body.get("tokenizer_config"), weight_manifest=body.get("weight_manifest"),
            license_id=body.get("license_id"))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/api/profiles/models/{model_id}")
def get_model_capability_profile(model_id: str):
    from .services.model_hardware_profiles import get_model_profile
    profile = get_model_profile(model_id)
    if profile is None:
        raise HTTPException(404, "Model profile not found")
    return profile


# Model Atom Library + Inference Engine Knowledge Graph.
@app.get("/api/model-intelligence/overview")
def model_intelligence_overview(db: Session = Depends(get_db)):
    from .services.model_intelligence import overview
    return overview(db)


@app.get("/api/model-intelligence/atoms")
def model_intelligence_atoms(q: str = Query(default="", max_length=160),
                             category: str = Query(default="", max_length=60),
                             limit: int = Query(default=100, ge=1, le=300),
                             include_candidates: bool = False, db: Session = Depends(get_db)):
    from .services.model_intelligence import list_atoms
    return list_atoms(db, q, category, limit, include_candidates)


@app.post("/api/model-intelligence/atoms/{atom_key}/review")
def model_intelligence_review_atom(atom_key: str, body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_intelligence import review_model_atom_candidate
    try:
        return review_model_atom_candidate(db, atom_key, body.get("decision", ""),
            canonical_key=body.get("canonical_key", ""), canonical_name=body.get("canonical_name", ""),
            category=body.get("category", ""), profile=body.get("profile"), aliases=body.get("aliases", []))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/model-intelligence/atoms/{atom_key}")
def model_intelligence_atom(atom_key: str, db: Session = Depends(get_db)):
    from .services.model_intelligence import get_atom
    result = get_atom(db, atom_key)
    if not result: raise HTTPException(404, "Model atom not found")
    return result


@app.post("/api/model-intelligence/recurrent-depth")
async def recurrent_depth_reference(request: Request):
    from starlette.concurrency import run_in_threadpool
    from .services.recurrent_depth import evaluate, Busy
    raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>2**21:
            raise HTTPException(413,"Recurrent depth input exceeds 2 MiB")
        raw.extend(chunk)
    try:
        return await run_in_threadpool(lambda:evaluate(json.loads(raw)))
    except Busy as exc:
        raise HTTPException(429,str(exc),headers={"Retry-After":"1"}) from exc
    except (ValueError,RecursionError,OverflowError) as exc:
        raise HTTPException(422,str(exc)[:1024]) from exc


@app.post("/api/model-intelligence/treecode-attention/reference",
          openapi_extra={"requestBody":{"required":True,"content":{"application/json":{"schema":
              TREECODE_INPUT_SCHEMA}}}})
async def treecode_attention_reference(request: Request):
    from starlette.concurrency import run_in_threadpool
    from .services.treecode_attention import evaluate, ReferenceBusy
    # Bound the incoming body before JSON decoding, including chunked transfer.
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > 8 * 1024 * 1024:
            raise HTTPException(413, "Treecode reference body exceeds 8 MiB")
        payload.extend(chunk)
    try:
        body = json.loads(payload)
        return await run_in_threadpool(evaluate, body)
    except ReferenceBusy as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After":"1"}) from exc
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/model-intelligence/algorithms")
def algorithm_catalog(q: str = Query(default="", max_length=160), model_atom: str = Query(default="", max_length=120)):
    from .services.algorithm_atoms import catalogue
    return catalogue(q, model_atom)


@app.post("/api/model-intelligence/algorithms/search")
def algorithm_search(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.algorithm_atoms import search
    try: return search(db,body)
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(422,str(exc)) from exc


@app.post("/api/model-intelligence/algorithms/prepare")
def algorithm_prepare(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.algorithm_atoms import prepare
    try:
        result=prepare(db,body)
        db.commit()
        return result
    except (ValueError, TypeError, OverflowError) as exc:
        db.rollback()
        raise HTTPException(422,str(exc)) from exc


@app.get("/api/model-intelligence/algorithms/candidates")
def algorithm_history(project_id: int = Query(ge=1), db: Session = Depends(get_db)):
    from .services.algorithm_atoms import history
    try: return history(db,project_id)
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc


@app.get("/api/model-intelligence/algorithms/candidates/{candidate_id}/audit")
def algorithm_audit(candidate_id: int, project_id: int = Query(ge=1), db: Session = Depends(get_db)):
    from .services.algorithm_atoms import audit
    try: return audit(db,project_id,candidate_id)
    except (ValueError, TypeError, KeyError, OverflowError) as exc: raise HTTPException(422,str(exc)) from exc


@app.post("/api/model-intelligence/algorithms/reference")
async def algorithm_reference(request: Request):
    from starlette.concurrency import run_in_threadpool
    from .services.algorithm_reference import evaluate
    from .services.treecode_attention import ReferenceBusy
    payload=bytearray()
    async for chunk in request.stream():
        if len(payload)+len(chunk)>8*1024*1024: raise HTTPException(413,"Algorithm reference body exceeds 8 MiB")
        payload.extend(chunk)
    try: return await run_in_threadpool(lambda: evaluate(json.loads(payload)))
    except ReferenceBusy as exc: raise HTTPException(429,str(exc),headers={"Retry-After":"1"}) from exc
    except (ValueError, TypeError, RecursionError) as exc: raise HTTPException(422,str(exc)) from exc


@app.get("/api/model-intelligence/execution-atoms")
def execution_atom_catalog(q: str = Query(default="", max_length=160),
                           model_atom: str = Query(default="", max_length=120),
                           include_candidates: bool = False, db: Session = Depends(get_db)):
    from .services.execution_atoms import catalogue
    return catalogue(db, q, model_atom, include_candidates)


@app.post("/api/model-intelligence/execution-plan")
def execution_atom_plan(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.execution_atoms import plan
    try:
        return plan(db, body)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/model-intelligence/execution-atoms/proposals")
def execution_atom_propose(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.execution_atoms import propose
    try:
        result = propose(db, body)
        db.commit()
        return result
    except ValueError as exc:
        db.rollback()
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/model-intelligence/execution-atoms/proposals/{proposal_id}/review")
def execution_atom_review(proposal_id: int, body: dict[str, Any], request: Request, db: Session = Depends(get_db)):
    from .services.execution_atoms import review
    try:
        result = review(db, proposal_id, body.get("decision"), body.get("note"), request.state.principal.subject)
        db.commit()
        return result
    except ValueError as exc:
        db.rollback()
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/model-intelligence/execution-atoms/evidence")
def execution_atom_learn(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.execution_atoms import learn
    try:
        result = learn(db, body)
        db.commit()
        return result
    except ValueError as exc:
        db.rollback()
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/model-intelligence/engines")
def model_intelligence_engines(q: str = Query(default="", max_length=160),
                               limit: int = Query(default=50, ge=1, le=100), db: Session = Depends(get_db)):
    from .services.model_intelligence import list_engines
    return list_engines(db, q, limit)


@app.get("/api/model-intelligence/engines/{engine_key}")
def model_intelligence_engine(engine_key: str, db: Session = Depends(get_db)):
    from .services.model_intelligence import get_engine
    result = get_engine(db, engine_key)
    if not result: raise HTTPException(404, "Inference engine not found")
    return result


@app.get("/api/model-intelligence/operators")
def model_intelligence_operators(q: str = Query(default="", max_length=160),
                                 engine: str = Query(default="", max_length=100),
                                 limit: int = Query(default=100, ge=1, le=300), db: Session = Depends(get_db)):
    from .services.model_intelligence import list_operators
    return list_operators(db, q, engine, limit)


@app.get("/api/model-intelligence/graph")
def model_intelligence_graph(model_id: str = Query(default="", max_length=180),
                             limit: int = Query(default=300, ge=1, le=1000), db: Session = Depends(get_db)):
    from .services.model_intelligence import model_graph
    return model_graph(db, model_id, limit)


@app.post("/api/model-intelligence/snapshots/ingest")
def model_intelligence_ingest_snapshot(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_intelligence import ingest_model_snapshot
    try:
        return ingest_model_snapshot(db, repository_id=body.get("repository_id", ""), revision=body.get("revision", ""),
            model_config=body.get("model_config", {}), model_id=body.get("model_id", ""), model_name=body.get("model_name", ""),
            tokenizer_config=body.get("tokenizer_config"), weight_manifest=body.get("weight_manifest"), source_url=body.get("source_url", ""))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/model-intelligence/snapshots/discover")
def model_intelligence_discover_snapshot(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_intelligence import discover_and_ingest_model_snapshot
    try:
        return discover_and_ingest_model_snapshot(db, repository_id=body.get("repository_id", ""),
            revision=body.get("revision", ""), model_id=body.get("model_id", ""), model_name=body.get("model_name", ""),
            include_source_scan=body.get("include_source_scan", True))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.post("/api/model-intelligence/plan")
def model_intelligence_plan(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_intelligence import model_engine_hardware_plan
    try:
        return model_engine_hardware_plan(db, str(body.get("model_id", "")), str(body.get("backend_id", "")))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/profiles/state-ir")
def state_ir_preview(body: dict[str, Any]):
    from .services.state_ir import compare,transition
    try:
        if body.get("action")=="compare":
            return compare(body["before"],body["after"],body["mode"])
        if body.get("action")=="transition":
            return transition(**body["step"])
        raise ValueError("invalid state action")
    except (ValueError,TypeError,KeyError,OverflowError) as exc:
        raise HTTPException(422,str(exc))

@app.post("/api/profiles/model-ir")
def create_unified_model_ir(body: dict[str, Any]):
    from .services.model_hardware_profiles import build_unified_model_ir
    try:
        return build_unified_model_ir(body.get("model_config", {}), body.get("graph_document"), body.get("model_id"))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/api/profiles/projects/{project_id}/model-ir")
def project_unified_model_ir(project_id: int, db: Session = Depends(get_db)):
    from .services.model_hardware_profiles import build_unified_model_ir
    project = db.get(Project, project_id)
    if not project:
        raise HTTPException(404, "Project not found")
    profile = json_load(project.model_profile_json, {})
    architecture = profile.get("architecture", {}) if isinstance(profile, dict) else {}
    return build_unified_model_ir(architecture, None, project.model_name)


@app.post("/api/profiles/compatibility")
def evaluate_model_hardware_compatibility(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_hardware_profiles import (get_model_profile, get_hardware_profile,
                                                   model_hardware_compatibility, enrich_hardware_profile_from_inventory, resolve_backend_id)
    supplied_profile = body.get("model_profile")
    model = supplied_profile if isinstance(supplied_profile, dict) else get_model_profile(body.get("model_id", ""))
    if not model or not isinstance(model.get("weights"), dict):
        raise HTTPException(404, "Model profile not found or missing weight evidence")
    backend_id = str(body.get("backend_id") or "").lower()
    hardware_id = body.get("hardware_id")
    inventory = None
    if hardware_id is not None:
        inventory = db.get(Hardware, int(hardware_id))
        if not inventory:
            raise HTTPException(404, "Hardware inventory record not found")
        inventory_backend = resolve_backend_id(inventory.vendor)
        if backend_id and inventory_backend != backend_id:
            raise HTTPException(409, "Hardware inventory vendor does not match requested FlagTree backend")
        backend_id = inventory_backend or backend_id
    hardware = get_hardware_profile(backend_id)
    if not hardware:
        raise HTTPException(404, "Hardware backend profile not found")
    if inventory:
        hardware = enrich_hardware_profile_from_inventory(db, inventory) or hardware
    return model_hardware_compatibility(model, hardware)


@app.post("/api/profiles/kernel-strategy")
def evaluate_kernel_generation_strategy(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_hardware_profiles import get_hardware_profile, recommend_kernel_level, enrich_hardware_profile_from_inventory, resolve_backend_id
    requested_backend = str(body.get("backend_id") or "").lower()
    hardware = get_hardware_profile(requested_backend)
    if body.get("hardware_id") is not None:
        row = db.get(Hardware, int(body["hardware_id"]))
        if not row:
            raise HTTPException(404, "Hardware inventory record not found")
        inventory_backend = resolve_backend_id(row.vendor)
        if requested_backend and inventory_backend != requested_backend:
            raise HTTPException(409, "Hardware inventory vendor does not match requested FlagTree backend")
        hardware = enrich_hardware_profile_from_inventory(db, row) or hardware
    if not hardware:
        raise HTTPException(404, "Hardware backend profile not found")
    try:
        return recommend_kernel_level(body.get("operator", ""), body.get("shape", {}),
            body.get("dtype", "unknown"), hardware, body.get("history", []), body.get("force_level"))
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/api/profiles/validation-gate")
def evaluate_kernel_validation_gate(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_hardware_profiles import evaluate_validation_state
    try:
        if "job_ids" in body:
            from .services.kernel_evidence import audit_kernel_evidence
            return audit_kernel_evidence(db, body.get("project_id"), body.get("hardware_id"), body["job_ids"])
        return {**evaluate_validation_state(body.get("evidence", body)), "evidence_mode": "hypothetical_flags", "promotion_authorized": False}
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.post("/api/profiles/kernel-validation-plan")
def create_kernel_validation_plan(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.model_hardware_profiles import build_kernel_validation_plan, resolve_backend_id
    project_id = body.get("project_id")
    hardware_id = body.get("hardware_id")
    if not project_id or not db.get(Project, int(project_id)):
        raise HTTPException(404, "Project not found")
    hardware_row = db.get(Hardware, int(hardware_id)) if hardware_id else None
    if not hardware_row:
        raise HTTPException(404, "Hardware inventory record not found")
    inventory_backend = resolve_backend_id(hardware_row.vendor)
    backend_id = str(body.get("backend_id") or inventory_backend or "")
    if inventory_backend != backend_id:
        raise HTTPException(409, "Hardware inventory vendor does not match requested FlagTree backend")
    try:
        plan = build_kernel_validation_plan(project_id=int(project_id), hardware_id=hardware_row.id, backend_id=backend_id,
            kernel_key=body.get("kernel_key", ""), source_hash=body.get("source_hash", ""),
            reference_hash=body.get("reference_hash", ""), test_manifest_hash=body.get("test_manifest_hash", ""),
            workload_hash=body.get("workload_hash", ""), search_space=body.get("search_space"))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    from .adapters.registry import get_adapter
    adapter = get_adapter(hardware_row.vendor)
    plan["inventory"] = {"vendor": hardware_row.vendor, "name": hardware_row.name, "status": hardware_row.status,
                          "is_demo": bool(hardware_row.is_demo), "execution_gate": "ready_for_worker_probe"
                          if hardware_row.status == "online" and not hardware_row.is_demo else "blocked_until_real_probe_and_online"}
    plan["adapter_manifest"] = adapter.manifest()
    plan["execution_readiness"] = "eligible_for_worker_probe" if hardware_row.status == "online" and not hardware_row.is_demo else "blocked"
    return plan

@app.get("/api/hardware")
def list_hardware(db: Session = Depends(get_db)):
    return [hardware_out(h) for h in db.query(Hardware).order_by(Hardware.id).all()]


@app.post("/api/hardware")
def add_hardware(body: HardwareCreate, db: Session = Depends(get_db)):
    hardware = Hardware(
        vendor=body.vendor, name=body.name, device_type=body.device_type, architecture=body.architecture,
        sdk_name=body.sdk_name, sdk_version=body.sdk_version, driver_version=body.driver_version,
        memory_gb=body.memory_gb, is_demo=body.is_demo,
        capabilities_json=json.dumps(body.capabilities, ensure_ascii=False), status="registered"
    )
    db.add(hardware)
    db.commit()
    db.refresh(hardware)
    return hardware_out(hardware)


@app.get("/api/hardware/adapters")
def hardware_adapters():
    return list_adapters()


@app.get("/api/hardware/{hardware_id}/manifest")
def hardware_manifest(hardware_id: int, db: Session = Depends(get_db)):
    hardware = db.get(Hardware, hardware_id)
    if not hardware:
        raise HTTPException(404, "Hardware not found")
    adapter = get_adapter(hardware.vendor)
    return {"hardware": hardware_out(hardware), "adapter": adapter.manifest(), "probe": {"available": None, "message": "Use POST /api/hardware/probe to query the current worker environment."}}


@app.post("/api/hardware/probe")
def probe_hardware(vendor: str = Query(..., min_length=1, max_length=80)):
    result = get_adapter(vendor).probe()
    return {"vendor": vendor, **result, "probe_scope": "api_container_only", "hardware_state_updated": False}


@app.post("/api/hardware/{hardware_id}/probe")
def probe_registered_hardware(hardware_id: int, db: Session = Depends(get_db)):
    """Diagnostic-only probe of the API container; never promotes hardware state.

    Real device state must be established by a `probe_device` queue job on the
    dedicated Hardware Worker, where the vendor driver and device nodes live.
    """
    hardware = db.get(Hardware, hardware_id)
    if not hardware:
        raise HTTPException(404, "Hardware not found")
    from .adapters.registry import ADAPTERS
    adapter = ADAPTERS.get(hardware.vendor)
    if adapter is None:
        from .adapters.vendor import VendorAdapter
        adapter = VendorAdapter(hardware.vendor)
    result = adapter.probe()
    return {"hardware": hardware_out(hardware), "adapter": adapter.manifest(), "probe": result,
            "probe_scope": "api_container_only", "hardware_state_updated": False,
            "message": "该探测仅检查 API 容器环境；真实设备状态请通过 /api/hardware/jobs 提交 probe_device，由专用 Hardware Worker 验证。"}


@app.post("/api/hardware/jobs", status_code=202)
def create_hardware_execution_job(body: HardwareExecutionCreate, db: Session = Depends(get_db)):
    """Queue an allowlisted vendor operation for the dedicated Hardware Worker."""
    from .services.hardware_jobs import enqueue_hardware_job
    task = db.get(Task, body.task_id) if body.task_id else None
    if body.task_id and not task:
        raise HTTPException(404, "Task not found")
    if task and (task.project_id != body.project_id or task.hardware_id != body.hardware_id):
        raise HTTPException(400, "task/project/hardware scope mismatch")
    try:
        row = enqueue_hardware_job(db, project_id=body.project_id, hardware_id=body.hardware_id,
                                   operation=body.operation, request=body.request, task_id=body.task_id)
        db.commit(); db.refresh(row)
        return {"job_id": row.id, "project_id": row.project_id, "hardware_id": row.hardware_id,
                "task_id": row.task_id, "operation": row.operation, "status": row.status,
                "request_sha256": row.request_sha256, "created_at": dt(row.created_at)}
    except ValueError as exc:
        db.rollback(); raise HTTPException(400, str(exc))


@app.get("/api/hardware/jobs")
def list_hardware_execution_jobs(project_id: int | None = Query(default=None, ge=1),
                                 status: str | None = Query(default=None, max_length=24),
                                 limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)):
    q = db.query(HardwareExecutionJob)
    if project_id is not None: q = q.filter(HardwareExecutionJob.project_id == project_id)
    if status: q = q.filter(HardwareExecutionJob.status == status)
    rows = q.order_by(HardwareExecutionJob.created_at.desc()).limit(limit).all()
    return [{"job_id": x.id, "project_id": x.project_id, "hardware_id": x.hardware_id, "task_id": x.task_id,
             "operation": x.operation, "status": x.status, "progress": x.progress, "attempts": x.attempts,
             "worker_id": x.worker_id, "error": x.error, "created_at": dt(x.created_at),
             "started_at": dt(x.started_at), "finished_at": dt(x.finished_at)} for x in rows]


@app.get("/api/hardware/jobs/{job_id}")
def get_hardware_execution_job(job_id: int, db: Session = Depends(get_db)):
    row = db.get(HardwareExecutionJob, job_id)
    if not row: raise HTTPException(404, "Hardware execution job not found")
    result = json_load(row.result_json, {})
    from .services.hardware_jobs import verify_worker_attestation
    trusted = bool(row.status == "completed" and verify_worker_attestation(result.get("worker_attestation", {}), evidence=result))
    return {"job_id": row.id, "project_id": row.project_id, "hardware_id": row.hardware_id, "task_id": row.task_id,
            "operation": row.operation, "status": row.status, "progress": row.progress, "attempts": row.attempts,
            "worker_id": row.worker_id, "error": row.error, "trusted_attestation_valid": trusted,
            "result": result if trusted or row.status != "completed" else {"status": "evidence_rejected", "reason": "worker_attestation_invalid"},
            "created_at": dt(row.created_at), "started_at": dt(row.started_at), "heartbeat_at": dt(row.heartbeat_at), "finished_at": dt(row.finished_at)}


@app.get("/api/tasks")
def list_tasks(limit: int = Query(50, ge=1, le=200), status: str | None = None, project_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(Task)
    if status:
        query = query.filter(Task.status == status)
    if project_id:
        query = query.filter(Task.project_id == project_id)
    return [task_out(t) for t in query.order_by(desc(Task.created_at)).limit(limit).all()]


@app.post("/api/tasks")
def create_task(body: TaskCreate, db: Session = Depends(get_db)):
    allowed = {"adapt", "profile", "benchmark", "inference_tune", "quantize", "distill", "lighten", "kernel"}
    if body.task_type not in allowed:
        raise HTTPException(400, f"task_type must be one of {sorted(allowed)}")
    if len(json.dumps(body.inputs, ensure_ascii=False).encode("utf-8")) > 1_000_000:
        raise HTTPException(413, "Task input payload exceeds 1 MB")
    if body.project_id and not db.get(Project, body.project_id):
        raise HTTPException(404, "Project not found")
    if body.hardware_id and not db.get(Hardware, body.hardware_id):
        raise HTTPException(404, "Hardware not found")
    hardware_id = body.hardware_id
    if hardware_id is None and body.project_id:
        project = db.get(Project, body.project_id)
        hardware_id = project.target_hardware_id if project else None
    title = body.title or f"{body.task_type.replace('_', ' ').title()} task"
    task = Task(project_id=body.project_id, hardware_id=hardware_id, task_type=body.task_type, title=title, input_json=json.dumps(body.inputs, ensure_ascii=False))
    db.add(task)
    db.commit()
    db.refresh(task)
    return task_out(task)


@app.get("/api/tasks/{task_id}")
def get_task(task_id: int, db: Session = Depends(get_db)):
    task = db.get(Task, task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    return task_out(task)


@app.get("/api/tasks/{task_id}/events")
def task_events(task_id: int, after: int = Query(0, ge=0), db: Session = Depends(get_db)):
    task = db.get(Task, task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    logs = json_load(task.logs_json, [])
    return {"task_id": task_id, "events": logs[after:], "next_offset": len(logs), "status": task.status}


@app.post("/api/tasks/{task_id}/cancel")
def cancel_task(task_id: int, body: TaskCancelRequest | None = None, db: Session = Depends(get_db)):
    task = db.get(Task, task_id)
    if not task:
        raise HTTPException(404, "Task not found")
    if task.status in {"queued", "running"}:
        task.status = "cancelled"
        task.stage = "Cancelled"
        task.finished_at = utc_now()
        logs = json_load(task.logs_json, [])
        logs.append({"time": utc_now().isoformat(), "level": "warning", "message": f"取消请求已记录。{body.reason if body and body.reason else ''}".strip()})
        task.logs_json = json.dumps(logs[-500:], ensure_ascii=False)
        db.commit()
    return task_out(task)


@app.post("/api/tasks/{task_id}/retry")
def retry_task(task_id: int, db: Session = Depends(get_db)):
    old = db.get(Task, task_id)
    if not old:
        raise HTTPException(404, "Task not found")
    if old.status not in {"failed", "cancelled"}:
        raise HTTPException(409, "Only failed or cancelled tasks can be retried")
    task = Task(project_id=old.project_id, hardware_id=old.hardware_id, task_type=old.task_type, title=f"Retry · {old.title}", input_json=old.input_json)
    db.add(task)
    db.commit()
    db.refresh(task)
    return task_out(task)


@app.get("/api/kernels")
def list_kernels(vendor: str | None = None, operator: str | None = None, correctness: str | None = None, db: Session = Depends(get_db)):
    query = db.query(Kernel)
    if vendor:
        query = query.filter(Kernel.vendor == vendor)
    if operator:
        query = query.filter(Kernel.operator.ilike(f"%{operator}%"))
    if correctness:
        query = query.filter(Kernel.correctness == correctness)
    return [kernel_out(k) for k in query.order_by(desc(Kernel.created_at)).all()]


@app.post("/api/kernels")
def create_kernel(body: KernelCreate, db: Session = Depends(get_db)):
    kernel = Kernel(**body.model_dump())
    db.add(kernel)
    db.commit()
    db.refresh(kernel)
    return kernel_out(kernel, include_source=True)


@app.get("/api/kernels/{kernel_id}")
def get_kernel(kernel_id: int, db: Session = Depends(get_db)):
    kernel = db.get(Kernel, kernel_id)
    if not kernel:
        raise HTTPException(404, "Kernel not found")
    return kernel_out(kernel, include_source=True)


@app.get("/api/experiments")
def list_experiments(limit: int = Query(100, ge=1, le=500), category: str | None = None, project_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(Experiment)
    if category:
        query = query.filter(Experiment.category == category)
    if project_id:
        query = query.filter(Experiment.project_id == project_id)
    return [experiment_out(e) for e in query.order_by(desc(Experiment.created_at)).limit(limit).all()]


@app.post("/api/profiler/import")
async def import_profiler(vendor: str = Query(..., min_length=1, max_length=80), project_id: int | None = None, file: UploadFile = File(...), db: Session = Depends(get_db)):
    filename = Path(file.filename or "trace.json").name
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext not in {"csv", "json"}:
        raise HTTPException(400, "Only CSV and JSON profiler exports are supported")
    artifact_dir = ARTIFACT_DIR / "profiler"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_id = uuid.uuid4().hex
    artifact_path = artifact_dir / f"{artifact_id}.{ext}"
    try:
        await _save_upload(file, artifact_path, MAX_PROFILER_UPLOAD)
        if ext == "json":
            payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        else:
            with artifact_path.open("r", encoding="utf-8-sig", newline="") as stream:
                payload = list(csv.DictReader(stream))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        artifact_path.unlink(missing_ok=True)
        raise HTTPException(400, f"Cannot parse profiler export: {exc}")
    except Exception:
        artifact_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()
    if project_id and not db.get(Project, project_id):
        artifact_path.unlink(missing_ok=True)
        raise HTTPException(404, "Project not found")
    normalized = normalize_profiler_payload(vendor, payload)
    from .services.profiler import attribute_profile
    normalized["bottleneck_attribution"] = attribute_profile(normalized)
    normalized.pop("raw", None)  # Keep the original export as a separate artifact to avoid bloating DB rows.
    config = {"vendor": vendor, "filename": filename, "artifact_id": artifact_id, "artifact_format": ext, "normalizer_version": "1.0"}
    experiment = Experiment(project_id=project_id, category="profiler_import", name=f"{vendor} profiler import: {filename}", config_json=json.dumps(config, ensure_ascii=False), metrics_json=json.dumps(normalized, ensure_ascii=False))
    db.add(experiment)
    db.commit()
    db.refresh(experiment)
    return {"experiment_id": experiment.id, "vendor": vendor, "records": normalized.get("normalized", {}).get("row_count", 0), "normalized": normalized.get("normalized", {}), "unit_warnings": normalized.get("unit_warnings", []), "message": "Profiler export ingested. Only explicit units are normalized; raw export is retained as a downloadable artifact."}


@app.get("/api/profiler/summary")
def profiler_summary(project_id: int | None = None, db: Session = Depends(get_db)):
    query = db.query(Experiment).filter(Experiment.category == "profiler_import")
    if project_id:
        query = query.filter(Experiment.project_id == project_id)
    imports = query.order_by(desc(Experiment.created_at)).limit(100).all()
    kernels = {}
    vendors = {}
    row_count = 0
    for experiment in imports:
        metrics = json_load(experiment.metrics_json, {})
        normalized = metrics.get("normalized", {})
        row_count += int(normalized.get("row_count", 0))
        vendor = metrics.get("vendor", json_load(experiment.config_json, {}).get("vendor", "Unknown"))
        vendors[vendor] = vendors.get(vendor, 0) + int(normalized.get("row_count", 0))
        for item in normalized.get("kernel_summary", []):
            key = f"{vendor}:{item.get('name')}"
            existing = kernels.setdefault(key, {"vendor": vendor, "name": item.get("name"), "duration_us": 0.0, "event_count": 0})
            existing["duration_us"] += float(item.get("duration_us", 0) or 0)
            existing["event_count"] += int(item.get("event_count", 0) or 0)
    return {"imports": len(imports), "row_count": row_count, "rows_by_vendor": vendors, "top_kernels": sorted(kernels.values(), key=lambda x: x["duration_us"], reverse=True)[:50], "measurement_scope": "Imported profiler exports only; vendor-specific metric semantics remain subject to adapter validation."}


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: int, db: Session = Depends(get_db)):
    experiment = db.get(Experiment, experiment_id)
    if not experiment:
        raise HTTPException(404, "Experiment not found")
    return experiment_out(experiment)


@app.get("/api/artifacts/profiler/{artifact_id}")
def download_profiler_artifact(artifact_id: str, db: Session = Depends(get_db)):
    if not artifact_id.isalnum() or len(artifact_id) != 32:
        raise HTTPException(400, "Invalid artifact id")
    matching = db.query(Experiment).filter(Experiment.category == "profiler_import").all()
    record = next((e for e in matching if json_load(e.config_json, {}).get("artifact_id") == artifact_id), None)
    if not record:
        raise HTTPException(404, "Profiler artifact not found")
    ext = json_load(record.config_json, {}).get("artifact_format", "json")
    path = ARTIFACT_DIR / "profiler" / f"{artifact_id}.{ext}"
    if not path.is_file():
        raise HTTPException(404, "Profiler artifact file is missing")
    return FileResponse(path, filename=json_load(record.config_json, {}).get("filename", path.name), media_type="application/octet-stream")


@app.get("/api/capabilities")
def capabilities():
    return {
        "platform": "HeteroForge", "version": RELEASE_VERSION,
        "features": ["pluggable_agent_backend", "deepseek_harness_full_sdk_profile", "agent_turn_request_dto", "agent_server_owned_session_run_message_event", "legacy_agent_kernel_compatibility_backend", "model_factory_mcp_bridge", "atomic_multi_file_diff_approval", "project_scoped_evidence_model_router", "agent_worker_model_probe_queue", "versioned_vendor_execution_evidence_contract", "model_source_profile", "static_compatibility_scan", "evidence_based_adaptation_plan", "database_task_queue", "separate_worker", "agent_run_queue", "dedicated_agent_worker", "hardware_adapter_registry", "kernel_registry", "profiler_normalization", "workload_aware_inference_plan", "hardware_aware_model_lightening_plan", "hierarchical_agent_memory", "evidence_gated_memory_reflection", "working_memory_ttl_and_expiry", "evidence_preserving_context_compression", "bounded_agent_loop_controller", "otel_style_agent_spans_and_event_timeline", "agent_feedback_evaluation", "unified_hardware_aware_model_lightening", "pareto_candidate_selection_for_trusted_measurements", "difficulty_stratified_ucb_policy_learning", "dedicated_async_policy_worker", "immutable_policy_snapshot_cache", "nonblocking_run_hot_path_policy_selection", "central_super_agent_control_plane", "parallel_agent_runtime_oversight_rsi_coevolution_lanes", "safe_boundary_supervisory_directives", "evidence_backed_rsi_proposals", "cross_model_procedure_transfer", "model_factory_operator_optimization_domain", "model_factory_communication_context_optimization_domain", "model_factory_inference_flow_optimization_domain", "model_factory_task_scheduling_optimization_domain", "platform_owned_objective_metric_direction_and_nonregression_gates", "agent_server_session_contract_v1", "incremental_session_event_feed", "renderer_neutral_tool_call_evidence_contract"],
        "execution_capabilities": {"source_code_execution": False, "kernel_compile": False, "kernel_execute": False, "live_profiler_capture": False, "model_benchmark": False, "quantization_training": False, "pruning_execution": False, "distillation_training": False, "model_lightening_execution": False},
        "adapters": list_adapters(),
        "safety": "Uploaded source code is never executed by the API or planning Worker. Real device execution requires a separately deployed, sandboxed vendor Worker and an adapter implementing explicit capabilities.",
    }


# ---------------- Agentic control plane ----------------
from pydantic import BaseModel, Field

class AgentSessionCreate(BaseModel):
    project_id: int | None = None
    title: str = Field(default="AI Model Factory Workspace", max_length=240)

class AgentTurnRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)

class ApprovalDecision(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    note: str = Field(default="", max_length=2000)

class AgentMemoryCreate(BaseModel):
    scope: str = Field(default="project", pattern="^(project|session|workspace)$")
    project_id: int | None = None
    session_id: int | None = None
    memory_type: str = Field(default="semantic", pattern="^(working|semantic|procedural|episodic)$")
    key: str = Field(default="", max_length=240)
    content: str = Field(min_length=8, max_length=12000)
    tags: list[str] = Field(default_factory=list, max_length=32)
    confidence: float = Field(default=0.6, ge=0, le=1)
    importance: float = Field(default=0.5, ge=0, le=1)

class AgentMemoryDecision(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    note: str = Field(default="", max_length=1000)

class AgentFeedback(BaseModel):
    dimension: str = Field(pattern="^(correctness|helpfulness|tool_selection|memory_recall|safety|efficiency)$")
    score: float = Field(ge=0, le=1)
    note: str = Field(default="", max_length=2000)

class AgentModelEndpointCreate(BaseModel):
    project_id: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=160)
    provider: str = Field(pattern="^(openai_compatible|anthropic)$")
    base_url: str = Field(min_length=8, max_length=500)
    model: str = Field(min_length=1, max_length=200)
    api_key_env: str = Field(default="", max_length=128)
    context_window: int = Field(default=16000, ge=1024, le=2000000)
    max_output_tokens: int = Field(default=4096, ge=128, le=65536)
    priority: int = Field(default=0, ge=-10, le=10)
    task_types: list[str] = Field(default_factory=lambda: ["*"], max_length=20)
    capabilities: dict[str, bool] = Field(default_factory=dict)

class AgentModelEndpointStatus(BaseModel):
    status: str = Field(pattern="^(active|disabled)$")

@app.get("/api/agent/capabilities")
def agent_capabilities(db: Session = Depends(get_db)):
    from .agent_backends.registry import selected_backend_name
    from .agent_kernel.vendor_knowledge import load_catalog
    # DeepSeek Harness is installed in the dedicated Agent Worker image, not the
    # API image. Report the Worker heartbeat as the runtime source of truth.
    worker_status = _agent_worker_status_snapshot(db)
    backend_health = worker_status.get("agent_backend", {})
    worker_model = worker_status.get("model_runtime", {})
    provider_type = str(worker_model.get("environment_provider") or "project-scoped")
    provider_ready = bool(worker_model.get("environment_default_ready"))
    catalog = load_catalog()
    return {
        "kernel": "HeteroForge Agent Server",
        "version": RELEASE_VERSION,
        "agent_backend": {**backend_health, "selected": selected_backend_name(),
                          "worker_ready": bool(worker_status.get("available") and backend_health.get("available"))},
        "architecture": [
            "Agent Server owns the stable Session/Run/Message/Event contract and durable HeteroForge run records",
            "The Agent Worker uses a replaceable Agent Runtime; HeteroForge owns the stable Agent Server Session/Run/Event contract and the first-party native Shell",
            "The browser Agent Console is embedded in the HeteroForge business portal at the same-origin /dsh/ mount; the upstream Web runtime is managed behind the portal reverse proxy",
            "Model Factory capabilities are exposed through the Agent Server and authenticated MCP bridge, independent of the terminal or browser presentation",
            "The previous HeteroForge runtime is a compatibility backend selected only by explicit configuration; no silent fallback",
            "Four model-factory pipelines remain backend-neutral and are planned through capability discovery/matching/composition",
            "Hardware compile, execution, profiler capture and benchmarking remain evidence-gated HeteroForge Worker capabilities",
        ],
        "provider": {"configured": provider_ready, "type": provider_type,
                     "base_url_configured": provider_ready,
                     "model": worker_model.get("environment_model_hint")},
        "mcp_tools": [
            "hforge_get_project_context",
            "hforge_list_atomic_capabilities",
            "hforge_match_atomic_capabilities",
            "hforge_compose_model_factory_pipeline", "hforge_search_hardware_profiles", "hforge_get_hardware_profile",
            "hforge_search_model_profiles", "hforge_get_model_profile", "hforge_inspect_model_artifacts", "hforge_build_model_ir",
            "hforge_evaluate_model_hardware_compatibility", "hforge_recommend_kernel_level",
            "hforge_algorithm_evolution", "hforge_algorithm_atoms", "hforge_algorithm_reference", "hforge_recurrent_depth","hforge_treecode_reference", "hforge_list_atom_patterns", "hforge_plan_atom_patterns", "hforge_get_kernel_source_candidate",
            "hforge_inference_search_space", "hforge_kernel_rsi_action", "hforge_evaluate_kernel_validation_gate", "hforge_build_kernel_validation_plan",
        ],
        "model_routing": {"scope": "project", "configured_endpoints_managed_by": "project_admin",
                          "feedback_driven": True, "silent_agent_backend_fallback": False},
        "vendor_knowledge": {"catalog_version": catalog.get("catalog_version"),
                             "vendors": [{"id": key, "name": value["display_name"],
                                          "components": len(value["software_stack"])}
                                         for key, value in catalog["vendors"].items()]},
        "execution_capabilities": {"source_code_execution": "disposable_workspace_via_harness",
                                   "kernel_compile": "hardware_worker_only", "kernel_execute": "hardware_worker_only",
                                   "live_profiler_capture": "hardware_worker_only", "model_benchmark": "hardware_worker_only"},
        "safety": {"no_automatic_legacy_fallback": True,
                   "project_workspace": os.getenv("HETEROFORGE_DSH_PROJECT_WORKSPACE_ENABLED", "true").lower() in {"1", "true", "yes", "on"},
                   "workspace_kind": "disposable_copy_not_original_source",
                   "permission_mode": os.getenv("HETEROFORGE_DSH_PERMISSION_MODE", "workspace-write"),
                   "telemetry_mode": os.getenv("HETEROFORGE_DSH_TELEMETRY_MODE", "DISABLED")},
        "queue": {"separate_worker_required": True, "run_statuses": ["queued", "running", "completed", "failed"],
                  "execution_backend": selected_backend_name()},
    }


@app.get("/api/agent/mcp/tools")
def agent_mcp_tools():
    """Return HeteroForge Model Factory MCP tools for a local DSH client.

    Protected by the normal API auth middleware. Metadata-only capability
    discovery: external plugin code is not loaded inside the API process.
    """
    from .agent_backends.mcp_server import _tool_specs
    return {"server": "heteroforge-model-factory", "version": RELEASE_VERSION, "tools": _tool_specs()}


@app.post("/api/agent/mcp/tools/call")
def agent_mcp_tool_call(body: dict, request: Request):
    """Call the current read-only HeteroForge MCP planning/discovery surface."""
    name = str(body.get("name") or "").strip()
    arguments = body.get("arguments") if isinstance(body.get("arguments"), dict) else {}
    project_id = body.get("project_id")
    if project_id is not None and (isinstance(project_id, bool) or not isinstance(project_id, int) or project_id < 1):
        raise HTTPException(422, "project_id must be a positive integer")
    allowed = {"hforge_get_project_context", "hforge_list_atomic_capabilities",
               "hforge_match_atomic_capabilities", "hforge_compose_model_factory_pipeline",
               "hforge_search_hardware_profiles", "hforge_get_hardware_profile", "hforge_search_model_profiles",
               "hforge_get_model_profile", "hforge_inspect_model_artifacts", "hforge_build_model_ir", "hforge_evaluate_model_hardware_compatibility",
               "hforge_recommend_kernel_level", "hforge_inference_search_space", "hforge_kernel_rsi_action", "hforge_evaluate_kernel_validation_gate", "hforge_build_kernel_validation_plan",
               "hforge_algorithm_evolution", "hforge_algorithm_atoms", "hforge_algorithm_reference", "hforge_recurrent_depth","hforge_treecode_reference", "hforge_list_atom_patterns", "hforge_plan_atom_patterns", "hforge_get_kernel_source_candidate", "hforge_search_model_atoms", "hforge_get_model_atom_profile", "hforge_search_inference_engines",
               "hforge_get_inference_engine_profile", "hforge_search_inference_operators", "hforge_get_model_knowledge_graph",
               "hforge_analyze_model_engine_hardware_path"}
    if name not in allowed:
        raise HTTPException(404, "Unknown HeteroForge MCP tool")
    if name in {"hforge_recurrent_depth","hforge_treecode_reference","hforge_algorithm_reference"} and request.state.principal.role not in {"operator", "admin"}:
        raise HTTPException(403, "Operator role required for CPU reference computation")
    from .services.treecode_attention import ReferenceBusy
    try:
        from .agent_backends.mcp_server import _call_tool, _text_result
        value = _call_tool(name, arguments, project_id_override=project_id, load_code=False)
        return {"name": name, "result": _text_result(value)}
    except ReferenceBusy as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After":"1"}) from exc
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        log.exception("HeteroForge MCP tool call failed: %s", name)
        raise HTTPException(500, f"HeteroForge MCP tool failed: {type(exc).__name__}") from exc


@app.get("/api/agent/skills")
def list_agent_skills(q: str = "", limit: int = Query(default=20, ge=1, le=30)):
    from .agent_kernel.skill_registry import discover_skills
    return {"loading_strategy":"metadata_first_full_content_on_demand","skills":discover_skills(q,limit)}


def _model_endpoint_out(row: AgentModelEndpoint):
    return {"id":row.id,"project_id":row.project_id,"name":row.name,"provider":row.provider,"base_url":row.base_url,
            "model":row.model,"worker_secret_reference_present":bool(row.api_key_env), "api_key_configured":None,
            "context_window":row.context_window,"max_output_tokens":row.max_output_tokens,"priority":row.priority,
            "task_types":json_load(row.task_types_json,[]),"capabilities":json_load(row.capabilities_json,{}),
            "verified_capabilities":json_load(row.verified_capabilities_json,{}),"stats":json_load(row.stats_json,{}),
            "status":row.status,"last_used_at":dt(row.last_used_at),"created_at":dt(row.created_at)}

@app.get("/api/agent/models")
def list_agent_model_endpoints(project_id: int = Query(..., ge=1), db: Session = Depends(get_db)):
    if not db.get(Project,project_id): raise HTTPException(404,"Project not found")
    rows=db.query(AgentModelEndpoint).filter(AgentModelEndpoint.project_id==project_id).order_by(AgentModelEndpoint.priority.desc(),AgentModelEndpoint.id.asc()).all()
    from .agent_kernel.model_router import rank_model_endpoints
    return {"endpoints":[_model_endpoint_out(x) for x in rows],"routing_preview":rank_model_endpoints(db,project_id,"general agent request",0)}

@app.post("/api/agent/models")
def create_agent_model_endpoint(body: AgentModelEndpointCreate, db: Session = Depends(get_db)):
    from .agent_kernel.model_router import validate_endpoint_url, validate_secret_env_name
    if not db.get(Project,body.project_id): raise HTTPException(404,"Project not found")
    try:
        url=validate_endpoint_url(body.base_url)
        secret_env=validate_secret_env_name(body.api_key_env)
    except ValueError as exc: raise HTTPException(400,str(exc))
    allowed_caps={"code_generation","kernel_reasoning","technical_reasoning","general_reasoning","structured_output","tool_calling","long_context","chinese"}
    if set(body.capabilities)-allowed_caps: raise HTTPException(400,"Unknown capability key")
    allowed_tasks={"*","code_engineering","kernel_engineering","model_lightening","hardware_analysis","inference_optimization","general"}
    if not body.task_types or set(body.task_types)-allowed_tasks: raise HTTPException(400,"Unknown or empty task_types")
    if body.provider=="anthropic" and not secret_env: raise HTTPException(400,"Anthropic endpoint requires api_key_env")
    duplicate=db.query(AgentModelEndpoint).filter(AgentModelEndpoint.project_id==body.project_id,AgentModelEndpoint.name==body.name).first()
    if duplicate: raise HTTPException(409,"An endpoint with this name already exists in this project")
    row=AgentModelEndpoint(project_id=body.project_id,name=body.name,provider=body.provider,base_url=url,model=body.model,
        api_key_env=secret_env,context_window=body.context_window,max_output_tokens=body.max_output_tokens,priority=body.priority,
        task_types_json=json.dumps(body.task_types,ensure_ascii=False),capabilities_json=json.dumps(body.capabilities,ensure_ascii=False),
        verified_capabilities_json="{}",stats_json=json.dumps({"success_count":0,"failure_count":0,"quality_ema":0.5},ensure_ascii=False),status="active")
    db.add(row);db.commit();db.refresh(row)
    return _model_endpoint_out(row)

@app.patch("/api/agent/models/{endpoint_id}")
def update_agent_model_endpoint(endpoint_id: int, body: AgentModelEndpointStatus, db: Session = Depends(get_db)):
    row=db.get(AgentModelEndpoint,endpoint_id)
    if not row: raise HTTPException(404,"Model endpoint not found")
    row.status=body.status;db.commit();db.refresh(row);return _model_endpoint_out(row)

@app.post("/api/agent/models/{endpoint_id}/probe", status_code=202)
def probe_agent_model_endpoint(endpoint_id: int, db: Session = Depends(get_db)):
    """Queue a smoke probe; API never resolves provider credentials."""
    row=db.get(AgentModelEndpoint,endpoint_id)
    if not row: raise HTTPException(404,"Model endpoint not found")
    job=AgentModelProbe(project_id=row.project_id,endpoint_id=row.id,status="queued")
    db.add(job);db.commit();db.refresh(job)
    return {"probe_id":job.id,"endpoint_id":row.id,"status":"queued",
            "note":"Probe is executed asynchronously by the secret-bearing Agent Worker. It validates only basic text generation."}

@app.get("/api/agent/model-probes/{probe_id}")
def get_agent_model_probe(probe_id: int, db: Session = Depends(get_db)):
    row=db.get(AgentModelProbe,probe_id)
    if not row: raise HTTPException(404,"Model probe not found")
    return {"probe_id":row.id,"endpoint_id":row.endpoint_id,"project_id":row.project_id,"status":row.status,
            "attempts":row.attempts,"result":json_load(row.result_json,{}),"error":row.error,
            "created_at":dt(row.created_at),"started_at":dt(row.started_at),"finished_at":dt(row.finished_at)}

@app.get("/api/projects/{project_id}/agent/workspace")
def get_project_agent_workspace(project_id: int, db: Session = Depends(get_db)):
    project=db.get(Project,project_id)
    if not project: raise HTTPException(404,"Project not found")
    if os.getenv("HETEROFORGE_AGENT_CODE_WORKSPACE_ENABLED","false").lower() not in {"1","true","yes","on"}:
        raise HTTPException(403,"Code workspace is disabled")
    from .agent_kernel.workspace import list_workspace_files
    try: return list_workspace_files(project)
    except Exception as exc: raise HTTPException(400,str(exc))

@app.get("/api/projects/{project_id}/agent/workspace/export")
def export_project_agent_workspace(project_id: int, db: Session = Depends(get_db)):
    project=db.get(Project,project_id)
    if not project: raise HTTPException(404,"Project not found")
    if os.getenv("HETEROFORGE_AGENT_CODE_WORKSPACE_ENABLED","false").lower() not in {"1","true","yes","on"}:
        raise HTTPException(403,"Code workspace is disabled")
    from .agent_kernel.workspace import export_workspace_zip
    try:
        content, manifest=export_workspace_zip(project)
    except Exception as exc:
        raise HTTPException(400,str(exc))
    filename=f"heteroforge-project-{project_id}-workspace.zip"
    return Response(content=content,media_type="application/zip",headers={
        "Content-Disposition":f'attachment; filename="{filename}"',
        "X-HeteroForge-Workspace-Files":str(manifest["file_count"]),
        "X-HeteroForge-Workspace-Source": "disposable-copy"})

@app.get("/api/projects/{project_id}/agent/code-changes")
def list_project_agent_code_changes(project_id: int, db: Session = Depends(get_db)):
    if not db.get(Project,project_id): raise HTTPException(404,"Project not found")
    from .agent_kernel.workspace import code_change_dict
    rows=db.query(AgentCodeChange).filter(AgentCodeChange.project_id==project_id).order_by(AgentCodeChange.created_at.desc()).limit(100).all()
    return [code_change_dict(x) for x in rows]

@app.get("/api/agent/sessions")
def list_agent_sessions(db: Session = Depends(get_db)):
    rows=db.query(AgentSession).filter(AgentSession.status != "benchmark").order_by(AgentSession.updated_at.desc()).limit(100).all()
    return [{"id":x.id,"project_id":x.project_id,"title":x.title,"status":x.status,"created_at":dt(x.created_at),"updated_at":dt(x.updated_at)} for x in rows]

@app.post("/api/agent/sessions")
def create_agent_session(body: AgentSessionCreate, db: Session = Depends(get_db)):
    if body.project_id and not db.get(Project,body.project_id): raise HTTPException(404,"Project not found")
    x=AgentSession(project_id=body.project_id,title=body.title)
    db.add(x);db.commit();db.refresh(x)
    return {"id":x.id,"project_id":x.project_id,"title":x.title,"status":x.status}

def _agent_worker_status_snapshot(db: Session, project_id: int | None = None) -> dict[str, Any]:
    """Single source of truth for Agent Worker liveness, used by status and enqueue."""
    row = db.query(AgentPolicyWorkerState).filter_by(state_key="agent_worker_heartbeat").first()
    payload = json_load(row.state_value, {}) if row else {}
    heartbeat_text = payload.get("heartbeat_at")
    heartbeat_at = None
    age_seconds = None
    if heartbeat_text:
        try:
            heartbeat_at = datetime.fromisoformat(str(heartbeat_text).replace("Z", "+00:00"))
            if heartbeat_at.tzinfo is None:
                heartbeat_at = heartbeat_at.replace(tzinfo=timezone.utc)
            age_seconds = max(0.0, (utc_now() - heartbeat_at).total_seconds())
        except (TypeError, ValueError):
            heartbeat_at = None
    stale_after = max(15, int(os.getenv("HETEROFORGE_AGENT_WORKER_HEARTBEAT_STALE_SECONDS", "20")))
    worker_state = str(payload.get("status") or "not_seen")
    available = bool(worker_state in {"idle", "running", "busy"} and age_seconds is not None and age_seconds <= stale_after)
    reason = None if available else (
        "worker_starting" if worker_state == "starting" else
        "worker_stopped" if worker_state == "stopped" else
        "heartbeat_stale" if age_seconds is not None and age_seconds > stale_after else
        "heartbeat_missing_or_invalid"
    )
    model_runtime = payload.get("model_runtime") if isinstance(payload.get("model_runtime"), dict) else {}
    agent_backend = payload.get("agent_backend") if isinstance(payload.get("agent_backend"), dict) else {}
    selected_backend = str(agent_backend.get("selected") or os.getenv("HETEROFORGE_AGENT_BACKEND", "deepseek_harness")).lower()
    backend_reported = bool(agent_backend)
    backend_available = bool(agent_backend.get("available")) if backend_reported else False
    ready_project_ids = {int(value) for value in model_runtime.get("ready_project_ids", []) if str(value).isdigit()}
    project_endpoint_ready = bool(project_id and int(project_id) in ready_project_ids)
    environment_default_ready = bool(model_runtime.get("environment_default_ready"))
    model_ready = environment_default_ready or project_endpoint_ready
    model_reason = None if model_ready else (
        "no_llm_endpoint_for_session" if project_id else "no_global_llm_endpoint"
    )
    backend_reason = agent_backend.get("reason") if backend_reported else "agent_backend_not_reported_by_worker"
    backend_ready = available and backend_available
    accepts = backend_ready and (selected_backend != "deepseek_harness" or model_ready)
    return {
        "available": available,
        "accepting_runs": accepts,
        "agent_backend": {**agent_backend, "selected": selected_backend, "available": backend_available,
                          "worker_ready": backend_ready, "reason": backend_reason},
        "model_runtime": {
            "ready": model_ready,
            "mode": "external_llm" if model_ready else "not_configured",
            "reason": model_reason,
            "project_id": project_id,
            "environment_default_ready": environment_default_ready,
            "environment_provider": model_runtime.get("environment_provider"),
            "environment_model_hint": model_runtime.get("environment_model_hint"),
            "project_endpoint_ready": project_endpoint_ready,
            "active_project_endpoint_count": int(model_runtime.get("active_project_endpoint_count", 0)),
        },
        "status": worker_state,
        "reason": reason,
        "heartbeat_at": heartbeat_at.isoformat() if heartbeat_at else None,
        "heartbeat_age_seconds": round(age_seconds, 2) if age_seconds is not None else None,
        "stale_after_seconds": stale_after,
        "pid": payload.get("pid"),
        "hostname": payload.get("hostname"),
        "current_run_id": payload.get("current_run_id"),
        "queued_runs": int(db.query(AgentRun).filter(AgentRun.status == "queued").count()),
        "running_runs": int(db.query(AgentRun).filter(AgentRun.status == "running").count()),
    }


@app.get("/api/agent/worker/status")
def get_agent_worker_status(project_id: int | None = Query(default=None), db: Session = Depends(get_db)):
    """Report Agent Worker liveness and whether this project can reach a configured LLM."""
    if project_id is not None and not db.get(Project, project_id):
        raise HTTPException(404, "Project not found")
    return _agent_worker_status_snapshot(db, project_id=project_id)


@app.get("/api/agent/sessions/{session_id}")
def get_agent_session(session_id: int, db: Session = Depends(get_db)):
    x=db.get(AgentSession,session_id)
    if not x: raise HTTPException(404,"Agent session not found")
    messages=db.query(AgentMessage).filter(AgentMessage.session_id==session_id).order_by(AgentMessage.id).all()
    approvals=db.query(AgentApproval).filter(AgentApproval.session_id==session_id).order_by(AgentApproval.id.desc()).all()
    active_run=db.query(AgentRun).filter(AgentRun.session_id==session_id,AgentRun.status.in_(["queued","running"])).order_by(AgentRun.id.desc()).first()
    run_out={"id":active_run.id,"session_id":active_run.session_id,"status":active_run.status,"user_message":active_run.user_message,"created_at":dt(active_run.created_at)} if active_run else None
    trace_events=db.query(AgentTraceEvent).filter(AgentTraceEvent.session_id==session_id).order_by(AgentTraceEvent.id.desc()).limit(200).all()[::-1]
    recent_memories=db.query(AgentMemory).filter(AgentMemory.session_id==session_id,AgentMemory.status.in_(["active","candidate"])).order_by(AgentMemory.updated_at.desc()).limit(40).all()
    # One authoritative session snapshot for every client (ForgeShell, desktop and API consumers).
    # Keep the payload bounded while including the data needed to render a real conversation timeline.
    runs=db.query(AgentRun).filter(AgentRun.session_id==session_id).order_by(AgentRun.id.desc()).limit(50).all()
    code_changes=[]
    if x.project_id:
        code_changes=db.query(AgentCodeChange).filter(AgentCodeChange.session_id==session_id).order_by(AgentCodeChange.created_at.desc()).limit(30).all()
    run_ids=[r.id for r in runs]
    factory_campaigns=db.query(ModelFactoryOptimizationJob).filter(ModelFactoryOptimizationJob.created_by_run_id.in_(run_ids)).order_by(ModelFactoryOptimizationJob.updated_at.desc()).limit(100).all() if run_ids else []
    return {"contract_version":"1.0","id":x.id,"project_id":x.project_id,"title":x.title,"status":x.status,"active_run":run_out,
            "event_cursor":trace_events[-1].id if trace_events else 0,
            "messages":[{"id":m.id,"run_id":m.run_id,"role":m.role,"content":m.content,"metadata":json_load(m.metadata_json,{}),"created_at":dt(m.created_at)} for m in messages],
            "runs":[{"id":r.id,"status":r.status,"user_message":r.user_message,"result":json_load(r.result_json,{}),"error":r.error,"attempts":r.attempts,"created_at":dt(r.created_at),"started_at":dt(r.started_at),"finished_at":dt(r.finished_at)} for r in reversed(runs)],
            "approvals":[{"id":a.id,"run_id":a.run_id,"title":a.title,"action_type":a.action_type,"payload":json_load(a.payload_json,{}),"status":a.status,"decision_note":a.decision_note,"created_at":dt(a.created_at),"decided_at":dt(a.decided_at)} for a in approvals],
            "trace_events":[{"id":e.id,"run_id":e.run_id,"event_type":e.event_type,"name":e.name,"status":e.status,"details":json_load(e.details_json,{}),"created_at":dt(e.created_at)} for e in trace_events],
            "code_changes":[{"id":c.id,"run_id":c.run_id,"relative_path":c.relative_path,"status":c.status,"diff_text":(c.diff_text or "")[:60000],"diff_chars":len(c.diff_text or ""),"diff_truncated":len(c.diff_text or "")>60000,"before_hash":c.before_hash,"after_hash":c.after_hash,"created_at":dt(c.created_at)} for c in code_changes],
            "factory_campaigns":[{"id":c.id,"run_id":c.created_by_run_id,"project_id":c.project_id,"hardware_id":c.hardware_id,"hardware_job_id":c.hardware_job_id,"module_type":c.module_type,"title":c.title,"objective":c.objective,"status":c.status,"plan":json_load(c.plan_json,{}),"result":json_load(c.result_json,{})} for c in factory_campaigns],
            "memories":[{"id":m.id,"memory_type":m.memory_type,"key":m.key,"content":m.content,"status":m.status,"confidence":m.confidence,"importance":m.importance,"created_at":dt(m.created_at)} for m in recent_memories]}

@app.get("/api/agent/sessions/{session_id}/events")
def get_agent_session_events(session_id: int, after_id: int = Query(default=0, ge=0), limit: int = Query(default=200, ge=1, le=1000), db: Session = Depends(get_db)):
    """Incremental, session-scoped event feed shared by ForgeShell and desktop clients."""
    if not db.get(AgentSession, session_id):
        raise HTTPException(404, "Agent session not found")
    rows=(db.query(AgentTraceEvent)
          .filter(AgentTraceEvent.session_id==session_id, AgentTraceEvent.id>after_id)
          .order_by(AgentTraceEvent.id.asc()).limit(limit).all())
    return {"contract_version":"1.0","session_id":session_id,
            "events":[{"id":e.id,"run_id":e.run_id,"event_type":e.event_type,"name":e.name,
                        "status":e.status,"details":json_load(e.details_json,{}),"created_at":dt(e.created_at)} for e in rows],
            "next_cursor":rows[-1].id if rows else after_id,
            "has_more":len(rows)==limit}

@app.post("/api/agent/sessions/{session_id}/turn", status_code=202)
def agent_turn(session_id: int, body: AgentTurnRequest, db: Session = Depends(get_db)):
    session=db.get(AgentSession,session_id)
    if not session: raise HTTPException(404,"Agent session not found")
    worker = _agent_worker_status_snapshot(db, project_id=session.project_id)
    if not worker["available"]:
        raise HTTPException(
            status_code=503,
            detail=(
                "Agent execution is unavailable: the Agent Worker is not online "
                f"(state={worker['status']}, reason={worker['reason']}). "
                "Start or restart the heteroforge-agent-worker service and wait for its heartbeat. "
                "No Run was queued and this message was not accepted."
            ),
            headers={"Retry-After": "5"},
        )
    if not worker.get("agent_backend", {}).get("worker_ready"):
        raise HTTPException(status_code=503, detail={
            "code": "agent_backend_unavailable",
            "backend": worker.get("agent_backend", {}).get("selected", "deepseek_harness"),
            "reason": worker.get("agent_backend", {}).get("reason"),
            "message": "Selected Agent Harness is unavailable in Agent Worker; no legacy runtime fallback is performed and no Run was queued.",
        }, headers={"Retry-After": "15"})
    if worker.get("agent_backend", {}).get("selected") == "deepseek_harness" and not worker.get("model_runtime", {}).get("ready"):
        raise HTTPException(status_code=503, detail={
            "code": "agent_model_route_unavailable",
            "reason": worker.get("model_runtime", {}).get("reason"),
            "message": "DeepSeek Harness has no configured model route for this session; no Run was queued.",
        }, headers={"Retry-After": "15"})
    in_flight=db.query(AgentRun.id).filter(AgentRun.session_id==session_id,AgentRun.status.in_(["queued","running"])).first()
    if in_flight: raise HTTPException(409,"This Agent session already has a queued or running turn")
    # Atomic session-state transition prevents two API processes from enqueueing concurrent turns.
    claimed=db.execute(
        update(AgentSession).where(AgentSession.id==session_id,AgentSession.status!="running").values(
            status="running",updated_at=utc_now()
        )
    )
    if claimed.rowcount != 1:
        db.rollback()
        raise HTTPException(409,"This Agent session is already running")
    run=AgentRun(session_id=session_id,user_message=body.message,status="queued")
    db.add(run);db.flush()
    # Persist the user's turn at enqueue time, not when a worker eventually claims it.
    # This makes the accepted request visible even while the queue is waiting and
    # ensures a disconnected worker cannot make the submitted prompt disappear.
    existing_user = db.query(AgentMessage.id).filter(
        AgentMessage.run_id == run.id, AgentMessage.role == "user"
    ).first()
    if not existing_user:
        db.add(AgentMessage(session_id=session_id, role="user", content=body.message,
                            metadata_json=json.dumps({"status": "queued", "run_id": run.id}, ensure_ascii=False),
                            run_id=run.id))
    db.add(AgentTraceEvent(session_id=session_id, run_id=run.id, event_type="run",
                           name="run_queued", status="queued",
                           details_json=json.dumps({"queue": "agent_run_queue", "worker_required": True}, ensure_ascii=False)))
    from .agent_kernel.task_intelligence import assess_task
    from .agent_kernel.super_agent import create_control_plane
    assessment=assess_task(body.message)
    create_control_plane(db,run,session,assessment)
    db.commit();db.refresh(run)
    return {"run_id":run.id,"session_id":session_id,"status":run.status,
            "control_plane":"super-agent-1.0","parallel_lanes":["runtime","oversight","rsi","coevolution"],
            "message":"Agent turn accepted; SuperAgent has initialized the parallel control lanes."}

@app.get("/api/agent/runs/{run_id}")
def get_agent_run(run_id: int, db: Session = Depends(get_db)):
    """Return one self-contained Run snapshot for robust terminal/desktop reconciliation.

    The Run endpoint is the critical execution contract. Conversation clients must
    not need a second, optional events/messages request to render progress or the
    final answer. Dedicated event feeds remain available for incremental updates.
    """
    run=db.get(AgentRun,run_id)
    if not run: raise HTTPException(404,"Agent run not found")
    assistant = (db.query(AgentMessage)
                 .filter(AgentMessage.run_id == run_id, AgentMessage.role == "assistant")
                 .order_by(AgentMessage.id.desc()).first())
    trace_events = (db.query(AgentTraceEvent)
                    .filter(AgentTraceEvent.run_id == run_id)
                    .order_by(AgentTraceEvent.id.desc()).limit(250).all())
    trace_events.reverse()
    return {
        "contract_version":"1.1",
        "id":run.id,
        "session_id":run.session_id,
        "user_message":run.user_message,
        "status":run.status,
        "result":json_load(run.result_json,{}),
        "assistant_message":({
            "id":assistant.id,"run_id":assistant.run_id,"role":assistant.role,
            "content":assistant.content,"metadata":json_load(assistant.metadata_json,{}),
            "created_at":dt(assistant.created_at),
        } if assistant else None),
        "trace_events":[{
            "id":event.id,"run_id":event.run_id,"session_id":event.session_id,
            "event_type":event.event_type,"name":event.name,"status":event.status,
            "details":json_load(event.details_json,{}),"created_at":dt(event.created_at),
        } for event in trace_events],
        "error":run.error,
        "attempts":run.attempts,
        "model_endpoint_id":run.model_endpoint_id,
        "model_task_category":run.model_task_category,
        "created_at":dt(run.created_at),
        "started_at":dt(run.started_at),
        "heartbeat_at":dt(run.heartbeat_at),
        "finished_at":dt(run.finished_at),
    }

@app.get("/api/agent/runs/{run_id}/events")
def get_agent_run_events(run_id: int, db: Session = Depends(get_db)):
    run=db.get(AgentRun,run_id)
    if not run: raise HTTPException(404,"Agent run not found")
    rows=db.query(AgentTraceEvent).filter(AgentTraceEvent.run_id==run_id).order_by(AgentTraceEvent.id).all()
    return [{"id":e.id,"run_id":e.run_id,"session_id":e.session_id,"event_type":e.event_type,
             "name":e.name,"status":e.status,"details":json_load(e.details_json,{}),"created_at":dt(e.created_at)} for e in rows]


@app.get("/api/agent/memory")
def list_agent_memory(project_id: int | None = None, session_id: int | None = None, status: str | None = None, memory_type: str | None = None, scope: str | None = None, db: Session = Depends(get_db)):
    from .agent_kernel.memory import memory_dict
    if project_id and not db.get(Project,project_id): raise HTTPException(404,"Project not found")
    if session_id and not db.get(AgentSession,session_id): raise HTTPException(404,"Agent session not found")
    q=db.query(AgentMemory)
    if project_id: q=q.filter(or_(AgentMemory.project_id==project_id, AgentMemory.scope=="workspace"))
    elif session_id: q=q.filter(or_(AgentMemory.session_id==session_id, AgentMemory.scope=="workspace"))
    if scope: q=q.filter(AgentMemory.scope==scope)
    if status: q=q.filter(AgentMemory.status==status)
    if memory_type: q=q.filter(AgentMemory.memory_type==memory_type)
    rows=q.order_by(AgentMemory.updated_at.desc()).limit(300).all()
    return [memory_dict(x) for x in rows]

@app.post("/api/agent/memory")
def create_agent_memory(body: AgentMemoryCreate, db: Session = Depends(get_db)):
    from .agent_kernel.memory import create_memory, memory_dict
    session=db.get(AgentSession,body.session_id) if body.session_id else None
    if body.session_id and not session: raise HTTPException(404,"Agent session not found")
    project_id=body.project_id or (session.project_id if session else None)
    if body.scope=="project":
        if not project_id or not db.get(Project,project_id): raise HTTPException(400,"A valid project_id is required for project-scoped memory")
        if session and session.project_id and session.project_id!=project_id: raise HTTPException(403,"Memory is outside the session project scope")
        scope_id=project_id
    elif body.scope=="workspace":
        scope_id=1; project_id=None; session=None
    else:
        if not session: raise HTTPException(400,"A session_id is required for session-scoped memory")
        scope_id=session.id;project_id=session.project_id
    row=create_memory(db,scope=body.scope,scope_id=scope_id,project_id=project_id,session_id=session.id if session else None,
        memory_type=body.memory_type,key=body.key,content=body.content,tags=body.tags,confidence=body.confidence,
        importance=body.importance,provenance={"kind":"human_created"},status="candidate")
    db.commit();db.refresh(row)
    return memory_dict(row)

@app.post("/api/agent/memory/consolidate")
def consolidate_agent_memory(project_id: int | None = None, session_id: int | None = None, db: Session = Depends(get_db)):
    from .agent_kernel.memory import consolidate_episodes
    if project_id and not db.get(Project,project_id): raise HTTPException(404,"Project not found")
    if not project_id and not session_id: raise HTTPException(400,"project_id or session_id is required")
    result=consolidate_episodes(db,project_id=project_id,session_id=session_id);db.commit();return result

@app.post("/api/agent/memory/{memory_id}/decision")
def decide_agent_memory(memory_id: int, body: AgentMemoryDecision, db: Session = Depends(get_db)):
    from .agent_kernel.memory import decide_memory, memory_dict
    try: row=decide_memory(db,memory_id,body.decision,body.note);db.commit();db.refresh(row);return memory_dict(row)
    except ValueError as exc: raise HTTPException(404 if "not found" in str(exc) else 409,str(exc))

@app.post("/api/agent/memory/{memory_id}/forget")
def forget_agent_memory(memory_id: int, db: Session = Depends(get_db)):
    from .agent_kernel.memory import forget_memory, memory_dict
    try: row=forget_memory(db,memory_id);db.commit();db.refresh(row);return memory_dict(row)
    except ValueError as exc: raise HTTPException(404,str(exc))

@app.get("/api/agent/observability/overview")
def agent_observability_overview(hours: int = Query(default=24, ge=1, le=720), db: Session = Depends(get_db)):
    from .agent_kernel.observability import observability_overview
    return observability_overview(db,hours)

@app.get("/api/agent/runs/{run_id}/spans")
def get_agent_run_spans(run_id: int, db: Session = Depends(get_db)):
    run=db.get(AgentRun,run_id)
    if not run: raise HTTPException(404,"Agent run not found")
    rows=db.query(AgentSpan).filter(AgentSpan.run_id==run_id).order_by(AgentSpan.started_at.asc()).all()
    return [{"id":x.id,"trace_id":x.trace_id,"span_id":x.span_id,"parent_span_id":x.parent_span_id,"name":x.name,"kind":x.kind,"status":x.status,"started_at":dt(x.started_at),"ended_at":dt(x.ended_at),"duration_ms":x.duration_ms,"input_summary":x.input_summary,"output_summary":x.output_summary,"attributes":json_load(x.attributes_json,{}),"tokens_input":x.tokens_input,"tokens_output":x.tokens_output} for x in rows]

@app.get("/api/agent/context/snapshots")
def list_agent_context_snapshots(session_id: int | None = None, run_id: int | None = None, limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)):
    q=db.query(AgentContextSnapshot)
    if session_id: q=q.filter(AgentContextSnapshot.session_id==session_id)
    if run_id: q=q.filter(AgentContextSnapshot.run_id==run_id)
    rows=q.order_by(AgentContextSnapshot.created_at.desc()).limit(limit).all()
    return [{"id":x.id,"session_id":x.session_id,"run_id":x.run_id,"strategy":x.strategy,"summary":x.summary,
        "source_message_ids":json_load(x.source_message_ids_json,[]),"source_digest":x.source_digest,
        "original_tokens":x.original_tokens,"compressed_tokens":x.compressed_tokens,"compression_ratio":x.compression_ratio,"created_at":dt(x.created_at)} for x in rows]

@app.post("/api/agent/runs/{run_id}/feedback")
def add_agent_feedback(run_id: int, body: AgentFeedback, db: Session = Depends(get_db)):
    run=db.get(AgentRun,run_id)
    if not run: raise HTTPException(404,"Agent run not found")
    row=AgentEvaluation(run_id=run_id,session_id=run.session_id,dimension=body.dimension,score=body.score,evaluator="human",note=body.note)
    db.add(row)
    db.flush()  # Include the newest feedback dimension before computing the Run mean.
    from .agent_kernel.strategy import record_strategy_outcome
    from .agent_kernel.policy_learning import enqueue_strategy_feedback
    scores = [float(x.score) for x in db.query(AgentEvaluation).filter(AgentEvaluation.run_id == run_id, AgentEvaluation.evaluator == "human").all()]
    feedback_score=(sum(scores) / len(scores)) if scores else body.score
    # UCB reward aggregation is deliberately deferred to the isolated policy-worker process.
    record_strategy_outcome(db, run_id, status="completed")
    policy_event = enqueue_strategy_feedback(db, run_id)
    from .agent_kernel.skill_deployments import record_outcome as record_skill_outcome
    record_skill_outcome(db, run_id, "scored", feedback_score)
    from .agent_kernel.transfer_experiences import record_feedback as record_transfer_feedback
    updated_experiences = record_transfer_feedback(db, run_id, feedback_score)
    if body.score <= 0.35:
        from .agent_kernel.task_intelligence import record_failure_case
        record_failure_case(db, run, "user_feedback_low_quality: " + (body.note or body.dimension))
    if run.model_endpoint_id:
        from .agent_kernel.model_router import apply_human_quality_feedback
        apply_human_quality_feedback(db,run.model_endpoint_id,body.score,body.dimension)
    # Feedback is a learning signal, not an unconditional memory rewrite. Low-quality episodes are removed from default recall and left reviewable.
    linked=db.query(AgentMemory).filter(AgentMemory.source_run_id==run_id).all()
    for memory in linked:
        provenance=json_load(memory.provenance_json,{})
        provenance.setdefault("feedback",[]).append({"dimension":body.dimension,"score":body.score,"note":body.note[:500],"at":utc_now().isoformat()})
        memory.provenance_json=json.dumps(provenance,ensure_ascii=False)
        if body.score >= 0.85 and body.dimension in {"correctness","helpfulness","tool_selection","memory_recall"}:
            memory.confidence=min(0.98,memory.confidence+0.05)
            memory.importance=max(memory.importance,0.6)
        elif body.score <= 0.35 and body.dimension in {"correctness","helpfulness","tool_selection","memory_recall"}:
            memory.confidence=max(0.05,memory.confidence-0.25)
            if memory.status=="active": memory.status="candidate"
        memory.updated_at=utc_now()
    db.commit();db.refresh(row)
    return {"id":row.id,"run_id":row.run_id,"dimension":row.dimension,"score":row.score,"note":row.note,
            "updated_memories":len(linked),"updated_experiences":updated_experiences,
            "strategy_learning":policy_event,"created_at":dt(row.created_at)}

def _benchmark_out(row: AgentBenchmarkRun):
    return {"id": row.id, "suite_id": row.suite_id, "project_id": row.project_id,
            "endpoint_ids": json_load(row.endpoint_ids_json, []), "skill_candidate_id": row.skill_candidate_id,
            "status": row.status, "evaluation_mode": getattr(row, "evaluation_mode", "strict"), "progress": row.progress, "attempts": row.attempts,
            "snapshot": {"suite_version": json_load(row.snapshot_json, {}).get("suite_version"),
                         "case_count": len(json_load(row.snapshot_json, {}).get("cases", [])),
                         "sha256": __import__("hashlib").sha256((row.snapshot_json or "{}").encode()).hexdigest()},
            "result": json_load(row.result_json, {}), "error": row.error,
            "created_at": dt(row.created_at), "started_at": dt(row.started_at),
            "heartbeat_at": dt(row.heartbeat_at), "finished_at": dt(row.finished_at)}


@app.get("/api/agent/evaluation/suites")
def list_agent_replay_suites(project_id: int = Query(..., ge=1), db: Session = Depends(get_db)):
    if not db.get(Project, project_id): raise HTTPException(404, "Project not found")
    rows = db.query(AgentReplaySuite).filter_by(project_id=project_id).order_by(AgentReplaySuite.updated_at.desc()).all()
    output = []
    for row in rows:
        count = db.query(AgentReplayCase).filter_by(suite_id=row.id, status="active").count()
        output.append({"id": row.id, "project_id": row.project_id, "name": row.name,
                       "task_category": row.task_category, "description": row.description,
                       "status": row.status, "version": row.version, "case_count": count,
                       "created_at": dt(row.created_at), "updated_at": dt(row.updated_at)})
    return {"suites": output}


@app.post("/api/agent/evaluation/suites", status_code=201)
def create_agent_replay_suite(body: AgentReplaySuiteCreate, db: Session = Depends(get_db)):
    if not db.get(Project, body.project_id): raise HTTPException(404, "Project not found")
    duplicate = db.query(AgentReplaySuite).filter_by(project_id=body.project_id, name=body.name).first()
    if duplicate: raise HTTPException(409, "Replay suite name already exists in project")
    row = AgentReplaySuite(project_id=body.project_id, name=body.name, task_category=body.task_category, description=body.description)
    db.add(row); db.commit(); db.refresh(row)
    return {"id": row.id, "project_id": row.project_id, "name": row.name, "task_category": row.task_category, "status": row.status, "version": row.version}


@app.get("/api/agent/evaluation/suites/{suite_id}/cases")
def list_agent_replay_cases(suite_id: int, db: Session = Depends(get_db)):
    suite = db.get(AgentReplaySuite, suite_id)
    if not suite: raise HTTPException(404, "Replay suite not found")
    rows = db.query(AgentReplayCase).filter_by(suite_id=suite.id).order_by(AgentReplayCase.id).all()
    return {"cases": [{"id": x.id, "case_key": x.case_key, "prompt": x.prompt,
        "assertions": json_load(x.assertions_json, {}), "tags": json_load(x.tags_json, []),
        "weight": x.weight, "status": x.status} for x in rows]}


@app.post("/api/agent/evaluation/cases", status_code=201)
def create_agent_replay_case(body: AgentReplayCaseCreate, db: Session = Depends(get_db)):
    suite = db.get(AgentReplaySuite, body.suite_id)
    if not suite: raise HTTPException(404, "Replay suite not found")
    if suite.status != "active": raise HTTPException(409, "Replay suite is not active")
    from .agent_kernel.evaluation import validate_assertions
    try: assertions = validate_assertions(body.assertions)
    except (ValueError, TypeError) as exc: raise HTTPException(400, str(exc))
    if db.query(AgentReplayCase).filter_by(suite_id=suite.id, case_key=body.case_key).first():
        raise HTTPException(409, "case_key already exists in replay suite")
    tags = [str(x)[:60] for x in body.tags]
    row = AgentReplayCase(suite_id=suite.id, case_key=body.case_key, prompt=body.prompt,
        assertions_json=json.dumps(assertions, ensure_ascii=False), tags_json=json.dumps(tags, ensure_ascii=False), weight=body.weight)
    db.add(row); suite.version += 1; suite.updated_at = utc_now(); db.commit(); db.refresh(row)
    return {"id": row.id, "suite_id": row.suite_id, "case_key": row.case_key, "status": row.status, "weight": row.weight}


@app.get("/api/agent/evaluation/runs")
def list_agent_benchmark_runs(project_id: int = Query(..., ge=1), limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)):
    if not db.get(Project, project_id): raise HTTPException(404, "Project not found")
    rows = db.query(AgentBenchmarkRun).filter_by(project_id=project_id).order_by(AgentBenchmarkRun.created_at.desc()).limit(limit).all()
    return {"runs": [_benchmark_out(x) for x in rows]}


@app.post("/api/agent/evaluation/runs", status_code=202)
def create_agent_benchmark_run(body: AgentBenchmarkRunCreate, db: Session = Depends(get_db)):
    suite = db.get(AgentReplaySuite, body.suite_id)
    if not suite: raise HTTPException(404, "Replay suite not found")
    if suite.status != "active": raise HTTPException(409, "Replay suite is not active")
    case_count = db.query(AgentReplayCase).filter_by(suite_id=suite.id, status="active").count()
    if case_count < 1 or case_count > 100: raise HTTPException(400, "A replay suite must contain 1 to 100 active cases")
    endpoints = db.query(AgentModelEndpoint).filter(AgentModelEndpoint.id.in_(body.endpoint_ids),
        AgentModelEndpoint.project_id == suite.project_id, AgentModelEndpoint.status == "active").all()
    if len(endpoints) != len(body.endpoint_ids): raise HTTPException(400, "All endpoints must be active and belong to the suite project")
    skill = None
    if body.skill_candidate_id:
        skill = db.get(AgentSkillCandidate, body.skill_candidate_id)
        if not skill or skill.status not in {"draft", "verification_failed"}:
            raise HTTPException(409, "Skill candidate is not available for verification")
        if skill.project_id not in {None, suite.project_id}: raise HTTPException(403, "Skill candidate is outside project scope")
        if len(body.endpoint_ids) < 2: raise HTTPException(400, "Skill verification requires at least two independent model endpoints")
        skill.status = "validating"
    # Freeze the exact active case set and assertions when the run is created. A later
    # suite edit must never mutate the meaning of an already queued benchmark.
    snapshot_cases = db.query(AgentReplayCase).filter_by(suite_id=suite.id, status="active").order_by(AgentReplayCase.id).all()
    replay_snapshot = {
        "schema_version": 1,
        "evaluation_mode": "strict",
        "suite_id": suite.id,
        "suite_version": suite.version,
        "task_category": suite.task_category,
        "cases": [{"id": x.id, "case_key": x.case_key, "prompt": x.prompt,
                   "assertions_json": x.assertions_json, "tags_json": x.tags_json, "weight": x.weight}
                  for x in snapshot_cases],
    }
    row = AgentBenchmarkRun(suite_id=suite.id, project_id=suite.project_id,
        endpoint_ids_json=json.dumps(body.endpoint_ids), skill_candidate_id=body.skill_candidate_id,
        snapshot_json=json.dumps(replay_snapshot, ensure_ascii=False, sort_keys=True), evaluation_mode="strict", status="queued")
    db.add(row); db.commit(); db.refresh(row)
    return _benchmark_out(row)


@app.get("/api/agent/evaluation/runs/{benchmark_id}")
def get_agent_benchmark_run(benchmark_id: int, db: Session = Depends(get_db)):
    row = db.get(AgentBenchmarkRun, benchmark_id)
    if not row: raise HTTPException(404, "Benchmark run not found")
    return _benchmark_out(row)


@app.get("/api/agent/evaluation/runs/{benchmark_id}/results")
def list_agent_benchmark_results(benchmark_id: int, db: Session = Depends(get_db)):
    run = db.get(AgentBenchmarkRun, benchmark_id)
    if not run: raise HTTPException(404, "Benchmark run not found")
    rows = db.query(AgentBenchmarkResult).filter_by(benchmark_run_id=run.id).order_by(AgentBenchmarkResult.id).all()
    return {"results": [{"id": x.id, "case_id": x.case_id, "endpoint_id": x.endpoint_id, "variant": x.variant,
        "agent_run_id": x.agent_run_id, "status": x.status, "score": x.score, "latency_ms": x.latency_ms,
        "tool_count": x.tool_count, "checks": json_load(x.checks_json, {}), "provider": x.provider,
        "error": x.error, "created_at": dt(x.created_at)} for x in rows]}


@app.get("/api/agent/models/capability-profiles")
def list_agent_model_capability_profiles(project_id: int = Query(..., ge=1), db: Session = Depends(get_db)):
    if not db.get(Project, project_id): raise HTTPException(404, "Project not found")
    endpoint_ids = [x.id for x in db.query(AgentModelEndpoint.id).filter_by(project_id=project_id).all()]
    rows = db.query(AgentModelCapabilityProfile).filter(AgentModelCapabilityProfile.endpoint_id.in_(endpoint_ids)).all() if endpoint_ids else []
    return {"profiles": [{"endpoint_id": x.endpoint_id, "task_category": x.task_category, "score": x.score,
        "success_rate": x.success_rate, "sample_count": x.sample_count, "latency_p50_ms": x.latency_p50_ms,
        "confidence_level": x.confidence_level, "evidence": json_load(x.evidence_json, {}), "updated_at": dt(x.updated_at)} for x in rows]}


@app.get("/api/agent/skills/candidates")
def list_agent_skill_candidates(project_id: int | None = Query(default=None, ge=1), db: Session = Depends(get_db)):
    q = db.query(AgentSkillCandidate)
    if project_id is not None: q = q.filter((AgentSkillCandidate.project_id == project_id) | (AgentSkillCandidate.project_id.is_(None)))
    rows = q.order_by(AgentSkillCandidate.updated_at.desc()).limit(200).all()
    return {"candidates": [{"id": x.id, "project_id": x.project_id, "name": x.name, "version": x.version,
        "description": x.description, "status": x.status, "content_sha256": x.content_sha256,
        "validation": json_load(x.validation_json, {}), "created_at": dt(x.created_at), "updated_at": dt(x.updated_at)} for x in rows]}


@app.post("/api/agent/skills/candidates", status_code=201)
def create_agent_skill_candidate(body: AgentSkillCandidateCreate, db: Session = Depends(get_db)):
    import hashlib
    from .agent_kernel.redaction import redact_text
    if body.project_id and not db.get(Project, body.project_id): raise HTTPException(404, "Project not found")
    if body.source_run_id:
        source = db.get(AgentRun, body.source_run_id)
        if not source: raise HTTPException(404, "Source Agent run not found")
        source_session = db.get(AgentSession, source.session_id)
        if body.project_id and source_session and source_session.project_id != body.project_id:
            raise HTTPException(403, "Source run is outside project scope")
    if redact_text(body.content) != body.content:
        raise HTTPException(400, "Skill content appears to contain credentials; remove secrets before saving")
    duplicate = db.query(AgentSkillCandidate).filter(AgentSkillCandidate.name == body.name,
        AgentSkillCandidate.project_id == body.project_id, AgentSkillCandidate.status.in_(["draft", "validating", "verified", "active"])).first()
    if duplicate: raise HTTPException(409, "A skill with this name is already under review or active")
    row = AgentSkillCandidate(project_id=body.project_id, name=body.name, version=body.version,
        description=body.description, content=body.content, content_sha256=hashlib.sha256(body.content.encode()).hexdigest(),
        source_run_id=body.source_run_id, status="draft")
    db.add(row); db.commit(); db.refresh(row)
    return {"id": row.id, "name": row.name, "version": row.version, "status": row.status, "content_sha256": row.content_sha256}


@app.post("/api/agent/skills/candidates/{candidate_id}/verify", status_code=202)
def verify_agent_skill_candidate(candidate_id: int, suite_id: int = Query(..., ge=1), endpoint_ids: str = Query(...), db: Session = Depends(get_db)):
    candidate = db.get(AgentSkillCandidate, candidate_id)
    if not candidate: raise HTTPException(404, "Skill candidate not found")
    try: parsed_ids = [int(x) for x in endpoint_ids.split(",") if x.strip()]
    except ValueError: raise HTTPException(400, "endpoint_ids must be comma-separated integers")
    body = AgentBenchmarkRunCreate(suite_id=suite_id, endpoint_ids=parsed_ids, skill_candidate_id=candidate_id)
    return create_agent_benchmark_run(body, db)


@app.post("/api/agent/skills/candidates/{candidate_id}/promote")
def promote_agent_skill_candidate(candidate_id: int, db: Session = Depends(get_db)):
    candidate = db.get(AgentSkillCandidate, candidate_id)
    if not candidate: raise HTTPException(404, "Skill candidate not found")
    raise HTTPException(409, "直接晋升已关闭。请先创建 Canary 部署，基于两组质量反馈通过非回归门禁后再晋升。")


@app.get("/api/agent/evolution/overview")
def agent_evolution_overview(project_id:int=Query(...,ge=1), db:Session=Depends(get_db)):
    if not db.get(Project,project_id): raise HTTPException(404,"Project not found")
    from sqlalchemy import func
    difficulty_rows=db.query(AgentTaskAssessment.difficulty,func.count(AgentTaskAssessment.id)).filter_by(project_id=project_id).group_by(AgentTaskAssessment.difficulty).all()
    clusters=db.query(AgentFailureCluster).filter_by(project_id=project_id).order_by(AgentFailureCluster.updated_at.desc()).limit(20).all()
    deployments=db.query(AgentSkillDeployment).filter(AgentSkillDeployment.project_id==project_id).order_by(AgentSkillDeployment.updated_at.desc()).limit(20).all()
    experiences=db.query(AgentTransferExperience).filter(AgentTransferExperience.project_id==project_id).all()
    return {"difficulty_distribution":{name:count for name,count in difficulty_rows},
        "failure_clusters":{"total":db.query(AgentFailureCluster).filter_by(project_id=project_id).count(),
            "open":sum(1 for x in clusters if x.status=="open"),"recent":[{"id":x.id,"category":x.task_category,
            "difficulty":x.difficulty,"family":x.error_family,"samples":x.sample_count,"replays":x.replay_count,
            "status":x.status,"last_replay_at":dt(x.last_replay_at)} for x in clusters]},
        "skill_deployments":[{"id":x.id,"skill_candidate_id":x.skill_candidate_id,"category":x.task_category,
            "status":x.status,"rollout_pct":x.rollout_pct} for x in deployments],
        "transfer_experiences":{"total":len(experiences),"active":sum(1 for x in experiences if x.status=="active"),
            "success_uses":sum(x.success_count for x in experiences),"failed_uses":sum(x.failure_count for x in experiences)}}


@app.get("/api/agent/runs/{run_id}/assessment")
def get_agent_task_assessment(run_id: int, db: Session = Depends(get_db)):
    run = db.get(AgentRun, run_id)
    if not run: raise HTTPException(404, "Agent run not found")
    row = db.query(AgentTaskAssessment).filter_by(run_id=run_id).first()
    if not row:
        from .agent_kernel.task_intelligence import persist_assessment
        session = db.get(AgentSession, run.session_id)
        row = persist_assessment(db, run_id, session.project_id if session else None, run.user_message)
        db.commit()
    return {"run_id":row.run_id,"project_id":row.project_id,"task_category":row.task_category,
        "difficulty":row.difficulty,"difficulty_score":row.difficulty_score,"features":json_load(row.features_json,{}),"created_at":dt(row.created_at)}


@app.get("/api/agent/failures/clusters")
def list_agent_failure_clusters(project_id: int = Query(..., ge=1), limit: int = Query(50, ge=1, le=200), db: Session = Depends(get_db)):
    if not db.get(Project, project_id): raise HTTPException(404, "Project not found")
    rows = db.query(AgentFailureCluster).filter_by(project_id=project_id).order_by(AgentFailureCluster.updated_at.desc()).limit(limit).all()
    return {"clusters":[{"id":x.id,"task_category":x.task_category,"difficulty":x.difficulty,"error_family":x.error_family,
        "fingerprint":x.fingerprint,"signature":x.signature_text,"sample_count":x.sample_count,"replay_count":x.replay_count,
        "last_replay_at":dt(x.last_replay_at),"status":x.status,"updated_at":dt(x.updated_at)} for x in rows]}


@app.get("/api/agent/skills/deployments")
def list_skill_deployments(project_id: int | None = Query(default=None, ge=1), db: Session = Depends(get_db)):
    q=db.query(AgentSkillDeployment)
    if project_id is not None: q=q.filter((AgentSkillDeployment.project_id==project_id)|(AgentSkillDeployment.project_id.is_(None)))
    rows=q.order_by(AgentSkillDeployment.updated_at.desc()).limit(200).all()
    from .agent_kernel.skill_deployments import summarize
    return {"deployments":[{"id":x.id,"project_id":x.project_id,"skill_candidate_id":x.skill_candidate_id,
        "baseline_skill_id":x.baseline_skill_id,"task_category":x.task_category,"status":x.status,
        "rollout_pct":x.rollout_pct,"min_sample_count":x.min_sample_count,
        "max_regression_tolerance":x.max_regression_tolerance,"stats":summarize(db,x),
        "result":json_load(x.result_json,{}),"created_at":dt(x.created_at),"updated_at":dt(x.updated_at)} for x in rows]}


@app.post("/api/agent/skills/deployments", status_code=201)
def create_skill_deployment(body: SkillDeploymentCreate, db: Session = Depends(get_db)):
    candidate=db.get(AgentSkillCandidate,body.skill_candidate_id)
    if not candidate or candidate.status!="verified": raise HTTPException(409,"Canary requires a cross-model verified Skill candidate")
    if candidate.project_id != body.project_id: raise HTTPException(400,"Skill/project scope mismatch")
    if body.project_id and not db.get(Project,body.project_id): raise HTTPException(404,"Project not found")
    active=db.query(AgentSkillDeployment).filter(AgentSkillDeployment.project_id==body.project_id,
        AgentSkillDeployment.task_category==body.task_category,AgentSkillDeployment.status.in_(["canary","active"])).first()
    if active: raise HTTPException(409,"An active or canary deployment already exists for this project/task category")
    baseline=db.query(AgentSkillCandidate).filter(AgentSkillCandidate.project_id==body.project_id,
        AgentSkillCandidate.name==candidate.name,AgentSkillCandidate.status=="active").first()
    row=AgentSkillDeployment(project_id=body.project_id,skill_candidate_id=candidate.id,
        baseline_skill_id=baseline.id if baseline else None,task_category=body.task_category,
        rollout_pct=body.rollout_pct,min_sample_count=body.min_sample_count,
        max_regression_tolerance=body.max_regression_tolerance,status="canary")
    db.add(row);db.commit();db.refresh(row)
    return {"id":row.id,"status":row.status,"rollout_pct":row.rollout_pct,"baseline_skill_id":row.baseline_skill_id}


@app.patch("/api/agent/skills/deployments/{deployment_id}")
def update_skill_deployment(deployment_id:int, body:SkillDeploymentRollout, db:Session=Depends(get_db)):
    row=db.get(AgentSkillDeployment,deployment_id)
    if not row: raise HTTPException(404,"Skill deployment not found")
    if row.status!="canary": raise HTTPException(409,"Only a canary deployment can change rollout percentage")
    row.rollout_pct=body.rollout_pct;row.updated_at=utc_now();db.commit()
    return {"id":row.id,"status":row.status,"rollout_pct":row.rollout_pct}


@app.post("/api/agent/skills/deployments/{deployment_id}/promote")
def promote_skill_deployment(deployment_id:int, db:Session=Depends(get_db)):
    row=db.get(AgentSkillDeployment,deployment_id)
    if not row: raise HTTPException(404,"Skill deployment not found")
    if row.status!="canary": raise HTTPException(409,"Deployment is not in canary state")
    from .agent_kernel.skill_deployments import promote
    try: stats=promote(db,row);db.commit()
    except ValueError as exc: db.rollback();raise HTTPException(409,str(exc))
    return {"id":row.id,"status":row.status,"stats":stats}


@app.post("/api/agent/skills/deployments/{deployment_id}/rollback")
def rollback_skill_deployment(deployment_id:int, body:RollbackRequest, db:Session=Depends(get_db)):
    row=db.get(AgentSkillDeployment,deployment_id)
    if not row: raise HTTPException(404,"Skill deployment not found")
    from .agent_kernel.skill_deployments import rollback
    rollback(db,row,body.reason);db.commit()
    return {"id":row.id,"status":row.status,"result":json_load(row.result_json,{})}


@app.post("/api/agent/experiences/from-skill/{skill_id}", status_code=201)
def create_transfer_experience(skill_id:int, db:Session=Depends(get_db)):
    from .agent_kernel.transfer_experiences import derive_experience
    try: row=derive_experience(db,skill_id);db.commit();db.refresh(row)
    except ValueError as exc: db.rollback();raise HTTPException(409,str(exc))
    return {"id":row.id,"name":row.name,"status":row.status,"utility_score":row.utility_score,
        "specificity_score":row.specificity_score,"abstractness_score":row.abstractness_score,
        "verified_endpoint_ids":json_load(row.verified_endpoint_ids_json,[]),"content_sha256":row.content_sha256}


@app.get("/api/agent/experiences")
def list_transfer_experiences(project_id:int|None=Query(default=None,ge=1), db:Session=Depends(get_db)):
    q=db.query(AgentTransferExperience)
    if project_id is not None:q=q.filter((AgentTransferExperience.project_id==project_id)|(AgentTransferExperience.project_id.is_(None)))
    rows=q.order_by(AgentTransferExperience.utility_score.desc(),AgentTransferExperience.updated_at.desc()).limit(200).all()
    return {"experiences":[{"id":x.id,"project_id":x.project_id,"name":x.name,"description":x.description,
        "task_category":x.task_category,"subtask_type":x.subtask_type,"status":x.status,"utility_score":x.utility_score,
        "specificity_score":x.specificity_score,"abstractness_score":x.abstractness_score,"success_count":x.success_count,
        "failure_count":x.failure_count,"verified_endpoint_ids":json_load(x.verified_endpoint_ids_json,[]),
        "content_sha256":x.content_sha256,"created_at":dt(x.created_at)} for x in rows]}


@app.post("/api/agent/experiences/{experience_id}/promote")
def promote_transfer_experience(experience_id:int, db:Session=Depends(get_db)):
    row=db.get(AgentTransferExperience,experience_id)
    if not row: raise HTTPException(404,"Experience not found")
    endpoints=json_load(row.verified_endpoint_ids_json,[])
    if len(set(endpoints))<2 or row.utility_score<0.15: raise HTTPException(409,"Promotion requires cross-model validation and utility_score >= 0.15")
    row.status="active";row.updated_at=utc_now();db.commit()
    return {"id":row.id,"status":row.status,"utility_score":row.utility_score}


@app.get("/api/hardware/kernel-benchmarks")
def list_kernel_benchmark_records(project_id:int=Query(...,ge=1), hardware_id:int|None=Query(default=None,ge=1), db:Session=Depends(get_db)):
    if not db.get(Project,project_id): raise HTTPException(404,"Project not found")
    q=db.query(AgentKernelBenchmarkRecord).filter(AgentKernelBenchmarkRecord.project_id==project_id)
    if hardware_id: q=q.filter(AgentKernelBenchmarkRecord.hardware_id==hardware_id)
    rows=q.order_by(AgentKernelBenchmarkRecord.created_at.desc()).limit(300).all()
    return {"records":[{"id":x.id,"job_id":x.job_id,"hardware_id":x.hardware_id,"kernel_key":x.kernel_key,
        "source_hash":x.source_hash,"workload_hash":x.workload_hash,"p50_us":x.p50_us,"p95_us":x.p95_us,
        "repetitions":x.repetitions,"regression_pct":x.regression_pct,"gate_status":x.gate_status,
        "metrics":json_load(x.metrics_json,{}),"raw_artifact_hash":x.raw_artifact_hash,"created_at":dt(x.created_at)} for x in rows]}


@app.get("/api/hardware/kernel-baselines")
def list_kernel_baselines(hardware_id:int|None=Query(default=None,ge=1), status:str|None=Query(default=None), db:Session=Depends(get_db)):
    q=db.query(AgentKernelBenchmarkBaseline)
    if hardware_id:q=q.filter_by(hardware_id=hardware_id)
    if status:q=q.filter_by(status=status)
    rows=q.order_by(AgentKernelBenchmarkBaseline.created_at.desc()).limit(300).all()
    return {"baselines":[{"id":x.id,"project_id":x.project_id,"hardware_id":x.hardware_id,"kernel_key":x.kernel_key,
        "workload_hash":x.workload_hash,"p50_us":x.p50_us,"p95_us":x.p95_us,"repetitions":x.repetitions,
        "status":x.status,"fingerprint":json_load(x.hardware_fingerprint_json,{}),"raw_artifact_hash":x.raw_artifact_hash} for x in rows]}


@app.post("/api/hardware/kernel-baselines/{baseline_id}/promote")
def promote_kernel_baseline(baseline_id:int, db:Session=Depends(get_db)):
    row=db.get(AgentKernelBenchmarkBaseline,baseline_id)
    if not row: raise HTTPException(404,"Kernel baseline not found")
    row.status="approved";db.commit()
    return {"id":row.id,"status":row.status,"warning":"基线仅对完全相同硬件/软件指纹、kernel_key 和 workload_hash 生效"}


@app.get("/api/agent/strategy-policy/status")
def get_strategy_policy_status(db: Session = Depends(get_db)):
    from .agent_kernel.policy_learning import policy_worker_status
    return policy_worker_status(db)


@app.get("/api/agent/strategy-experiments")
def list_agent_strategy_experiments(project_id: int = Query(..., ge=1), db: Session = Depends(get_db)):
    if not db.get(Project, project_id): raise HTTPException(404, "Project not found")
    from .agent_kernel.strategy import experiment_results
    rows = db.query(AgentStrategyExperiment).filter_by(project_id=project_id).order_by(AgentStrategyExperiment.created_at.desc()).all()
    return {"experiments": [{**experiment_results(db, x), "id": x.id, "name": x.name,
        "baseline_config": json_load(x.baseline_config_json, {}), "candidate_config": json_load(x.candidate_config_json, {}),
        "created_at": dt(x.created_at)} for x in rows]}


@app.post("/api/agent/strategy-experiments", status_code=201)
def create_agent_strategy_experiment(body: AgentStrategyExperimentCreate, db: Session = Depends(get_db)):
    if not db.get(Project, body.project_id): raise HTTPException(404, "Project not found")
    from .agent_kernel.strategy import validate_strategy_config
    try:
        baseline = validate_strategy_config(body.baseline_config)
        candidate = validate_strategy_config(body.candidate_config)
    except (ValueError, TypeError) as exc: raise HTTPException(400, str(exc))
    for config in (baseline, candidate):
        endpoint_id = config.get("preferred_model_endpoint_id")
        if endpoint_id:
            endpoint = db.get(AgentModelEndpoint, endpoint_id)
            if not endpoint or endpoint.project_id != body.project_id or endpoint.status != "active":
                raise HTTPException(400, "Strategy endpoint must be active and belong to the project")
    row = AgentStrategyExperiment(project_id=body.project_id, name=body.name, task_category=body.task_category,
        baseline_config_json=json.dumps(baseline, ensure_ascii=False), candidate_config_json=json.dumps(candidate, ensure_ascii=False),
        candidate_pct=body.candidate_pct, status="draft")
    db.add(row); db.commit(); db.refresh(row)
    return {"id": row.id, "name": row.name, "task_category": row.task_category, "status": row.status,
            "candidate_pct": row.candidate_pct, "baseline_config": baseline, "candidate_config": candidate}


@app.patch("/api/agent/strategy-experiments/{experiment_id}")
def update_agent_strategy_experiment(experiment_id: int, body: AgentStrategyExperimentStatus, db: Session = Depends(get_db)):
    row = db.get(AgentStrategyExperiment, experiment_id)
    if not row: raise HTTPException(404, "Strategy experiment not found")
    if body.status == "active":
        other = db.query(AgentStrategyExperiment).filter(AgentStrategyExperiment.project_id == row.project_id,
            AgentStrategyExperiment.task_category == row.task_category, AgentStrategyExperiment.status == "active",
            AgentStrategyExperiment.id != row.id).first()
        if other: raise HTTPException(409, f"Experiment {other.id} is already active for this task category")
    row.status = body.status; row.updated_at = utc_now(); db.commit()
    from .agent_kernel.strategy import experiment_results
    return experiment_results(db, row)


@app.get("/api/agent/knowledge/vendors")
def list_agent_vendor_knowledge():
    from .agent_kernel.vendor_knowledge import load_catalog
    catalog=load_catalog()
    return {"catalog_version":catalog["catalog_version"],"evidence_policy":catalog["evidence_policy"],"vendors":[{"id":key,"name":value["display_name"],"role":value["role"],"components":value["software_stack"]} for key,value in catalog["vendors"].items()]}


@app.get("/api/agent/knowledge/vendors/{vendor}")
def get_agent_vendor_knowledge(vendor: str):
    from .agent_kernel.vendor_knowledge import get_vendor_profile
    profile=get_vendor_profile(vendor)
    if not profile: raise HTTPException(404,"Vendor is not in the curated knowledge catalog")
    return profile


@app.get("/api/agent/knowledge/search")
def search_agent_vendor_knowledge(vendor: str | None = None, q: str = "", limit: int = Query(default=12, ge=1, le=30)):
    from .agent_kernel.vendor_knowledge import search_vendor_knowledge
    return search_vendor_knowledge(vendor,q,limit)


@app.post("/api/agent/approvals/{approval_id}/decision")
def decide_agent_approval(approval_id: int, body: ApprovalDecision, db: Session = Depends(get_db)):
    approval=db.get(AgentApproval,approval_id)
    if not approval: raise HTTPException(404,"Approval not found")
    if approval.status != "pending": raise HTTPException(409,"Approval has already been decided")
    session=db.get(AgentSession,approval.session_id)
    if not session: raise HTTPException(404,"Agent session not found")
    payload=json_load(approval.payload_json,{})
    if not isinstance(payload,dict): raise HTTPException(400,"Approval payload must be a JSON object")

    if body.decision=="reject":
        changed=db.execute(update(AgentApproval).where(AgentApproval.id==approval_id,AgentApproval.status=="pending").values(
            status="rejected",decision_note=body.note,decided_at=utc_now()))
        if changed.rowcount!=1: db.rollback();raise HTTPException(409,"Approval has already been decided")
        if approval.action_type=="apply_code_change":
            change=db.get(AgentCodeChange,int(payload.get("change_id",0)))
            if change and change.status=="pending": change.status="rejected"
        if approval.action_type=="apply_code_change_batch":
            for change_id in payload.get("change_ids",[]):
                change=db.get(AgentCodeChange,int(change_id))
                if change and change.status=="pending": change.status="rejected"
        db.commit()
        return {"approval_id":approval_id,"status":"rejected","task":None,"code_change":None}

    if approval.action_type=="apply_code_change_batch":
        project_id=payload.get("project_id")
        if session.project_id and project_id!=session.project_id: raise HTTPException(403,"Code change batch is outside the session project scope")
        change_ids=payload.get("change_ids")
        if not isinstance(change_ids,list) or not change_ids or len(change_ids)>20: raise HTTPException(400,"Invalid code change batch")
        claimed=db.execute(update(AgentApproval).where(AgentApproval.id==approval_id,AgentApproval.status=="pending").values(status="processing",decision_note=body.note))
        if claimed.rowcount!=1: db.rollback();raise HTTPException(409,"Approval is already being processed")
        db.commit()
        try:
            from .agent_kernel.workspace import apply_file_change_batch
            result=apply_file_change_batch(db,change_ids)
            approval=db.get(AgentApproval,approval_id);approval.status="approved";approval.decided_at=utc_now();approval.decision_note=body.note
            db.commit()
            return {"approval_id":approval_id,"status":"approved","task":None,"code_change":result}
        except Exception as exc:
            db.rollback();approval=db.get(AgentApproval,approval_id)
            if approval: approval.status="failed";approval.decision_note=f"{body.note} | {type(exc).__name__}: {exc}"[:2000];approval.decided_at=utc_now()
            db.commit();raise HTTPException(409,str(exc))

    if approval.action_type=="apply_code_change":
        claimed=db.execute(update(AgentApproval).where(AgentApproval.id==approval_id,AgentApproval.status=="pending").values(status="processing",decision_note=body.note))
        if claimed.rowcount!=1: db.rollback();raise HTTPException(409,"Approval is already being processed")
        db.commit()
        try:
            from .agent_kernel.workspace import apply_file_change
            result=apply_file_change(db,int(payload.get("change_id",0)))
            approval=db.get(AgentApproval,approval_id);approval.status="approved";approval.decided_at=utc_now();approval.decision_note=body.note
            db.commit()
            return {"approval_id":approval_id,"status":"approved","task":None,"code_change":result}
        except Exception as exc:
            db.rollback();approval=db.get(AgentApproval,approval_id)
            if approval: approval.status="failed";approval.decision_note=f"{body.note} | {type(exc).__name__}: {exc}"[:2000];approval.decided_at=utc_now()
            db.commit();raise HTTPException(409,str(exc))

    if approval.action_type=="queue_code_validation":
        project_id=payload.get("project_id")
        if session.project_id and project_id!=session.project_id: raise HTTPException(403,"Validation request is outside the session project scope")
        if not isinstance(project_id,int) or not db.get(Project,project_id): raise HTTPException(404,"Project not found")
        profile=payload.get("profile")
        if profile not in {"python_ast","pytest","unittest"}: raise HTTPException(400,"Unsupported validation profile")
        task=Task(project_id=project_id,task_type="code_validate",title=f"代码验证：{profile}",input_json=json.dumps({"profile":profile},ensure_ascii=False))
        db.add(task)
        changed=db.execute(update(AgentApproval).where(AgentApproval.id==approval_id,AgentApproval.status=="pending").values(status="approved",decision_note=body.note,decided_at=utc_now()))
        if changed.rowcount!=1: db.rollback();raise HTTPException(409,"Approval has already been decided")
        db.commit();db.refresh(task)
        return {"approval_id":approval_id,"status":"approved","task":task_out(task),"code_change":None}

    if approval.action_type != "create_workflow":
        raise HTTPException(400,"Unsupported approval action type")
    allowed={"adapt","profile","benchmark","inference_tune","quantize","distill","lighten","kernel"}
    task_type=payload.get("task_type")
    if task_type not in allowed: raise HTTPException(400,"Unsupported workflow type")
    project_id=payload.get("project_id")
    if session.project_id and project_id != session.project_id: raise HTTPException(403,"Approval payload is outside the session project scope")
    if project_id is not None and (not isinstance(project_id,int) or not db.get(Project,project_id)): raise HTTPException(404,"Project not found")
    hardware_id=payload.get("hardware_id")
    if hardware_id is not None and (not isinstance(hardware_id,int) or not db.get(Hardware,hardware_id)): raise HTTPException(404,"Hardware not found")
    inputs=payload.get("inputs") or {}
    if not isinstance(inputs,dict): raise HTTPException(400,"Workflow inputs must be an object")
    title=str(payload.get("title") or task_type).strip()[:240] or task_type
    engineering_plan=payload.get("engineering_plan")
    if isinstance(engineering_plan,dict): inputs["_agentic_plan"]=engineering_plan
    task=Task(project_id=project_id,hardware_id=hardware_id,task_type=task_type,title=title,input_json=json.dumps(inputs,ensure_ascii=False))
    db.add(task)
    changed=db.execute(update(AgentApproval).where(AgentApproval.id==approval_id,AgentApproval.status=="pending").values(
        status="approved",decision_note=body.note,decided_at=utc_now()))
    if changed.rowcount!=1: db.rollback();raise HTTPException(409,"Approval has already been decided")
    db.flush();result=task_out(task);db.commit()
    return {"approval_id":approval_id,"status":"approved","task":result,"code_change":None}



# ---------------------------------------------------------------------------
# SuperAgent control plane: Runtime, Oversight, RSI and Co-evolution lanes.
# ---------------------------------------------------------------------------
@app.get("/api/super-agent/overview")
def get_super_agent_overview(project_id: int | None = Query(default=None, ge=1), db: Session = Depends(get_db)):
    from .agent_kernel.super_agent import overview
    if project_id is not None and not db.get(Project, project_id): raise HTTPException(404, "Project not found")
    return overview(db, project_id)


@app.get("/api/super-agent/runs/{run_id}")
def get_super_agent_run(run_id: int, db: Session = Depends(get_db)):
    run=db.get(AgentRun,run_id)
    if not run: raise HTTPException(404,"Agent Run not found")
    control=db.query(AgentControlPlaneRun).filter_by(run_id=run_id).first()
    if not control: raise HTTPException(404,"SuperAgent control-plane record not found for this Run")
    oversight=db.query(AgentOversightRecord).filter_by(run_id=run_id).order_by(AgentOversightRecord.created_at.desc()).limit(100).all()
    directives=db.query(AgentRuntimeDirective).filter_by(run_id=run_id).order_by(AgentRuntimeDirective.created_at.desc()).limit(50).all()
    proposals=db.query(AgentRSIProposal).filter_by(source_run_id=run_id).order_by(AgentRSIProposal.created_at.desc()).all()
    transfers=db.query(AgentCoEvolutionTransfer).filter_by(run_id=run_id).order_by(AgentCoEvolutionTransfer.created_at.desc()).all()
    return {"run":{"id":run.id,"status":run.status,"created_at":dt(run.created_at),"started_at":dt(run.started_at),
                    "heartbeat_at":dt(run.heartbeat_at),"finished_at":dt(run.finished_at)},
        "controller":control.controller_version,"task_category":control.task_category,"difficulty":control.difficulty,
        "status":control.status,"lanes":json_load(control.lane_states_json,{}),"budgets":json_load(control.budgets_json,{}),
        "plan":json_load(control.plan_json,{}),"latest_decision":json_load(control.latest_decision_json,{}),
        "oversight":[{"id":x.id,"severity":x.severity,"event_type":x.event_type,"action":x.action,"status":x.status,
                       "title":x.title,"detail":x.detail,"evidence":json_load(x.evidence_json,{}),
                       "recommendation":json_load(x.recommendation_json,{}),"created_at":dt(x.created_at)} for x in oversight],
        "directives":[{"id":x.id,"kind":x.directive_kind,"priority":x.priority,"instruction":x.instruction,
                        "status":x.status,"created_at":dt(x.created_at),"consumed_at":dt(x.consumed_at)} for x in directives],
        "rsi_proposals":[{"id":x.id,"title":x.title,"target_lane":x.target_lane,"status":x.status,"hypothesis":x.hypothesis,
                           "proposal":json_load(x.proposal_json,{}),"evaluation_plan":json_load(x.evaluation_plan_json,{}),
                           "evidence_digest":x.evidence_digest} for x in proposals],
        "coevolution":[{"id":x.id,"experience_id":x.experience_id,"source_endpoint_id":x.source_endpoint_id,
                         "target_endpoint_id":x.target_endpoint_id,"status":x.status,"score":x.outcome_score,
                         "evidence":json_load(x.evidence_json,{})} for x in transfers]}


@app.get("/api/super-agent/rsi-proposals")
def list_super_agent_rsi_proposals(project_id: int | None = Query(default=None, ge=1), status: str | None = None,
                                  db: Session = Depends(get_db)):
    q=db.query(AgentRSIProposal)
    if project_id is not None: q=q.filter(AgentRSIProposal.project_id==project_id)
    if status: q=q.filter(AgentRSIProposal.status==status)
    rows=q.order_by(AgentRSIProposal.updated_at.desc()).limit(200).all()
    return [{"id":x.id,"project_id":x.project_id,"source_run_id":x.source_run_id,"target_lane":x.target_lane,
        "proposal_type":x.proposal_type,"title":x.title,"hypothesis":x.hypothesis,"status":x.status,
        "proposal":json_load(x.proposal_json,{}),"evaluation_plan":json_load(x.evaluation_plan_json,{}),
        "evidence_digest":x.evidence_digest,"decision_note":x.decision_note,"created_at":dt(x.created_at),"updated_at":dt(x.updated_at)} for x in rows]


@app.post("/api/super-agent/rsi-proposals/{proposal_id}/validation")
def validate_super_agent_rsi_proposal(proposal_id: int, body: AgentRSIValidation, db: Session = Depends(get_db)):
    row=db.get(AgentRSIProposal,proposal_id)
    if not row: raise HTTPException(404,"RSI proposal not found")
    if row.status not in {"candidate","validated"}: raise HTTPException(409,"Only candidate RSI proposals can be validated")
    if body.correctness_regression > 0: raise HTTPException(409,"Correctness regression must be zero")
    if body.latency_regression_pct > 5: raise HTTPException(409,"Latency regression exceeds the 5% safety threshold")
    proposal=json_load(row.proposal_json,{})
    proposal["validation"]={"case_count":body.case_count,"endpoint_ids":body.endpoint_ids,
        "correctness_regression":body.correctness_regression,"task_success_delta":body.task_success_delta,
        "latency_regression_pct":body.latency_regression_pct,"evidence_digest":body.evidence_digest,
        "validated_at":utc_now().isoformat()}
    row.proposal_json=json.dumps(proposal,ensure_ascii=False)
    row.status="validated";row.updated_at=utc_now();db.commit()
    return {"id":row.id,"status":row.status,"validation":proposal["validation"],"next_gate":"human_approval_required"}


@app.post("/api/super-agent/rsi-proposals/{proposal_id}/decision")
def decide_super_agent_rsi_proposal(proposal_id: int, body: AgentRSIDecision, db: Session = Depends(get_db)):
    row=db.get(AgentRSIProposal,proposal_id)
    if not row: raise HTTPException(404,"RSI proposal not found")
    if body.decision=="approve":
        if row.status!="validated": raise HTTPException(409,"RSI proposal must pass replay validation before approval")
        row.status="approved"
    elif body.decision=="reject": row.status="rejected"
    else:
        if row.status not in {"approved","canary","active"}: raise HTTPException(409,"Only approved or deployed proposals can be rolled back")
        row.status="rolled_back"
    row.decision_note=body.note;row.updated_at=utc_now();db.commit()
    return {"id":row.id,"status":row.status,"decision_note":row.decision_note,
            "production_effect":"none; proposal approval does not mutate the active Runtime"}


# ---------------------------------------------------------------------------
# Model Factory core: operator, communication/context, inference and scheduling.
# ---------------------------------------------------------------------------
@app.get("/api/model-factory/optimization/capabilities")
def model_factory_optimization_capabilities():
    from .services.model_factory_optimizer import MODULES
    from .services.model_factory_optimizer import OBJECTIVE_METRICS
    return {"modules":[{"key":k,"title":v["title"],"purpose":v["purpose"],"dimensions":v["dimensions"],
        "metrics":v["metrics"],"supported_objectives":{name:{"metric":spec[0],"direction":spec[1]} for name,spec in OBJECTIVE_METRICS[k].items()},
        "workflow":v["workflow"],"strategies":v["strategies"],"required_evidence":v["required_evidence"],
        "operation":v["operation"]} for k,v in MODULES.items()],
        "execution_boundary":"Plans are local and deterministic. Real execution requires an online non-demo device and a trusted vendor adapter implementing the module operation."}


@app.post("/api/model-factory/optimization/jobs", status_code=201)
def create_model_factory_optimization_job(body: ModelFactoryOptimizationCreate, db: Session = Depends(get_db)):
    from .services.model_factory_optimizer import create_job
    try:
        row=create_job(db,project_id=body.project_id,hardware_id=body.hardware_id,module_type=body.module_type,
            title=body.title,objective=body.objective,workload=body.workload,constraints=body.constraints,
            created_by_run_id=body.created_by_run_id)
        db.commit();db.refresh(row)
    except ValueError as exc:
        db.rollback();raise HTTPException(400,str(exc))
    return model_factory_job_out(row)


def model_factory_job_out(row):
    return {"id":row.id,"project_id":row.project_id,"hardware_id":row.hardware_id,"hardware_job_id":row.hardware_job_id,
        "module_type":row.module_type,"title":row.title,"objective":row.objective,"status":row.status,
        "workload":json_load(row.workload_json,{}),"constraints":json_load(row.constraints_json,{}),
        "plan":json_load(row.plan_json,{}),"baseline":json_load(row.baseline_json,{}),"result":json_load(row.result_json,{}),
        "created_at":dt(row.created_at),"updated_at":dt(row.updated_at)}


@app.get("/api/model-factory/optimization/jobs")
def list_model_factory_optimization_jobs(project_id: int = Query(..., ge=1), module_type: str | None = None,
                                         db: Session = Depends(get_db)):
    if not db.get(Project,project_id): raise HTTPException(404,"Project not found")
    q=db.query(ModelFactoryOptimizationJob).filter_by(project_id=project_id)
    if module_type:q=q.filter_by(module_type=module_type)
    return [model_factory_job_out(x) for x in q.order_by(ModelFactoryOptimizationJob.updated_at.desc()).limit(200).all()]


@app.get("/api/model-factory/optimization/jobs/{job_id}")
def get_model_factory_optimization_job(job_id: int, db: Session = Depends(get_db)):
    row=db.get(ModelFactoryOptimizationJob,job_id)
    if not row: raise HTTPException(404,"Model Factory optimization job not found")
    trials=db.query(ModelFactoryOptimizationTrial).filter_by(job_id=job_id).order_by(ModelFactoryOptimizationTrial.created_at.desc()).limit(100).all()
    data=model_factory_job_out(row)
    data["trials"]=[{"id":x.id,"candidate_key":x.candidate_key,"config":json_load(x.config_json,{}),
        "correctness":json_load(x.correctness_json,{}),"metrics":json_load(x.metrics_json,{}),
        "evidence_digest":x.evidence_digest,"gate_status":x.gate_status,"created_at":dt(x.created_at)} for x in trials]
    return data


@app.post("/api/model-factory/optimization/jobs/{job_id}/dispatch", status_code=202)
def dispatch_model_factory_optimization_job(job_id: int, body: ModelFactoryOptimizationDispatch, db: Session = Depends(get_db)):
    row=db.get(ModelFactoryOptimizationJob,job_id)
    if not row: raise HTTPException(404,"Model Factory optimization job not found")
    if row.status not in {"proposed","blocked"}: raise HTTPException(409,"Optimization job is not dispatchable")
    if not body.approved: raise HTTPException(409,"Explicit approval is required before hardware execution")
    if not row.hardware_id: raise HTTPException(409,"A target hardware device is required")
    hardware=db.get(Hardware,row.hardware_id)
    if not hardware or hardware.is_demo or hardware.status!="online":
        raise HTTPException(409,"Hardware must be a real device and online after a trusted probe")
    from .services.model_factory_optimizer import MODULES
    from .services.hardware_jobs import enqueue_hardware_job
    plan=json_load(row.plan_json,{})
    request={"model_factory_job_id":row.id,"module_type":row.module_type,"objective":row.objective,
        "workload":json_load(row.workload_json,{}),"constraints":json_load(row.constraints_json,{}),
        "plan":plan,"approval_note":body.approval_note,"required_evidence":plan.get("required_evidence",[])}
    try:
        from .services.algorithm_atoms import bound_campaign, dispatch_artifacts
        binding=bound_campaign(db,row)
        if binding is not None:
            from .services.algorithm_evolution import verify_lineage
            verify_lineage(db,binding[1],dispatch=True)
            # Atomic claim prevents two approvers from queueing the same candidate.
            claimed=db.execute(update(ModelFactoryOptimizationJob).where(
                ModelFactoryOptimizationJob.id==row.id,
                ModelFactoryOptimizationJob.status.in_(["proposed","blocked"])).values(status="dispatching"))
            if claimed.rowcount!=1:
                db.rollback()
                raise HTTPException(409,"Algorithm campaign already claimed")
            request.update(dispatch_artifacts(binding[1]))
            request["required_evidence"]=[*request["required_evidence"], "algorithm_validation_report", "operator_and_system_raw", "model_quality_raw_for_approximation"]
        job=enqueue_hardware_job(db,project_id=row.project_id,hardware_id=hardware.id,
            operation=MODULES[row.module_type]["operation"],request=request)
        row.hardware_job_id=job.id;row.status="queued"
        row.result_json=json.dumps({"execution":"queued","hardware_job_id":job.id,"approval_note":body.approval_note[:1000]},ensure_ascii=False)
        db.commit()
    except ValueError as exc:
        db.rollback();raise HTTPException(400,str(exc))
    return {"id":row.id,"status":row.status,"hardware_job_id":job.id,
            "message":"Queued for the dedicated Hardware Worker; completion requires trusted adapter evidence."}


from .control_plane.router import router as workflow_router
app.include_router(workflow_router)

from .agent_kernel.capability_router import router as atomic_capability_router
app.include_router(atomic_capability_router)


@app.post("/api/kernel-rsi/action")
def kernel_rsi_action(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.kernel_rsi import execute_action
    try:
        result = execute_action(db, body)
        db.commit()
        return result
    except (ValueError, TypeError, OverflowError) as exc:
        db.rollback()
        raise HTTPException(422, str(exc))

@app.post("/api/inference/search-space/action")
def inference_search_space_action(body: dict[str, Any], db: Session = Depends(get_db)):
    from .services.inference_search_space import execute_action
    try:
        result=execute_action(db,body); db.commit(); return result
    except (ValueError, TypeError, OverflowError) as exc:
        db.rollback(); raise HTTPException(422,str(exc))


@app.post("/api/algorithm-evolution/action")
def algorithm_evolution_action(body: dict[str,Any],db: Session=Depends(get_db)):
    from sqlalchemy.exc import IntegrityError
    from sqlalchemy.orm.exc import StaleDataError
    from .services.algorithm_evolution import action
    try:
        result=action(db,body)
        db.commit()
        return result
    except (StaleDataError,IntegrityError) as exc:
        db.rollback()
        raise HTTPException(409,"Concurrent evolution update. Refresh the run.") from exc
    except (ValueError,KeyError,TypeError,IndexError,OverflowError,AttributeError) as exc:
        db.rollback()
        raise HTTPException(422,str(exc)) from exc
