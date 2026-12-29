"""Dedicated, allowlisted Hardware Worker queue. No arbitrary shell execution."""
from __future__ import annotations
import hashlib
import hmac
import base64
import json
import logging
import os
import socket
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import update, or_, and_
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import HardwareExecutionJob, Hardware, Project, Task
from ..config import ARTIFACT_DIR
from ..adapters.registry import get_adapter, get_device_probe_adapter, load_plugins
from ..adapters.contracts import EvidenceContractError, validate_artifact_hash

log=logging.getLogger("heteroforge.hardware_worker")

OPERATIONS={"probe_device":"device_probe","compile_kernel":"compile_kernel","run_kernel":"run_kernel","capture_profile":"capture_profile",
 "benchmark_model":"benchmark_model","quantize_model":"quantize_model","prune_model":"prune_model",
 "distill_model":"distill_model","evaluate_lightened_model":"evaluate_lightened_model","export_lightened_model":"export_lightened_model",
 "lighten_model":"lighten_model","benchmark_kernel":"benchmark_kernel","autotune_kernel":"autotune_kernel",
 "optimize_operator":"optimize_operator","optimize_communication":"optimize_communication",
 "optimize_inference":"optimize_inference","optimize_scheduling":"optimize_scheduling"}


def utc_now(): return datetime.now(timezone.utc)
def _enabled(name): return os.getenv(name,"false").lower() in {"1","true","yes","on"}
def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def canonical_hash(payload: dict[str,Any])->str:
    return hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def enqueue_hardware_job(db: Session, *, project_id: int, hardware_id: int, operation: str,
                         request: dict[str,Any], task_id: int|None=None) -> HardwareExecutionJob:
    if operation not in OPERATIONS: raise ValueError("unsupported hardware operation")
    if not isinstance(request,dict) or len(json.dumps(request,ensure_ascii=False))>1_000_000:
        raise ValueError("hardware request must be an object up to 1 MB")
    if not db.get(Project,project_id): raise ValueError("project not found")
    if not db.get(Hardware,hardware_id): raise ValueError("hardware not found")
    if task_id is not None:
        task = db.get(Task, task_id)
        if not task or (task.project_id, task.hardware_id) != (project_id, hardware_id):
            raise ValueError("task/project/hardware scope mismatch")
    # Vendor adapters receive structured operation arguments only. Reject command
    # execution primitives recursively, not just at the JSON root.
    forbidden={"command","cmd","shell","script","pre_exec","post_exec","executable","argv","subprocess","exec_command"}
    def inspect_payload(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).strip().lower() in forbidden:
                    raise ValueError("arbitrary command fields are forbidden")
                inspect_payload(child)
        elif isinstance(value, list):
            for child in value:
                inspect_payload(child)
    inspect_payload(request)
    row=HardwareExecutionJob(project_id=project_id,hardware_id=hardware_id,task_id=task_id,operation=operation,
        request_json=json.dumps(request,ensure_ascii=False),request_sha256=canonical_hash(request),status="queued")
    db.add(row);db.flush();return row


def claim_next_hardware_job() -> int|None:
    db=SessionLocal()
    try:
        candidate=db.query(HardwareExecutionJob.id).filter(HardwareExecutionJob.status=="queued").order_by(
            HardwareExecutionJob.created_at.asc(),HardwareExecutionJob.id.asc()).first()
        if not candidate:return None
        job_id=candidate[0]
        changed=db.execute(update(HardwareExecutionJob).where(HardwareExecutionJob.id==job_id,HardwareExecutionJob.status=="queued").values(
            status="running",started_at=utc_now(),heartbeat_at=utc_now(),worker_id=f"{socket.gethostname()}:{os.getpid()}",attempts=HardwareExecutionJob.attempts+1))
        db.commit();return job_id if changed.rowcount==1 else None
    finally:db.close()


def _decode_attestation_key(value: str | bytes | None) -> bytes:
    if value is None:
        return b""
    if isinstance(value, bytes):
        raw = value
    else:
        try:
            raw = base64.b64decode(str(value).strip(), validate=True)
        except Exception:
            return b""
    return raw


def _attestation_keypair() -> tuple[bytes, bytes]:
    """Return the Worker private seed and public key, verifying they form a pair."""
    private_raw = _decode_attestation_key(os.getenv("HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64"))
    public_raw = _decode_attestation_key(os.getenv("HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64"))
    if len(private_raw) != 32 or len(public_raw) != 32:
        raise RuntimeError("Worker attestation requires Ed25519 private/public keys (32-byte raw keys, base64 encoded)")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    derived_public = Ed25519PrivateKey.from_private_bytes(private_raw).public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    if not hmac.compare_digest(derived_public, public_raw):
        raise RuntimeError("Worker attestation private/public key pair does not match")
    return private_raw, public_raw


def _evidence_digest(result: dict[str, Any]) -> str:
    """Hash the complete evidence envelope, excluding only its signature wrapper."""
    evidence = {k: v for k, v in result.items() if k != "worker_attestation"}
    canonical = json.dumps(evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()
    return hashlib.sha256(canonical).hexdigest()


def _worker_attest(result: dict[str,Any], job: HardwareExecutionJob) -> dict[str,Any]:
    private_raw, public_raw = _attestation_keypair()
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    payload={"job_id":job.id,"request_sha256":job.request_sha256,"operation":job.operation,
             "vendor":result.get("hardware_fingerprint",{}).get("vendor"),"artifact_hash":result.get("artifact_hash") or result.get("raw_artifact_hash"),
             "evidence_sha256":_evidence_digest(result),
             "issued_at":utc_now().isoformat(),"worker_id":job.worker_id,
             "key_id":hashlib.sha256(public_raw).hexdigest()[:16]}
    canonical=json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
    signature=Ed25519PrivateKey.from_private_bytes(private_raw).sign(canonical)
    result["worker_attestation"]={**payload,"algorithm":"Ed25519","signature":base64.b64encode(signature).decode("ascii")}
    return result


def verify_worker_attestation(attestation: dict[str,Any], public_key: str|bytes|None=None, *, evidence: dict[str, Any] | None = None)->bool:
    if not isinstance(attestation,dict) or attestation.get("algorithm")!="Ed25519":
        return False
    public_raw = _decode_attestation_key(public_key if public_key is not None else os.getenv("HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64"))
    if len(public_raw) != 32:
        return False
    expected_key_id=hashlib.sha256(public_raw).hexdigest()[:16]
    if not hmac.compare_digest(str(attestation.get("key_id", "")), expected_key_id):
        return False
    try:
        if evidence is not None and not hmac.compare_digest(
            str(attestation.get("evidence_sha256", "")), _evidence_digest(evidence)
        ):
            return False
        if not attestation.get("evidence_sha256"):
            return False
        signature=base64.b64decode(str(attestation.get("signature", "")), validate=True)
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        payload={k:v for k,v in attestation.items() if k not in {"algorithm","signature"}}
        canonical=json.dumps(payload,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
        Ed25519PublicKey.from_public_bytes(public_raw).verify(signature,canonical)
        return True
    except Exception:
        return False

def _hardware_execution_ready(hardware) -> tuple[bool, str]:
    if hardware is None:
        return False, "hardware_not_found"
    if bool(getattr(hardware, "is_demo", True)):
        return False, "demo_hardware_cannot_execute_real_jobs"
    if str(getattr(hardware, "status", "")).lower() != "online":
        return False, "hardware_must_be_online_after_a_real_device_probe"
    return True, "ready"


def _trusted(adapter) -> tuple[bool,str]:
    if not _enabled("HETEROFORGE_ENABLE_VENDOR_EXECUTION") or not _enabled("HETEROFORGE_HARDWARE_WORKER_ENABLED"):
        return False,"hardware execution is disabled"
    manifest=adapter.manifest()
    if not manifest.get("configured") or not manifest.get("isolated_execution"):
        return False,"adapter is not configured for isolated execution"
    trusted={x.strip().lower() for x in os.getenv("HETEROFORGE_TRUSTED_ADAPTERS","").split(",") if x.strip()}
    if str(manifest.get("vendor","")).lower() not in trusted:
        return False,"adapter vendor is not in HETEROFORGE_TRUSTED_ADAPTERS"
    try:
        _attestation_keypair()
    except Exception as exc:
        return False, str(exc)
    return True,"trusted"


def _invoke(adapter, operation: str, request: dict[str,Any]) -> dict[str,Any]:
    if operation == "probe_device":
        return adapter.probe()
    if operation=="lighten_model":
        from .model_lightening_pipeline import execute_lightening
        return execute_lightening(adapter,request)
    if operation=="autotune_kernel":
        from .kernel_autotune import run_bounded_autotune
        return run_bounded_autotune(adapter, request)
    method=OPERATIONS[operation]
    return getattr(adapter,method)({**request,"operation":operation})


def _resolve_job_artifact(db: Session, *, project_id: int, hardware_id: int, artifact_id: str) -> dict[str, Any] | None:
    """Resolve a prior completed Worker artifact within the same project/device scope."""
    target = str(artifact_id or "").strip()
    if not target or len(target) > 256:
        return None
    rows = db.query(HardwareExecutionJob).filter(
        HardwareExecutionJob.project_id == project_id,
        HardwareExecutionJob.hardware_id == hardware_id,
        HardwareExecutionJob.status == "completed",
    ).order_by(HardwareExecutionJob.id.desc()).limit(300).all()
    for prior in rows:
        try:
            payload = json.loads(prior.result_json or "{}")
        except Exception:
            continue
        sig = payload.get("worker_attestation", {})
        if sig.get("job_id") != prior.id or sig.get("operation") != prior.operation or sig.get("request_sha256") != prior.request_sha256 or not verify_worker_attestation(sig, evidence=payload):
            continue
        matches = []
        if payload.get("artifact_id") == target:
            matches.append({"source_hash": payload.get("source_hash") or payload.get("source_model_hash"), "artifact_hash": payload.get("artifact_hash")})
        export = payload.get("export") or {}
        if isinstance(export, dict) and export.get("artifact_id") == target:
            matches.append({"source_hash": payload.get("source_model_hash"), "artifact_hash": export.get("artifact_hash")})
        for item in payload.get("artifacts", []) if isinstance(payload.get("artifacts"), list) else []:
            if isinstance(item, dict) and item.get("artifact_id") == target:
                matches.append({"source_hash": None, "artifact_hash": item.get("artifact_hash")})
        if not matches:
            continue
        expected_hash = str(matches[-1].get("artifact_hash") or "").lower()
        if len(expected_hash) != 64:
            continue
        for item in payload.get("verified_artifacts", []):
            if not isinstance(item, dict) or str(item.get("sha256", "")).lower() != expected_hash:
                continue
            root = (ARTIFACT_DIR / "hardware" / str(prior.id)).resolve()
            candidate = (root / str(item.get("path") or "")).resolve()
            if root not in candidate.parents or not candidate.is_file():
                continue
            actual = _file_sha256(candidate)
            if not hmac.compare_digest(actual, expected_hash):
                continue
            return {"artifact_id": target, "path": str(candidate), "sha256": actual,
                    "source_hash": matches[-1].get("source_hash"), "source_job_id": prior.id,
                    "hardware_id": hardware_id, "project_id": project_id, "store": "worker_local_verified"}
    return None


def _resolve_request_artifacts(db: Session, job: HardwareExecutionJob, request: dict[str, Any], manifest: dict[str, Any],
                               *, adapter=None, output_dir: Path | None = None) -> dict[str, Any]:
    refs = ("compiled_artifact_id", "source_artifact_id", "reference_artifact_id", "source_model_artifact_id",
            "teacher_model_artifact_id", "calibration_dataset_artifact_id", "evaluation_dataset_artifact_id")
    expected_hash_fields = {
        "compiled_artifact_id": "compiled_artifact_hash", "source_artifact_id": "source_hash",
        "reference_artifact_id": "reference_hash", "source_model_artifact_id": "source_model_hash",
        "teacher_model_artifact_id": "teacher_model_hash", "calibration_dataset_artifact_id": "calibration_dataset_hash",
        "evaluation_dataset_artifact_id": "evaluation_dataset_hash",
    }
    resolved = {}
    for key in refs:
        artifact_id = request.get(key)
        if not artifact_id:
            continue
        item = _resolve_job_artifact(db, project_id=job.project_id, hardware_id=job.hardware_id, artifact_id=str(artifact_id))
        if item is None:
            if manifest.get("capabilities", {}).get("artifact_store") is not True:
                raise EvidenceContractError(f"{key} cannot be resolved to a verified artifact in this project/device; a trusted external artifact_store plugin is required")
            expected_hash = request.get(expected_hash_fields[key])
            if not expected_hash:
                raise EvidenceContractError(f"external {key} requires {expected_hash_fields[key]} so the Worker can verify downloaded bytes")
            expected_hash = validate_artifact_hash(expected_hash, expected_hash_fields[key])
            resolver = getattr(adapter, "resolve_artifact", None)
            if not callable(resolver) or output_dir is None:
                raise EvidenceContractError("artifact_store capability requires an implemented resolve_artifact method")
            fetched = resolver({"artifact_id": str(artifact_id), "expected_sha256": expected_hash,
                "project_id": job.project_id, "hardware_id": job.hardware_id, "job_id": job.id,
                "output_dir": str(output_dir), "artifact_role": key})
            if not isinstance(fetched, dict) or fetched.get("artifact_id") != str(artifact_id):
                raise EvidenceContractError("external artifact resolver did not bind the requested artifact_id")
            root = output_dir.resolve()
            candidate = (root / str(fetched.get("path") or "")).resolve()
            if root not in candidate.parents or not candidate.is_file():
                raise EvidenceContractError("external artifact resolver path escapes the current job directory or is missing")
            actual = _file_sha256(candidate)
            if not hmac.compare_digest(actual, expected_hash) or not hmac.compare_digest(str(fetched.get("sha256", "")).lower(), actual):
                raise EvidenceContractError("external artifact bytes do not match the requested SHA256")
            item = {"artifact_id": str(artifact_id), "path": str(candidate), "relative_path": candidate.relative_to(root).as_posix(),
                "sha256": actual, "source_job_id": None, "hardware_id": job.hardware_id, "project_id": job.project_id,
                "store": "external_store_worker_verified"}
        else:
            expected_source = request.get("source_hash") if key in {"compiled_artifact_id", "source_artifact_id"} else request.get("reference_hash") if key == "reference_artifact_id" else request.get("source_model_hash") if key == "source_model_artifact_id" else None
            if expected_source and item.get("source_hash") and not hmac.compare_digest(str(expected_source).lower(), str(item["source_hash"]).lower()):
                raise EvidenceContractError(f"{key} source hash does not match the referenced artifact")
            expected_hash = request.get(expected_hash_fields[key])
            if expected_hash and not hmac.compare_digest(str(expected_hash).lower(), item["sha256"]):
                raise EvidenceContractError(f"{key} hash does not match the verified artifact")
        resolved[key] = item
    return resolved


def _validate_fingerprint_matches_hardware(fingerprint: dict[str, str], hardware) -> None:
    """Bind an adapter-reported fingerprint to the registered, probed hardware record."""
    def vendor_key(value: str) -> str:
        raw = str(value or "").strip().lower()
        if any(x in raw for x in ("nvidia", "英伟达")): return "nvidia"
        if any(x in raw for x in ("metax", "mxmaca", "沐曦")): return "muxi"
        if any(x in raw for x in ("ascend", "昇腾", "huawei")): return "ascend"
        return raw
    if vendor_key(fingerprint.get("vendor")) != vendor_key(hardware.vendor):
        raise EvidenceContractError("adapter fingerprint vendor does not match the probed hardware record")
    expected_sku = str(hardware.name or "").strip().lower()
    actual_sku = str(fingerprint.get("device_sku") or "").strip().lower()
    if expected_sku and expected_sku not in {"unknown", "gpu", "target gpu"} and actual_sku != expected_sku:
        raise EvidenceContractError("adapter fingerprint device_sku does not match the probed hardware record")
    for field, expected in (("driver_version", hardware.driver_version), ("sdk_version", hardware.sdk_version)):
        expected = str(expected or "").strip()
        actual = str(fingerprint.get(field) or "").strip()
        if expected and expected.lower() not in {"unknown", "not_applicable"} and actual != expected:
            raise EvidenceContractError(f"adapter fingerprint {field} does not match the probed hardware record")


def _sync_linked_task(db: Session, job: HardwareExecutionJob, status: str, result: dict[str, Any] | None = None):
    if not job.task_id:
        return
    task = db.get(Task, job.task_id)
    if not task:
        return
    prior = json.loads(task.result_json or "{}")
    prior["hardware_execution"] = {"job_id": job.id, "operation": job.operation, "status": status,
                                   "result": result or {}, "error": job.error}
    if status == "completed":
        prior["is_real_execution"] = bool((result or {}).get("is_real_execution") is True)
        if (result or {}).get("is_real_measurement") is True:
            prior["is_real_measurement"] = True
            prior["measurements"] = (result or {}).get("metrics") or (result or {}).get("benchmark")
        task.stage = "Hardware execution completed" if (result or {}).get("status") == "completed" else f"Hardware execution outcome: {(result or {}).get('status', 'completed')}"
    elif status in {"failed", "blocked"}:
        task.stage = f"Hardware execution {status}"
    task.result_json = json.dumps(prior, ensure_ascii=False, default=str)


def _record_kernel_benchmark(db: Session, job: HardwareExecutionJob, request: dict[str, Any], result: dict[str, Any]) -> None:
    """Persist benchmark evidence and compare only against an explicitly approved baseline."""
    from ..models import AgentKernelBenchmarkBaseline, AgentKernelBenchmarkRecord
    from ..adapters.contracts import validate_artifact_hash
    kernel_key = str(result.get("kernel_key") or request.get("kernel_key") or request.get("kernel_name") or "").strip()
    if not kernel_key:
        raise EvidenceContractError("kernel benchmark request must provide kernel_key")
    source_hash = validate_artifact_hash(result.get("source_hash") or request.get("source_hash"), "source_hash")
    workload_hash = validate_artifact_hash(result.get("workload_hash") or request.get("workload_hash"), "workload_hash")
    metrics = result.get("metrics") or {}
    p50 = float(metrics["p50_us"]); p95 = float(metrics["p95_us"])
    fingerprint = result["hardware_fingerprint"]
    fkey = canonical_hash(fingerprint)
    baseline = db.query(AgentKernelBenchmarkBaseline).filter_by(project_id=job.project_id, hardware_id=job.hardware_id,
        kernel_key=kernel_key, workload_hash=workload_hash, fingerprint_key=fkey, status="approved").first()
    regression = ((p95 - baseline.p95_us) / baseline.p95_us * 100.0) if baseline and baseline.p95_us > 0 else None
    threshold = max(1.0, float(os.getenv("HETEROFORGE_KERNEL_REGRESSION_THRESHOLD_PCT", "5")))
    gate = "unbaselined" if baseline is None else "regression" if regression is not None and regression > threshold else "passed"
    row = AgentKernelBenchmarkRecord(project_id=job.project_id, job_id=job.id, baseline_id=baseline.id if baseline else None,
        hardware_id=job.hardware_id, kernel_key=kernel_key, source_hash=source_hash, workload_hash=workload_hash,
        p50_us=p50, p95_us=p95, repetitions=int(result.get("repetitions", 0)),
        regression_pct=round(regression, 3) if regression is not None else None, gate_status=gate,
        metrics_json=json.dumps(metrics, ensure_ascii=False),
        hardware_fingerprint_json=json.dumps(fingerprint, ensure_ascii=False),
        raw_artifact_hash=validate_artifact_hash(result.get("raw_artifact_hash"), "raw_artifact_hash"))
    db.add(row)
    if baseline:
        result["performance_regression"] = {"baseline_id": baseline.id, "regression_pct": row.regression_pct,
            "threshold_pct": threshold, "gate_status": gate}
    else:
        candidate = db.query(AgentKernelBenchmarkBaseline).filter_by(project_id=job.project_id, hardware_id=job.hardware_id,
            kernel_key=kernel_key, workload_hash=workload_hash, fingerprint_key=fkey, status="candidate").first()
        occupied = db.query(AgentKernelBenchmarkBaseline).filter_by(hardware_id=job.hardware_id, kernel_key=kernel_key, workload_hash=workload_hash, fingerprint_key=fkey).first()
        if not candidate and not occupied:
            db.add(AgentKernelBenchmarkBaseline(project_id=job.project_id, hardware_id=job.hardware_id,
                kernel_key=kernel_key, source_hash=source_hash, workload_hash=workload_hash, fingerprint_key=fkey,
                hardware_fingerprint_json=json.dumps(fingerprint, ensure_ascii=False), p50_us=p50, p95_us=p95,
                repetitions=int(result.get("repetitions", 0)), raw_artifact_hash=result["raw_artifact_hash"], status="candidate"))
        result["performance_regression"] = {"gate_status":"unbaselined", "message":"首次测量仅形成待审批基线候选，不自动晋升"}
    db.flush()


def process_hardware_job(job_id: int) -> None:
    db=SessionLocal()
    try:
        job=db.get(HardwareExecutionJob,job_id)
        if not job or job.status!="running":return
        hardware=db.get(Hardware,job.hardware_id)
        if not hardware:
            job.status="failed";job.error="hardware_not_found";job.finished_at=utc_now();_sync_linked_task(db,job,job.status);db.commit();return
        # A compiler being installed is not proof that a real device is present.
        # Never execute hardware work against demo, registered-only or offline rows.
        hardware_ready, hardware_reason = _hardware_execution_ready(hardware)
        if job.operation != "probe_device" and not hardware_ready:
            reason = hardware_reason
            job.status="blocked";job.error=reason;job.finished_at=utc_now()
            job.result_json=json.dumps({"status":"blocked","reason":reason,"is_real_execution":False,
                "hardware":{"id":hardware.id,"vendor":hardware.vendor,"status":hardware.status,"is_demo":bool(hardware.is_demo)}},ensure_ascii=False)
            _sync_linked_task(db,job,job.status,json.loads(job.result_json));db.commit();return
        # Third-party SDK entry points are loaded only in this dedicated worker.
        load_plugins(force=True)
        # A device probe must use the actual vendor device adapter, not a compiler-only adapter.
        adapter=(get_device_probe_adapter(hardware.vendor)
                 if job.operation == "probe_device" else get_adapter(hardware.vendor, load_external=True, operation=job.operation))
        trusted,reason=_trusted(adapter)
        if not trusted:
            job.status="blocked";job.error=reason;job.finished_at=utc_now();job.result_json=json.dumps({"status":"blocked","reason":reason,"is_real_execution":False},ensure_ascii=False);_sync_linked_task(db,job,job.status,json.loads(job.result_json));db.commit();return
        manifest=adapter.manifest()
        capability_key={"probe_device":"device_probe","compile_kernel":"kernel_compile","run_kernel":"kernel_execute","capture_profile":"profiler_capture",
            "benchmark_kernel":"kernel_benchmark","autotune_kernel":"kernel_tuning",
            "benchmark_model":"model_benchmark","quantize_model":"quantization","prune_model":"pruning",
            "distill_model":"distillation_training","evaluate_lightened_model":"model_quality_evaluation",
            "export_lightened_model":"model_lightening","lighten_model":"model_lightening",
            "optimize_operator":"operator_optimization","optimize_communication":"communication_optimization",
            "optimize_inference":"inference_optimization","optimize_scheduling":"scheduling_optimization"}[job.operation]
        capability=manifest.get("capabilities",{}).get(capability_key,False)
        if job.operation == "autotune_kernel":
            capability = capability and manifest.get("capabilities",{}).get("kernel_execute",False) and manifest.get("capabilities",{}).get("kernel_benchmark",False)
        if not capability:
            job.status="blocked";job.error=f"adapter_capability_unavailable:{job.operation}";job.finished_at=utc_now();job.result_json=json.dumps({"status":"capability_unavailable","adapter":manifest},ensure_ascii=False);_sync_linked_task(db,job,job.status,json.loads(job.result_json));db.commit();return
        request=json.loads(job.request_json or "{}")
        if canonical_hash(request)!=job.request_sha256:
            raise RuntimeError("queued request integrity check failed")
        execution_ticket=None
        if job.operation in {"optimize_operator","optimize_communication","optimize_inference","optimize_scheduling"}:
            from ..models import ModelFactoryOptimizationJob
            from .algorithm_atoms import bound_campaign
            campaign=db.get(ModelFactoryOptimizationJob,int(request.get("model_factory_job_id",0)))
            if campaign is None: raise EvidenceContractError("optimization campaign missing")
            algorithm_binding=bound_campaign(db,campaign,request)
            if algorithm_binding is not None:
                from .algorithm_evolution import verify_lineage
                verify_lineage(db,algorithm_binding[1],dispatch=True)
                if "evolution" in algorithm_binding[1]:
                    from .hardware_contract import admission
                    execution_ticket=admission(adapter,algorithm_binding[1])
            if algorithm_binding is not None and (job.operation!="optimize_inference" or (job.project_id,job.hardware_id)!=(algorithm_binding[0].project_id,algorithm_binding[0].hardware_id) or campaign.hardware_job_id!=job.id or campaign.status not in {"queued","running"}):
                raise EvidenceContractError("algorithm job scope mismatch")
        job.progress=5;job.heartbeat_at=utc_now();db.commit()
        # Long compiler/training jobs keep their lease alive using a separate DB session.
        import threading
        heartbeat_stop=threading.Event()
        def heartbeat_loop():
            while not heartbeat_stop.wait(max(5.0,float(os.getenv("HETEROFORGE_HARDWARE_WORKER_HEARTBEAT_SECONDS","15")))):
                hb=SessionLocal()
                try:
                    hb.query(HardwareExecutionJob).filter(HardwareExecutionJob.id==job.id,HardwareExecutionJob.status=="running").update(
                        {HardwareExecutionJob.heartbeat_at:utc_now()},synchronize_session=False)
                    hb.commit()
                finally:hb.close()
        heartbeat_thread=threading.Thread(target=heartbeat_loop,daemon=True)
        heartbeat_thread.start()
        output_dir=ARTIFACT_DIR/"hardware"/str(job.id)
        output_dir.mkdir(parents=True,exist_ok=True)
        hardware_record={"vendor":hardware.vendor,"device_sku":hardware.name,"driver_version":hardware.driver_version,
            "sdk_version":hardware.sdk_version,"architecture":hardware.architecture,"device_type":hardware.device_type}
        try:
            resolved_artifacts = _resolve_request_artifacts(db, job, request, manifest, adapter=adapter, output_dir=output_dir)
            result=_invoke(adapter,job.operation,{**request,**({"execution_ticket":execution_ticket} if execution_ticket else {}),"job_id":job.id,"project_id":job.project_id,"hardware_id":job.hardware_id,
                "hardware_record":hardware_record,"output_dir":str(output_dir),"request_sha256":job.request_sha256,
                "adapter_manifest":manifest,"resolved_artifacts":resolved_artifacts})
        finally:
            heartbeat_stop.set();heartbeat_thread.join(timeout=2)
        if not isinstance(result,dict):raise TypeError("adapter result must be an object")
        if execution_ticket and result.get("execution_receipt",{}).get("binding")!=execution_ticket["binding"]:
            raise EvidenceContractError("missing live hardware execution proof")
        if job.operation in {"optimize_operator","optimize_communication","optimize_inference","optimize_scheduling"}:
            # The Worker already re-computed canonical_hash(request) above. Attach that
            # trusted digest rather than trusting a plugin-echoed request identity.
            if result.get("request_sha256") not in (None, job.request_sha256):
                raise EvidenceContractError("adapter returned a mismatched request_sha256")
            if result.get("job_input_sha256") not in (None, job.request_sha256):
                raise EvidenceContractError("adapter returned a mismatched job_input_sha256")
            result["request_sha256"] = job.request_sha256
            result["job_input_sha256"] = job.request_sha256
        if job.operation == "probe_device":
            if result.get("available") is not True or result.get("is_demo") is True:
                hardware.status="probe_unavailable"
                job.status="failed";job.error=str(result.get("message") or "real_device_probe_failed")[:3000]
                job.result_json=json.dumps({**result,"status":"probe_unavailable","is_real_execution":False},ensure_ascii=False,default=str)
                job.finished_at=utc_now();_sync_linked_task(db,job,job.status,result);db.commit();return
            devices=result.get("devices") if isinstance(result.get("devices"),list) else []
            selected_device=devices[0] if devices and isinstance(devices[0],dict) else {}
            adapter_vendor=str(getattr(adapter,"vendor",hardware.vendor))
            runtime_prefix="NVIDIA" if adapter_vendor.lower()=="nvidia" else "MUXI" if adapter_vendor in {"沐曦","沐曦 MACA"} else "ASCEND" if "ascend" in adapter_vendor.lower() else adapter_vendor.upper().replace(" ","_")
            hardware_fingerprint=result.get("hardware_fingerprint") or {
                "vendor":adapter_vendor,
                "device_sku":str(selected_device.get("name") or hardware.name),
                "driver_version":str(selected_device.get("driver_version") or hardware.driver_version),
                "runtime_version":str(result.get("runtime_version") or os.getenv(f"HETEROFORGE_{runtime_prefix}_RUNTIME_VERSION", "") or hardware.sdk_version),
                "compiler_version":str(result.get("compiler_version") or "not_applicable"),
                "sdk_version":str(result.get("sdk_version") or hardware.sdk_version),
                "framework_version":"not_applicable",
            }
            from ..adapters.contracts import validate_fingerprint
            result["hardware_fingerprint"]=validate_fingerprint(hardware_fingerprint)
            result.update({"status":"completed","is_real_execution":True})
            from .hardware_contract import register
            register(hardware,result)
            hardware.status="online";hardware.is_demo=False
            if selected_device.get("driver_version"):hardware.driver_version=str(selected_device["driver_version"])
            if selected_device.get("name"):hardware.name=str(selected_device["name"])
        autotune_diagnostic = (job.operation == "autotune_kernel" and result.get("status") == "no_valid_candidate"
            and result.get("is_real_execution") is True)
        if result.get("is_real_execution") is not True or (result.get("status") not in {"completed","passed"} and not autotune_diagnostic):
            raise RuntimeError(f"adapter did not complete with real execution evidence: {result.get('status','unknown')}")
        # Revalidate vendor-neutral evidence before the result is accepted as a trusted measurement.
        from ..adapters.contracts import validate_fingerprint, validate_artifact_hash
        result["hardware_fingerprint"] = validate_fingerprint(result.get("hardware_fingerprint"))
        if job.operation != "probe_device":
            _validate_fingerprint_matches_hardware(result["hardware_fingerprint"], hardware)
        if job.operation=="probe_device":
            pass  # A valid versioned hardware fingerprint plus worker attestation is the probe evidence.
        elif job.operation=="compile_kernel":
            adapter.validate_execution_evidence("compile_kernel",result)
            if result.get("source_hash") != request.get("source_hash"):
                raise EvidenceContractError("compile source hash does not match submitted request")
        elif job.operation=="run_kernel":
            adapter.validate_execution_evidence("correctness",result)
            for field in ("source_hash", "reference_hash", "test_manifest_hash"):
                if not hmac.compare_digest(str(result.get(field, "")).lower(), str(request.get(field, "")).lower()):
                    raise EvidenceContractError(f"kernel correctness {field} does not match submitted request")
            compiled_ref = resolved_artifacts.get("compiled_artifact_id") or resolved_artifacts.get("source_artifact_id")
            if not compiled_ref or not hmac.compare_digest(str(result.get("executed_artifact_hash", "")).lower(), compiled_ref["sha256"]):
                raise EvidenceContractError("executed_artifact_hash does not match the verified compiled artifact")
        elif job.operation in {"benchmark_kernel", "autotune_kernel"}:
            if not (job.operation == "autotune_kernel" and autotune_diagnostic):
                adapter.validate_execution_evidence("kernel_benchmark",result)
            for field in ("source_hash", "workload_hash"):
                if not hmac.compare_digest(str(result.get(field, "")).lower(), str(request.get(field, "")).lower()):
                    raise EvidenceContractError(f"kernel benchmark {field} does not match submitted request")
            expected_kernel = str(request.get("kernel_key") or request.get("kernel_name") or "")
            if str(result.get("kernel_key", "")) != expected_kernel:
                raise EvidenceContractError("kernel benchmark kernel_key does not match submitted request")
            if job.operation == "benchmark_kernel":
                compiled_ref = resolved_artifacts.get("compiled_artifact_id") or resolved_artifacts.get("source_artifact_id")
                if not compiled_ref or not hmac.compare_digest(str(result.get("executed_artifact_hash", "")).lower(), compiled_ref["sha256"]):
                    raise EvidenceContractError("benchmark executed_artifact_hash does not match the verified compiled artifact")
        elif job.operation=="benchmark_model":adapter.validate_execution_evidence("benchmark",result)
        elif job.operation=="evaluate_lightened_model":adapter.validate_execution_evidence("model_quality",result)
        elif job.operation in {"quantize_model", "prune_model", "distill_model", "export_lightened_model"}:
            if not result.get("artifact_id"):
                raise EvidenceContractError(f"{job.operation} must return artifact_id")
            validate_artifact_hash(result.get("artifact_hash"))
        elif job.operation == "capture_profile":
            adapter.validate_execution_evidence("profile", result)
            compiled_ref = resolved_artifacts.get("compiled_artifact_id") or resolved_artifacts.get("source_artifact_id")
            if not compiled_ref or not hmac.compare_digest(str(result.get("executed_artifact_hash", "")).lower(), compiled_ref["sha256"]):
                raise EvidenceContractError("profiler executed_artifact_hash does not match the verified compiled artifact")
            for field in ("source_hash", "workload_hash"):
                if not hmac.compare_digest(str(result.get(field, "")).lower(), str(request.get(field, "")).lower()):
                    raise EvidenceContractError(f"profiler {field} does not match submitted workload")
            if str(result.get("kernel_key", "")) != str(request.get("kernel_key", "")):
                raise EvidenceContractError("profiler kernel_key does not match submitted request")
            from .profiler import attribute_profile
            result["bottleneck_attribution"] = attribute_profile(result["profile_summary"])
        elif job.operation in {"optimize_operator","optimize_communication","optimize_inference","optimize_scheduling"}:
            from ..models import ModelFactoryOptimizationJob
            model_factory_row = db.get(ModelFactoryOptimizationJob, int(request.get("model_factory_job_id", 0)))
            if not model_factory_row:
                raise EvidenceContractError("model_factory_job_id does not resolve to a registered campaign")
            if model_factory_row.project_id != job.project_id or model_factory_row.hardware_id != job.hardware_id:
                raise EvidenceContractError("Model Factory campaign scope does not match hardware job")
            expected_module = {"optimize_operator":"operator", "optimize_communication":"communication_context",
                "optimize_inference":"inference_flow", "optimize_scheduling":"task_scheduling"}[job.operation]
            if model_factory_row.module_type != expected_module:
                raise EvidenceContractError("Model Factory module type does not match hardware operation")
        elif job.operation == "lighten_model":
            export = result.get("export") or {}
            if not isinstance(export, dict) or not export.get("artifact_id"):
                raise EvidenceContractError("model lightening must return an exported artifact_id")
            validate_artifact_hash(export.get("artifact_hash"), "export.artifact_hash")
            result["artifact_id"] = export["artifact_id"]
            result["artifact_hash"] = export["artifact_hash"]
        if job.operation in {"benchmark_kernel", "autotune_kernel"} and not autotune_diagnostic:
            _record_kernel_benchmark(db, job, request, result)
        # When the plugin returns concrete artifact paths, verify containment and bytes
        # before attesting. Plugins may alternatively use an external immutable store.
        artifact_paths=list(result.get("artifact_paths", []) or [])
        # Include external immutable inputs downloaded into this job directory in the
        # evidence package so a replay can resolve them without trusting a bare ID.
        for resolved in resolved_artifacts.values():
            if resolved.get("store") == "external_store_worker_verified" and resolved.get("relative_path"):
                artifact_paths.append({"path": resolved["relative_path"], "sha256": resolved["sha256"]})
        if artifact_paths:
            verified_paths=[]
            root=output_dir.resolve()
            for item in artifact_paths:
                rel=str(item.get("path") if isinstance(item,dict) else item)
                candidate=(root/rel).resolve()
                if root not in candidate.parents or not candidate.is_file():
                    raise RuntimeError("adapter artifact path escapes output directory or does not exist")
                digest=_file_sha256(candidate)
                declared=item.get("sha256") if isinstance(item,dict) else None
                if declared and not hmac.compare_digest(digest,str(declared).lower()):
                    raise RuntimeError("adapter artifact hash mismatch")
                verified_paths.append({"path":rel,"sha256":digest,"size_bytes":candidate.stat().st_size})
            result["verified_artifacts"]=verified_paths
            required_output_hash = None
            if job.operation == "compile_kernel":
                required_output_hash = result.get("artifact_hash")
            elif job.operation in {"capture_profile", "benchmark_kernel"}:
                required_output_hash = result.get("raw_artifact_hash")
            elif job.operation == "autotune_kernel" and result.get("is_real_measurement") is True:
                required_output_hash = result.get("raw_artifact_hash")
            elif job.operation in {"optimize_operator","optimize_communication","optimize_inference","optimize_scheduling"}:
                required_output_hash = result.get("evidence_artifact_hash")
            elif job.operation == "lighten_model":
                required_output_hash = (result.get("export") or {}).get("artifact_hash")
            if required_output_hash:
                digest = validate_artifact_hash(required_output_hash, "required_output_artifact_hash")
                if not any(hmac.compare_digest(item["sha256"], digest) for item in verified_paths):
                    raise EvidenceContractError(f"{job.operation} must persist a verifiable output file matching {digest}")
        elif job.operation in {"optimize_operator","optimize_communication","optimize_inference","optimize_scheduling"}:
            raise EvidenceContractError("Model Factory optimization must return verifiable artifact_paths")

        # The complete Model Factory result is validated only after evidence files have
        # been re-hashed by this Worker. A digest string alone is never accepted as proof.
        if job.operation in {"optimize_operator","optimize_communication","optimize_inference","optimize_scheduling"}:
            from ..models import ModelFactoryOptimizationJob
            from .model_factory_optimizer import validate_trial_result
            campaign = db.get(ModelFactoryOptimizationJob, int(request.get("model_factory_job_id", 0)))
            if not campaign:
                raise EvidenceContractError("Model Factory campaign disappeared before evidence validation")
            verified_hashes = {str(item.get("sha256", "")).lower() for item in result.get("verified_artifacts", [])}
            evidence_hash = str(result.get("evidence_artifact_hash", "")).lower()
            if not evidence_hash or evidence_hash not in verified_hashes:
                raise EvidenceContractError("evidence_artifact_hash must match a Worker-verified artifact file")
            from .algorithm_atoms import worker_validate
            algorithm_evidence=worker_validate(db,campaign,job,request,result,resolved_artifacts,output_dir)
            if algorithm_evidence is not None:
                result["validated_algorithm_evidence"]=algorithm_evidence
            result["validated_trial_evidence"] = validate_trial_result(campaign, result)
        result=_worker_attest(result,job)
        if not verify_worker_attestation(result.get("worker_attestation", {}), evidence=result):
            raise RuntimeError("hardware worker attestation self-verification failed")
        # Prevent adapters from accidentally echoing credentials into persisted result JSON.
        encoded=json.dumps(result,ensure_ascii=False,default=str)
        if any(token in encoded.lower() for token in ("sk-proj-","sk-ant-","bearer ")):
            raise RuntimeError("adapter result contains a credential-like token; result was rejected")
        job.result_json=json.dumps(result,ensure_ascii=False,default=str)
        job.status="completed";job.progress=100;job.finished_at=utc_now();job.heartbeat_at=utc_now();job.error=""
        if job.operation in {"optimize_operator","optimize_communication","optimize_inference","optimize_scheduling"}:
            from ..models import ModelFactoryOptimizationJob, ModelFactoryOptimizationTrial
            campaign=db.get(ModelFactoryOptimizationJob,int(request.get("model_factory_job_id",0)))
            if campaign:
                validated = result.get("validated_trial_evidence", {})
                metrics={"baseline":result.get("baseline_metrics",{}),"candidate":result.get("candidate_metrics",{}),
                         "objective_metric":validated.get("objective_metric"),
                         "objective_direction":validated.get("objective_direction"),
                         "improvement_pct":validated.get("objective_improvement_pct"),
                         "improvement_absolute":validated.get("objective_improvement_absolute"),
                         "repetitions":validated.get("repetitions"),"hardware_fingerprint":validated.get("hardware_fingerprint")}
                evidence_digest=hashlib.sha256(json.dumps({"result":result,"attestation":result.get("worker_attestation")},
                    sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
                candidate_key=str(result.get("candidate_key") or f"job-{job.id}")[:120]
                existing=db.query(ModelFactoryOptimizationTrial).filter_by(job_id=campaign.id,candidate_key=candidate_key).first()
                if not existing:
                    db.add(ModelFactoryOptimizationTrial(job_id=campaign.id,candidate_key=candidate_key,
                        config_json=json.dumps(result.get("candidate_config",{}),ensure_ascii=False),
                        correctness_json=json.dumps(result.get("quality_gates",{}),ensure_ascii=False),
                        metrics_json=json.dumps(metrics,ensure_ascii=False),evidence_digest=evidence_digest,gate_status="passed"))
                campaign.status="evaluated"
                campaign.result_json=json.dumps({"execution":"completed","hardware_job_id":job.id,
                    "is_real_execution":True,"worker_attested":True,"evidence_digest":evidence_digest,
                    "objective_metric":result.get("objective_metric"),"improvement_pct":result.get("improvement_pct"),
                    "quality_gates":result.get("quality_gates",{})},ensure_ascii=False)
                campaign.updated_at=utc_now()
        from .failure_atoms import hardware_result
        hardware_result(db,job,result=result)
        _sync_linked_task(db,job,job.status,result)
        db.commit()
    except Exception as exc:
        db.rollback();job=db.get(HardwareExecutionJob,job_id)
        if job:
            max_attempts=max(1,int(os.getenv("HETEROFORGE_HARDWARE_WORKER_MAX_ATTEMPTS","1")))
            job.error=f"{type(exc).__name__}: {exc}"[:3000]
            job.status="queued" if job.attempts<max_attempts else "failed"
            job.finished_at=None if job.status=="queued" else utc_now()
            try:
                request_payload=json.loads(job.request_json or "{}")
                campaign_id=int(request_payload.get("model_factory_job_id") or 0)
                if campaign_id:
                    from ..models import ModelFactoryOptimizationJob
                    campaign=db.get(ModelFactoryOptimizationJob,campaign_id)
                    if campaign and job.status=="failed":
                        campaign.status="failed";campaign.result_json=json.dumps({"execution":"failed","hardware_job_id":job.id,"error":job.error},ensure_ascii=False)
            except Exception:
                pass
            from .failure_atoms import hardware_result
            hardware_result(db,job,error=exc)
            _sync_linked_task(db,job,job.status)
            db.commit()
        log.exception("Hardware job %s failed",job_id)
    finally:db.close()


def recover_stale_hardware_jobs(stale_seconds: int=1800)->dict[str,int]:
    db=SessionLocal();counts={"requeued":0,"failed":0};cutoff=utc_now()-timedelta(seconds=max(60,stale_seconds))
    try:
        rows=db.query(HardwareExecutionJob).filter(HardwareExecutionJob.status=="running",
            or_(and_(HardwareExecutionJob.heartbeat_at.is_not(None),HardwareExecutionJob.heartbeat_at<cutoff),
                and_(HardwareExecutionJob.heartbeat_at.is_(None),HardwareExecutionJob.started_at<cutoff))).all()
        for row in rows:
            maximum=max(1,int(os.getenv("HETEROFORGE_HARDWARE_WORKER_MAX_ATTEMPTS","1")))
            if row.attempts<maximum:row.status="queued";row.started_at=None;row.heartbeat_at=None;row.error="worker_heartbeat_expired";counts["requeued"]+=1
            else:row.status="failed";row.finished_at=utc_now();row.error="worker_heartbeat_expired_retry_limit";counts["failed"]+=1
        db.commit();return counts
    finally:db.close()


def hardware_worker_loop():
    if not _enabled("HETEROFORGE_HARDWARE_WORKER_ENABLED"):
        log.warning("Hardware Worker is disabled. Set HETEROFORGE_HARDWARE_WORKER_ENABLED=true only in a dedicated GPU worker deployment.")
    poll=max(.25,float(os.getenv("HETEROFORGE_HARDWARE_WORKER_POLL_SECONDS","1")))
    stale=int(os.getenv("HETEROFORGE_HARDWARE_WORKER_STALE_SECONDS","1800"))
    import signal
    stop={"value":False}
    signal.signal(signal.SIGTERM,lambda *_:stop.update(value=True));signal.signal(signal.SIGINT,lambda *_:stop.update(value=True))
    last_recovery=0.0
    while not stop["value"]:
        if time.monotonic()-last_recovery>max(10,stale/10):
            counts=recover_stale_hardware_jobs(stale);last_recovery=time.monotonic()
            if counts["requeued"] or counts["failed"]:log.warning("Recovered hardware jobs: %s",counts)
        job_id=claim_next_hardware_job()
        if job_id is None:time.sleep(poll);continue
        log.info("Claimed hardware execution job %s",job_id);process_hardware_job(job_id)
