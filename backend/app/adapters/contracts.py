"""Version-pinned, evidence-bearing contract shared by NVIDIA, Muxi and Ascend adapters.

Vendor plugins may differ internally, but the platform accepts comparable outputs only
when the device/software fingerprint and source/result artifacts are attached.
"""
from __future__ import annotations

import re
import math
from typing import Any

FINGERPRINT_FIELDS = (
    "vendor", "device_sku", "driver_version", "runtime_version",
    "compiler_version", "sdk_version", "framework_version",
)
HASH_RE = re.compile(r"^[0-9a-f]{64}$", re.I)


class EvidenceContractError(ValueError):
    pass


def validate_fingerprint(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise EvidenceContractError("hardware_fingerprint must be an object")
    normalized = {key: str(value.get(key) or "").strip() for key in FINGERPRINT_FIELDS}
    invalid_placeholders = {"unknown", "n/a", "na", "none", "not set", "unset", ""}
    missing = [key for key, item in normalized.items()
               if not item or (key != "compiler_version" and item.lower() in invalid_placeholders)]
    if missing:
        raise EvidenceContractError("hardware fingerprint missing: " + ", ".join(missing))
    return normalized


def validate_artifact_hash(value: Any, field: str = "artifact_hash") -> str:
    digest = str(value or "").strip()
    if not HASH_RE.fullmatch(digest):
        raise EvidenceContractError(f"{field} must be a SHA256 hex digest")
    return digest.lower()


def validate_compile_evidence(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict) or result.get("status") != "completed":
        raise EvidenceContractError("kernel compilation did not complete")
    validate_fingerprint(result.get("hardware_fingerprint"))
    validate_artifact_hash(result.get("artifact_hash"))
    validate_artifact_hash(result.get("source_hash"), "source_hash")
    if result.get("is_real_execution") is not True:
        raise EvidenceContractError("compile result is not attested as real isolated execution")
    return result


def validate_correctness_evidence(result: Any) -> dict[str, Any]:
    """Require evidence that a specific source actually ran against a full test manifest."""
    if not isinstance(result, dict) or result.get("status") != "passed":
        raise EvidenceContractError("kernel correctness gate did not pass")
    if result.get("is_real_execution") is not True:
        raise EvidenceContractError("correctness report is not from a real isolated device execution")
    validate_fingerprint(result.get("hardware_fingerprint"))
    for field in ("source_hash", "executed_artifact_hash", "reference_hash", "test_manifest_hash"):
        validate_artifact_hash(result.get(field), field)
    tested = result.get("tested_cases")
    passed = result.get("passed_cases")
    if not isinstance(tested, int) or tested < 1 or not isinstance(passed, int) or passed != tested:
        raise EvidenceContractError("correctness evidence must show every manifest case passed")
    for field in ("max_abs_error", "max_rel_error"):
        value = result.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
            raise EvidenceContractError(f"{field} must be a finite non-negative number")
    abs_tol = result.get("absolute_tolerance")
    rel_tol = result.get("relative_tolerance")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in (abs_tol, rel_tol)):
        raise EvidenceContractError("correctness evidence must include explicit absolute and relative tolerances")
    if float(result["max_abs_error"]) > float(abs_tol) or float(result["max_rel_error"]) > float(rel_tol):
        raise EvidenceContractError("observed numeric error exceeds declared tolerance")
    if result.get("nan_count", 0) != 0 or result.get("inf_count", 0) != 0:
        raise EvidenceContractError("correctness evidence contains NaN or Inf outputs")
    return result


def validate_kernel_benchmark_evidence(result: Any, *, min_repetitions: int = 5) -> dict[str, Any]:
    validate_benchmark_evidence(result, min_repetitions=min_repetitions)
    for field in ("source_hash", "executed_artifact_hash"):
        validate_artifact_hash(result.get(field), field)
    if not str(result.get("kernel_key") or "").strip():
        raise EvidenceContractError("kernel benchmark must identify kernel_key")
    metrics = result.get("metrics") or {}
    for field in ("p50_us", "p95_us"):
        value = metrics.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0:
            raise EvidenceContractError(f"kernel benchmark metrics.{field} must be a finite positive duration in microseconds")
    if metrics["p95_us"] < metrics["p50_us"]:
        raise EvidenceContractError("kernel benchmark p95_us cannot be below p50_us")
    return result


def validate_benchmark_evidence(result: Any, *, min_repetitions: int = 3) -> dict[str, Any]:
    if not isinstance(result, dict) or result.get("is_real_measurement") is not True:
        raise EvidenceContractError("benchmark must be explicitly attested as a real device measurement")
    validate_fingerprint(result.get("hardware_fingerprint"))
    repetitions = result.get("repetitions")
    if not isinstance(repetitions, int) or repetitions < min_repetitions:
        raise EvidenceContractError(f"benchmark requires at least {min_repetitions} clean repetitions")
    metrics = result.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise EvidenceContractError("benchmark metrics are missing")
    validate_artifact_hash(result.get("raw_artifact_hash"), "raw_artifact_hash")
    validate_artifact_hash(result.get("workload_hash"), "workload_hash")
    return result


def validate_profile_evidence(result: Any) -> dict[str, Any]:
    """Require a real, workload-bound profiler artifact before causal analysis."""
    if not isinstance(result, dict) or result.get("is_real_execution") is not True:
        raise EvidenceContractError("profiler capture must come from a real isolated device execution")
    validate_fingerprint(result.get("hardware_fingerprint"))
    for field in ("raw_artifact_hash", "source_hash", "workload_hash", "executed_artifact_hash"):
        validate_artifact_hash(result.get(field), field)
    if not str(result.get("kernel_key") or "").strip():
        raise EvidenceContractError("profiler evidence must identify kernel_key")
    if not isinstance(result.get("profile_summary"), dict) or not result["profile_summary"]:
        raise EvidenceContractError("profiler profile_summary is missing")
    if result.get("measurement_mode") not in {"profiled", "trace", "counter_capture"}:
        raise EvidenceContractError("profiler evidence must declare measurement_mode")
    return result


def validate_quality_gate(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict) or result.get("quality_gate") != "passed":
        raise EvidenceContractError("model quality gate did not pass")
    if result.get("is_real_execution") is not True:
        raise EvidenceContractError("model quality gate must come from real isolated device evaluation")
    validate_fingerprint(result.get("hardware_fingerprint"))
    metrics = result.get("quality_metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise EvidenceContractError("quality metrics are required for model promotion")
    for name, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise EvidenceContractError(f"quality metric {name} must be a finite number")
    validate_artifact_hash(result.get("quality_report_hash"), "quality_report_hash")
    return result
