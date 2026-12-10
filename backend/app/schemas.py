from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import Any
import hashlib, json


class ProjectCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=160)
    model_name: str = Field(default="Unspecified model", max_length=160)
    description: str = Field(default="", max_length=4000)
    reference_hardware: str = Field(default="NVIDIA", max_length=80)
    target_hardware_id: int | None = None


class HardwareCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    vendor: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=160)
    device_type: str = Field(default="GPU", max_length=32)
    architecture: str = Field(default="Unknown", max_length=120)
    sdk_name: str = Field(default="Unknown", max_length=120)
    sdk_version: str = Field(default="Unknown", max_length=80)
    driver_version: str = Field(default="Unknown", max_length=80)
    memory_gb: float = Field(default=0, ge=0, le=1_000_000)
    capabilities: dict[str, Any] = Field(default_factory=dict)
    is_demo: bool = True


class TaskCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    task_type: str = Field(min_length=1, max_length=40)
    title: str | None = Field(default=None, max_length=240)
    project_id: int | None = None
    hardware_id: int | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)


class KernelCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=180)
    operator: str = Field(min_length=1, max_length=100)
    vendor: str = Field(default="Portable", max_length=80)
    hardware: str = Field(default="Any", max_length=160)
    language: str = Field(default="Python", max_length=80)
    dtype: str = Field(default="FP16", max_length=80)
    source_code: str = Field(default="", max_length=1_000_000)
    shape_profile: str = Field(default="General", max_length=2000)
    correctness: str = Field(default="unverified", max_length=24)
    latency_us: float | None = Field(default=None, ge=0)
    version: str = Field(default="0.1.0", max_length=40)


class FindingStatusUpdate(BaseModel):
    status: str = Field(min_length=1, max_length=24)


class ProjectTargetUpdate(BaseModel):
    target_hardware_id: int | None = None
    reference_hardware: str | None = Field(default=None, max_length=80)


class TaskCancelRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class AgentReplaySuiteCreate(BaseModel):
    project_id: int = Field(ge=1)
    name: str = Field(min_length=2, max_length=180)
    task_category: str = Field(default="general", pattern="^(general|code_engineering|kernel_engineering|model_lightening|hardware_analysis|inference_optimization)$")
    description: str = Field(default="", max_length=2000)


class AgentReplayCaseCreate(BaseModel):
    suite_id: int = Field(ge=1)
    case_key: str = Field(min_length=1, max_length=120, pattern="^[A-Za-z0-9_.-]+$")
    prompt: str = Field(min_length=1, max_length=8000)
    assertions: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=20)
    weight: float = Field(default=1.0, ge=0.01, le=100)


class AgentBenchmarkRunCreate(BaseModel):
    suite_id: int = Field(ge=1)
    endpoint_ids: list[int] = Field(min_length=1, max_length=8)
    skill_candidate_id: int | None = Field(default=None, ge=1)

    @field_validator("endpoint_ids")
    @classmethod
    def unique_endpoints(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("endpoint_ids must be unique")
        return value


class AgentSkillCandidateCreate(BaseModel):
    project_id: int | None = Field(default=None, ge=1)
    name: str = Field(min_length=2, max_length=100, pattern="^[a-z0-9][a-z0-9._-]+$")
    version: str = Field(default="0.1.0", min_length=1, max_length=40)
    description: str = Field(default="", max_length=500)
    content: str = Field(min_length=100, max_length=20000)
    source_run_id: int | None = Field(default=None, ge=1)


class AgentStrategyExperimentCreate(BaseModel):
    project_id: int = Field(ge=1)
    name: str = Field(min_length=2, max_length=180)
    task_category: str = Field(default="general", pattern="^(general|code_engineering|kernel_engineering|model_lightening|hardware_analysis|inference_optimization)$")
    baseline_config: dict[str, Any] = Field(default_factory=dict)
    candidate_config: dict[str, Any] = Field(default_factory=dict)
    candidate_pct: int = Field(default=50, ge=10, le=90)


class AgentStrategyExperimentStatus(BaseModel):
    status: str = Field(pattern="^(draft|active|paused)$")


class HardwareExecutionCreate(BaseModel):
    project_id: int = Field(ge=1)
    hardware_id: int = Field(ge=1)
    task_id: int | None = Field(default=None, ge=1)
    operation: str = Field(pattern="^(probe_device|compile_kernel|run_kernel|capture_profile|benchmark_kernel|autotune_kernel|benchmark_model|quantize_model|prune_model|distill_model|evaluate_lightened_model|export_lightened_model|lighten_model|optimize_operator|optimize_communication|optimize_inference|optimize_scheduling)$")
    request: dict[str, Any] = Field(default_factory=dict)

    @field_validator("request")
    @classmethod
    def validate_kernel_evidence_inputs(cls, value, info):
        op = info.data.get("operation")
        if op in {"run_kernel", "benchmark_kernel", "autotune_kernel", "capture_profile"}:
            if op == "run_kernel":
                required = ["kernel_key", "source_hash", "reference_hash", "reference_artifact_id", "test_manifest"]
            elif op == "autotune_kernel":
                required = ["kernel_key", "source_hash", "reference_hash", "reference_artifact_id", "test_manifest",
                            "workload_manifest", "workload_hash"]
            else:
                required = ["kernel_key", "source_hash", "workload_manifest", "workload_hash"]
            missing = [x for x in required if not value.get(x)]
            if missing: raise ValueError("kernel operation missing evidence inputs: " + ", ".join(missing))
            if not (value.get("compiled_artifact_id") or value.get("source_artifact_id")):
                raise ValueError("kernel operation requires compiled_artifact_id or source_artifact_id")
            if op in {"run_kernel", "autotune_kernel"}:
                manifest = value.get("test_manifest")
                if not isinstance(manifest, list) or not 1 <= len(manifest) <= 200:
                    raise ValueError("test_manifest must contain 1-200 test cases")
                computed = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                declared = value.get("test_manifest_hash")
                if declared and declared != computed:
                    raise ValueError("test_manifest_hash does not match canonical test_manifest")
                value["test_manifest_hash"] = computed
            if op in {"benchmark_kernel", "autotune_kernel", "capture_profile"}:
                manifest = value.get("workload_manifest")
                if not isinstance(manifest, (dict, list)) or not manifest:
                    raise ValueError("workload_manifest must be a non-empty object or list")
                computed = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                declared = value.get("workload_hash")
                if declared and declared != computed:
                    raise ValueError("workload_hash does not match canonical workload_manifest")
                value["workload_hash"] = computed
            if op in {"benchmark_kernel", "autotune_kernel"}:
                from .services.kernel_autotune import expand_search_space
                if op == "autotune_kernel": expand_search_space(value.get("search_space") or {}, int(value.get("max_candidates", 24)))
                repetitions = value.get("repetitions", 5)
                if not isinstance(repetitions, int) or repetitions < 5 or repetitions > 1000:
                    raise ValueError("kernel benchmark repetitions must be 5-1000")
        return value


class SkillDeploymentCreate(BaseModel):
    project_id: int | None = Field(default=None, ge=1)
    skill_candidate_id: int = Field(ge=1)
    task_category: str = Field(min_length=2, max_length=48)
    rollout_pct: int = Field(default=5, ge=1, le=50)
    min_sample_count: int = Field(default=20, ge=5, le=1000)
    max_regression_tolerance: float = Field(default=0.02, ge=0, le=0.15)


class SkillDeploymentRollout(BaseModel):
    rollout_pct: int = Field(ge=0, le=50)


class RollbackRequest(BaseModel):
    reason: str = Field(default="operator_rollback", max_length=500)


class AgentRSIValidation(BaseModel):
    case_count: int = Field(ge=10, le=10000)
    endpoint_ids: list[int] = Field(min_length=2, max_length=12)
    correctness_regression: float = Field(ge=0, le=1)
    task_success_delta: float = Field(ge=-1, le=1)
    latency_regression_pct: float = Field(ge=-100, le=1000)
    evidence_digest: str = Field(pattern="^[0-9a-fA-F]{64}$")

    @field_validator("endpoint_ids")
    @classmethod
    def unique_endpoint_ids(cls, value):
        if len(set(value)) != len(value):
            raise ValueError("endpoint_ids must be unique")
        return value


class AgentRSIDecision(BaseModel):
    decision: str = Field(pattern="^(approve|reject|rollback)$")
    note: str = Field(default="", max_length=1000)


class ModelFactoryOptimizationCreate(BaseModel):
    project_id: int = Field(ge=1)
    hardware_id: int | None = Field(default=None, ge=1)
    created_by_run_id: int | None = Field(default=None, ge=1)
    module_type: str = Field(pattern="^(operator|communication_context|inference_flow|task_scheduling)$")
    title: str = Field(min_length=3, max_length=240)
    objective: str = Field(default="latency", pattern="^(latency|throughput|memory|quality|fairness|slo)$")
    workload: dict[str, Any] = Field(min_length=1)
    constraints: dict[str, Any] = Field(default_factory=dict)


class ModelFactoryOptimizationDispatch(BaseModel):
    approved: bool = False
    approval_note: str = Field(default="", max_length=1000)
