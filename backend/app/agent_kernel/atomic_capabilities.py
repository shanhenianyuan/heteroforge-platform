"""Unified, signed and namespaced extension contract for AI factory atomic capabilities.

Discovery is metadata-only by default. Plugin code is imported only in an explicitly
configured Agent Worker after signature, file digest and allowlist verification.
"""
from __future__ import annotations

import importlib.metadata as metadata
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from ..control_plane.plugin_registry import verify_distribution

log = logging.getLogger(__name__)
API_VERSION = "1"
PLUGIN_GROUP = "heteroforge.atomic_capabilities"
PLUGIN_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,62}$")
CAPABILITY_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{1,62}$")
CAPABILITY_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
MAX_INPUT_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 256 * 1024

# Stable domain taxonomy shared by the four model-factory pipelines and plugin SDK.
# This describes extension points, not a claim that every domain is fully implemented.
ATOMIC_DOMAINS = [
    {"id": "data_production", "name": "训练与测试数据生产", "description": "数据接入、清洗、切分、合成、质量校验与数据集版本化", "native_entrypoints": ["data upload APIs", "task queue"]},
    {"id": "training", "name": "模型训练", "description": "预训练、微调、训练任务编排、容错与训练监控", "native_entrypoints": ["workflow controller", "task runner"]},
    {"id": "testing", "name": "测试与正确性验证", "description": "单元测试、算子数值正确性、兼容性和回归验证", "native_entrypoints": ["code validation worker", "hardware evidence contracts", "Treecode CPU differential reference", "algorithm differential reference", "signed operator/model/system validation"]},
    {"id": "model_design", "name": "模型设计与分析", "description": "模型结构分析、算子画像、适配规划与专家评审", "native_entrypoints": ["adaptation planner", "execution atom planner", "model atom catalogue", "computational algorithm catalogue", "Treecode attention CPU reference", "specialist team"]},
    {"id": "kernel_generation", "name": "Kernel 生成", "description": "算子语义分析、Kernel 代码生成、代码审查与版本管理", "native_entrypoints": ["kernel engineering skills", "workspace change tools"]},
    {"id": "compilation", "name": "编译", "description": "工具链选择、编译参数、产物管理和编译证据", "native_entrypoints": ["hardware adapters", "toolchain adapters"]},
    {"id": "profiler_attribution", "name": "Profiler 归因", "description": "采集、导入、标准化、瓶颈定位和因果归因", "native_entrypoints": ["profiler service", "profiler evidence contracts"]},
    {"id": "evaluation", "name": "模型与算子评测", "description": "性能、精度、质量、吞吐、时延和回归门禁", "native_entrypoints": ["benchmark services", "quality gates"]},
    {"id": "monitoring", "name": "监控跟踪", "description": "运行事件、指标、Trace、日志、告警和审计", "native_entrypoints": ["Agent Server events", "OTel exporter", "oversight worker"]},
    {"id": "model_management", "name": "模型管理", "description": "模型资产、版本、适配状态、实验和服务生命周期", "native_entrypoints": ["project and model APIs", "model factory jobs"]},
    {"id": "compute_management", "name": "算力管理", "description": "设备发现、资源画像、队列、调度和运行环境管理", "native_entrypoints": ["hardware inventory", "hardware worker"]},
    {"id": "data_management", "name": "数据管理", "description": "数据集、源码、制品、元数据、血缘和访问策略", "native_entrypoints": ["project source access", "artifact store"]},
    {"id": "optimization_strategy", "name": "优化策略管理", "description": "策略选择、参数搜索、策略评估、经验沉淀和回滚", "native_entrypoints": ["strategy assignment", "joint algorithm and execution planner", "policy learning", "RSI lane"]},
    {"id": "framework_management", "name": "训练与推理框架管理", "description": "框架、推理引擎、运行时、编译器和算子库适配", "native_entrypoints": ["vendor adapters", "versioned skills and knowledge"]},
    {"id": "runtime_execution", "name": "运行时执行", "description": "隔离 Worker、任务执行、设备运行和资源回收", "native_entrypoints": ["agent worker", "hardware worker"]},
    {"id": "artifact_management", "name": "产物与证据管理", "description": "源代码、二进制、模型、报告、Profiler 原始数据及哈希追踪", "native_entrypoints": ["artifact store", "execution evidence contracts"]},
    {"id": "workflow_support", "name": "流程编排支撑", "description": "DAG、依赖、重试、幂等、审批、断点恢复和状态协调", "native_entrypoints": ["declarative workflow controller", "Agent Kernel runtime"]},
]


class CapabilityContractError(ValueError):
    pass


def _json_size(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise CapabilityContractError("payload must contain JSON-safe values only") from exc


def _validate_schema(schema: Any, *, label: str, depth: int = 0) -> dict[str, Any]:
    if depth > 8 or not isinstance(schema, dict) or schema.get("type") not in {"object", "array", "string", "integer", "number", "boolean"}:
        raise CapabilityContractError(f"{label} must be a supported JSON Schema (maximum nesting depth 8)")
    if any(str(key).startswith("$") for key in schema):
        raise CapabilityContractError(f"{label} does not support external or dynamic schema references")
    kind = schema["type"]
    if kind == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise CapabilityContractError(f"{label} properties/required are invalid")
        if len(properties) > 100 or any(not isinstance(k, str) or not k or len(k) > 80 for k in properties):
            raise CapabilityContractError(f"{label} has too many or invalid properties")
        if len(set(required)) != len(required) or any(k not in properties for k in required):
            raise CapabilityContractError(f"{label} required references an unknown or duplicate property")
        if not isinstance(schema.get("additionalProperties", False), bool):
            raise CapabilityContractError(f"{label}.additionalProperties must be boolean")
        for key, child in properties.items():
            _validate_schema(child, label=f"{label}.{key}", depth=depth + 1)
    if kind == "array":
        if "items" not in schema:
            raise CapabilityContractError(f"{label}.items schema is required for arrays")
        _validate_schema(schema["items"], label=f"{label}.items", depth=depth + 1)
        if schema.get("maxItems", 10000) > 10000 or schema.get("minItems", 0) < 0:
            raise CapabilityContractError(f"{label} has unsafe array bounds")
    if kind == "string":
        if schema.get("maxLength", 20000) > 20000 or schema.get("minLength", 0) < 0:
            raise CapabilityContractError(f"{label} has unsafe string bounds")
    enum = schema.get("enum")
    if enum is not None and (not isinstance(enum, list) or len(enum) > 100):
        raise CapabilityContractError(f"{label}.enum must contain at most 100 values")
    return schema


def validate_capability_spec(plugin_id: str, raw: Any) -> dict[str, Any]:
    if not PLUGIN_ID_RE.fullmatch(str(plugin_id or "")):
        raise CapabilityContractError("plugin id must be a lowercase namespaced-safe identifier")
    if not isinstance(raw, dict):
        raise CapabilityContractError("capability spec must be an object")
    capability_id = str(raw.get("id", ""))
    if not CAPABILITY_ID_RE.fullmatch(capability_id):
        raise CapabilityContractError("capability id must be a lowercase namespaced-safe identifier")
    name = str(raw.get("name") or capability_id).strip()
    capability_version = str(raw.get("capability_version") or "1.0.0").strip()
    if not CAPABILITY_VERSION_RE.fullmatch(capability_version):
        raise CapabilityContractError("capability_version must be semantic version MAJOR.MINOR.PATCH")
    description = str(raw.get("description") or "").strip()
    category = str(raw.get("category") or "engineering").strip()
    if not name or len(name) > 120 or not description or len(description) > 1000 or len(category) > 80:
        raise CapabilityContractError("capability name/description/category is invalid")
    side_effects = raw.get("side_effects", False)
    approval_required = raw.get("approval_required", side_effects)
    if not isinstance(side_effects, bool) or not isinstance(approval_required, bool):
        raise CapabilityContractError("side_effects and approval_required must be booleans")
    if side_effects and not approval_required:
        raise CapabilityContractError("side-effect capabilities must require human approval")
    timeout = raw.get("timeout_seconds", 60)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or not 1 <= timeout <= 900:
        raise CapabilityContractError("timeout_seconds must be between 1 and 900")
    domain = str(raw.get("domain") or "workflow_support").strip()
    builtin_domains = {item["id"] for item in ATOMIC_DOMAINS}
    if domain not in builtin_domains and not domain.startswith(plugin_id + "."):
        raise CapabilityContractError("domain must be a built-in domain or namespaced under the plugin id")
    compatibility = raw.get("compatibility", {})
    if not isinstance(compatibility, dict):
        raise CapabilityContractError("compatibility must be an object")
    allowed_compat_keys = {"vendors", "hardware_models", "frameworks", "versions", "task_types", "evidence_types", "precision", "layouts"}
    if set(compatibility) - allowed_compat_keys:
        raise CapabilityContractError("compatibility contains unsupported fields")
    for key in ("vendors", "hardware_models", "task_types", "evidence_types", "precision", "layouts"):
        value = compatibility.get(key, [])
        if not isinstance(value, list) or len(value) > 100 or any(not isinstance(x, str) or not x.strip() or len(x) > 100 for x in value):
            raise CapabilityContractError(f"compatibility.{key} must be a bounded string list")
    frameworks = compatibility.get("frameworks", {})
    if not isinstance(frameworks, dict) or len(frameworks) > 50:
        raise CapabilityContractError("compatibility.frameworks must be a bounded object")
    for framework, rule in frameworks.items():
        if not isinstance(framework, str) or not framework.strip() or not isinstance(rule, dict) or set(rule) - {"min", "max", "eq"}:
            raise CapabilityContractError("compatibility.frameworks contains an invalid version rule")
        if any(not isinstance(v, str) or not CAPABILITY_VERSION_RE.fullmatch(v) for v in rule.values()):
            raise CapabilityContractError("framework version constraints must use semantic versions")
    versions = compatibility.get("versions", {})
    if not isinstance(versions, dict) or set(versions) - {"runtime", "compiler"}:
        raise CapabilityContractError("compatibility.versions may contain runtime/compiler only")
    for rule in versions.values():
        if not isinstance(rule, dict) or set(rule) - {"min", "max", "eq"} or any(not isinstance(v, str) or not CAPABILITY_VERSION_RE.fullmatch(v) for v in rule.values()):
            raise CapabilityContractError("compatibility version constraints are invalid")
    idempotent = raw.get("idempotent", False)
    if not isinstance(idempotent, bool):
        raise CapabilityContractError("idempotent must be a boolean")
    return {
        "id": f"{plugin_id}.{capability_id}", "plugin_id": plugin_id, "local_id": capability_id,
        "name": name, "capability_version": capability_version, "description": description,
        "category": category, "domain": domain, "idempotent": idempotent,
        "input_schema": _validate_schema(raw.get("input_schema", {"type": "object", "properties": {}, "additionalProperties": False}), label="input_schema"),
        "output_schema": _validate_schema(raw.get("output_schema", {"type": "object", "properties": {}, "additionalProperties": True}), label="output_schema"),
        "side_effects": side_effects, "approval_required": approval_required,
        "timeout_seconds": timeout, "tags": [str(x)[:64] for x in raw.get("tags", [])[:20]] if isinstance(raw.get("tags", []), list) else [],
        "compatibility": compatibility,
    }


def _validate_value(schema: dict[str, Any], value: Any, *, label: str, depth: int = 0) -> None:
    if depth > 8:
        raise CapabilityContractError(f"{label} exceeds maximum nesting depth")
    kind = schema["type"]
    type_map = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool), "object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
    }
    if not type_map[kind](value):
        raise CapabilityContractError(f"{label} must be {kind}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        import math
        if not math.isfinite(float(value)):
            raise CapabilityContractError(f"{label} must be finite")
        if "minimum" in schema and value < schema["minimum"]:
            raise CapabilityContractError(f"{label} is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise CapabilityContractError(f"{label} exceeds maximum")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 20000):
            raise CapabilityContractError(f"{label} violates string length bounds")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10000):
            raise CapabilityContractError(f"{label} violates array length bounds")
        for index, child in enumerate(value):
            _validate_value(schema["items"], child, label=f"{label}[{index}]", depth=depth + 1)
    if isinstance(value, dict):
        props = schema.get("properties", {})
        missing = [key for key in schema.get("required", []) if key not in value]
        if missing:
            raise CapabilityContractError(f"{label} missing required field(s): " + ", ".join(missing))
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(props))
            if unknown:
                raise CapabilityContractError(f"{label} contains unknown {label.split('.')[0]} field(s): " + ", ".join(unknown))
        for key, child in value.items():
            if key in props:
                _validate_value(props[key], child, label=f"{label}.{key}", depth=depth + 1)
    if "enum" in schema and value not in schema["enum"]:
        raise CapabilityContractError(f"{label} is not an allowed enum value")


def validate_capability_payload(schema: dict[str, Any], payload: Any, *, label: str, max_bytes: int) -> dict[str, Any]:
    if not isinstance(payload, dict) or _json_size(payload) > max_bytes:
        raise CapabilityContractError(f"{label} must be a JSON object <= {max_bytes} bytes")
    _validate_value(schema, payload, label=label)
    return payload


def validate_capability_input(spec: dict[str, Any], payload: Any) -> dict[str, Any]:
    return validate_capability_payload(spec["input_schema"], payload, label="input", max_bytes=MAX_INPUT_BYTES)


@dataclass
class RegisteredCapability:
    spec: dict[str, Any]
    plugin: Any | None = None
    entry_name: str = ""
    distribution: str = ""


class AtomicCapabilityRegistry:
    def __init__(self) -> None:
        self._capabilities: dict[str, RegisteredCapability] = {}
        self._loaded_plugins: set[str] = set()
        self._metadata_discovered: set[str] = set()
        self._rejected_plugin_ids: set[str] = set()
        self._rejected: list[dict[str, str]] = []

    @staticmethod
    def trusted_plugins() -> set[str]:
        return {x.strip() for x in os.getenv("HETEROFORGE_TRUSTED_ATOMIC_PLUGINS", "").split(",") if x.strip()}

    def discover(self, *, load_code: bool = False) -> list[dict[str, Any]]:
        """Return signed catalog entries; import code only when worker explicitly opts in."""
        allowed = self.trusted_plugins()
        if load_code and os.getenv("HETEROFORGE_LOAD_ATOMIC_PLUGINS", "false").lower() not in {"1", "true", "yes", "on"}:
            load_code = False
        discovered = metadata.entry_points()
        entries = discovered.select(group=PLUGIN_GROUP) if hasattr(discovered, "select") else discovered.get(PLUGIN_GROUP, [])
        for entry in entries:
            if entry.name not in allowed:
                continue
            if entry.name in self._loaded_plugins or entry.name in self._rejected_plugin_ids:
                continue
            if entry.name in self._metadata_discovered and not load_code:
                continue
            try:
                manifest = verify_distribution(entry, require_dependency_manifest=True)
                if not PLUGIN_ID_RE.fullmatch(entry.name):
                    raise CapabilityContractError("plugin id is invalid")
                declared = manifest.get("capabilities")
                if not isinstance(declared, list) or not declared or len(declared) > 200:
                    raise CapabilityContractError("signed manifest must declare 1..200 capabilities")
                specs = [validate_capability_spec(entry.name, item) for item in declared]
                if len({s["id"] for s in specs}) != len(specs):
                    raise CapabilityContractError("duplicate capability ids in signed manifest")
                plugin = None
                if load_code:
                    factory = entry.load()
                    plugin = factory() if callable(factory) else factory
                    runtime_manifest = plugin.manifest()
                    if not isinstance(runtime_manifest, dict) or runtime_manifest.get("api_version") != API_VERSION:
                        raise CapabilityContractError("runtime plugin API version mismatch")
                    runtime_ids = runtime_manifest.get("capabilities", [])
                    if not isinstance(runtime_ids, list) or set(runtime_ids) != {s["local_id"] for s in specs}:
                        raise CapabilityContractError("runtime capabilities do not match signed manifest")
                    if not callable(getattr(plugin, "execute", None)):
                        raise CapabilityContractError("plugin must implement execute(capability_id, inputs, context)")
                self._metadata_discovered.add(entry.name)
                for spec in specs:
                    current = self._capabilities.get(spec["id"])
                    if current and current.entry_name != entry.name:
                        raise CapabilityContractError(f"capability collision: {spec['id']}")
                    self._capabilities[spec["id"]] = RegisteredCapability(
                        spec=spec, plugin=plugin, entry_name=entry.name,
                        distribution=entry.dist.metadata.get("Name", entry.name) if entry.dist else entry.name,
                    )
                if load_code:
                    self._loaded_plugins.add(entry.name)
            except Exception as exc:
                self._rejected_plugin_ids.add(entry.name)
                self._rejected.append({"plugin_id": entry.name, "reason": str(exc)[:500]})
                log.warning("Atomic capability plugin rejected: %s (%s)", entry.name, exc)
        return self.catalog()

    def catalog(self) -> list[dict[str, Any]]:
        return [{**row.spec, "loaded": row.plugin is not None, "distribution": row.distribution}
                for row in sorted(self._capabilities.values(), key=lambda x: x.spec["id"])]

    def rejected(self) -> list[dict[str, str]]:
        return list(self._rejected)

    def get(self, capability_id: str) -> RegisteredCapability | None:
        return self._capabilities.get(capability_id)

    def execute(self, capability_id: str, inputs: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        row = self.get(capability_id)
        if not row:
            return {"error": "capability_not_found", "capability_id": capability_id}
        if row.plugin is None:
            return {"error": "capability_plugin_not_loaded", "plugin_id": row.entry_name,
                    "message": "Plugin code is not loaded in this Agent Worker. Check worker allowlist and HETEROFORGE_LOAD_ATOMIC_PLUGINS."}
        validate_capability_input(row.spec, inputs)
        started = time.perf_counter()
        result = row.plugin.execute(row.spec["local_id"], inputs, {
            "api_version": API_VERSION, "session_id": context.get("session_id"),
            "run_id": context.get("run_id"), "project_id": context.get("project_id"),
            "request_id": context.get("request_id"),
        })
        validate_capability_payload(row.spec["output_schema"], result, label="output", max_bytes=MAX_OUTPUT_BYTES)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        return {"capability_id": capability_id, "plugin_id": row.entry_name, "status": "completed",
                "duration_ms": duration_ms, "declared_timeout_seconds": row.spec["timeout_seconds"],
                "deadline_exceeded": duration_ms > row.spec["timeout_seconds"] * 1000, "result": result}


_REGISTRY = AtomicCapabilityRegistry()

def get_atomic_capability_registry() -> AtomicCapabilityRegistry:
    return _REGISTRY
