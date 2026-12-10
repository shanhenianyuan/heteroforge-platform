from abc import ABC, abstractmethod
from typing import Any
from .errors import AdapterCapabilityUnavailable
from ..services.profiler import normalize_profiler_payload


class HardwareAdapter(ABC):
    """Version-pinnable vendor adapter contract.

    A plugin may provide only probe/profile ingestion initially. Real compilation,
    correctness and benchmark capabilities must be implemented explicitly.
    """
    vendor: str = "Generic"
    adapter_version: str = "0.1.0"
    configured: bool = False

    @abstractmethod
    def probe(self) -> dict[str, Any]:
        raise NotImplementedError

    def manifest(self) -> dict[str, Any]:
        return {
            "vendor": self.vendor,
            "adapter_version": self.adapter_version,
            "configured": self.configured,
            "isolated_execution": bool(getattr(self, "isolated_execution", False)),
            "capabilities": {
                "device_probe": True,
                "profiler_import": True,
                "profiler_capture": False,
                "kernel_compile": False,
                "kernel_execute": False,
                "kernel_benchmark": False,
                "kernel_tuning": False,
                "artifact_store": False,
                "model_benchmark": False,
                "model_lightening": False,
                "quantization": False,
                "pruning": False,
                "distillation_training": False,
                "model_quality_evaluation": False,
                "operator_optimization": False,
                "communication_optimization": False,
                "inference_optimization": False,
                "scheduling_optimization": False,
            },
            "version_pinning": ["driver", "runtime", "compiler", "operator_library", "profiler", "framework_backend"],
        }

    def normalize_profile(self, payload: dict[str, Any]) -> dict[str, Any]:
        return normalize_profiler_payload(self.vendor, payload)

    def validate_execution_evidence(self, operation: str, result: dict[str, Any]) -> dict[str, Any]:
        """Validate vendor-neutral evidence before results enter the experiment store."""
        from .contracts import (validate_compile_evidence, validate_correctness_evidence,
                                validate_benchmark_evidence, validate_kernel_benchmark_evidence, validate_quality_gate,
                                validate_profile_evidence)
        validators = {
            "compile_kernel": validate_compile_evidence,
            "correctness": validate_correctness_evidence,
            "benchmark": validate_benchmark_evidence,
            "kernel_benchmark": validate_kernel_benchmark_evidence,
            "profile": validate_profile_evidence,
            "model_quality": validate_quality_gate,
        }
        validator = validators.get(operation)
        if not validator:
            raise ValueError(f"unsupported evidence operation: {operation}")
        return validator(result)

    def resolve_artifact(self, request: dict[str, Any]) -> dict[str, Any]:
        """Fetch an immutable external artifact into the current job output directory.

        Implementations must return a relative path, the exact SHA256 of bytes
        written there, and the requested artifact identifier. The Worker re-hashes
        the file and rejects paths escaping the job directory.
        """
        raise AdapterCapabilityUnavailable(self.vendor, "artifact_store")

    def compile_kernel(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "kernel_compile")

    def run_kernel(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "kernel_execute")

    def benchmark_kernel(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "kernel_benchmark")

    def capture_profile(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "profiler_capture")

    def benchmark_model(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "model_benchmark")

    def quantize_model(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "quantization")

    def prune_model(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "pruning")

    def distill_model(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "distillation_training")

    def evaluate_lightened_model(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "model_quality_evaluation")

    def export_lightened_model(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "model_lightening_export")

    def optimize_operator(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "operator_optimization")

    def optimize_communication(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "communication_optimization")

    def optimize_inference(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "inference_optimization")

    def optimize_scheduling(self, request: dict[str, Any]) -> dict[str, Any]:
        raise AdapterCapabilityUnavailable(self.vendor, "scheduling_optimization")
