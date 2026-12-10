"""Conservative vendor adapter scaffold. Nothing is advertised until implemented."""
from __future__ import annotations

import os
from app.adapters.base import HardwareAdapter
from app.adapters.errors import AdapterCapabilityUnavailable


class VendorXAdapter(HardwareAdapter):
    vendor = "VendorX"
    adapter_version = "0.2.0-template"
    configured = False
    isolated_execution = False

    def manifest(self):
        result = super().manifest()
        # Capability flags are opt-in and should be set True only after the
        # corresponding method calls a pinned SDK and emits contract evidence.
        result["configured"] = os.getenv("VENDORX_CONFIGURED", "false").lower() == "true"
        result["isolated_execution"] = os.getenv("VENDORX_ISOLATED_EXECUTION", "false").lower() == "true"
        result["capabilities"].update({
            "device_probe": False,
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
        })
        result["notes"] = [
            "Template only: no device probe, execution, profiler capture or model transformation is implemented.",
            "Do not enable capabilities by environment flag alone; implement the method and evidence contract first.",
            "Pin SDK/driver/compiler versions and run inside a dedicated isolated GPU Worker image.",
        ]
        return result

    def probe(self):
        return {"available": False, "is_demo": False, "probe_source": "vendorx-template",
                "message": "Template only. Implement and validate a real device probe.", "devices": []}

    def compile_kernel(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "kernel_compile")

    def run_kernel(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "kernel_execute")

    def benchmark_kernel(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "kernel_benchmark")

    def capture_profile(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "profiler_capture")

    def quantize_model(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "quantization")

    def prune_model(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "pruning")

    def distill_model(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "distillation_training")

    def evaluate_lightened_model(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "model_quality_evaluation")

    def export_lightened_model(self, request):
        raise AdapterCapabilityUnavailable(self.vendor, "model_lightening_export")
