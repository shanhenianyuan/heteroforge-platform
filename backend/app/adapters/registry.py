"""Built-in adapters plus optional Python entry-point plugins."""
from importlib.metadata import entry_points
import os
from .simulator import SimulatorAdapter
from .nvidia import NvidiaAdapter
from .vendor import VendorAdapter

ADAPTERS = {
    "NVIDIA": NvidiaAdapter(),
    "Ascend": VendorAdapter("Ascend"),
    "Huawei Ascend": VendorAdapter("Ascend"),
    "沐曦": VendorAdapter("沐曦"),
    "MetaX": VendorAdapter("沐曦"),
    "摩尔线程": VendorAdapter("摩尔线程 MUSA"),
    "Moore Threads": VendorAdapter("摩尔线程 MUSA"),
    "寒武纪": VendorAdapter("寒武纪 Neuware"),
    "海光": VendorAdapter("海光 DTK"),
    "Simulator": SimulatorAdapter(),
}
_PLUGINS_LOADED = False


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_plugins(*, force: bool = False):
    """Load third-party SDK plugins only in an explicitly enabled worker process.

    The API and general task worker never import vendor SDK code. A hardware worker
    must opt in and configure an adapter allowlist before loading plugin entry points.
    """
    global _PLUGINS_LOADED
    if _PLUGINS_LOADED:
        return
    if not force and not _truthy(os.getenv("HETEROFORGE_LOAD_VENDOR_PLUGINS")):
        return
    trusted = {x.strip().lower() for x in os.getenv("HETEROFORGE_TRUSTED_ADAPTERS", "").split(",") if x.strip()}
    if not trusted:
        return
    _PLUGINS_LOADED = True
    try:
        discovered = entry_points()
        selected = discovered.select(group="heteroforge.hardware_adapters") if hasattr(discovered, "select") else discovered.get("heteroforge.hardware_adapters", [])
        for entry in selected:
            try:
                # Always apply the entry-point allowlist BEFORE importing plugin code.
                # `force` means the dedicated Hardware Worker explicitly opted in; it
                # never bypasses trust configuration.
                entry_name = entry.name.strip().lower()
                if entry_name not in trusted:
                    continue
                plugin_factory = entry.load()
                plugin = plugin_factory() if callable(plugin_factory) else plugin_factory
                vendor = str(getattr(plugin, "vendor", entry.name)).strip()
                if vendor.lower() not in trusted and entry_name not in trusted:
                    continue
                if callable(getattr(plugin, "probe", None)) and callable(getattr(plugin, "manifest", None)):
                    ADAPTERS[vendor] = plugin
            except Exception:
                # An invalid optional plugin must not prevent worker startup.
                continue
    except Exception:
        pass


def get_adapter(vendor: str, *, load_external: bool | None = None, operation: str | None = None):
    """Resolve a vendor adapter for the requested operation, not just compilation.

    A production plugin may expose execution/profile/model-lightening capabilities
    without implementing the compiler path; selection therefore follows the
    operation's capability contract. Built-in toolchains remain compile-only.
    """
    if load_external is None:
        load_external = _truthy(os.getenv("HETEROFORGE_LOAD_VENDOR_PLUGINS"))
    load_plugins(force=bool(load_external))
    if vendor=="HeteroForge CPU" and operation=="optimize_inference":
        from .evolution_cpu import EvolutionCPU
        return EvolutionCPU()
    canonical = str(vendor or "").strip().lower()
    aliases = {
        "metax": ("MetaX", "沐曦", "MXMACA"),
        "mxmaca": ("MXMACA", "沐曦", "MetaX"),
        "沐曦": ("沐曦", "MetaX", "MXMACA"),
        "huawei ascend": ("Huawei Ascend", "Ascend", "昇腾"),
        "昇腾": ("昇腾", "Ascend", "Huawei Ascend"),
        "ascend": ("Ascend", "Huawei Ascend", "昇腾"),
        "nvidia": ("NVIDIA",),
    }
    required = {
        "compile_kernel": ("kernel_compile",),
        "run_kernel": ("kernel_execute",),
        "capture_profile": ("profiler_capture",),
        "benchmark_kernel": ("kernel_benchmark",),
        "autotune_kernel": ("kernel_tuning", "kernel_execute", "kernel_benchmark"),
        "benchmark_model": ("model_benchmark",),
        "quantize_model": ("quantization",),
        "prune_model": ("pruning",),
        "distill_model": ("distillation_training",),
        "evaluate_lightened_model": ("model_quality_evaluation",),
        "export_lightened_model": ("model_lightening",),
        "lighten_model": ("model_lightening",),
        "optimize_operator": ("operator_optimization",),
        "optimize_communication": ("communication_optimization",),
        "optimize_inference": ("inference_optimization",),
        "optimize_scheduling": ("scheduling_optimization",),
    }
    existing = ADAPTERS.get(vendor)
    for name in aliases.get(canonical, (vendor,)):
        candidate = ADAPTERS.get(name)
        if candidate is None:
            continue
        try:
            plugin_manifest = candidate.manifest()
            capabilities = plugin_manifest.get("capabilities", {})
            if not plugin_manifest.get("configured"):
                continue
            if operation is None:
                return candidate
            required_caps = required.get(operation, ())
            if required_caps and all(capabilities.get(key, False) for key in required_caps):
                return candidate
        except Exception:
            continue
    # Built-in compilers are deliberately limited to compile_kernel. They must
    # never be selected for runtime execution, profiling or model transformations.
    if operation in (None, "compile_kernel"):
        from .toolchain import NvidiaCudaToolchainAdapter, MuxiMxccToolchainAdapter, AscendBishengToolchainAdapter
        toolchains = {
            "nvidia": ("HETEROFORGE_NVIDIA_TOOLCHAIN_ENABLED", NvidiaCudaToolchainAdapter),
            "沐曦": ("HETEROFORGE_MUXI_TOOLCHAIN_ENABLED", MuxiMxccToolchainAdapter),
            "mxmaca": ("HETEROFORGE_MUXI_TOOLCHAIN_ENABLED", MuxiMxccToolchainAdapter),
            "metax": ("HETEROFORGE_MUXI_TOOLCHAIN_ENABLED", MuxiMxccToolchainAdapter),
            "ascend": ("HETEROFORGE_ASCEND_TOOLCHAIN_ENABLED", AscendBishengToolchainAdapter),
            "昇腾": ("HETEROFORGE_ASCEND_TOOLCHAIN_ENABLED", AscendBishengToolchainAdapter),
            "huawei ascend": ("HETEROFORGE_ASCEND_TOOLCHAIN_ENABLED", AscendBishengToolchainAdapter),
        }
        selected = toolchains.get(canonical)
        if selected and _truthy(os.getenv(selected[0])):
            return selected[1]()
    return existing or VendorAdapter(vendor)


def list_adapters():
    load_plugins()
    rows = []
    names = list(ADAPTERS.keys())
    seen = set()
    for name in names:
        adapter = get_adapter(name, load_external=False)
        manifest = adapter.manifest()
        key = str(manifest.get("vendor") or name).lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append(manifest)
    return rows


def get_device_probe_adapter(vendor: str):
    """Resolve the actual device probe plugin for common vendor aliases."""
    load_plugins(force=_truthy(os.getenv("HETEROFORGE_LOAD_VENDOR_PLUGINS")))
    if vendor=="HeteroForge CPU":
        from .evolution_cpu import EvolutionCPU
        return EvolutionCPU()
    key = str(vendor or "").strip().lower()
    aliases = {
        "metax": ("MetaX", "沐曦", "MXMACA"),
        "mxmaca": ("MXMACA", "沐曦", "MetaX"),
        "沐曦": ("沐曦", "MetaX", "MXMACA"),
        "huawei ascend": ("Huawei Ascend", "Ascend"),
        "昇腾": ("昇腾", "Ascend", "Huawei Ascend"),
        "ascend": ("Ascend", "Huawei Ascend", "昇腾"),
    }
    candidates = aliases.get(key, (vendor,))
    for name in candidates:
        if name in ADAPTERS:
            return ADAPTERS[name]
    return VendorAdapter(vendor)
