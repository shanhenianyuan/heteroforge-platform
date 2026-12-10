"""Opt-in, argv-only compiler adapters for NVIDIA, MetaX and Ascend.

These adapters compile source only. Runtime execution, profiler capture, model
benchmarking and lightening remain separate capabilities and fail closed until
implemented by a version-pinned vendor plugin.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .base import HardwareAdapter


_COMPILER_ENV_DEFAULTS = {
    "PATH", "HOME", "TMPDIR", "TEMP", "TMP", "LANG", "LC_ALL", "LD_LIBRARY_PATH",
    "LIBRARY_PATH", "CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "CUDA_HOME",
    "CUDA_PATH", "CUDA_ROOT", "CUDAHOSTCXX", "MACA_PATH", "MACA_CLANG_PATH",
    "CUCC_PATH", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "ASCEND_OPP_PATH",
    "ASCEND_AICPU_PATH", "ASCEND_CUSTOM_PATH", "ASCEND_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
}
_COMPILER_ENV_SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "DATABASE", "DSN", "AUTH", "PRIVATE", "OTLP_HEADERS")


def _compiler_child_environment() -> dict[str, str]:
    """Build a minimal environment for untrusted source compilation.

    The Hardware Worker itself needs signing/model/database secrets. Compiler
    processes must not inherit them. Extra SDK variables require an explicit
    administrator allowlist and are still filtered for secret-like names.
    """
    allowed = set(_COMPILER_ENV_DEFAULTS)
    extra = os.getenv("HETEROFORGE_TOOLCHAIN_ENV_ALLOWLIST", "")
    allowed.update(item.strip() for item in extra.split(",") if item.strip())
    result: dict[str, str] = {}
    for key in allowed:
        upper = key.upper()
        if any(marker in upper for marker in _COMPILER_ENV_SECRET_MARKERS):
            continue
        value = os.getenv(key)
        if value is not None:
            result[key] = value
    return result


def _run_with_bounded_logs(argv: list[str], *, cwd: str | None = None, timeout: int = 15,
                            tail_bytes: int = 16_384) -> tuple[int, str, str]:
    """Run a trusted compiler with output streamed to bounded /tmp files.

    Only a bounded tail is loaded into Python memory, preventing a noisy compiler
    from exhausting the Hardware Worker process by emitting unbounded logs.
    """
    def tail(stream) -> str:
        stream.flush()
        size = stream.tell()
        stream.seek(max(0, size - tail_bytes))
        return stream.read(tail_bytes).decode("utf-8", errors="replace")

    with tempfile.TemporaryFile(mode="w+b") as stdout_file, tempfile.TemporaryFile(mode="w+b") as stderr_file:
        result = subprocess.run(
            argv, cwd=cwd, stdout=stdout_file, stderr=stderr_file, text=False,
            timeout=timeout, check=False, shell=False, close_fds=True,
            env=_compiler_child_environment(),
        )
        return result.returncode, tail(stdout_file), tail(stderr_file)


class CompilerToolchainAdapter(HardwareAdapter):
    vendor = "Generic"
    env_prefix = "GENERIC"
    compiler_default = ""
    source_suffix = ".cpp"
    adapter_version = "builtin-toolchain-0.1.0"
    allowed_optimizations = {"O0", "O1", "O2", "O3"}

    def __init__(self):
        self.compiler = self._resolve_compiler()
        self.configured = self._opted_in() and bool(self.compiler)
        self.isolated_execution = True  # Called only from app.hardware_worker process.

    def _opted_in(self) -> bool:
        return os.getenv(f"HETEROFORGE_{self.env_prefix}_TOOLCHAIN_ENABLED", "false").lower() in {"1", "true", "yes", "on"}

    def _resolve_compiler(self) -> str | None:
        configured = os.getenv(f"HETEROFORGE_{self.env_prefix}_COMPILER", self.compiler_default).strip()
        if not configured:
            return None
        candidate = shutil.which(configured)
        if candidate:
            return str(Path(candidate).resolve())
        path = Path(configured).expanduser()
        if path.is_absolute() and path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
        return None

    def _compiler_version(self) -> str:
        if not self.compiler:
            return "unavailable"
        try:
            returncode, stdout, stderr = _run_with_bounded_logs([self.compiler, "--version"], timeout=15, tail_bytes=8192)
            lines = (stdout or stderr).strip().splitlines()
            return lines[0][:240] if returncode == 0 and lines else "version_unavailable"
        except (OSError, subprocess.TimeoutExpired):
            return "version_unavailable"

    def manifest(self) -> dict[str, Any]:
        available = bool(self.configured and self.compiler)
        base = super().manifest()
        base.update({
            "vendor": self.vendor,
            "adapter_version": self.adapter_version,
            "configured": available,
            "isolated_execution": True,
            "toolchain": {"compiler": Path(self.compiler).name if self.compiler else None,
                          "compiler_path_configured": bool(self.compiler), "source_suffix": self.source_suffix},
            "capabilities": {**base.get("capabilities", {}), "device_probe": False, "kernel_compile": available,
                             "kernel_execute": False, "profiler_capture": False, "model_benchmark": False},
            "limitations": ["仅实现受限命令参数的源文件编译；Kernel 运行、数值正确性、Profiler、Benchmark 和模型轻量化需要额外版本化插件。"],
        })
        return base

    def probe(self) -> dict[str, Any]:
        manifest = self.manifest()
        if not self.compiler:
            return {"available": False, "is_demo": False, "probe_source": "toolchain_lookup",
                    "message": f"{self.compiler_default} compiler was not found in the Hardware Worker environment."}
        version = self._compiler_version()
        if version == "version_unavailable":
            return {"available": False, "is_demo": False, "probe_source": "compiler_version",
                    "message": "Compiler executable exists but version probe failed."}
        return {"available": bool(manifest["configured"]), "is_demo": False,
                "probe_source": "compiler_version", "compiler": Path(self.compiler).name,
                "compiler_version": version, "message": "Compiler is available; device readiness still requires a successful device probe and registered hardware fingerprint."}

    def _fingerprint(self, request: dict[str, Any], compiler_version: str) -> dict[str, str]:
        hardware = request.get("hardware_record") or {}
        required = {
            "vendor": str(hardware.get("vendor") or self.vendor),
            "device_sku": str(hardware.get("device_sku") or ""),
            "driver_version": str(hardware.get("driver_version") or ""),
            "runtime_version": str(os.getenv(f"HETEROFORGE_{self.env_prefix}_RUNTIME_VERSION", "")).strip(),
            "compiler_version": compiler_version,
            "sdk_version": str(hardware.get("sdk_version") or os.getenv(f"HETEROFORGE_{self.env_prefix}_SDK_VERSION", "")),
            "framework_version": str(request.get("framework_version") or "not_applicable"),
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise RuntimeError("incomplete hardware/toolchain fingerprint: " + ", ".join(missing))
        return required

    def _compile_argv(self, source: Path, output: Path, request: dict[str, Any]) -> list[str]:
        raise NotImplementedError

    def compile_kernel(self, request: dict[str, Any]) -> dict[str, Any]:
        if not self.configured or not self.compiler:
            raise RuntimeError(f"{self.vendor} toolchain is not explicitly enabled or compiler is unavailable")
        source_code = request.get("source_code")
        if not isinstance(source_code, str) or not source_code.strip() or len(source_code.encode("utf-8")) > 1_000_000:
            raise ValueError("source_code must be non-empty UTF-8 text up to 1 MB")
        declared_hash = str(request.get("source_hash") or "").lower()
        source_hash = hashlib.sha256(source_code.encode("utf-8")).hexdigest()
        if declared_hash and declared_hash != source_hash:
            raise ValueError("source_hash does not match submitted source_code")
        output_root = Path(str(request.get("output_dir") or "")).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        source = output_root / f"kernel_source{self.source_suffix}"
        output = output_root / "kernel_object.o"
        if source.exists() or output.exists():
            # Job IDs are unique, but retries reuse a directory. Remove only fixed
            # adapter-owned filenames inside the job output directory.
            source.unlink(missing_ok=True)
            output.unlink(missing_ok=True)
        source.write_text(source_code, encoding="utf-8")
        optimization = str(request.get("optimization", "O2"))
        if optimization not in self.allowed_optimizations:
            raise ValueError("optimization is not supported by this toolchain; allowed: " + "/".join(sorted(self.allowed_optimizations)))
        argv = self._compile_argv(source, output, request)
        argv.insert(1, f"-{optimization}")
        timeout = min(600, max(10, int(request.get("timeout_seconds", 180))))
        try:
            returncode, stdout_tail, stderr_tail = _run_with_bounded_logs(argv, cwd=str(output_root), timeout=timeout, tail_bytes=16_384)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"compiler_timeout_after_{timeout}s") from exc
        if returncode != 0:
            stderr = (stderr_tail or stdout_tail or "compiler returned a non-zero exit code")[-6000:]
            raise RuntimeError(f"compiler_failed_exit_{returncode}: {stderr}")
        if not output.is_file():
            raise RuntimeError("compiler exited successfully but expected object artifact is missing")
        artifact_hash = hashlib.sha256(output.read_bytes()).hexdigest()
        compiler_version = self._compiler_version()
        fingerprint = self._fingerprint(request, compiler_version)
        return {
            "status": "completed", "is_real_execution": True,
            "vendor": self.vendor, "operation": "compile_kernel",
            "source_hash": source_hash, "artifact_id": f"hardware-job-{request.get('job_id')}-kernel-object",
            "artifact_hash": artifact_hash,
            "artifact_paths": [{"path": output.name, "sha256": artifact_hash}],
            "hardware_fingerprint": fingerprint,
            "compiler": Path(self.compiler).name,
            "command_profile": "fixed_argv_no_shell",
            "stdout_tail": stdout_tail[-3000:],
            "stderr_tail": stderr_tail[-3000:],
        }


class NvidiaCudaToolchainAdapter(CompilerToolchainAdapter):
    vendor = "NVIDIA"
    env_prefix = "NVIDIA"
    compiler_default = "nvcc"
    source_suffix = ".cu"

    def _compile_argv(self, source: Path, output: Path, request: dict[str, Any]) -> list[str]:
        argv = [self.compiler, "-c", str(source), "-o", str(output)]
        architecture = str(request.get("architecture") or "").strip()
        if architecture:
            if not re.fullmatch(r"sm_[0-9]{2,3}", architecture):
                raise ValueError("NVIDIA architecture must look like sm_80/sm_90")
            argv.append(f"-arch={architecture}")
        return argv


class MuxiMxccToolchainAdapter(CompilerToolchainAdapter):
    vendor = "沐曦"
    env_prefix = "MUXI"
    compiler_default = "mxcc"
    source_suffix = ".maca"

    def _compile_argv(self, source: Path, output: Path, request: dict[str, Any]) -> list[str]:
        return [self.compiler, "-c", str(source), "-o", str(output)]


class AscendBishengToolchainAdapter(CompilerToolchainAdapter):
    vendor = "Ascend"
    env_prefix = "ASCEND"
    compiler_default = "bisheng"
    source_suffix = ".asc"
    # CANN 9.2 current docs list -O0/-O2/-O3; do not assume -O1 exists.
    allowed_optimizations = {"O0", "O2", "O3"}

    def _compile_argv(self, source: Path, output: Path, request: dict[str, Any]) -> list[str]:
        architecture = str(request.get("npu_arch") or os.getenv("HETEROFORGE_ASCEND_NPU_ARCH", "")).strip()
        if not re.fullmatch(r"dav-[A-Za-z0-9_-]{2,40}", architecture):
            raise ValueError("Ascend compile requires an explicit NPU architecture such as dav-xxx")
        return [self.compiler, "-dc", str(source), "-o", str(output), f"--npu-arch={architecture}"]
