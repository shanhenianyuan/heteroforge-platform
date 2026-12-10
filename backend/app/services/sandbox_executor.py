"""Opt-in, no-network container execution for project validation.

The executor deliberately accepts named validation profiles, never arbitrary shell text.
Uploaded project code is mounted read-only, without credentials or GPU devices.
"""
from __future__ import annotations
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
from ..agent_kernel.workspace import ensure_workspace

PROFILES = {
    "python_ast": ["python", "-c", "import ast,pathlib,sys; files=list(pathlib.Path('/workspace').rglob('*.py')); errors=[]; [(errors.append((str(p),str(e)))) for p in files for e in []];\nfor p in files:\n try: ast.parse(p.read_text(encoding='utf-8'), filename=str(p))\n except Exception as e: errors.append((str(p),str(e)))\nprint({'files':len(files),'errors':errors[:50]}); sys.exit(1 if errors else 0)"],
    "pytest": ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
    "unittest": ["python", "-m", "unittest", "discover", "-s", "tests", "-v"],
}


def run_validation(project, profile: str) -> dict[str, Any]:
    if profile not in PROFILES:
        return {"status": "rejected", "reason": "unsupported_validation_profile", "allowed_profiles": sorted(PROFILES), "is_real_execution": False}
    enabled = os.getenv("HETEROFORGE_CODE_SANDBOX_ENABLED", "false").lower() in {"1", "true", "yes", "on"}
    if not enabled:
        return {"status": "sandbox_disabled", "reason": "Set HETEROFORGE_CODE_SANDBOX_ENABLED=true after provisioning an isolated container runtime.", "is_real_execution": False}
    docker = shutil.which("docker")
    if not docker:
        return {"status": "sandbox_unavailable", "reason": "Docker CLI is not available in the validation Worker; no local execution fallback is permitted.", "is_real_execution": False}
    image = os.getenv("HETEROFORGE_CODE_SANDBOX_IMAGE", "").strip()
    if not image:
        return {"status": "sandbox_unavailable", "reason": "HETEROFORGE_CODE_SANDBOX_IMAGE must point to a prebuilt, dependency-pinned validation image.", "is_real_execution": False}
    try:
        workspace = ensure_workspace(project)
    except Exception as exc:
        return {"status": "workspace_error", "reason": f"{type(exc).__name__}: {exc}", "is_real_execution": False}
    argv = [docker, "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", "128", "--memory", "4g", "--cpus", "2",
            "--user", "10001:10001", "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m",
            "-e", "PYTHONDONTWRITEBYTECODE=1", "-v", f"{workspace}:/workspace:ro", "-w", "/workspace",
            image, *PROFILES[profile]]
    timeout = max(10, min(1800, int(os.getenv("HETEROFORGE_CODE_SANDBOX_TIMEOUT_SECONDS", "600"))))
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return {"status": "passed" if result.returncode == 0 else "failed", "exit_code": result.returncode,
                "stdout": (result.stdout or "")[-16000:], "stderr": (result.stderr or "")[-16000:],
                "profile": profile, "runtime": "docker_isolated_no_network_read_only", "image": image,
                "timeout_seconds": timeout, "is_real_execution": True,
                "execution_limits": {"network": "none", "filesystem": "read_only", "gpu_devices": "not_mounted", "credentials": "not_forwarded"}}
    except subprocess.TimeoutExpired as exc:
        return {"status": "timeout", "profile": profile, "runtime": "docker_isolated_no_network_read_only",
                "stdout": str(exc.stdout or "")[-8000:], "stderr": str(exc.stderr or "")[-8000:],
                "timeout_seconds": timeout, "is_real_execution": True}
    except Exception as exc:
        return {"status": "sandbox_error", "reason": f"{type(exc).__name__}: {exc}", "profile": profile, "is_real_execution": False}
