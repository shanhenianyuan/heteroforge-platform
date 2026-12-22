"""Opt-in hardware Worker adapter for measured CPU classifier experiments."""

import os
import platform
import subprocess
import sys
import json
import shutil
from pathlib import Path

from ..agent_kernel.implementation import CPU_VENDOR, sha


class EvolutionCPU:
    vendor = CPU_VENDOR

    def manifest(self):
        return dict(
            vendor=self.vendor,
            configured=bool(os.getenv("HETEROFORGE_CPU_INPUTS") and shutil.which("gcc")),
            isolated_execution=True,
            capabilities=dict(artifact_store=True, inference_optimization=True, device_probe=True),
        )

    def probe(self):
        import numpy
        import onnx

        from ..services.hardware_contract import cpu

        name = platform.machine()
        if Path("/proc/cpuinfo").is_file():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
        gcc = subprocess.check_output(["gcc", "-dumpfullversion"], text=True, timeout=5).strip()
        fp = dict(
            vendor=self.vendor,
            device_sku=name,
            driver_version=platform.release(),
            sdk_version=gcc,
            runtime_version=platform.python_version(),
            compiler_version=gcc,
            framework_version=f"numpy-{numpy.__version__}/onnx-{onnx.__version__}",
        )
        return dict(
            available=True,
            is_demo=False,
            devices=[{"name": name, "driver_version": platform.release()}],
            hardware_fingerprint=fp,
            execution_capabilities=cpu(fp),
        )

    def resolve_artifact(self, r):
        key = r["expected_sha256"]
        root = Path(os.environ["HETEROFORGE_CPU_INPUTS"]).resolve() / str(r["project_id"])
        src = root / key
        if (
            r["artifact_id"] != key
            or not src.is_file()
            or src.is_symlink()
            or src.stat().st_size > 32 * 1024**2
        ):
            raise ValueError("expected a project-scoped CPU artifact <=32 MiB")
        filename = r["artifact_role"] + ".bin"
        target = Path(r["output_dir"]) / filename
        shutil.copyfile(src, target)
        return {"artifact_id": key, "path": filename, "sha256": sha(target.read_bytes())}

    def optimize_inference(self, request):
        if not request["constraints"].get("algorithm_validation_contract", {}).get("evolution"):
            raise ValueError("CPU adapter requires a bound evolution")
        env = {
            "PATH": os.environ["PATH"],
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        payload = {**request, "hardware_fingerprint": self.probe()["hardware_fingerprint"]}
        proc = subprocess.run(
            [sys.executable, "-m", "app.adapters.cpu_measure"],
            input=json.dumps(payload),
            env=env,
            capture_output=True,
            text=True,
            timeout=150,
        )
        if proc.returncode:
            raise RuntimeError("CPU measurement failed: " + proc.stderr[-800:])
        return json.loads(proc.stdout)
