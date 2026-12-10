import shutil
import subprocess
from .base import HardwareAdapter


class NvidiaAdapter(HardwareAdapter):
    vendor = "NVIDIA"
    adapter_version = "builtin-0.3.0"

    def __init__(self):
        self.configured = bool(shutil.which("nvidia-smi"))
        self.isolated_execution = True

    def manifest(self):
        payload = super().manifest()
        payload["vendor"] = self.vendor
        payload["adapter_version"] = self.adapter_version
        payload["capabilities"]["device_probe"] = self.configured
        return payload

    def probe(self):
        exe = shutil.which("nvidia-smi")
        if not exe:
            return {"available": False, "is_demo": False, "probe_source": "nvidia-smi", "message": "nvidia-smi not found in this worker environment."}
        query = [
            exe, "--query-gpu=index,name,uuid,memory.total,driver_version,pstate,power.draw,utilization.gpu,utilization.memory",
            "--format=csv,noheader,nounits"
        ]
        try:
            result = subprocess.run(query, capture_output=True, text=True, timeout=10, check=False)
            if result.returncode != 0:
                return {"available": False, "is_demo": False, "probe_source": "nvidia-smi", "message": result.stderr.strip() or "nvidia-smi failed"}
            devices = []
            for line in result.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    devices.append({
                        "index": parts[0], "name": parts[1], "uuid": parts[2],
                        "memory_total_mib": _int_or_none(parts[3]), "driver_version": parts[4],
                        "power_state": parts[5] if len(parts) > 5 else None,
                        "power_draw_w": _float_or_none(parts[6]) if len(parts) > 6 else None,
                        "gpu_utilization_pct": _float_or_none(parts[7]) if len(parts) > 7 else None,
                        "memory_utilization_pct": _float_or_none(parts[8]) if len(parts) > 8 else None,
                    })
            return {"available": bool(devices), "is_demo": False, "probe_source": "nvidia-smi", "message": f"Detected {len(devices)} NVIDIA device(s)", "devices": devices}
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"available": False, "is_demo": False, "probe_source": "nvidia-smi", "message": str(exc)}


def _int_or_none(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _float_or_none(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
