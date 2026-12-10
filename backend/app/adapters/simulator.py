from .base import HardwareAdapter


class SimulatorAdapter(HardwareAdapter):
    vendor = "Simulator"
    adapter_version = "builtin-0.2.0"

    def probe(self):
        return {"available": True, "is_demo": True, "probe_source": "simulator", "message": "Demo adapter. No real GPU measurements are performed.", "devices": []}
