"""Safe vendor scaffold. No undocumented command is guessed or executed."""
from .base import HardwareAdapter


class VendorAdapter(HardwareAdapter):
    def __init__(self, vendor: str, adapter_version: str = "scaffold-0.2.0"):
        self.vendor = vendor
        self.adapter_version = adapter_version
        self.configured = False

    def probe(self):
        return {
            "available": False,
            "is_demo": True,
            "probe_source": "adapter_scaffold",
            "message": f"{self.vendor} adapter scaffold. Install the matching vendor SDK and register a version-pinned plugin to enable real probing.",
            "devices": [],
        }
