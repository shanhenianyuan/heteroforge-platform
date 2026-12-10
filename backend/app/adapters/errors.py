class AdapterCapabilityUnavailable(RuntimeError):
    def __init__(self, vendor: str, capability: str):
        self.vendor = vendor
        self.capability = capability
        super().__init__(f"{vendor} adapter does not implement capability: {capability}")
