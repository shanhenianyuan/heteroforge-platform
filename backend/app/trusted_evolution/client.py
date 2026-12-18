"""Read-only Super Agent integration port; never grants promotion authority."""
import json
from urllib.request import urlopen

class TrustedEvolutionClient:
    def __init__(self, base_url, timeout=3):
        self.base_url=base_url.rstrip('/')
        self.timeout=timeout
    def state(self):
        with urlopen(self.base_url+'/state',timeout=self.timeout) as response:
            return json.load(response)
    def trusted_version(self, asset):
        for row in self.state()['assets']:
            if row['id']==asset:
                if row['pending'] or row['observed']!=row['active']:
                    raise RuntimeError('asset not confirmed trusted')
                return row['active']
        raise LookupError(asset)
