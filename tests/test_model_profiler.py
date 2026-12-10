import json
import tempfile
import unittest
from pathlib import Path
from backend.app.services.model_profiler import build_source_profile


class ModelProfilerTests(unittest.TestCase):
    def test_extracts_config_and_does_not_hash_weight_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": 4096, "num_hidden_layers": 32}), encoding="utf-8")
            (root / "model.py").write_text("import torch\n", encoding="utf-8")
            (root / "weights.safetensors").write_bytes(b"not-a-real-weight-file")
            manifest, profile, digest = build_source_profile(root)
            self.assertEqual("llama", profile["architecture"]["model_type"])
            self.assertEqual(1, manifest["weight_file_count"])
            self.assertTrue(manifest["source_digest_excludes_weights"])
            self.assertEqual(64, len(digest))


if __name__ == "__main__":
    unittest.main()
