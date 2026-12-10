import unittest
from backend.app.services.diagnostics import scan_files

class DiagnosticsTests(unittest.TestCase):
    def test_cuda_api_is_reported(self):
        findings = scan_files([("model.py", "import torch\ntorch.cuda.synchronize()")], "Ascend")
        codes = {item["code"] for item in findings}
        self.assertIn("CUDA_DEVICE_API", codes)

    def test_cuda_extension_is_reported(self):
        findings = scan_files([("ext.py", "from torch.utils.cpp_extension import CUDAExtension")], "MetaX")
        self.assertIn("CUDA_EXTENSION", {item["code"] for item in findings})

    def test_cuda_device_literal_is_reported(self):
        findings = scan_files([("model.py", "x = x.to('cuda:0')\nif x.is_cuda: pass")], "MUSA")
        self.assertIn("CUDA_DEVICE_LITERAL", {item["code"] for item in findings})

    def test_non_cuda_source_has_no_cuda_finding(self):
        findings = scan_files([("model.py", "def forward(x):\n    return x + 1")], "MUSA")
        self.assertEqual([], findings)

if __name__ == "__main__":
    unittest.main()
