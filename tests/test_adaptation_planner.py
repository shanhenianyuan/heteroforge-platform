import unittest
from backend.app.services.adaptation_planner import build_adaptation_plan


class AdaptationPlanTests(unittest.TestCase):
    def test_maps_findings_to_validation_gates(self):
        plan = build_adaptation_plan(
            {"id": 1, "name": "demo", "model_name": "Demo", "source_hash": "abc"},
            {"vendor": "Ascend", "name": "Ascend device", "capabilities": {}},
            [{"id": 9, "code": "CUDA_EXTENSION", "severity": "high", "title": "CUDA extension", "file_path": "ops.py", "line_number": 9, "detail": "Potential issue", "recommendation": "Port extension"}],
        )
        self.assertEqual("CANN / torch_npu / AscendC", plan["target"]["runtime_hint"])
        self.assertEqual("P0", plan["priority_backlog"][0]["priority"])
        self.assertFalse(plan["is_real_measurement"])


if __name__ == "__main__":
    unittest.main()
