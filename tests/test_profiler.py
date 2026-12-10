import unittest
from backend.app.services.profiler import normalize_profiler_payload


class ProfilerNormalizationTests(unittest.TestCase):
    def test_explicit_units_are_normalized(self):
        data = [{"kernel_name": "attention_fwd", "duration_ns": 2500}, {"kernel_name": "gemm", "duration_us": 3.5}]
        result = normalize_profiler_payload("NVIDIA", data)
        kernels = {x["name"]: x["duration_us"] for x in result["normalized"]["kernel_summary"]}
        self.assertEqual(kernels["attention_fwd"], 2.5)
        self.assertEqual(kernels["gemm"], 3.5)

    def test_unknown_duration_unit_is_not_guessed(self):
        result = normalize_profiler_payload("Unknown", [{"kernel": "x", "duration": 123}])
        self.assertEqual([], result["normalized"]["kernel_summary"])
        self.assertTrue(result["unit_warnings"])

    def test_json_trace_event_shape_is_supported(self):
        result = normalize_profiler_payload("NVIDIA", {"traceEvents": [{"name": "kernel_a", "duration_us": 12}]})
        self.assertEqual(1, result["normalized"]["row_count"])
        self.assertEqual("kernel_a", result["normalized"]["kernel_summary"][0]["name"])


if __name__ == "__main__":
    unittest.main()
