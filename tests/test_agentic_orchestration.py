import unittest
from unittest.mock import patch

from backend.app.agent_kernel.vendor_knowledge import search_vendor_knowledge, get_vendor_profile, normalize_vendor
from backend.app.agent_kernel.workflow_planner import build_engineering_plan
from backend.app.agent_kernel.team import run_specialist_team, TEAM_BY_TASK
from backend.app.agent_kernel.policy import authorize
from backend.app.agent_kernel.contracts import Tool


class AgenticOrchestrationTests(unittest.TestCase):
    def test_vendor_aliases_and_profiles(self):
        self.assertEqual("nvidia", normalize_vendor("英伟达 CUDA"))
        self.assertEqual("muxi", normalize_vendor("沐曦 MXMACA"))
        self.assertEqual("ascend", normalize_vendor("昇腾 CANN"))
        self.assertIsNone(normalize_vendor("unknown accelerator"))
        self.assertIsNotNone(get_vendor_profile("Ascend"))

    def test_vendor_catalog_exposes_versioned_profiler_routes(self):
        nvidia = search_vendor_knowledge("NVIDIA", "Nsight", 10)
        muxi = search_vendor_knowledge("沐曦", "mcProfiler", 10)
        ascend = search_vendor_knowledge("Ascend", "CANNBot", 10)
        self.assertTrue(any(x["id"] == "ncu" for x in nvidia["matches"]))
        self.assertTrue(any(x["id"] == "mc_profiler" for x in muxi["matches"]))
        cann_bot = next(x for x in ascend["matches"] if x["id"] == "cannbot_dsl")
        self.assertEqual("experimental_preview", cann_bot["maturity"])
        self.assertIn("950PR/950DT", cann_bot["usage"])

    def test_kernel_workflow_is_dependency_aware_and_vendor_specific(self):
        plan = build_engineering_plan("kernel", "沐曦", {"id": 7, "name": "demo", "model_name": "Qwen"}, {"id": 9, "vendor": "沐曦", "name": "MXC500", "is_demo": True})
        self.assertEqual("muxi", plan["vendor"])
        self.assertEqual("mcTracer", plan["vendor_toolchain"]["system"])
        self.assertEqual("mcProfiler", plan["vendor_toolchain"]["kernel"])
        steps = {x["id"]: x for x in plan["steps"]}
        self.assertIn("semantic_contract", steps)
        self.assertEqual({"library_reuse", "bottleneck"}, set(steps["implementation_select"]["depends_on"]))
        self.assertEqual(["implementation_select"], steps["codegen"]["depends_on"])
        self.assertEqual(["compile"], steps["correctness"]["depends_on"])
        self.assertEqual("plan_only_until_approved_and_dispatched_to_a_version_pinned_isolated_worker", plan["execution_semantics"])
        self.assertGreaterEqual(len(plan["global_acceptance_gates"]), 5)

    def test_ascend_experimental_path_is_scoped_and_marked(self):
        plan = build_engineering_plan("adapt", "昇腾")
        cann = next(x for x in plan["source_evidence"] if x["name"] == "CANNBot-DSL")
        self.assertEqual("experimental_preview", cann["maturity"])
        self.assertEqual("ascend", plan["vendor"])

    def test_parallel_specialist_council_uses_independent_roles(self):
        def fake_llm(messages, _tools):
            prompt = messages[0]["content"]
            role = next((name for name in TEAM_BY_TASK["kernel"] if name in prompt), "specialist")
            return {"content": f"report:{role}", "tool_calls": []}, "mock-provider"
        with patch("backend.app.agent_kernel.runtime._llm", side_effect=fake_llm):
            result = run_specialist_team("Optimize attention", "kernel", {"facts": ["shape=128"]})
        self.assertEqual("parallel_bounded_specialists", result["mode"])
        self.assertEqual(len(TEAM_BY_TASK["kernel"]), result["specialist_count"])
        self.assertEqual(set(TEAM_BY_TASK["kernel"]), set(result["reports"]))
        self.assertTrue(all(x["status"] == "completed" for x in result["reports"].values()))
        self.assertTrue(result["synthesis_required"])

    def test_vendor_knowledge_and_dag_planner_are_read_only(self):
        for name in ("search_vendor_knowledge", "plan_engineering_workflow", "run_specialist_team"):
            tool = Tool(name, "read-only", {"type": "object"}, lambda a, d: {})
            self.assertEqual("allow", authorize(tool, {}))


if __name__ == "__main__":
    unittest.main()
