from app.agent_kernel.atomic_capabilities import validate_capability_spec
from app.agent_kernel.capability_matcher import match_capabilities
from app.agent_kernel.pipeline_composer import PIPELINES, compose_pipeline


def _cap(plugin, cap_id, domain, compatibility, loaded=True):
    return {
        "id": f"{plugin}.{cap_id}", "plugin_id": plugin, "name": cap_id,
        "domain": domain, "capability_version": "1.2.0", "loaded": loaded,
        "compatibility": compatibility,
    }


def test_capability_contract_normalizes_compatibility_metadata():
    raw = {
        "id": "compile", "name": "Compile", "description": "Compile model kernels",
        "domain": "compilation", "compatibility": {
            "vendors": ["nvidia", "muxi"], "hardware_models": ["mtt-s4000"],
            "frameworks": {"pytorch": {"min": "2.1.0", "max": "2.6.0"}},
            "versions": {"compiler": {"min": "1.0.0"}},
            "task_types": ["heterogeneous_migration"], "evidence_types": ["compile_log"],
        },
    }
    spec = validate_capability_spec("vendor_toolkit", raw)
    assert spec["compatibility"]["vendors"] == ["nvidia", "muxi"]


def test_matcher_filters_hardware_and_framework_then_scores_evidence():
    catalog = [
        _cap("muxi", "compile", "compilation", {
            "vendors": ["muxi"], "hardware_models": ["mtt-s4000"],
            "frameworks": {"pytorch": {"min": "2.1.0", "max": "2.6.0"}},
            "task_types": ["heterogeneous_migration"], "evidence_types": ["compile_log"],
        }),
        _cap("ascend", "compile", "compilation", {"vendors": ["ascend"], "task_types": ["*"]}),
    ]
    result = match_capabilities(catalog, {
        "domain": "compilation", "task_type": "heterogeneous_migration",
        "hardware": {"vendor": "muxi", "model": "mtt-s4000"},
        "framework": {"name": "pytorch", "version": "2.5.1"},
        "required_evidence": ["compile_log"],
        "evidence": {"muxi.compile": {"status": "passed", "verified_types": ["compile_log"], "success_rate": 0.98}},
    })
    assert [x["capability_id"] for x in result["candidates"]] == ["muxi.compile"]
    assert "verified_evidence" in result["candidates"][0]["matched_dimensions"]
    assert result["rejected"][0]["reason"] == "hardware_vendor_not_supported"


def test_matcher_rejects_framework_version_outside_declared_range():
    catalog = [_cap("vendor", "profiler", "profiler_attribution", {
        "frameworks": {"pytorch": {"min": "2.0.0", "max": "2.4.0"}}
    })]
    result = match_capabilities(catalog, {"domain": "profiler_attribution", "framework": {"name": "pytorch", "version": "2.6.0"}})
    assert not result["candidates"]
    assert result["rejected"][0]["reason"] == "framework_version_mismatch"


def test_four_pipeline_templates_are_composed_as_ordered_dependency_graphs():
    assert set(PIPELINES) == {"training_optimization", "inference_optimization", "model_lightening", "heterogeneous_migration"}
    for pipeline_id in PIPELINES:
        plan = compose_pipeline(pipeline_id, [], {"hardware": {"vendor": "nvidia"}})
        assert plan["composition_status"] == "needs_capability_binding"
        assert plan["unresolved_stages"]
        assert all(node["status"] == "unresolved" for node in plan["nodes"])
        for index, node in enumerate(plan["nodes"]):
            assert node["depends_on"] == ([plan["nodes"][index-1]["id"]] if index else [])


def test_pipeline_selects_best_compatible_plugin_for_matching_stage():
    catalog = [_cap("cuda_tools", "compile", "compilation", {
        "vendors": ["nvidia"], "task_types": ["inference_optimization"], "evidence_types": ["compile_log", "binary_artifact"]
    })]
    plan = compose_pipeline("inference_optimization", catalog, {"hardware": {"vendor": "nvidia"}, "task_type": "inference_optimization"})
    compile_node = next(node for node in plan["nodes"] if node["id"] == "compile")
    assert compile_node["selected_capability"]["capability_id"] == "cuda_tools.compile"
    assert compile_node["implementation"] == "plugin"
    assert compile_node["executable"] is True


def test_matcher_normalizes_vendor_and_framework_aliases():
    catalog = [_cap("muxi_tools", "compile", "compilation", {
        "vendors": ["muxi"], "frameworks": {"PyTorch": {"min": "2.0.0"}}
    })]
    result = match_capabilities(catalog, {
        "domain": "compilation", "hardware": {"vendor": "沐曦"},
        "framework": {"name": "torch", "version": "2.5.0"},
    })
    assert result["candidates"][0]["capability_id"] == "muxi_tools.compile"
