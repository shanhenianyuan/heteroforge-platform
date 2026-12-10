from __future__ import annotations

import pytest

from backend.app.services.model_hardware_profiles import (
    HARDWARE_PROFILES,
    MODEL_PROFILES,
    build_unified_model_ir,
    build_kernel_validation_plan,
    evaluate_validation_state,
    get_hardware_profile,
    get_model_profile,
    list_hardware_profiles,
    list_model_profiles,
    model_hardware_compatibility,
    recommend_kernel_level,
    inspect_model_artifact_manifest,
    merge_attested_device_probe,
)


def test_flagtree_inventory_covers_published_backend_targets_and_tileir_variant():
    result = list_hardware_profiles()
    ids = {item["id"] for item in result["profiles"]}
    expected = {
        "nvidia", "amd", "enflame", "iluvatar", "hcu", "mthreads", "damoacademy", "ascend",
        "rpu", "metax", "sunrise", "xpu", "ppu", "spacemit", "tsingmicro", "evas",
        "intellifusion", "aipu", "cpu", "cambricon", "tileir",
    }
    assert ids == expected
    assert result["hardware_backend_count"] == 20
    assert HARDWARE_PROFILES["tileir"]["profile_type"] == "compiler_variant"
    assert HARDWARE_PROFILES["tileir"]["parent_backend"] == "nvidia"
    assert HARDWARE_PROFILES["cpu"]["kind"] == "CPU"


def test_unknown_device_facts_are_never_fabricated():
    profile = get_hardware_profile("nvidia")
    assert profile["hardware"]["memory"]["hbm_or_device_memory"]["value"] is None
    assert profile["hardware"]["parallelism"]["warp_wavefront_or_subgroup"]["value"] is None
    assert profile["hardware"]["performance"]["operator_shape_benchmarks"]["evidence_status"] == "requires_device_probe"
    assert profile["runtime_adapter"]["probe_status"] == "not_probed"


def test_tle_extension_matrix_preserves_unknown_vs_supported():
    nvidia = get_hardware_profile("nvidia")["hardware"]["compiler"]["tle_extensions"]
    amd = get_hardware_profile("amd")["hardware"]["compiler"]["tle_extensions"]
    spacemit = get_hardware_profile("spacemit")["hardware"]["compiler"]["tle_extensions"]
    assert nvidia["raw"]["value"] is True
    assert amd["raw"]["value"] is None
    assert spacemit["lite"]["value"] is True
    assert spacemit["struct"]["evidence_status"] == "not_listed"


def test_model_catalog_uses_verified_open_model_profiles_and_excludes_glm54():
    expected = {"deepseek-v2", "deepseek-v3", "deepseek-v3.2", "deepseek-v4-pro", "deepseek-v4-flash",
                "deepseek-v4.1-flash", "deepseek-v4.1-flash-1017", "qwen3-235b-a22b-instruct-2507",
                "qwen3.8-flash-next", "qwen4-35b-a3b", "kimi-k2-base", "kimi-k3.1-pro",
                "llama4-scout", "llama4-maverick", "minimax-m2.1", "minimax-m3.1-flash", "amazon-ergo"}
    assert set(MODEL_PROFILES) == expected
    assert get_model_profile("glm-5-4") is None
    assert get_model_profile("deepseek-v4-pro")["weights"]["status"] == "public"
    assert get_model_profile("deepseek-v4.1-flash")["architecture"].startswith("CED")
    assert get_model_profile("qwen3.8-flash-next")["context_tokens"] == 262144
    assert get_model_profile("qwen3.8-flash-next")["weights"]["license"] == "qwen-community-1.0"
    assert get_model_profile("qwen4-35b-a3b")["context_tokens"] == 1048576
    assert get_model_profile("qwen4-35b-a3b")["parameters"]["total"] == "35B main + ~20B N-gram/PLE + 2B MTP"
    assert "gated residual" in get_model_profile("amazon-ergo")["architecture"]
    assert get_model_profile("qwen4-35b-a3b")["parameters"]["active"].startswith("~3B")
    assert get_model_profile("kimi-k3.1-pro")["weights"]["license"] == "kimi-k3.1-pro custom license"
    assert get_model_profile("minimax-m3.1-flash")["context_tokens"] == 1000000
    assert get_model_profile("amazon-ergo")["parameters"]["total"] == "1.1T"


def test_model_ir_config_only_does_not_invent_operator_graph():
    ir = build_unified_model_ir({"model_type": "mixtral", "hidden_size": 4096}, model_id="example")
    assert ir["graph_status"] == "metadata_only"
    assert ir["nodes"] == []
    assert ir["model"]["architecture"]["hidden_size"] == 4096


def test_model_ir_validates_and_topologically_orders_graph():
    ir = build_unified_model_ir({"model_type": "llama"}, {
        "nodes": [
            {"id": "norm", "op_type": "RMSNorm", "inputs": ["x"], "outputs": ["n"], "dtype": "bf16"},
            {"id": "proj", "op_type": "MatMul", "inputs": ["norm"], "outputs": ["y"], "dtype": "bf16",
             "precision_constraints": {"atol": 0.001, "rtol": 0.01, "accumulate_dtype": "fp32"}, "dynamic": True},
        ],
        "control_flow": [{"kind": "conditional", "condition": "use_cache"}],
    })
    assert ir["graph_status"] == "graph_validated"
    assert ir["dependencies"]["topological_order"] == ["norm", "proj"]
    assert ir["tensor_semantics"]["dynamic_shapes"] is True
    assert ir["operator_semantics"][1]["op_type"] == "MatMul"


def test_model_ir_rejects_cycles_and_invalid_edges():
    with pytest.raises(ValueError, match="cycle"):
        build_unified_model_ir({}, {"nodes": [{"id": "a", "op_type": "A"}, {"id": "b", "op_type": "B"}],
                                  "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}]})
    with pytest.raises(ValueError, match="existing"):
        build_unified_model_ir({}, {"nodes": [{"id": "a", "op_type": "A"}],
                                  "edges": [{"source": "missing", "target": "a"}]})


def test_kernel_level_strategy_uses_backend_evidence_and_blocks_unverified_l3():
    nvidia = get_hardware_profile("nvidia")
    strategy = recommend_kernel_level("FlashAttention", {"batch": 1, "seq": 8192}, "bf16", nvidia)
    assert strategy["recommended_level"] == "L2"
    assert "L3" not in strategy["candidate_levels"]
    with pytest.raises(ValueError, match="device probe"):
        recommend_kernel_level("FlashAttention", {}, "bf16", nvidia, force_level="L3")


def test_compatibility_report_does_not_confuse_flagtree_backend_with_device_ready():
    report = model_hardware_compatibility(get_model_profile("deepseek-v4-pro"), get_hardware_profile("nvidia"))
    assert report["compatibility"] == "candidate_path_exists"
    assert report["device_ready"] is False
    assert report["probe_status"] == "not_probed"


def test_validation_gate_keeps_compile_correctness_and_optimization_separate():
    compiled = evaluate_validation_state({"compile_real": True})
    assert compiled["state"] == "compile_success"
    assert compiled["adaptation_accepted"] is False
    assert compiled["optimization_accepted"] is False
    executed = evaluate_validation_state({"compile_real": True, "execution_real": True})
    assert executed["state"] == "device_executed"
    correct = evaluate_validation_state({"compile_real": True, "execution_real": True, "correctness_passed": True})
    assert correct["adaptation_accepted"] is True
    assert correct["optimization_accepted"] is False
    simulated = evaluate_validation_state({"compile_real": True, "execution_real": True, "correctness_passed": True,
                                            "profiler_attribution": True, "autotune_completed": True,
                                            "regression_passed": True, "is_simulated": True})
    assert simulated["state"] == "simulation_only"
    assert simulated["optimization_accepted"] is False
    promoted = evaluate_validation_state({"compile_real": True, "execution_real": True, "correctness_passed": True,
                                          "profiler_attribution": True, "autotune_completed": True,
                                          "regression_passed": True})
    assert promoted["optimization_accepted"] is True


def test_agent_registry_exposes_profile_and_decision_tools():
    from backend.app.agent_kernel.tools import build_registry
    registry = build_registry(None, session_id=901, project_id=None)
    expected = {
        "search_hardware_capability_profiles", "get_hardware_capability_profile", "search_model_capability_profiles",
        "get_model_capability_profile", "inspect_model_artifact_manifest", "build_unified_model_ir", "evaluate_model_hardware_compatibility",
        "recommend_kernel_generation_level", "evaluate_kernel_validation_gate", "build_kernel_validation_plan",
    }
    assert expected.issubset({x.name for x in registry.all()})
    plan_tool = registry.get("build_kernel_validation_plan")
    assert plan_tool.handler({"hardware_id":1,"kernel_key":"x","source_hash":"a"*64,
        "reference_hash":"b"*64,"test_manifest_hash":"c"*64,"workload_hash":"d"*64}, None) == {"error":"project_scope_required"}
    hw = registry.get("get_hardware_capability_profile").handler({"backend_id": "ascend"}, None)
    assert hw["id"] == "ascend"
    model = registry.get("get_model_capability_profile").handler({"model_id": "qwen3-235b-a22b-instruct-2507"}, None)
    assert model["weights"]["status"] == "public"
    decision = registry.get("recommend_kernel_generation_level").handler(
        {"backend_id": "nvidia", "operator": "RMSNorm", "dtype": "bf16"}, None)
    assert decision["recommended_level"] == "L1"


def test_kernel_validation_plan_is_dependency_ordered_and_not_dispatched():
    digest = "a" * 64
    plan = build_kernel_validation_plan(project_id=11, hardware_id=22, backend_id="nvidia", kernel_key="flash-attn-v1",
        source_hash=digest, reference_hash="b" * 64, test_manifest_hash="c" * 64, workload_hash="d" * 64,
        search_space={"num_warps": [4, 8], "num_stages": [2, 3]})
    assert [x["operation"] for x in plan["steps"]] == [
        "compile_kernel", "run_kernel", "capture_profile", "autotune_kernel", "benchmark_kernel"]
    assert plan["dispatch_policy"] == "plan_only; each operation must be explicitly submitted to POST /api/hardware/jobs"
    assert plan["minimum_benchmark_repetitions"] == 5
    with pytest.raises(ValueError, match="SHA256"):
        build_kernel_validation_plan(project_id=11, hardware_id=22, backend_id="nvidia", kernel_key="x",
            source_hash="bad", reference_hash="b" * 64, test_manifest_hash="c" * 64, workload_hash="d" * 64)
    with pytest.raises(ValueError, match="compiler variant"):
        build_kernel_validation_plan(project_id=11, hardware_id=22, backend_id="tileir", kernel_key="x",
            source_hash=digest, reference_hash="b" * 64, test_manifest_hash="c" * 64, workload_hash="d" * 64)


def test_dynamic_model_artifact_inspection_uses_supplied_metadata_and_does_not_overclaim_integrity():
    report = inspect_model_artifact_manifest(
        {"model_type":"qwen_moe", "architectures":["QwenForCausalLM"], "hidden_size":4096,
         "num_hidden_layers":32, "num_attention_heads":32, "num_key_value_heads":8,
         "max_position_embeddings":262144, "num_parameters":35000000000,
         "num_active_parameters":3800000000, "vision_config":{}},
        repository_id="org/model", revision="a" * 40,
        tokenizer_config={"tokenizer_class":"QwenTokenizerFast", "model_max_length":262144},
        weight_manifest=[{"filename":"model-00001.safetensors","size_bytes":1000,"sha256":"b" * 64}],
        license_id="apache-2.0")
    assert report["profile_status"] == "inspected_user_supplied_artifacts"
    assert report["model"]["parameter_count"]["total"] == 35000000000
    assert report["model"]["parameter_count"]["active"] == 3800000000
    assert report["model"]["context_tokens"] == 262144
    assert report["model"]["modalities"] == ["text", "image"]
    assert report["weights"]["declared_total_bytes"] == 1000
    assert report["weights"]["integrity_status"] == "hashes_declared_not_rehashed"
    assert report["weights"]["availability_status"] == "manifest_declared"
    assert "未读取文件字节重新计算" in " ".join(report["limitations"])


def test_dynamic_model_artifact_inspection_rejects_unsafe_paths_and_bad_hashes():
    with pytest.raises(ValueError, match="safe relative filename"):
        inspect_model_artifact_manifest({"model_type":"x"}, weight_manifest=[{"filename":"../weights.bin"}])
    with pytest.raises(ValueError, match="SHA256"):
        inspect_model_artifact_manifest({"model_type":"x"}, weight_manifest=[{"filename":"weights.bin","sha256":"bad"}])


def test_device_profile_enrichment_requires_attested_real_probe_and_enables_l3_only_with_native_compiler():
    profile = get_hardware_profile("nvidia")
    inventory = {"id":7,"vendor":"NVIDIA","name":"Test GPU","status":"online","is_demo":False}
    probe = {"status":"completed", "is_real_execution":True,
             "hardware_fingerprint":{"vendor":"NVIDIA","device_sku":"Test GPU","compiler_version":"CUDA 13.0"},
             "device_capabilities":{"matrix_units":{"kind":"tensor_core"},"memory_capacity":{"bytes":100000},
                                     "execution_group":{"kind":"SM"},"max_threads_per_block":1024}}
    untrusted = merge_attested_device_probe(profile, inventory, probe, attested=False,
        adapter_manifest={"configured":True,"capabilities":{"native_kernel_compile":True}})
    assert untrusted["runtime_adapter"]["probe_status"] == "not_probed"
    assert untrusted["hardware"]["memory"]["hbm_or_device_memory"]["value"] is None
    trusted = merge_attested_device_probe(profile, inventory, probe, attested=True,
        adapter_manifest={"configured":True,"capabilities":{"native_kernel_compile":True}})
    assert trusted["runtime_adapter"]["probe_status"] == "passed"
    assert trusted["hardware"]["memory"]["hbm_or_device_memory"]["value"] == {"bytes":100000}
    decision = recommend_kernel_level("FlashAttention", {"seq":8192}, "bf16", trusted)
    assert "L3" in decision["candidate_levels"]
    assert decision["l3_allowed"] is True


def test_validation_plan_rejects_non_positive_project_or_hardware_ids():
    with pytest.raises(ValueError, match="positive inventory identifiers"):
        build_kernel_validation_plan(project_id=0, hardware_id=22, backend_id="nvidia", kernel_key="x",
            source_hash="a"*64, reference_hash="b"*64, test_manifest_hash="c"*64, workload_hash="d"*64)


def test_dynamic_model_profile_chains_into_hardware_compatibility_without_overclaiming_weights():
    hardware = get_hardware_profile("nvidia")
    inspected_with_manifest = inspect_model_artifact_manifest(
        {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 4096},
        repository_id="org/model", revision="a" * 40,
        weight_manifest=[{"filename": "model.safetensors", "size_bytes": 4096}],
    )
    candidate = model_hardware_compatibility(inspected_with_manifest, hardware)
    assert candidate["compatibility"] == "candidate_path_exists"
    assert candidate["weights_status"] == "local_manifest_declared"
    assert candidate["local_weight_manifest_declared"] is True
    assert candidate["local_weights_available"] is False

    metadata_only = inspect_model_artifact_manifest({"model_type": "llama"}, repository_id="org/empty")
    insufficient = model_hardware_compatibility(metadata_only, hardware)
    assert insufficient["compatibility"] == "insufficient_evidence"
    assert insufficient["weights_status"] == "not_established"


def test_model_atom_parser_keeps_vendor_specific_sparse_and_linear_atoms_distinct():
    from backend.app.services.model_intelligence import _extract_atoms

    qwen_atoms, _ = _extract_atoms({"model_type":"qwen4_moe", "layer_types":["GatedDeltaNet", "QwenSparseAttention", "GatedResidual", "NgramEmbedding"]})
    assert {"gated_delta_net", "qwen_sparse_attention", "gated_residual", "ngram_embedding"}.issubset(set(qwen_atoms))
    assert "dsa" not in qwen_atoms

    kimi_atoms, _ = _extract_atoms({"model_type":"kimi_k31", "layer_types":["KimiDeltaAttention", "GatedDSA"]})
    assert {"kimi_delta_attention", "gated_dsa"}.issubset(set(kimi_atoms))
    assert "dsa" not in kimi_atoms

    minimax_atoms, _ = _extract_atoms({"model_type":"minimax_moe", "layer_types":["MiniMaxSparseAttention"]})
    assert "minimax_sparse_attention" in minimax_atoms
    assert "dsa" not in minimax_atoms

    deepseek_atoms, _ = _extract_atoms({"model_type":"deepseek_v3", "architectures":["DeepSeekSparseAttentionForCausalLM"], "layer_types":["DSA"]})
    assert "dsa" in deepseek_atoms


def test_model_atom_and_model_engine_catalog_links_are_seedable_and_evidence_scoped():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from backend.app.db import Base
    from backend.app import models as _models  # register all mapped tables on Base
    from backend.app.services.model_intelligence import seed_model_intelligence_catalog, model_engine_hardware_plan
    engine = create_engine("sqlite://", connect_args={"check_same_thread":False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine, autoflush=False, autocommit=False)()
    try:
        seed_model_intelligence_catalog(db)
        plan = model_engine_hardware_plan(db, "qwen4-35b-a3b", "nvidia")
        assert plan["decision"] == "candidate_ranking_only"
        assert plan["required_atoms"]
        qwen4_engines = {row["engine"]:row["model_specific_integration"] for row in plan["engines"]}
        assert "vllm" in qwen4_engines and qwen4_engines["vllm"]["support_status"] == "documented_model_recipe"
        assert "sglang" in qwen4_engines and qwen4_engines["sglang"]["support_status"] == "documented_model_recipe"
        assert qwen4_engines["vllm"]["local_model_load_verified"] is False
    finally:
        db.close()
        engine.dispose()
