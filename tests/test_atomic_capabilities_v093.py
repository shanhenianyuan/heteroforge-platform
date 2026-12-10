import pytest

from app.agent_kernel.atomic_capabilities import (
    AtomicCapabilityRegistry,
    CapabilityContractError,
    validate_capability_input,
    validate_capability_spec,
)


def _spec(**overrides):
    value = {
        "id": "inspect_manifest",
        "name": "Inspect manifest",
        "description": "Read a manifest and return structured validation metadata.",
        "category": "data",
        "input_schema": {
            "type": "object",
            "properties": {"manifest_name": {"type": "string", "minLength": 1, "maxLength": 64}},
            "required": ["manifest_name"],
            "additionalProperties": False,
        },
        "output_schema": {"type": "object", "properties": {}, "additionalProperties": True},
        "side_effects": False,
        "approval_required": False,
        "timeout_seconds": 30,
    }
    value.update(overrides)
    return value


def test_capability_specs_are_namespaced_and_version_contracted():
    spec = validate_capability_spec("data_ingest", _spec())
    assert spec["id"] == "data_ingest.inspect_manifest"
    assert spec["timeout_seconds"] == 30
    assert spec["capability_version"] == "1.0.0"
    assert spec["side_effects"] is False


def test_capability_input_enforces_required_types_and_extra_fields():
    spec = validate_capability_spec("data_ingest", _spec())
    assert validate_capability_input(spec, {"manifest_name": "dataset.json"})["manifest_name"] == "dataset.json"
    with pytest.raises(CapabilityContractError, match="missing required"):
        validate_capability_input(spec, {})
    with pytest.raises(CapabilityContractError, match="must be string"):
        validate_capability_input(spec, {"manifest_name": 42})
    with pytest.raises(CapabilityContractError, match="unknown input"):
        validate_capability_input(spec, {"manifest_name": "x", "unsafe": True})


def test_side_effect_capability_defaults_to_approval_gate():
    raw = _spec(side_effects=True)
    raw.pop("approval_required")
    spec = validate_capability_spec("training_ops", raw)
    assert spec["approval_required"] is True
    with pytest.raises(CapabilityContractError, match="must require human approval"):
        validate_capability_spec("training_ops", _spec(side_effects=True, approval_required=False))


def test_capability_contract_rejects_unbounded_timeout_and_bad_namespace():
    with pytest.raises(CapabilityContractError, match="timeout_seconds"):
        validate_capability_spec("data_ingest", _spec(timeout_seconds=3600))
    with pytest.raises(CapabilityContractError, match="plugin id"):
        validate_capability_spec("Bad Plugin", _spec())
    with pytest.raises(CapabilityContractError, match="semantic version"):
        validate_capability_spec("data_ingest", _spec(capability_version="v1"))


def test_registry_does_not_load_code_without_explicit_worker_flag(monkeypatch):
    monkeypatch.delenv("HETEROFORGE_LOAD_ATOMIC_PLUGINS", raising=False)
    registry = AtomicCapabilityRegistry()
    assert registry.discover(load_code=True) == []


def test_plugin_execution_validates_output_contract_and_bounds():
    from app.agent_kernel.atomic_capabilities import RegisteredCapability

    class Plugin:
        def execute(self, capability_id, inputs, context):
            return {"accepted": "yes"}

    registry = AtomicCapabilityRegistry()
    spec = validate_capability_spec("data_ingest", _spec(
        output_schema={"type": "object", "properties": {"accepted": {"type": "boolean"}}, "required": ["accepted"], "additionalProperties": False}
    ))
    registry._capabilities[spec["id"]] = RegisteredCapability(spec=spec, plugin=Plugin(), entry_name="data_ingest")
    with pytest.raises(CapabilityContractError, match="must be boolean"):
        registry.execute(spec["id"], {"manifest_name": "dataset.json"}, {"session_id": 1, "run_id": 2})


def test_nested_object_and_array_contracts_are_validated():
    spec = validate_capability_spec("dataset_tools", _spec(input_schema={
        "type": "object",
        "properties": {"columns": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string", "maxLength": 20}}, "required": ["name"], "additionalProperties": False}, "maxItems": 4}},
        "required": ["columns"], "additionalProperties": False,
    }))
    assert validate_capability_input(spec, {"columns": [{"name": "tokens"}]})["columns"][0]["name"] == "tokens"
    with pytest.raises(CapabilityContractError, match="unknown .* field"):
        validate_capability_input(spec, {"columns": [{"name": "tokens", "sql": "DROP"}]})


def test_agent_kernel_exposes_only_loaded_read_only_plugin_capabilities(monkeypatch):
    from app.agent_kernel import atomic_capabilities as atomic_module
    from app.agent_kernel.atomic_capabilities import RegisteredCapability
    from app.agent_kernel.tools import build_registry

    class Plugin:
        def execute(self, capability_id, inputs, context):
            return {"accepted": True, "session": context["session_id"]}

    registry = AtomicCapabilityRegistry()
    readonly = validate_capability_spec("data_ingest", _spec(output_schema={
        "type": "object", "properties": {"accepted": {"type": "boolean"}, "session": {"type": "integer"}},
        "required": ["accepted", "session"], "additionalProperties": False,
    }))
    mutating_raw = _spec(id="write_dataset", side_effects=True)
    mutating_raw.pop("approval_required")
    mutating = validate_capability_spec("data_ingest", mutating_raw)
    registry._capabilities[readonly["id"]] = RegisteredCapability(readonly, Plugin(), "data_ingest")
    registry._capabilities[mutating["id"]] = RegisteredCapability(mutating, Plugin(), "data_ingest")
    monkeypatch.setattr(atomic_module, "get_atomic_capability_registry", lambda: registry)

    tools = build_registry(None, session_id=21, project_id=7, run_id=88)
    list_tool = tools.get("list_atomic_capabilities")
    assert list_tool is not None
    assert tools.get("match_atomic_capabilities") is not None
    compose_tool = tools.get("compose_model_factory_pipeline")
    assert compose_tool is not None
    composed = compose_tool.handler({"pipeline_id": "heterogeneous_migration", "task_type": "heterogeneous_migration",
                                     "hardware": {"vendor": "muxi"}}, None)
    assert composed["pipeline_id"] == "heterogeneous_migration"
    assert len(composed["nodes"]) >= 5
    catalog = list_tool.handler({}, None)
    assert {item["id"] for item in catalog["capabilities"]} == {readonly["id"], mutating["id"]}

    callable_tools = [tool for tool in tools.all() if tool.name.startswith("cap_")]
    assert len(callable_tools) == 1
    result = callable_tools[0].handler({"manifest_name": "dataset.json"}, None)
    assert result["status"] == "completed"
    assert result["result"] == {"accepted": True, "session": 21}
