"""Starter template for a HeteroForge Atomic Capability plugin."""
from __future__ import annotations


class AtomicCapabilityPlugin:
    def manifest(self):
        return {"api_version": "1", "capabilities": ["inspect_manifest"]}

    def execute(self, capability_id: str, inputs: dict, context: dict):
        if capability_id != "inspect_manifest":
            raise ValueError("unsupported capability")
        # Replace this implementation with a real, bounded and evidence-producing
        # integration. Never claim hardware execution or benchmark results here.
        return {
            "accepted": True,
            "input_keys": sorted(inputs.keys()),
            "project_id": context.get("project_id"),
            "evidence_level": "plugin_contract_smoke_test_only",
        }


def create_plugin():
    return AtomicCapabilityPlugin()
