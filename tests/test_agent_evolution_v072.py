"""Focused safety and statistics tests for v0.7.2 evolution controls."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.agent_kernel.strategy import experiment_results
from app.services.hardware_jobs import _trusted, verify_worker_attestation
from app.adapters import registry


class _FakeQuery:
    def __init__(self, rows):
        self.rows = rows
    def filter_by(self, **kwargs):
        return self
    def all(self):
        return self.rows


class _FakeDB:
    def __init__(self, rows):
        self.rows = rows
    def query(self, _model):
        return _FakeQuery(self.rows)


class AgentEvolutionV072Tests(unittest.TestCase):
    def test_ab_results_require_twenty_feedbacks_per_arm_and_never_auto_promote(self):
        experiment = SimpleNamespace(id=7, name="kernel-ab", status="active", task_category="kernel_engineering", candidate_pct=50)
        few = [SimpleNamespace(variant="baseline", outcome_score=0.5, outcome_status="completed") for _ in range(3)]
        few += [SimpleNamespace(variant="candidate", outcome_score=0.9, outcome_status="completed") for _ in range(3)]
        result = experiment_results(_FakeDB(few), experiment)
        self.assertEqual("insufficient_sample", result["recommendation"])
        self.assertFalse(result["auto_promotion"])

        enough = [SimpleNamespace(variant="baseline", outcome_score=0.4, outcome_status="completed") for _ in range(20)]
        enough += [SimpleNamespace(variant="candidate", outcome_score=0.8, outcome_status="completed") for _ in range(20)]
        result = experiment_results(_FakeDB(enough), experiment)
        self.assertEqual("candidate_promising_review_required", result["recommendation"])
        self.assertGreater(result["candidate_minus_baseline_feedback_delta"], 0)
        self.assertEqual(20, result["variants"]["candidate"]["feedback_count"])
        self.assertFalse(result["auto_promotion"])

    def test_worker_attestation_requires_matching_ed25519_keypair(self):
        with patch.dict(os.environ, {"HETEROFORGE_ENABLE_VENDOR_EXECUTION": "true",
                                     "HETEROFORGE_HARDWARE_WORKER_ENABLED": "true",
                                     "HETEROFORGE_TRUSTED_ADAPTERS": "nvidia",
                                     "HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64": "bad",
                                     "HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64": "bad"}, clear=False):
            adapter = SimpleNamespace(manifest=lambda: {
                "vendor": "nvidia", "configured": True, "isolated_execution": True
            })
            ok, reason = _trusted(adapter)
            self.assertFalse(ok)
            self.assertIn("Ed25519", reason)

    def test_external_plugin_code_is_not_imported_without_entrypoint_allowlist(self):
        class FakeEntry:
            name = "untrusted-plugin"
            loaded = False
            def load(self):
                self.loaded = True
                return lambda: SimpleNamespace(vendor="nvidia", manifest=lambda: {}, probe=lambda: {})
        entry = FakeEntry()
        class FakeEntries:
            def select(self, group):
                return [entry] if group == "heteroforge.hardware_adapters" else []
        old_loaded = registry._PLUGINS_LOADED
        try:
            registry._PLUGINS_LOADED = False
            with patch("app.adapters.registry.entry_points", return_value=FakeEntries()), \
                 patch.dict(os.environ, {"HETEROFORGE_TRUSTED_ADAPTERS": "nvidia", "HETEROFORGE_LOAD_VENDOR_PLUGINS": "true"}):
                registry.load_plugins(force=True)
            self.assertFalse(entry.loaded)
        finally:
            registry._PLUGINS_LOADED = old_loaded

    def test_ed25519_attestation_verification_rejects_tampering(self):
        import base64
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption
        from app.services.hardware_jobs import _worker_attest
        private = Ed25519PrivateKey.generate()
        private_raw = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
        public_raw = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        private_b64 = base64.b64encode(private_raw).decode()
        public_b64 = base64.b64encode(public_raw).decode()
        job = SimpleNamespace(id=2, request_sha256="f" * 64, operation="benchmark_model", worker_id="hw-worker-1")
        result = {"hardware_fingerprint": {"vendor": "NVIDIA"}, "artifact_hash": "a" * 64}
        with patch.dict(os.environ, {"HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64": private_b64,
                                     "HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64": public_b64}, clear=False):
            signed = _worker_attest(result, job)
            self.assertTrue(verify_worker_attestation(signed["worker_attestation"], public_b64, evidence=signed))
            tampered = dict(signed)
            tampered["artifact_hash"] = "b" * 64
            self.assertFalse(verify_worker_attestation(tampered["worker_attestation"], public_b64, evidence=tampered))
            signed["worker_attestation"]["operation"] = "compile_kernel"
            self.assertFalse(verify_worker_attestation(signed["worker_attestation"], public_b64, evidence=signed))


if __name__ == "__main__":
    unittest.main()
