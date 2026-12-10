"""Tests for argv-only, opt-in compiler adapters; fake compilers never execute GPU code."""
from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from app.adapters.contracts import EvidenceContractError, validate_fingerprint
from app.adapters.registry import get_adapter, get_device_probe_adapter
from app.adapters.nvidia import NvidiaAdapter
from app.adapters.toolchain import (
    AscendBishengToolchainAdapter,
    MuxiMxccToolchainAdapter,
    NvidiaCudaToolchainAdapter,
)
from app.services.hardware_jobs import _hardware_execution_ready


class ToolchainAdapterTests(unittest.TestCase):
    def _fake_compiler(self, root: Path, name: str) -> Path:
        compiler = root / name
        compiler.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "if '--version' in sys.argv:\n"
            " print('fake-compiler 1.2.3'); raise SystemExit(0)\n"
            "args=sys.argv[1:]\n"
            "out=pathlib.Path(args[args.index('-o')+1])\n"
            "import os\n"
            "secret = any(any(m in k.upper() for m in ('KEY','TOKEN','SECRET','PASSWORD','CREDENTIAL','DATABASE','DSN','AUTH','PRIVATE','OTLP_HEADERS')) for k in os.environ)\n"
            "out.write_bytes(b'FAKE_OBJECT_ONLY_NOT_GPU_BINARY' + (b'_SECRET_LEAK' if secret else b'_CLEAN_ENV'))\n"
            "print('fake compile complete')\n",
            encoding="utf-8",
        )
        compiler.chmod(0o755)
        return compiler

    def test_muxi_compile_uses_fixed_argv_and_returns_hashed_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            compiler = self._fake_compiler(root, "mxcc-test")
            env = {
                "HETEROFORGE_MUXI_TOOLCHAIN_ENABLED": "true",
                "HETEROFORGE_MUXI_COMPILER": str(compiler),
                "HETEROFORGE_MUXI_RUNTIME_VERSION": "maca-runtime-test",
                "HETEROFORGE_MUXI_SDK_VERSION": "mx-sdk-test",
                "HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64": "private-signing-secret",
                "HETEROFORGE_LLM_API_KEY": "model-secret",
                "DATABASE_URL": "postgres://secret",
                "MACA_PATH": "/opt/maca",
            }
            source = "__global__ void add_kernel() {}"
            with patch.dict(os.environ, env, clear=False):
                adapter = MuxiMxccToolchainAdapter()
                self.assertTrue(adapter.manifest()["capabilities"]["kernel_compile"])
                output_dir = root / "job-output"
                result = adapter.compile_kernel({
                    "source_code": source,
                    "source_hash": hashlib.sha256(source.encode()).hexdigest(),
                    "output_dir": str(output_dir),
                    "job_id": 17,
                    "timeout_seconds": 10,
                    "hardware_record": {
                        "vendor": "沐曦", "device_sku": "MX-GPU-test",
                        "driver_version": "driver-test", "sdk_version": "mx-sdk-test",
                    },
                })
            self.assertTrue(result["is_real_execution"])
            self.assertEqual("fixed_argv_no_shell", result["command_profile"])
            self.assertEqual("fake-compiler 1.2.3", result["hardware_fingerprint"]["compiler_version"])
            artifact = output_dir / "kernel_object.o"
            self.assertTrue(artifact.exists())
            self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), result["artifact_hash"])
            self.assertTrue(artifact.read_bytes().endswith(b"_CLEAN_ENV"))
            self.assertFalse(artifact.read_bytes().endswith(b"_SECRET_LEAK"))
            self.assertEqual("沐曦", result["hardware_fingerprint"]["vendor"])

    def test_nvidia_architecture_validation_rejects_command_injection(self):
        adapter = NvidiaCudaToolchainAdapter()
        adapter.compiler = "/usr/bin/nvcc"
        with self.assertRaisesRegex(ValueError, "architecture"):
            adapter._compile_argv(Path("k.cu"), Path("k.o"), {"architecture": "sm_90; touch /tmp/pwn"})
        argv = adapter._compile_argv(Path("k.cu"), Path("k.o"), {"architecture": "sm_90"})
        self.assertEqual(["/usr/bin/nvcc", "-c", "k.cu", "-o", "k.o", "-arch=sm_90"], argv)

    def test_ascend_requires_explicit_target_architecture(self):
        adapter = AscendBishengToolchainAdapter()
        adapter.compiler = "/usr/bin/bisheng"
        with self.assertRaisesRegex(ValueError, "NPU architecture"):
            adapter._compile_argv(Path("k.asc"), Path("k.o"), {})
        argv = adapter._compile_argv(Path("k.asc"), Path("k.o"), {"npu_arch": "dav-2201"})
        self.assertIn("--npu-arch=dav-2201", argv)
        self.assertEqual("-dc", argv[1])
        self.assertNotIn("-O1", argv)
        self.assertEqual({"O0", "O2", "O3"}, adapter.allowed_optimizations)

    def test_ascend_rejects_optimization_level_not_documented_for_bisheng(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            compiler = self._fake_compiler(root, "bisheng-test")
            env = {
                "HETEROFORGE_ASCEND_TOOLCHAIN_ENABLED": "true",
                "HETEROFORGE_ASCEND_COMPILER": str(compiler),
                "HETEROFORGE_ASCEND_RUNTIME_VERSION": "cann-runtime-test",
                "HETEROFORGE_ASCEND_SDK_VERSION": "cann-test",
            }
            with patch.dict(os.environ, env, clear=False):
                adapter = AscendBishengToolchainAdapter()
                with self.assertRaisesRegex(ValueError, "not supported"):
                    adapter.compile_kernel({
                        "source_code": "__global__ void add() {}",
                        "optimization": "O1",
                        "npu_arch": "dav-2201",
                        "output_dir": str(root / "out"),
                        "hardware_record": {"vendor":"Ascend", "device_sku":"test", "driver_version":"driver", "sdk_version":"cann-test"},
                    })

    def test_toolchain_is_opt_in_and_does_not_claim_runtime_capabilities(self):
        with patch.dict(os.environ, {
            "HETEROFORGE_NVIDIA_TOOLCHAIN_ENABLED": "false",
            "HETEROFORGE_NVIDIA_COMPILER": "/not/a/real/nvcc",
        }, clear=False):
            manifest = NvidiaCudaToolchainAdapter().manifest()
        self.assertFalse(manifest["configured"])
        self.assertFalse(manifest["capabilities"]["kernel_compile"])
        self.assertFalse(manifest["capabilities"]["kernel_execute"])
        self.assertFalse(manifest["capabilities"]["profiler_capture"])

    def test_unknown_hardware_fingerprint_versions_are_rejected(self):
        with self.assertRaises(EvidenceContractError):
            validate_fingerprint({
                "vendor": "NVIDIA", "device_sku": "A100", "driver_version": "Unknown",
                "runtime_version": "cuda-12", "compiler_version": "nvcc-12",
                "sdk_version": "cuda-12", "framework_version": "not_applicable",
            })

    def test_nvidia_probe_adapter_is_scoped_to_real_device_probe_only(self):
        adapter = NvidiaAdapter()
        manifest = adapter.manifest()
        self.assertTrue(manifest["isolated_execution"])
        self.assertIn("device_probe", manifest["capabilities"])
        self.assertFalse(manifest["capabilities"]["kernel_execute"])

    def test_hardware_probe_alias_resolves_muxi_and_ascend(self):
        self.assertEqual("沐曦", get_device_probe_adapter("MetaX").vendor)
        self.assertEqual("Ascend", get_device_probe_adapter("Huawei Ascend").vendor)

    def test_vendor_aliases_select_correct_builtin_toolchain(self):
        with patch.dict(os.environ, {
            "HETEROFORGE_MUXI_TOOLCHAIN_ENABLED": "true",
            "HETEROFORGE_ASCEND_TOOLCHAIN_ENABLED": "true",
            "HETEROFORGE_MUXI_COMPILER": "mxcc",
            "HETEROFORGE_ASCEND_COMPILER": "bisheng",
        }, clear=False):
            self.assertIsInstance(get_adapter("MXMACA"), MuxiMxccToolchainAdapter)
            self.assertIsInstance(get_adapter("昇腾"), AscendBishengToolchainAdapter)

    def test_aliases_resolve_mx_maca_and_chinese_ascend_toolchains(self):
        with patch.dict(os.environ, {
            "HETEROFORGE_MUXI_TOOLCHAIN_ENABLED": "true",
            "HETEROFORGE_ASCEND_TOOLCHAIN_ENABLED": "true",
            "HETEROFORGE_MUXI_COMPILER": "mxcc",
            "HETEROFORGE_ASCEND_COMPILER": "bisheng",
        }, clear=False):
            self.assertIsInstance(get_adapter("MXMACA"), MuxiMxccToolchainAdapter)
            self.assertIsInstance(get_adapter("昇腾"), AscendBishengToolchainAdapter)

    def test_hardware_must_be_real_and_online_before_execution(self):
        class Hardware:
            is_demo = True
            status = "online"
        self.assertFalse(_hardware_execution_ready(Hardware())[0])
        Hardware.is_demo = False
        Hardware.status = "registered"
        self.assertFalse(_hardware_execution_ready(Hardware())[0])
        Hardware.status = "online"
        self.assertEqual((True, "ready"), _hardware_execution_ready(Hardware()))


if __name__ == "__main__":
    unittest.main()
