"""Build a safe, metadata-only model/source profile. Never loads model weights or imports source."""
from __future__ import annotations
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

WEIGHT_SUFFIXES = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"}
CONFIG_NAMES = {"config.json", "generation_config.json", "tokenizer_config.json"}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache"}


def _safe_json(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > 5 * 1024 * 1024:
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def build_source_profile(root: Path) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Return source manifest, model profile and deterministic source digest."""
    extensions: Counter[str] = Counter()
    file_names: list[str] = []
    python_files = 0
    custom_kernel_files = 0
    weight_files: list[dict[str, Any]] = []
    imports: Counter[str] = Counter()
    digest = hashlib.sha256()
    config: dict[str, Any] = {}
    config_file = None
    total_source_bytes = 0

    if not root.exists():
        return ({"file_count": 0, "extensions": {}, "files": []}, {"status": "source_missing"}, "")

    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        rel = path.relative_to(root).as_posix()
        suffix = path.suffix.lower() or "[no extension]"
        extensions[suffix] += 1
        if len(file_names) < 500:
            file_names.append(rel)
        if suffix == ".py":
            python_files += 1
            try:
                source = path.read_text(encoding="utf-8", errors="replace")[:2_000_000]
                total_source_bytes += len(source.encode("utf-8", errors="ignore"))
                try:
                    tree = ast.parse(source)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                imports[alias.name.split(".")[0]] += 1
                        elif isinstance(node, ast.ImportFrom) and node.module:
                            imports[node.module.split(".")[0]] += 1
                except SyntaxError:
                    pass
            except OSError:
                pass
        if suffix in {".cu", ".cuh", ".cc", ".cpp", ".h", ".hpp"}:
            custom_kernel_files += 1
        if suffix in WEIGHT_SUFFIXES:
            try:
                weight_files.append({"path": rel, "size_bytes": path.stat().st_size, "hash_included": False})
            except OSError:
                pass
        if path.name == "config.json" and config_file is None:
            candidate = _safe_json(path)
            if candidate:
                config = candidate
                config_file = rel
        # Hash source/config/build metadata, not large model weights.
        if suffix not in WEIGHT_SUFFIXES:
            try:
                digest.update(rel.encode("utf-8"))
                with path.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
            except OSError:
                continue

    selected_keys = (
        "model_type", "architectures", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "vocab_size", "max_position_embeddings",
        "torch_dtype", "tie_word_embeddings", "rope_scaling", "quantization_config", "moe_intermediate_size",
        "num_experts", "num_local_experts", "n_routed_experts", "first_k_dense_replace", "n_shared_experts"
    )
    architecture = {key: config[key] for key in selected_keys if key in config}
    model_profile = {
        "status": "parsed_config" if config else "config_not_found",
        "config_file": config_file,
        "architecture": architecture,
        "detected_frameworks": sorted(name for name in imports if name in {
            "torch", "transformers", "trl", "peft", "onnx", "tensorrt", "triton", "flash_attn",
            "xformers", "vllm", "sglang", "deepspeed", "accelerate"
        }),
        "import_roots_top": [{"name": name, "count": count} for name, count in imports.most_common(30)],
        "notes": [
            "模型画像来自配置文件和源码静态解析，不会导入 Python 模块或读取权重张量。",
            "模型参数量、实际算子执行图和运行时 Shape 需要通过受控加载/Profiling Worker 获取。"
        ]
    }
    manifest = {
        "file_count": sum(extensions.values()),
        "python_file_count": python_files,
        "native_source_file_count": custom_kernel_files,
        "source_bytes_scanned": total_source_bytes,
        "extensions": dict(extensions.most_common()),
        "files": file_names,
        "files_truncated": sum(extensions.values()) > len(file_names),
        "weight_files": weight_files,
        "weight_file_count": len(weight_files),
        "source_digest_excludes_weights": True
    }
    return manifest, model_profile, digest.hexdigest()
