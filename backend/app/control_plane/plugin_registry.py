from __future__ import annotations

import base64
import hashlib
import hmac
import importlib.metadata as metadata
import json
import os
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


class PluginTrustError(RuntimeError):
    pass


def _canonical(value: dict[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _trusted_keys() -> dict[str, bytes]:
    try:
        raw = json.loads(os.getenv("HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS", "{}"))
    except json.JSONDecodeError as exc:
        raise PluginTrustError("HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS must be valid JSON") from exc
    if not isinstance(raw, dict):
        raise PluginTrustError("plugin trust keys must be an object")
    result = {}
    for key_id, encoded in raw.items():
        try:
            result[str(key_id)] = base64.b64decode(str(encoded), validate=True)
        except Exception as exc:
            raise PluginTrustError(f"invalid public key encoding for {key_id}") from exc
    return result


def verify_distribution(entry: metadata.EntryPoint, *, require_dependency_manifest: bool = False) -> dict[str, Any]:
    """Verify signed plugin manifest and every declared package file before import."""
    dist = entry.dist
    if dist is None:
        raise PluginTrustError("entry point has no distribution metadata")
    manifest_file = next((f for f in (dist.files or []) if Path(str(f)).name == "heteroforge_plugin.json"), None)
    if manifest_file is None:
        raise PluginTrustError("signed heteroforge_plugin.json is missing")
    manifest_path = Path(dist.locate_file(manifest_file)).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PluginTrustError("plugin manifest cannot be read") from exc
    required = {"schema_version", "plugin_id", "version", "entry_point", "api_version", "files", "key_id", "signature"}
    if not isinstance(manifest, dict) or not required.issubset(manifest):
        raise PluginTrustError("plugin manifest is missing required fields")
    if manifest["schema_version"] != 1 or manifest["api_version"] != "1":
        raise PluginTrustError("unsupported plugin manifest/API schema version")
    if manifest["plugin_id"] != entry.name or manifest["entry_point"] != entry.name:
        raise PluginTrustError("plugin manifest identity does not match discovered entry point")
    if str(manifest["version"]) != str(dist.version):
        raise PluginTrustError("plugin distribution version does not match signed manifest")
    dependencies = manifest.get("dependencies")
    if require_dependency_manifest and dependencies is None:
        raise PluginTrustError("signed plugin dependency manifest is required")
    if dependencies is not None:
        if not isinstance(dependencies, list) or len(dependencies) > 100 or any(
            not isinstance(item, str) or not __import__("re").fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", item)
            for item in dependencies
        ):
            raise PluginTrustError("plugin dependencies must be an exact-version pinned list")
        installed_dependencies = sorted(dist.requires or [])
        if sorted(dependencies) != installed_dependencies:
            raise PluginTrustError("signed plugin dependencies do not match distribution metadata")
    files = manifest["files"]
    if not isinstance(files, dict) or not files or len(files) > 5000:
        raise PluginTrustError("plugin manifest files must contain 1..5000 entries")
    # Check package contents and prevent path traversal before importing any plugin code.
    dist_root = Path(dist.locate_file("")).resolve()
    total_bytes = 0
    for relative, expected in sorted(files.items()):
        rel = Path(str(relative))
        if rel.is_absolute() or ".." in rel.parts or len(str(relative)) > 300:
            raise PluginTrustError("plugin manifest contains an unsafe package path")
        path = Path(dist.locate_file(str(relative))).resolve()
        if dist_root not in path.parents or not path.is_file():
            raise PluginTrustError(f"declared plugin file is missing or outside distribution: {relative}")
        total_bytes += path.stat().st_size
        if total_bytes > 200 * 1024 * 1024:
            raise PluginTrustError("plugin package exceeds 200 MiB verification limit")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if not isinstance(expected, str) or not hmac.compare_digest(actual, expected.lower()):
            raise PluginTrustError(f"plugin file digest mismatch: {relative}")
    unsigned = {k: v for k, v in manifest.items() if k != "signature"}
    key = _trusted_keys().get(str(manifest["key_id"]))
    if not key:
        raise PluginTrustError(f"plugin signing key is not trusted: {manifest['key_id']}")
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(base64.b64decode(manifest["signature"], validate=True), _canonical(unsigned))
    except Exception as exc:
        raise PluginTrustError("plugin manifest signature is invalid") from exc
    return manifest


def discover_workflow_plugins() -> dict[str, Any]:
    allowed = {x.strip() for x in os.getenv("HETEROFORGE_TRUSTED_WORKFLOW_PLUGINS", "").split(",") if x.strip()}
    if not allowed:
        return {}
    discovered = metadata.entry_points()
    entries = discovered.select(group="heteroforge.workflow_actions") if hasattr(discovered, "select") else discovered.get("heteroforge.workflow_actions", [])
    plugins = {}
    for entry in entries:
        if entry.name not in allowed:
            continue
        manifest = verify_distribution(entry)
        factory = entry.load()
        plugin = factory() if callable(factory) else factory
        runtime_manifest = plugin.manifest()
        step_types = runtime_manifest.get("step_types", [])
        declared = manifest.get("step_types", [])
        if not isinstance(step_types, list) or not set(step_types).issubset(set(declared)):
            raise PluginTrustError(f"runtime plugin capabilities do not match signed manifest: {entry.name}")
        for step_type in step_types:
            if not str(step_type).startswith(entry.name + "."):
                raise PluginTrustError("plugin step type must be namespaced under plugin id")
            plugins[str(step_type)] = plugin
    return plugins
