#!/usr/bin/env python3
"""Create the signed HeteroForge plugin manifest before building a wheel."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import tomllib
from pathlib import Path
from cryptography.hazmat.primitives import serialization


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plugin-dir", required=True, type=Path)
    parser.add_argument("--plugin-id", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--entry-point", required=True)
    parser.add_argument("--key-id", required=True)
    parser.add_argument("--private-key", required=True, type=Path)
    parser.add_argument("--include", action="append", required=True, help="Installed distribution-relative file; repeat per file")
    parser.add_argument("--manifest-path", default="heteroforge_plugin.json", help="Manifest path inside plugin distribution")
    parser.add_argument("--capabilities-file", required=True, type=Path, help="JSON file containing the signed capabilities array")
    args = parser.parse_args()
    root = args.plugin_dir.resolve()
    files = {}
    for relative in args.include:
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            parser.error(f"unsafe or missing plugin file: {relative}")
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    capabilities = json.loads(args.capabilities_file.read_text(encoding="utf-8"))
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = pyproject.get("project", {}).get("dependencies", [])
    if any("==" not in item for item in dependencies):
        parser.error("all plugin direct dependencies must use exact == pins before signing")
    manifest = {"schema_version": 1, "plugin_id": args.plugin_id, "version": args.version,
                "entry_point": args.entry_point, "api_version": "1", "capabilities": capabilities,
                "files": files, "dependencies": sorted(dependencies), "key_id": args.key_id}
    private_key = serialization.load_pem_private_key(args.private_key.read_bytes(), password=None)
    manifest["signature"] = base64.b64encode(private_key.sign(canonical(manifest))).decode("ascii")
    manifest_path = (root / args.manifest_path).resolve()
    if root not in manifest_path.parents:
        parser.error("manifest path must remain inside plugin directory")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Signed manifest written: {manifest_path}")


if __name__ == "__main__":
    main()
