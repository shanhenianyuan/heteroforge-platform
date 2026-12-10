#!/usr/bin/env python3
"""Create a signed heteroforge_plugin.json manifest in a built plugin package root."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--plugin-id", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--key-id", required=True)
    ap.add_argument("--step-type", action="append", required=True, dest="step_types")
    args = ap.parse_args()
    encoded = os.getenv("HETEROFORGE_PLUGIN_SIGNING_PRIVATE_KEY_B64", "")
    if not encoded:
        raise SystemExit("HETEROFORGE_PLUGIN_SIGNING_PRIVATE_KEY_B64 is required; never put the key in source control")
    private = Ed25519PrivateKey.from_private_bytes(base64.b64decode(encoded, validate=True))
    root = args.root.resolve()
    if not root.is_dir(): raise SystemExit("--root must be a directory")
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "heteroforge_plugin.json" or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(root).as_posix()
        if relative.startswith("..") or path.is_symlink():
            raise SystemExit(f"unsafe plugin package path: {relative}")
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    if not files: raise SystemExit("plugin package contains no files to sign")
    if any(not x.startswith(args.plugin_id + ".") for x in args.step_types):
        raise SystemExit("all step types must be namespaced using '<plugin-id>.<action>'")
    manifest = {"schema_version": 1, "plugin_id": args.plugin_id, "version": args.version,
                "entry_point": args.plugin_id, "api_version": "1", "step_types": sorted(set(args.step_types)),
                "key_id": args.key_id, "files": files}
    manifest["signature"] = base64.b64encode(private.sign(canonical(manifest))).decode("ascii")
    target = root / "heteroforge_plugin.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Signed {target}; files={len(files)}; sha256={hashlib.sha256(target.read_bytes()).hexdigest()}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
