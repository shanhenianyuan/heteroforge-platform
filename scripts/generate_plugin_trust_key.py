#!/usr/bin/env python3
"""Generate an Ed25519 signing key for HeteroForge plugin distribution manifests."""
from __future__ import annotations
import argparse
import base64
import os
from pathlib import Path
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-key", required=True, type=Path)
    args = parser.parse_args()
    if args.private_key.exists():
        parser.error("refusing to overwrite an existing private key")
    args.private_key.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    fd = os.open(args.private_key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(pem)
    public_raw = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    print(base64.b64encode(public_raw).decode("ascii"))
    print(f"Private key stored with owner-only permissions: {args.private_key}")


if __name__ == "__main__":
    main()
