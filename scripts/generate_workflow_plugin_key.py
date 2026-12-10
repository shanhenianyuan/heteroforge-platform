#!/usr/bin/env python3
"""Generate an Ed25519 key pair for signing trusted HeteroForge workflow plugins."""
from __future__ import annotations
import base64
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

key = Ed25519PrivateKey.generate()
private = key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
public = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
print("PRIVATE_KEY_B64=" + base64.b64encode(private).decode())
print("PUBLIC_KEY_B64=" + base64.b64encode(public).decode())
print("Store PRIVATE_KEY_B64 offline/in CI secret storage; configure PUBLIC_KEY_B64 in HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS.")
