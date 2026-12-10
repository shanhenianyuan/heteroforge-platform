"""Generate an Ed25519 key pair for Hardware Worker result attestations.

Run inside the backend image: python -m app.generate_worker_keys
Keep the private key only in the dedicated Hardware Worker Secret store.
The public key may be configured on the API service for verification.
"""
import base64
import hashlib
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption

private = Ed25519PrivateKey.generate()
private_raw = private.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
public_raw = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
print("# Keep PRIVATE key only in the dedicated Hardware Worker secret store")
print("HETEROFORGE_WORKER_ATTESTATION_PRIVATE_KEY_B64=" + base64.b64encode(private_raw).decode())
print("# Public key may be shared with the API for signature verification")
print("HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64=" + base64.b64encode(public_raw).decode())
print("# Key ID: " + hashlib.sha256(public_raw).hexdigest()[:16])
