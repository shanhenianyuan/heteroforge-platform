# Trusted Evolution Controller — v1.0.12

Independent reference control plane, not a production-certified deployment. No domain-specific evaluator. Existing business services remain unchanged.

## Deployment
Use a separate OS identity, private directory and protected network. Set HETEROFORGE_TEC_DB to a local SQLite file and HETEROFORGE_TEC_TRUST_FILE to an administrator-owned JSON file. Run from repository root:

```
PYTHONPATH=backend uvicorn app.trusted_evolution.api:factory --factory --host 127.0.0.1 --port 8091
PYTHONPATH=backend python -m app.trusted_evolution.worker
```

Trust file maps actor IDs to {role, assets, key} where key is hex raw Ed25519 public key. Proposer entries additionally contain policy {required: [evidence kinds], max_ttl: seconds}; verifier entries contain kinds. Use separate keys and OS identities for administrator, proposer, verifier, observer, actuator. Protect configuration and DB from all candidate processes. No keys are generated or shipped by default. API reads are unauthenticated: do not expose outside a protected network. Use TLS/authenticated transport in deployment.

POST /events/{register,propose,evidence,observe,receipt,rollback} accepts {payload,signature}, signature is hex Ed25519 over sorted compact UTF-8 JSON (ensure_ascii=false, no NaN). Payload includes actor, role, asset, action, issued_at (Unix seconds), nonce (unique random string). See tests for complete working payloads. GET /state exposes pending commands and asset state; GET /audit verifies local ledger hash chain. Worker polls pending evidence. Actuator must implement durable fencing and idempotency externally, observer must independently measure actual asset digest. Receipt is rejected until matching observation. No actuator or observer for existing business assets is installed by this release. Client provides read-only integration port; existing Super Agent does not yet enforce it.

## Limits
SQLite serializes local writes; not distributed HA. No external signed ledger checkpoint, authenticated read endpoint, key rotation, durable external event bus, automatic quarantine/rollback, observation expiry, resource enforcement, or policy replay engine. Pending commands require external completion; no timeout recovery. Local ledger is tamper-evident only against partial edits, not privileged rewrite. Signed evidence authenticates origin, not truth. Contract policy is administrator-configured, not domain evaluation. Do not use as sole production security boundary. Existing business promotion paths are not intercepted. Tests use ephemeral keys and synthetic asset digests, not production assets.
