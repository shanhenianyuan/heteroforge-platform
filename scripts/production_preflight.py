#!/usr/bin/env python3
"""Fail-closed validation for a single-tenant production Compose installation."""
from __future__ import annotations
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env"


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        raise RuntimeError(".env is missing; run scripts/install.sh")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def main() -> int:
    errors = []
    values = read_env(ENV)
    required = ["POSTGRES_PASSWORD", "HETEROFORGE_ADMIN_TOKEN", "HETEROFORGE_OPERATOR_TOKEN",
                "HETEROFORGE_VIEWER_TOKEN", "HETEROFORGE_AUDIT_HASH_SALT"]
    for key in required:
        value = values.get(key, "")
        if len(value) < 32 or re.search(r"replace|change-me|example|placeholder", value, re.I):
            errors.append(f"{key} must be a unique random value of at least 32 characters")
    secrets = [values.get(x, "") for x in required]
    nonempty = [x for x in secrets if x]
    if len(nonempty) != len(set(nonempty)):
        errors.append("database password, role tokens and audit salt must all be different")
    if values.get("HETEROFORGE_AUTH_ENABLED", "true").lower() not in {"true", "1", "yes", "on"}:
        errors.append("API authentication must remain enabled")
    if values.get("HETEROFORGE_ENV", "production").lower() != "production":
        errors.append("HETEROFORGE_ENV must be production for this installer")
    if values.get("HETEROFORGE_AUTO_MIGRATE", "false").lower() in {"true", "1", "yes", "on"}:
        errors.append("production schema migrations must run through the dedicated migrate service")
    origins = [x.strip() for x in values.get("HETEROFORGE_CORS_ORIGINS", "").split(",") if x.strip()]
    if not origins:
        errors.append("HETEROFORGE_CORS_ORIGINS must contain at least one explicit origin")
    if "*" in origins:
        errors.append("wildcard CORS origin is not allowed in production")
    for origin in origins:
        if origin.startswith("http://") and not any(host in origin for host in ("localhost", "127.0.0.1", "[::1]", "tauri.localhost")):
            errors.append(f"non-local CORS origin must use HTTPS: {origin}")
    domain = values.get("HETEROFORGE_DOMAIN", "").strip()
    if domain and not re.fullmatch(r"[A-Za-z0-9.-]+", domain):
        errors.append("HETEROFORGE_DOMAIN contains invalid characters")
    if domain and f"https://{domain}" not in origins:
        errors.append("HETEROFORGE_CORS_ORIGINS must include https://HETEROFORGE_DOMAIN")
    bind = values.get("HETEROFORGE_FRONTEND_BIND", "127.0.0.1:8080").strip()
    if bind.startswith(("0.0.0.0:", "[::]:")) and not domain:
        errors.append("public frontend bind requires HETEROFORGE_DOMAIN and HTTPS edge configuration")
    try:
        import json
        trust = json.loads(values.get("HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS", "") or "{}")
        if not isinstance(trust, dict):
            errors.append("HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS must be a JSON object")
    except json.JSONDecodeError:
        errors.append("HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS must be valid JSON")
    if errors:
        print("Production preflight failed:", file=sys.stderr)
        for error in errors:
            print(f" - {error}", file=sys.stderr)
        return 2
    try:
        mode = ENV.stat().st_mode & 0o777
        if mode & 0o077:
            print("Warning: .env permissions are broader than 0600; run chmod 600 .env", file=sys.stderr)
    except OSError:
        pass
    print("Production preflight passed (single-tenant bootstrap-token mode).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
