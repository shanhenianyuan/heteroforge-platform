#!/usr/bin/env python3
"""Prepare a legacy Compose installation for a secure, non-destructive upgrade.

Missing API role tokens/audit salt are generated locally. Existing DB credentials
are preserved until a verified backup has been taken by upgrade.sh.
"""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"


def read_container_password() -> str:
    try:
        result = subprocess.run(
            ["docker", "inspect", "heteroforge-db", "--format", "{{range .Config.Env}}{{println .}}{{end}}"],
            check=True, capture_output=True, text=True, timeout=10,
        )
    except Exception as exc:
        raise RuntimeError("POSTGRES_PASSWORD is missing and no existing heteroforge-db container could be inspected") from exc
    for line in result.stdout.splitlines():
        if line.startswith("POSTGRES_PASSWORD="):
            value = line.split("=", 1)[1].strip()
            if value:
                return value
    raise RuntimeError("Existing heteroforge-db container does not expose POSTGRES_PASSWORD; provide it manually in .env")


def parse_lines(lines: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        item = line.strip()
        if item and not item.startswith("#") and "=" in item:
            key, value = item.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def main() -> int:
    if ENV_FILE.exists():
        lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    else:
        lines = ["# Recovered from the existing heteroforge-db container by prepare_upgrade.py"]
    values = parse_lines(lines)
    if not values.get("POSTGRES_PASSWORD"):
        values["POSTGRES_PASSWORD"] = read_container_password()

    generated: list[str] = []
    for role in ("ADMIN", "OPERATOR", "VIEWER"):
        key = f"HETEROFORGE_{role}_TOKEN"
        if len(values.get(key, "")) < 32 or any(x in values.get(key, "").lower() for x in ("replace", "change-me", "placeholder")):
            values[key] = secrets.token_hex(32)
            generated.append(key)
    if len(values.get("HETEROFORGE_AUDIT_HASH_SALT", "")) < 32:
        values["HETEROFORGE_AUDIT_HASH_SALT"] = secrets.token_hex(32)
        generated.append("HETEROFORGE_AUDIT_HASH_SALT")

    # Upgrade always enters the production security profile; API/Worker services
    # never perform schema changes in production.
    values["HETEROFORGE_ENV"] = "production"
    values["HETEROFORGE_AUTH_ENABLED"] = "true"
    values["HETEROFORGE_AUTO_MIGRATE"] = "false"
    role_tokens = [values[f"HETEROFORGE_{role}_TOKEN"] for role in ("ADMIN", "OPERATOR", "VIEWER")]
    if len(set(role_tokens)) != len(role_tokens):
        for role in ("ADMIN", "OPERATOR", "VIEWER"):
            values[f"HETEROFORGE_{role}_TOKEN"] = secrets.token_hex(32)
            generated.append(f"HETEROFORGE_{role}_TOKEN")

    defaults = {
        "HETEROFORGE_DATABASE_URL": "",
        "HETEROFORGE_API_RATE_LIMIT_RPM": "600",
        "HETEROFORGE_CORS_ORIGINS": "http://localhost:8080,tauri://localhost,http://tauri.localhost",
        "HETEROFORGE_FRONTEND_BIND": "127.0.0.1:8080",
        "HETEROFORGE_DOMAIN": "",
        "HETEROFORGE_LLM_PROVIDER": "openai_compatible",
        "HETEROFORGE_LLM_BASE_URL": "",
        "HETEROFORGE_LLM_MODEL": "",
        "HETEROFORGE_LLM_API_KEY": "",
        "HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS": "",
        "HETEROFORGE_TRUSTED_WORKFLOW_PLUGINS": "",
        "HETEROFORGE_TRUSTED_WORKFLOW_STEP_TYPES": "",
        "HETEROFORGE_AUTO_MIGRATE": "false",
    }
    for key, value in defaults.items():
        values.setdefault(key, value)
    domain = values.get("HETEROFORGE_DOMAIN", "").strip()
    if domain:
        origins = [x.strip() for x in values.get("HETEROFORGE_CORS_ORIGINS", "").split(",") if x.strip()]
        if f"https://{domain}" not in origins:
            origins.append(f"https://{domain}")
        values["HETEROFORGE_CORS_ORIGINS"] = ",".join(origins)

    # Keep user comments, but normalize keys and remove duplicate assignments so
    # Compose and python-dotenv cannot interpret conflicting last-wins values.
    output: list[str] = []
    seen: set[str] = set()
    for line in lines:
        item = line.strip()
        if not item or item.startswith("#") or "=" not in item:
            output.append(line)
            continue
        key = item.split("=", 1)[0].strip()
        if key in values and key not in seen:
            output.append(f"{key}={values[key]}")
            seen.add(key)
    for key, value in values.items():
        if key not in seen:
            output.append(f"{key}={value}")
    temp = ENV_FILE.with_suffix(".env.tmp")
    temp.write_text("\n".join(output) + "\n", encoding="utf-8")
    try:
        os.chmod(temp, 0o600)
    except OSError:
        pass
    temp.replace(ENV_FILE)
    try:
        os.chmod(ENV_FILE, 0o600)
    except OSError:
        pass
    print("Upgrade environment prepared. Existing PostgreSQL password has not been changed.")
    if generated:
        print("Generated missing security values in .env: " + ", ".join(generated))
    print("Protect .env; newly generated tokens are not printed to the console.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Upgrade preparation failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
