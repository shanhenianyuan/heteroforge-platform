#!/usr/bin/env python3
"""Rotate weak legacy PostgreSQL role credentials after a successful backup."""
from __future__ import annotations

import os
import re
import secrets
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit, quote

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"


def parse_env(lines: list[str]) -> dict[str, str]:
    result = {}
    for line in lines:
        item = line.strip()
        if item and not item.startswith("#") and "=" in item:
            k, v = item.split("=", 1)
            result[k.strip()] = v.strip().strip('"').strip("'")
    return result


def main() -> int:
    if not ENV_FILE.is_file():
        raise RuntimeError(".env missing")
    lines = ENV_FILE.read_text(encoding="utf-8-sig").splitlines()
    values = parse_env(lines)
    old = values.get("POSTGRES_PASSWORD", "")
    if len(old) >= 32 and not re.search(r"replace|change-me|example|placeholder", old, re.I):
        print("PostgreSQL password already meets the minimum length; no rotation needed.")
        return 0
    backups = sorted((ROOT / "backups").glob("heteroforge-db-*.dump"))
    if not backups:
        raise RuntimeError("No PostgreSQL backup found; refusing to rotate credentials before backup")

    new = secrets.token_hex(32)
    database_url = values.get("HETEROFORGE_DATABASE_URL", "")
    new_url = database_url
    if database_url:
        parsed = urlsplit(database_url)
        username = parsed.username or ""
        host = parsed.hostname or ""
        if host != "postgres" or username != "heteroforge":
            raise RuntimeError("Custom HETEROFORGE_DATABASE_URL is not the Compose PostgreSQL role; rotate it manually")
        host_port = host + (f":{parsed.port}" if parsed.port else "")
        userinfo = f"{quote(username, safe='')}:{new}@"
        new_url = parsed._replace(netloc=userinfo + host_port).geturl()

    sql = f"ALTER ROLE heteroforge WITH PASSWORD '{new}';"
    subprocess.run(["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "heteroforge", "-d", "postgres", "-v", "ON_ERROR_STOP=1", "-c", sql], check=True, timeout=30)
    values["POSTGRES_PASSWORD"] = new
    if database_url:
        values["HETEROFORGE_DATABASE_URL"] = new_url
    updated: list[str] = []
    seen = set()
    for line in lines:
        item = line.strip()
        if item and not item.startswith("#") and "=" in item:
            key = item.split("=", 1)[0].strip()
            if key in values:
                if key not in seen:
                    updated.append(f"{key}={values[key]}")
                    seen.add(key)
                continue
        updated.append(line)
    for key in ("POSTGRES_PASSWORD", "HETEROFORGE_DATABASE_URL"):
        if key not in seen:
            updated.append(f"{key}={values[key]}")
    tmp = ENV_FILE.with_suffix(".env.tmp")
    tmp.write_text("\n".join(updated) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    tmp.replace(ENV_FILE)
    try:
        os.chmod(ENV_FILE, 0o600)
    except OSError:
        pass
    print("Legacy PostgreSQL role password rotated after backup. New value stored in .env.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PostgreSQL credential rotation failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
