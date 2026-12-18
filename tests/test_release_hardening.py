from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


preflight = load_script("hf_preflight", ROOT / "scripts" / "production_preflight.py")
prepare = load_script("hf_prepare_upgrade", ROOT / "scripts" / "prepare_upgrade.py")
rotate = load_script("hf_rotate_password", ROOT / "scripts" / "rotate_postgres_password.py")


def env_text(**overrides):
    values = {
        "POSTGRES_PASSWORD": "p" * 64,
        "HETEROFORGE_ADMIN_TOKEN": "a" * 64,
        "HETEROFORGE_OPERATOR_TOKEN": "o" * 64,
        "HETEROFORGE_VIEWER_TOKEN": "v" * 64,
        "HETEROFORGE_AUDIT_HASH_SALT": "s" * 64,
        "HETEROFORGE_AUTH_ENABLED": "true",
        "HETEROFORGE_ENV": "production",
        "HETEROFORGE_AUTO_MIGRATE": "false",
        "HETEROFORGE_CORS_ORIGINS": "http://localhost:8080,https://hf.example.com",
        "HETEROFORGE_DOMAIN": "hf.example.com",
        "HETEROFORGE_FRONTEND_BIND": "127.0.0.1:8080",
        "HETEROFORGE_PLUGIN_TRUST_PUBLIC_KEYS": "{}",
    }
    values.update(overrides)
    return "\n".join(f"{key}={value}" for key, value in values.items()) + "\n"


def test_preflight_accepts_explicit_secure_production_configuration(tmp_path, capsys):
    path = tmp_path / ".env"
    path.write_text(env_text(), encoding="utf-8")
    preflight.ENV = path
    assert preflight.main() == 0
    assert "passed" in capsys.readouterr().out


def test_preflight_rejects_plain_http_public_origin_and_auto_migrate(tmp_path, capsys):
    path = tmp_path / ".env"
    path.write_text(env_text(HETEROFORGE_CORS_ORIGINS="http://hf.example.com"), encoding="utf-8")
    preflight.ENV = path
    assert preflight.main() == 2
    output = capsys.readouterr().err
    assert "HTTPS" in output
    path.write_text(env_text(HETEROFORGE_AUTO_MIGRATE="true"), encoding="utf-8")
    assert preflight.main() == 2
    assert "dedicated migrate service" in capsys.readouterr().err


def test_prepare_upgrade_preserves_existing_secrets_and_adds_missing_audit_salt(tmp_path, capsys):
    path = tmp_path / ".env"
    old_db = "d" * 64
    admin = "a" * 64
    operator = "o" * 64
    viewer = "v" * 64
    path.write_text(
        f"POSTGRES_PASSWORD={old_db}\nHETEROFORGE_ADMIN_TOKEN={admin}\n"
        f"HETEROFORGE_OPERATOR_TOKEN={operator}\nHETEROFORGE_VIEWER_TOKEN={viewer}\n"
        "HETEROFORGE_AUTO_MIGRATE=true\n",
        encoding="utf-8",
    )
    prepare.ENV_FILE = path
    assert prepare.main() == 0
    values = prepare.parse_lines(path.read_text().splitlines())
    assert values["POSTGRES_PASSWORD"] == old_db
    assert values["HETEROFORGE_ADMIN_TOKEN"] == admin
    assert values["HETEROFORGE_OPERATOR_TOKEN"] == operator
    assert values["HETEROFORGE_VIEWER_TOKEN"] == viewer
    assert len(values["HETEROFORGE_AUDIT_HASH_SALT"]) == 64
    assert values["HETEROFORGE_ENV"] == "production"
    assert values["HETEROFORGE_AUTH_ENABLED"] == "true"
    assert values["HETEROFORGE_AUTO_MIGRATE"] == "false"
    assert "HETEROFORGE_AUDIT_HASH_SALT" in capsys.readouterr().out
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


def test_prepare_upgrade_recovers_database_password_only_when_env_missing(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("# old install\n", encoding="utf-8")
    prepare.ENV_FILE = path
    monkeypatch.setattr(prepare, "read_container_password", lambda: "legacy-container-password")
    assert prepare.main() == 0
    values = prepare.parse_lines(path.read_text().splitlines())
    assert values["POSTGRES_PASSWORD"] == "legacy-container-password"


def test_password_rotation_is_noop_for_strong_existing_secret(tmp_path, monkeypatch, capsys):
    path = tmp_path / ".env"
    path.write_text(env_text(), encoding="utf-8")
    rotate.ENV_FILE = path
    assert rotate.main() == 0
    assert "no rotation needed" in capsys.readouterr().out


def test_migration_revision_is_versioned_and_checksums_its_plan():
    sys.path.insert(0, str(ROOT / "backend"))
    from app import db_migrations
    assert db_migrations.REVISION.endswith("0003-model-atom-engine-knowledge-graph")
    assert db_migrations.PREVIOUS_REVISION.endswith("0002-production-reconciliation-hardening")
    previous_expected = __import__("hashlib").sha256(
        (db_migrations.PREVIOUS_REVISION + "\n" + "\n".join(db_migrations.PREVIOUS_REVISION_PLAN)).encode("utf-8")
    ).hexdigest()
    assert db_migrations.PREVIOUS_REVISION_CHECKSUM == previous_expected
    assert db_migrations.REVISION != db_migrations.PREVIOUS_REVISION
    expected = __import__("hashlib").sha256(
        (db_migrations.REVISION + "\n" + "\n".join(db_migrations.MIGRATION_PLAN)).encode("utf-8")
    ).hexdigest()
    assert db_migrations.REVISION_CHECKSUM == expected


def test_production_frontend_csp_blocks_arbitrary_plain_http_origins():
    nginx = (ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    policy_line = next(line for line in nginx.splitlines() if "Content-Security-Policy" in line)
    assert "connect-src 'self'" in policy_line
    assert "https:" in policy_line and "wss:" in policy_line and "ws:" in policy_line
    assert "tauri:" in policy_line
    assert "http://127.0.0.1:*" in policy_line
    assert "http://localhost:*" in policy_line
    assert "connect-src 'self' http: https:" not in policy_line
