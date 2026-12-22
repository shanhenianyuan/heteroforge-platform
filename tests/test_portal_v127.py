from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.portal import Console, load_key
from hforge.main import managed_patch

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1:7862"


def test_version_and_assets():
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/sync_version.py"), "--check"], check=True
    )
    import re

    dist = ROOT / "frontend/dist"
    resources = re.findall(
        r'(?:src|href)="(/assets/[^"]+)"', (dist / "index.html").read_text()
    )
    assert len(resources) >= 2 and all((dist / r[1:]).is_file() for r in resources)


def test_key_reuse_and_private_permissions(tmp_path):
    file = tmp_path / "private/key"
    key = load_key(file)
    assert len(key) > 32 and key == load_key(file)
    if os.name == "posix":
        assert file.stat().st_mode & 0o777 == 0o600
        file.chmod(0o644)
        with pytest.raises(RuntimeError):
            load_key(file)


def test_portal_gate_and_restart(tmp_path):
    key = load_key(tmp_path / "key")

    def client(secret):
        console = Console(ORIGIN, ORIGIN, 3080, secret)
        app = FastAPI()
        console.install(app, ROOT / "frontend/dist")
        return TestClient(app, base_url=ORIGIN), console

    c, console = client(key)
    assert c.get("/dsh/_ready").status_code == 503
    assert c.get("/dsh/api").status_code == 401
    assert c.get("/dsh/_ready", headers={"Host": "evil.example"}).status_code == 403
    assert (
        c.post(
            "/dsh/_login", content=key, headers={"origin": "https://other.example"}
        ).status_code
        == 403
    )
    assert (
        c.post("/dsh/_login", content=b"wrong", headers={"origin": ORIGIN}).status_code
        == 401
    )
    login = c.post("/dsh/_login", content=key, headers={"origin": ORIGIN})
    assert login.status_code == 200 and "HttpOnly" in login.headers["set-cookie"]
    assert key not in login.content
    cookie = login.cookies["hf_console"]
    c2, console = client(load_key(tmp_path / "key"))
    c2.cookies.set("hf_console", cookie)
    console.phase = "ready"
    console.cookie = "dsh-auth-private=private-secret"
    ready = c2.get("/dsh/_ready")
    assert ready.json()["authenticated"] and ready.json()["ready"]
    assert "private-secret" not in ready.text
    assert c2.get("/dsh/?token=x").status_code == 403
    assert (
        c2.get("/dsh/api", headers={"Origin": "http://other.example"}).status_code
        == 403
    )
    assert not Console(ORIGIN, ORIGIN, 3080, b"z" * 32).authorized(
        SimpleNamespace(cookies={"hf_console": cookie})
    )
    assert not console.authorized(
        SimpleNamespace(cookies={"hf_console": console.sign("1").decode()})
    )
    headers = console.headers(
        SimpleNamespace(
            headers={
                "Authorization": "Bearer abc",
                "Cookie": "hf_console=x",
                "X-Forwarded-For": "bad",
            }
        )
    )
    assert (
        headers["Cookie"] == console.cookie
        and "Authorization" not in headers
        and "X-Forwarded-For" not in headers
    )


def test_model_overlay_uses_secret_reference(tmp_path):
    p = tmp_path / "config.yml"
    p.write_text("- id: sample\n")
    env = {
        "DSH_HOME": str(tmp_path),
        "HETEROFORGE_LLM_MODEL": "local",
        "HETEROFORGE_LLM_BASE_URL": "http://127.0.0.1:9999/v1",
        "HETEROFORGE_LLM_API_KEY": "private-key",
    }
    output = managed_patch(p, env).read_text()
    assert (
        "apiKeyEnv: HETEROFORGE_LLM_API_KEY" in output and "private-key" not in output
    )
    assert p.read_text() == "- id: sample\n"
    assert managed_patch(p, {}) == p


def test_standalone_trusted_hosts_reach_node(tmp_path, monkeypatch):
    from hforge import main as cli

    info = dict(
        node_ready=True,
        dsh_ready=True,
        node="node",
        dsh_entry="web.js",
        dsh_home=str(tmp_path),
    )
    calls = []
    monkeypatch.setattr(
        cli.ForgeUI, "_ready", lambda self: (info, {}, tmp_path / "patch")
    )
    monkeypatch.setattr(cli, "_ensure_web_brand", lambda *args: None)
    monkeypatch.setattr(cli, "verify_web_profile", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli.subprocess, "call", lambda cmd, **kwargs: calls.append(cmd) or 0
    )
    assert (
        cli.main(
            [
                "web",
                "--host",
                "127.0.0.1",
                "--standalone",
                "--trusted-host",
                "forge.local:7862",
                "--trusted-host",
                "forge.internal",
            ]
        )
        == 0
    )
    assert calls[0][-4:] == [
        "--trusted-host",
        "forge.local:7862",
        "--trusted-host",
        "forge.internal",
    ]
