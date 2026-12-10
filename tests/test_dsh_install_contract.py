"""Install-time contract tests for DSH alpha.4 TUI and official Web UI."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hforge_install_cli", ROOT / "scripts" / "install_cli.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)

from hforge.dsh_profile import BRAND_PACKAGE, BRAND_VERSION


def test_installer_pins_alpha4_runtime_and_compatible_tui():
    from hforge.dsh_profile import BRAND_PACKAGE, BRAND_VERSION, DSH_CLI_VERSION, TUI_PACKAGE, TUI_VERSION
    assert installer.DSH_CLI_VERSION == DSH_CLI_VERSION == "0.2.3-alpha.4"
    assert TUI_PACKAGE == "@gblelis/dsh-tui"
    assert installer.TUI_VERSION == TUI_VERSION == "0.2.2"
    assert BRAND_PACKAGE == "hforge-dsh-web-brand"
    assert BRAND_VERSION == "1.0.5"
    assert installer.PNPM_VERSION == "11.28.5"
    assert installer.NODE_MINIMUM == (24, 22, 3)
    assert installer.NODE_ALTERNATIVE_MINIMUM == (26, 13, 1)


def test_node_semver_matches_alpha4_engine_range():
    assert installer.node_supported((24, 22, 3))
    assert installer.node_supported((24, 25, 0))
    assert installer.node_supported((26, 13, 1))
    assert installer.node_supported((27, 0, 0))
    assert not installer.node_supported((24, 22, 2))
    assert not installer.node_supported((25, 0, 0))
    assert not installer.node_supported((26, 13, 0))
    assert not installer.node_supported(None)


def test_npm_runtime_manifest_overrides_tui_transitive_rc_to_alpha4(tmp_path):
    path = installer.write_npm_runtime_manifest(tmp_path / "dsh-runtime")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["dependencies"]["@deepseek-ai/dsh"] == "0.2.3-alpha.4"
    assert manifest["dependencies"]["@gblelis/dsh-tui"] == "0.2.2"
    assert BRAND_PACKAGE not in manifest["dependencies"]
    assert manifest["dependencies"]["pnpm"] == "11.28.5"
    assert manifest["overrides"]["@deepseek-ai/dsh"] == "$@deepseek-ai/dsh"
    assert path.read_text(encoding="utf-8") == json.dumps(manifest, indent=2) + "\n"
    assert installer.write_npm_runtime_manifest(path.parent) == path


def _write_brand_package(directory: Path, *, version: str = BRAND_VERSION) -> None:
    source = ROOT / "plugins" / "dsh-heteroforge-brand"
    shutil.copytree(source, directory, dirs_exist_ok=True)
    manifest_path = directory / "package.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = version
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_brand_bundle_installs_through_dsh_web_profile_and_not_runtime_root(tmp_path, monkeypatch):
    from hforge.dsh_profile import install_web_brand_bundle, web_brand_bundle_installed
    node = tmp_path / "node"
    dsh = tmp_path / "runtime/node_modules/@deepseek-ai/dsh/lib/bin.js"
    source = tmp_path / "managed/plugins" / BRAND_PACKAGE
    for path in (node, dsh):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    _write_brand_package(source)
    home = tmp_path / "dsh-home"
    profile = home / "profiles/web"
    profile.mkdir(parents=True)
    (profile / "package.json").write_text(json.dumps({"name": "dsh-profile-web", "dsh": {"profile": {"bundles": []}}}))
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[-2] == "add":
            manifest_path = profile / "package.json"
            manifest = json.loads(manifest_path.read_text())
            manifest.setdefault("dsh", {}).setdefault("profile", {})["bundles"] = [BRAND_PACKAGE]
            manifest_path.write_text(json.dumps(manifest))
            installed = profile / "node_modules" / BRAND_PACKAGE
            shutil.copytree(source, installed, dirs_exist_ok=True)
        return subprocess.CompletedProcess(command, 0, "ok", "")

    monkeypatch.setattr("hforge.dsh_profile.subprocess.run", fake_run)
    install_web_brand_bundle(str(node), dsh, home, source, env={"DSH_HOME": str(home)})
    assert web_brand_bundle_installed(home, source)
    assert commands == [[str(node), str(dsh), "plugin", "--profile", "web", "add", str(source.resolve())]]
    assert not (dsh.parent.parent.parent.parent / "node_modules" / BRAND_PACKAGE).exists()


def test_brand_bundle_upgrade_removes_and_readds_stale_profile_bundle(tmp_path, monkeypatch):
    from hforge.dsh_profile import install_web_brand_bundle, web_brand_bundle_installed
    node = tmp_path / "node"
    dsh = tmp_path / "runtime/node_modules/@deepseek-ai/dsh/lib/bin.js"
    source = tmp_path / "managed/plugins" / BRAND_PACKAGE
    for path in (node, dsh):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    _write_brand_package(source)
    home = tmp_path / "dsh-home"
    profile = home / "profiles/web"
    installed = profile / "node_modules" / BRAND_PACKAGE
    _write_brand_package(installed, version="1.0.2")
    profile.mkdir(parents=True, exist_ok=True)
    (profile / "package.json").write_text(json.dumps({"dsh": {"profile": {"bundles": [BRAND_PACKAGE]}}}))
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[-2] == "remove":
            manifest_path = profile / "package.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["dsh"]["profile"]["bundles"] = []
            manifest_path.write_text(json.dumps(manifest))
            shutil.rmtree(installed, ignore_errors=True)
        elif command[-2] == "add":
            manifest_path = profile / "package.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["dsh"]["profile"]["bundles"] = [BRAND_PACKAGE]
            manifest_path.write_text(json.dumps(manifest))
            shutil.copytree(source, installed)
        return subprocess.CompletedProcess(command, 0, "ok", "")

    monkeypatch.setattr("hforge.dsh_profile.subprocess.run", fake_run)
    install_web_brand_bundle(str(node), dsh, home, source)
    assert web_brand_bundle_installed(home, source)
    assert [command[-2] for command in commands] == ["remove", "add"]


def test_package_verification_rejects_wrong_runtime_version(tmp_path):
    root = tmp_path / "runtime"
    dsh = root / "node_modules/@deepseek-ai/dsh"
    tui = root / "node_modules/@gblelis/dsh-tui"
    (dsh / "lib").mkdir(parents=True)
    (tui / "lib").mkdir(parents=True)
    (dsh / "package.json").write_text('{"name":"@deepseek-ai/dsh","version":"0.2.3-alpha.4"}')
    (tui / "package.json").write_text('{"name":"@gblelis/dsh-tui","version":"0.2.2"}')
    (dsh / "lib/bin.js").write_text("")
    (tui / "lib/bin.js").write_text("")
    assert installer._verify_installed_packages(root) == (dsh / "lib/bin.js", tui / "lib/bin.js")
    (dsh / "package.json").write_text('{"name":"@deepseek-ai/dsh","version":"0.2.2-rc.5"}')
    try:
        installer._verify_installed_packages(root)
    except SystemExit as exc:
        assert "Expected DSH 0.2.3-alpha.4" in str(exc)
    else:
        raise AssertionError("installer accepted a non-alpha.4 runtime")


def test_generated_mcp_overlay_is_credential_free_and_system_readable(tmp_path):
    path = tmp_path / "hforge" / "mcp.patch.yml"
    installer.write_mcp_patch(path, Path("/opt/hforge/python"), Path("/opt/hforge/cli"), private=False)
    content = path.read_text(encoding="utf-8")
    assert "@deepseek-ai/dsh-mcp-client" in content
    assert "hforge-web-brand" not in content
    assert BRAND_PACKAGE not in content
    assert "includeHarnessIdentity: false" in content
    assert "personaSuffix" in content
    assert "personaPrefix" not in content
    assert "异构算力智能模型工厂" in content
    assert "serverName: heteroforge" in content
    assert "transport: stdio" in content
    assert "hforge.mcp_proxy" in content
    assert "process.env.HFORGE_TOKEN" in content
    assert "secret" not in content.lower()
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o644


def test_generated_user_mcp_overlay_is_private(tmp_path):
    path = tmp_path / "hforge" / "mcp.patch.yml"
    installer.write_mcp_patch(path, Path("/opt/hforge/python"), Path("/opt/hforge/cli"), private=True)
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600


def test_install_tui_profile_uses_exact_alpha4_runtime_and_shared_home(tmp_path, monkeypatch):
    from hforge.dsh_profile import install_tui_profile
    node = tmp_path / "node"
    dsh = tmp_path / "dsh/lib/bin.js"
    tui = tmp_path / "tui/lib/bin.js"
    for path in (node, dsh, tui):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        return subprocess.CompletedProcess(command, 0, "installed", "")

    monkeypatch.setattr("hforge.dsh_profile.subprocess.run", fake_run)
    home = tmp_path / "dsh-home"
    install_tui_profile(str(node), tui, dsh, home, env={"DSH_HOME": str(home)})
    assert captured["command"] == [
        str(node), str(tui), "install", "--dsh-bin", str(dsh), "--home", str(home)
    ]
    assert captured["env"]["DSH_HOME"] == str(home)
    assert home.is_dir()


def test_tui_profile_installed_requires_bundle_stamp_and_package(tmp_path):
    from hforge.dsh_profile import TUI_VERSION, tui_profile_installed
    profile = tmp_path / "profiles/tui"
    stamp = profile / ".dsh-tui/stamp.json"
    package = profile / "node_modules/@gblelis/dsh-tui-bundle/package.json"
    stamp.parent.mkdir(parents=True)
    package.parent.mkdir(parents=True)
    stamp.write_text(json.dumps({"version": TUI_VERSION, "hash": "deadbeef"}))
    package.write_text(json.dumps({"name": "@gblelis/dsh-tui-bundle", "version": TUI_VERSION}))
    assert tui_profile_installed(tmp_path, TUI_VERSION)
    assert not tui_profile_installed(tmp_path, "0.2.3")
    package.write_text(json.dumps({"name": "@gblelis/dsh-tui-bundle", "version": "0.2.1"}))
    assert not tui_profile_installed(tmp_path, TUI_VERSION)


def test_web_profile_validator_requires_profile_bundle_and_same_dsh_home(tmp_path, monkeypatch):
    from hforge.dsh_profile import verify_web_profile
    node = tmp_path / "node"
    dsh = tmp_path / "runtime/node_modules/@deepseek-ai/dsh/lib/bin.js"
    patch = tmp_path / "hforge.patch.yml"
    for path in (node, dsh):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    patch.write_text(
        "- id: system-prompt\n  config:\n    includeHarnessIdentity: false\n    personaSuffix: |\n      你的对外产品身份是 HeteroForge。不得自称 DeepSeek Harness\n"
        "- insert: heteroforge-model-factory-mcp\n",
        encoding="utf-8",
    )
    home = tmp_path / "shared-home"
    profile = home / "profiles/web"
    profile.mkdir(parents=True)
    (profile / "package.json").write_text(json.dumps({"dsh": {"profile": {"bundles": [BRAND_PACKAGE]}}}))
    brand = profile / "node_modules" / BRAND_PACKAGE
    _write_brand_package(brand)
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["env"] = kwargs["env"]
        output = (
            '{"heteroforge-model-factory-mcp":{},"hforge-web-brand":{},'
            '"hforge-dsh-web-brand":{},"includeHarnessIdentity":false,'
            '"personaSuffix":"你的对外产品身份是 HeteroForge。不得自称 DeepSeek Harness",'
            '"heroHeadlineZh":"面向异构算力的智能模型工厂",'
            '"sidebarName":"HeteroForge"}'
        )
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr("hforge.dsh_profile.subprocess.run", fake_run)
    verify_web_profile(str(node), dsh, home, patch)
    assert captured["command"] == [
        str(node), str(dsh), "--profile", "web", "--patch", str(patch), "--dump-config"
    ]
    assert captured["env"]["DSH_HOME"] == str(home)


def test_web_profile_validator_rejects_brand_package_not_registered_as_bundle(tmp_path, monkeypatch):
    from hforge.dsh_profile import verify_web_profile
    node = tmp_path / "node"
    dsh = tmp_path / "runtime/node_modules/@deepseek-ai/dsh/lib/bin.js"
    patch = tmp_path / "hforge.patch.yml"
    for path in (node, dsh):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    patch.write_text("- id: system-prompt\n  config:\n    includeHarnessIdentity: false\n    personaSuffix: |\n      你的对外产品身份是 HeteroForge。不得自称 DeepSeek Harness\n")
    home = tmp_path / "shared-home"
    profile = home / "profiles/web"
    profile.mkdir(parents=True)
    (profile / "package.json").write_text(json.dumps({"dsh": {"profile": {"bundles": []}}}))
    _write_brand_package(profile / "node_modules" / BRAND_PACKAGE)
    monkeypatch.setattr(
        "hforge.dsh_profile.subprocess.run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0,
            '{"hforge-web-brand":{},"hforge-dsh-web-brand":{},"includeHarnessIdentity":false,"personaSuffix":"HeteroForge，不得自称 DeepSeek Harness"}', ""),
    )
    try:
        verify_web_profile(str(node), dsh, home, patch)
    except RuntimeError as exc:
        assert "registered Web profile bundle" in str(exc)
    else:
        raise AssertionError("validator accepted an unregistered Web profile bundle")


def test_heteroforge_web_brand_plugin_uses_public_slots_theme_locale_and_no_vendor_patch():
    plugin = ROOT / "plugins" / "dsh-heteroforge-brand"
    package = json.loads((plugin / "package.json").read_text(encoding="utf-8"))
    client = (plugin / "client.js").read_text(encoding="utf-8")
    host = (plugin / "index.js").read_text(encoding="utf-8")
    assert package["name"] == BRAND_PACKAGE
    assert package["version"] == BRAND_VERSION
    assert package["dsh"]["client"]["platform"] == "web"
    assert "sidebar.brand.mark" in client
    assert "sidebar.brand.name" in client
    assert "conversation.hero.brand.mark" in client
    assert "overrideTokens" in client
    assert "addLanguage" in client and "register(CONVERSATION_NS" in client
    assert "MutationObserver" in client and "document.title" in client
    assert "__HFORGE_WEB_BRAND__" in host
    assert "export const inject = ['systemPrompt']" in host
    assert "ctx.systemPrompt.section({" in host
    assert "heteroforge:product-identity" in host
    assert "order: HFORGE_IDENTITY_SECTION_ORDER" in host
    assert "HETEROFORGE_WEB_IDENTITY_POLICY" in host
    assert "不是 DeepSeek Harness" in host
    assert "不得输出“我是运行在 DeepSeek Harness Web GUI 中的助手”" in host
    assert "DeepSeek Harness" not in client
    assert (plugin / "icon.svg").is_file()
    assert (plugin / "cordis.patch.yml").is_file()


def test_brand_plugin_js_sources_have_valid_syntax_when_node_is_available():
    node = __import__("shutil").which("node")
    if not node:
        return
    plugin = ROOT / "plugins" / "dsh-heteroforge-brand"
    for source in (plugin / "client.js", plugin / "index.js"):
        subprocess.run([node, "--check", str(source)], check=True, capture_output=True, text=True)


def test_host_brand_bundle_registers_late_heteroforge_system_prompt_when_node_is_available():
    node = shutil.which("node")
    if not node:
        return
    plugin = (ROOT / "plugins" / "dsh-heteroforge-brand" / "index.js").resolve().as_uri()
    script = f"""
import assert from 'node:assert/strict'
const mod = await import({json.dumps(plugin)})
assert.deepEqual(mod.inject, ['systemPrompt'])
const sections = []
const listeners = []
const ctx = {{
  systemPrompt: {{ section: (section) => sections.push(section) }},
  on: (event, handler) => listeners.push([event, handler]),
}}
mod.apply(ctx)
assert.equal(sections.length, 1)
assert.equal(sections[0].name, 'heteroforge:product-identity')
assert.equal(sections[0].order, 20000)
assert.ok(sections[0].order > 10100)
assert.ok(sections[0].order > 10200)
assert.match(sections[0].text, /HeteroForge 智能模型工厂助手/)
assert.match(sections[0].text, /不得输出/)
assert.match(sections[0].text, /不得输出“我是运行在 DeepSeek Harness Web GUI 中的助手”/)
assert.equal(listeners[0][0], 'webserver/index-inject')
"""
    subprocess.run([node, "--input-type=module", "-e", script], check=True, capture_output=True, text=True)
