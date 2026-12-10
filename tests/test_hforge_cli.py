import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stderr

CLI_ROOT = Path(__file__).resolve().parents[1] / "cli"
sys.path.insert(0, str(CLI_ROOT))
from hforge.main import API, ForgeUI, dsh_runtime_info, main, node_version_supported


class HForgeCliTests(unittest.TestCase):
    def _info(self, home: Path, node: str, dsh: str, tui: str, installed=True):
        return {
            "node": node, "node_version": "24.22.3", "node_ready": True,
            "dsh_entry": dsh, "dsh_version": "0.2.3-alpha.4", "dsh_ready": True,
            "tui_entry": tui, "tui_version": "0.2.2",
            "tui_profile": str(home / "profiles/tui"),
            "tui_profile_installed": installed, "dsh_home": str(home),
            "expected_dsh_version": "0.2.3-alpha.4", "expected_tui_version": "0.2.2",
            "brand_source": "/opt/hforge/plugins/hforge-dsh-web-brand",
            "brand_plugin_ready": True, "brand_plugin_version": "1.0.5", "expected_brand_plugin_version": "1.0.5",
        }

    def test_cli_uses_gblelis_dsh_tui_and_official_dsh_web_profile_not_opentui(self):
        project = (CLI_ROOT / "pyproject.toml").read_text()
        self.assertIn('hforge = "hforge.main:main"', project)
        self.assertIn('dependencies = []', project)
        self.assertFalse((CLI_ROOT / "tui").exists())
        source = (CLI_ROOT / "hforge" / "main.py").read_text()
        profile = (CLI_ROOT / "hforge" / "dsh_profile.py").read_text()
        self.assertIn('"--dsh-bin"', source)
        self.assertIn('"--profile", "web"', source)
        self.assertIn('TUI_PROFILE = "tui"', profile)
        self.assertIn("@gblelis/dsh-tui-bundle", profile)
        self.assertNotIn("opentui", source.lower())
        self.assertNotIn("solid-js", source.lower())
        self.assertIn("BRAND_PACKAGE", source)
        self.assertIn("brand_plugin_ready", source)

    def test_installer_creates_user_command_without_global_python_changes(self):
        home = Path(tempfile.mkdtemp())
        env = dict(os.environ, HOME=str(home), XDG_DATA_HOME=str(home / "data"))
        installer = Path(__file__).resolve().parents[1] / "scripts" / "install_cli.py"
        result = subprocess.run([sys.executable, str(installer), "--scope", "user", "--skip-deps"], env=env, capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)
        launcher = home / ".local/bin/hforge"
        self.assertTrue(launcher.exists())
        self.assertTrue((home / "data/hforge/cli/hforge/mcp_proxy.py").is_file())
        self.assertIn("OFFLINE MODE", result.stdout)
        launcher_text = launcher.read_text(encoding="utf-8")
        self.assertIn("HFORGE_DSH_HOME:-", launcher_text)
        self.assertIn("/hforge/dsh-home", launcher_text)
        self.assertIn("HFORGE_DSH_ENTRY", launcher_text)
        self.assertIn("HFORGE_DSH_TUI_ENTRY", launcher_text)
        self.assertNotIn("cli/tui", launcher_text)
        env["PATH"] = str(launcher.parent) + os.pathsep + env.get("PATH", "")
        version = subprocess.run([str(launcher), "--version"], env=env, capture_output=True, text=True)
        self.assertEqual("hforge 1.0.7", version.stdout.strip())

    def test_tui_launches_gblelis_frontend_with_explicit_alpha4_dsh_bin(self):
        home = Path(tempfile.mkdtemp())
        node, dsh, tui = "/opt/node/bin/node", "/opt/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js", "/opt/dsh/node_modules/@gblelis/dsh-tui/lib/bin.js"
        info = self._info(home, node, dsh, tui)
        patch_file = home / "hforge.patch.yml"
        patch_file.write_text("overlay")
        ui = ForgeUI(API("https://forge.example", "token"), project_id=42)
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file)}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._ensure_tui") as ensure, \
             patch("hforge.main.subprocess.call", return_value=0) as call:
            self.assertEqual(0, ui.run())
        ensure.assert_called_once()
        command = call.call_args.args[0]
        env = call.call_args.kwargs["env"]
        self.assertEqual(command, [node, tui, "--dsh-bin", dsh, "--home", str(home), "--", "--patch", str(patch_file)])
        self.assertEqual("https://forge.example", env["HFORGE_URL"])
        self.assertEqual("token", env["HFORGE_TOKEN"])
        self.assertEqual("42", env["HFORGE_PROJECT_ID"])

    def test_tui_continue_passes_native_continue_flag(self):
        home = Path(tempfile.mkdtemp())
        node, dsh, tui = "/opt/node", "/opt/dsh/lib/bin.js", "/opt/tui/lib/bin.js"
        info = self._info(home, node, dsh, tui)
        patch_file = home / "hforge.patch.yml"
        patch_file.write_text("overlay")
        ui = ForgeUI(API("http://localhost:8080"))
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file)}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._ensure_tui"), \
             patch("hforge.main.subprocess.call", return_value=0) as call:
            self.assertEqual(0, ui.run(resume=True))
        self.assertEqual("--continue", call.call_args.args[0][-1])

    def test_web_launches_official_dsh_web_profile_using_same_home_and_overlay(self):
        home = Path(tempfile.mkdtemp())
        node, dsh = "/opt/node/bin/node", "/opt/dsh/lib/bin.js"
        info = self._info(home, node, dsh, "/opt/tui/lib/bin.js")
        patch_file = home / "hforge.patch.yml"
        patch_file.write_text("overlay")
        ui = ForgeUI(API("http://forge.local:8080", "secret"), project_id=9)
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file)}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._ensure_web_brand") as ensure_brand, \
             patch("hforge.main.verify_web_profile") as verify, \
             patch("hforge.main.subprocess.call", return_value=0) as call:
            self.assertEqual(0, ui.run_web(host="127.0.0.1", port=3081, no_open=True))
        ensure_brand.assert_called_once()
        verify.assert_called_once()
        command = call.call_args.args[0]
        self.assertEqual(command, [node, dsh, "--profile", "web", "--patch", str(patch_file), "--host", "127.0.0.1", "--port", "3081", "--no-open"])
        env = call.call_args.kwargs["env"]
        self.assertEqual(str(home), env["DSH_HOME"])
        self.assertEqual("secret", env["HFORGE_TOKEN"])
        self.assertEqual("9", env["HFORGE_PROJECT_ID"])


    def test_web_refuses_to_launch_when_brand_bundle_cannot_be_repaired(self):
        home = Path(tempfile.mkdtemp())
        info = self._info(home, "/opt/node", "/opt/dsh/lib/bin.js", "/opt/tui/lib/bin.js")
        info["brand_plugin_ready"] = False
        patch_file = home / "hforge.patch.yml"
        patch_file.write_text("overlay")
        ui = ForgeUI(API("http://localhost:8080"))
        err = io.StringIO()
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file)}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._ensure_web_brand", side_effect=RuntimeError("brand profile bundle install failed")) as ensure_brand, \
             patch("hforge.main.subprocess.call") as call, redirect_stderr(err):
            self.assertEqual(2, ui.run_web())
        ensure_brand.assert_called_once()
        call.assert_not_called()
        self.assertIn("brand profile bundle install failed", err.getvalue())

    def test_web_refuses_wildcard_and_invalid_ports(self):
        home = Path(tempfile.mkdtemp())
        info = self._info(home, "/opt/node", "/opt/dsh/lib/bin.js", "/opt/tui/lib/bin.js")
        patch_file = home / "hforge.patch.yml"
        patch_file.write_text("overlay")
        ui = ForgeUI(API("http://localhost:8080"))
        for host, port, expected in [("0.0.0.0", 3080, "wildcard"), ("localhost", 3080, "concrete"), ("127.0.0.1", 70000, "between")]:
            err = io.StringIO()
            with patch("hforge.main.dsh_runtime_info", return_value=info), \
                 patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file)}), \
                 patch.object(ui.api, "request", return_value={}), \
                 patch("hforge.main._ensure_web_brand"), \
                 patch("hforge.main.verify_web_profile"), \
                 patch("hforge.main.subprocess.call") as call, redirect_stderr(err):
                self.assertEqual(2, ui.run_web(host=host, port=port))
            call.assert_not_called()
            self.assertIn(expected, err.getvalue())

    def test_node_version_constraints_are_strict(self):
        self.assertTrue(node_version_supported((24, 22, 3)))
        self.assertTrue(node_version_supported((26, 13, 1)))
        self.assertFalse(node_version_supported((24, 9, 0)))
        self.assertFalse(node_version_supported((25, 0, 0)))

    def test_failed_tui_profile_setup_does_not_fallback(self):
        home = Path(tempfile.mkdtemp())
        node, dsh, tui = "/opt/node", "/opt/dsh/lib/bin.js", "/opt/tui/lib/bin.js"
        info = self._info(home, node, dsh, tui, installed=False)
        patch_file = home / "hforge.patch.yml"
        patch_file.write_text("overlay")
        ui = ForgeUI(API("http://localhost:8080"))
        err = io.StringIO()
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file)}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main.install_tui_profile", side_effect=RuntimeError("broken profile")), \
             patch("hforge.main.subprocess.call") as call, redirect_stderr(err):
            self.assertEqual(2, ui.run())
        call.assert_not_called()
        self.assertIn("broken profile", err.getvalue())

    def test_runtime_info_requires_exact_registered_web_profile_bundle_and_assets(self):
        from hforge.dsh_profile import BRAND_PACKAGE, BRAND_VERSION
        import shutil
        root = Path(tempfile.mkdtemp())
        runtime = root / "dsh-runtime"
        dsh = runtime / "node_modules/@deepseek-ai/dsh/lib/bin.js"
        tui = runtime / "node_modules/@gblelis/dsh-tui/lib/bin.js"
        brand_source = root / "plugins" / BRAND_PACKAGE
        brand_installed = root / "home/profiles/web/node_modules" / BRAND_PACKAGE
        for path in (dsh, tui):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        (runtime / "node_modules/@deepseek-ai/dsh/package.json").write_text('{"version":"0.2.3-alpha.4"}')
        (runtime / "node_modules/@gblelis/dsh-tui/package.json").write_text('{"version":"0.2.2"}')
        plugin_source = Path(__file__).resolve().parents[1] / "plugins/dsh-heteroforge-brand"
        shutil.copytree(plugin_source, brand_source)
        shutil.copytree(brand_source, brand_installed)
        profile = root / "home/profiles/web"
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "package.json").write_text(json.dumps({"dsh": {"profile": {"bundles": [BRAND_PACKAGE]}}}))
        env = {
            "HFORGE_DSH_ENTRY": str(dsh),
            "HFORGE_DSH_TUI_ENTRY": str(tui),
            "HFORGE_DSH_HOME": str(root / "home"),
        }
        with patch.dict(os.environ, env, clear=False), patch("hforge.main._node_version", return_value=(24, 22, 3)):
            info = dsh_runtime_info()
        self.assertTrue(info["dsh_ready"])
        self.assertTrue(info["brand_plugin_ready"])
        self.assertEqual(BRAND_VERSION, info["brand_plugin_version"])
        self.assertEqual(str(brand_source), info["brand_source"])
        (brand_installed / "package.json").write_text('{"name":"hforge-dsh-web-brand","version":"0.9.0"}')
        with patch.dict(os.environ, env, clear=False), patch("hforge.main._node_version", return_value=(24, 22, 3)):
            info = dsh_runtime_info()
        self.assertFalse(info["brand_plugin_ready"])

    def test_runtime_info_rejects_unsupported_node(self):
        home = Path(tempfile.mkdtemp())
        with patch.dict(os.environ, {"HFORGE_DSH_BIN": "/definitely/missing/dsh"}, clear=False), \
             patch("hforge.main._node_version", return_value=(22, 16, 0)), \
             patch("shutil.which", side_effect=lambda name: None):
            info = dsh_runtime_info()
        self.assertFalse(info["node_ready"])
        self.assertFalse(info["dsh_ready"])
        self.assertFalse(info["tui_profile_installed"])

    def test_main_accepts_web_command_and_rejects_legacy_session(self):
        import hforge.main as module
        ui = ForgeUI(API("http://localhost:8080"))
        with patch.object(module, "ForgeUI", return_value=ui), patch.object(ui, "run_web", return_value=0) as web:
            self.assertEqual(0, main(["web", "--no-open", "--port", "3090"]))
        web.assert_called_once_with(host="127.0.0.1", port=3090, no_open=True)
        err = io.StringIO()
        with redirect_stderr(err):
            self.assertEqual(2, main(["--session", "5", "config"]))
        self.assertIn("Use --resume", err.getvalue())

    def test_system_launcher_resolves_dsh_home_for_invoking_user(self):
        installer = Path(__file__).resolve().parents[1] / "scripts" / "install_cli.py"
        source = installer.read_text(encoding="utf-8")
        self.assertIn('HFORGE_DSH_HOME:-${{XDG_DATA_HOME:-$HOME/.local/share}}/hforge/dsh-home', source)
        self.assertIn('export DSH_HOME="$HFORGE_DSH_HOME"', source)
        self.assertNotIn('export HFORGE_DSH_HOME="{dsh_home}"', source)

    def test_api_uses_bearer_token_and_json(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b'{"status":"ready"}'
        captured = {}
        def fake_open(req, timeout):
            captured["auth"] = req.get_header("Authorization")
            captured["method"] = req.get_method()
            captured["body"] = req.data
            return Response()
        with patch("urllib.request.urlopen", fake_open):
            result = API("http://localhost:8080", "secret").request("/api/health", "POST", {"x": 1})
        self.assertEqual({"status": "ready"}, result)
        self.assertEqual("Bearer secret", captured["auth"])
        self.assertEqual("POST", captured["method"])
        self.assertEqual({"x": 1}, json.loads(captured["body"]))

    def test_config_roundtrip_and_no_token_field(self):
        from hforge import main
        tmp = Path(tempfile.mkdtemp()) / "config.json"
        with patch.object(main, "CONFIG_DIR", tmp.parent), patch.object(main, "CONFIG_FILE", tmp):
            main.write_config({"url": "https://forge.example", "project_id": 7})
            self.assertEqual({"url": "https://forge.example", "project_id": 7}, main.read_config())
            self.assertNotIn("token", json.loads(tmp.read_text()))
            if os.name != "nt": self.assertEqual(0o600, tmp.stat().st_mode & 0o777)


if __name__ == "__main__":
    unittest.main()
