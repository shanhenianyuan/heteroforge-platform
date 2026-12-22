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
from hforge.main import API, ForgeUI, dsh_runtime_info, main, node_version_supported, shell_node_supported


class HForgeCliTests(unittest.TestCase):
    def _info(self, home: Path, node: str, dsh: str, tui: str | None = None, installed=True):
        return {
            "node": node, "node_version": "24.22.3", "node_ready": True,
            "dsh_entry": dsh, "dsh_version": "0.2.3-alpha.4", "dsh_ready": True,
            "dsh_home": str(home), "expected_dsh_version": "0.2.3-alpha.4",
            "brand_source": "/opt/hforge/plugins/hforge-dsh-web-brand",
            "brand_plugin_ready": True, "brand_plugin_version": "1.0.19", "expected_brand_plugin_version": "1.0.19",
        }

    def test_cli_uses_first_party_shell_and_official_web_profile_without_dsh_tui_dependency(self):
        project = (CLI_ROOT / "pyproject.toml").read_text()
        manifest = (Path(__file__).resolve().parents[1] / "scripts/install_cli.py").read_text()
        self.assertIn('hforge = "hforge.main:main"', project)
        self.assertIn('dependencies = []', project)
        self.assertIn('hforge = ["*.mjs"]', project)
        source = (CLI_ROOT / "hforge" / "main.py").read_text()
        shell = (CLI_ROOT / "hforge" / "tui.mjs").read_text()
        self.assertIn('Path(__file__).with_name("tui.mjs")', source)
        self.assertIn('"--profile", "web"', source)
        self.assertIn("HETEROFORGE", shell)
        self.assertIn("/api/agent/sessions", shell)
        self.assertIn("/api/agent/runs/", shell)
        self.assertNotIn("@gblelis/dsh-tui", manifest)
        self.assertNotIn("HFORGE_DSH_TUI_ENTRY", manifest)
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
        self.assertNotIn("HFORGE_DSH_TUI_ENTRY", launcher_text)
        self.assertTrue((home / "data/hforge/cli/hforge/tui.mjs").is_file())
        self.assertNotIn("cli/tui", launcher_text)
        env["PATH"] = str(launcher.parent) + os.pathsep + env.get("PATH", "")
        version = subprocess.run([str(launcher), "--version"], env=env, capture_output=True, text=True)
        self.assertEqual("hforge " + (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip(), version.stdout.strip())

    def test_native_shell_uses_shared_agent_server_without_dsh_tui_profile(self):
        home = Path(tempfile.mkdtemp())
        node, dsh = "/opt/node/bin/node", "/opt/dsh/node_modules/@deepseek-ai/dsh/lib/bin.js"
        info = self._info(home, node, dsh)
        ui = ForgeUI(API("https://forge.example", "token"), project_id=42)
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_NODE_BIN": node}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._node_version", return_value=(22, 16, 0)), \
             patch("hforge.main.subprocess.call", return_value=0) as call:
            self.assertEqual(0, ui.run())
        command = call.call_args.args[0]
        self.assertEqual(node, command[0])
        self.assertTrue(command[1].endswith("/hforge/tui.mjs"))
        self.assertEqual(["--url", "https://forge.example", "--project-id", "42"], command[2:])
        self.assertEqual("token", call.call_args.kwargs["env"].get("HFORGE_TOKEN"))
        self.assertNotIn("token", command)

    def test_native_shell_resume_uses_agent_server_resume_flag(self):
        home = Path(tempfile.mkdtemp())
        node, dsh = "/opt/node", "/opt/dsh/lib/bin.js"
        info = self._info(home, node, dsh)
        ui = ForgeUI(API("http://localhost:8080"))
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._node_version", return_value=(22, 16, 0)), \
             patch("hforge.main.subprocess.call", return_value=0) as call:
            self.assertEqual(0, ui.run(resume=True))
        self.assertEqual("--resume", call.call_args.args[0][-1])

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
            self.assertEqual(0, ui.run_web(host="127.0.0.1", port=3081, no_open=True, standalone=True))
        ensure_brand.assert_called_once()
        verify.assert_called_once()
        command = call.call_args.args[0]
        self.assertEqual(command, [node, dsh, "--profile", "web", "--patch", str(patch_file), "--host", "127.0.0.1", "--port", "3081", "--no-open"])
        env = call.call_args.kwargs["env"]
        self.assertEqual(str(home), env["DSH_HOME"])
        self.assertEqual("secret", env["HFORGE_TOKEN"])
        self.assertEqual("9", env["HFORGE_PROJECT_ID"])



    def test_integrated_web_uses_public_mount_and_host_trust_through_one_portal(self):
        home = Path(tempfile.mkdtemp())
        node, dsh = "/opt/node", "/opt/dsh/lib/bin.js"
        info = self._info(home, node, dsh)
        patch_file = home / "hforge.patch.yml"
        patch_file.write_text("overlay")
        ui = ForgeUI(API("http://localhost:8080"))

        class FakeProcess:
            stdout = []
            def wait(self): return 0
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file), "HFORGE_NODE_BIN": node}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._ensure_web_brand"), \
             patch("hforge.main.verify_web_profile"), \
             patch("hforge.main._default_web_host", return_value="127.0.0.1"), \
             patch("hforge.main.subprocess.Popen", return_value=FakeProcess()) as popen:
            self.assertEqual(0, ui.run_web(no_open=True, portal_url="https://forge.example"))
        command = popen.call_args.args[0]
        self.assertEqual(["--host", "127.0.0.1", "--port", "3080", "--no-open", "--public-url", "https://forge.example/dsh/", "--trusted-host", "forge.example"], command[-9:])
        self.assertEqual("https://forge.example/dsh/", ui._integrated_portal_url("https://forge.example")[0])
        self.assertEqual("forge.example", ui._integrated_portal_url("https://forge.example")[1])
        self.assertIn("hforge_view=agent_console", ui._portal_url_with_token("https://forge.example", "launch-token"))


    def test_default_web_host_prefers_docker_bridge_gateway_and_supports_explicit_override(self):
        from hforge.main import _default_web_host
        with patch.dict(os.environ, {"HFORGE_DSH_BIND_HOST": "127.0.0.1"}, clear=False):
            self.assertEqual("127.0.0.1", _default_web_host())
        with patch.dict(os.environ, {"HFORGE_DSH_BIND_HOST": "0.0.0.0"}, clear=False):
            with self.assertRaises(RuntimeError):
                _default_web_host()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HFORGE_DSH_BIND_HOST", None)
            with patch("hforge.main._docker_bridge_gateway", return_value="127.0.0.1"):
                self.assertEqual("127.0.0.1", _default_web_host())

    def test_integrated_portal_requires_origin_root_and_valid_authority(self):
        for value in ("https://forge.example/console", "https://forge.example:99999", "https://forge.example:abc"):
            with self.assertRaises(RuntimeError):
                ForgeUI._integrated_portal_url(value)
        self.assertEqual(("https://[::1]/dsh/", "[::1]"), ForgeUI._integrated_portal_url("https://[::1]/"))

    def test_integrated_mount_rejects_unsafe_portal_urls_and_wildcard_listener(self):
        for value in ("javascript:alert(1)", "https://user:pass@forge.example", "https://forge.example/?x=1", "https://forge.example/console/"):
            with self.assertRaises(RuntimeError):
                ForgeUI._integrated_portal_url(value)
        home = Path(tempfile.mkdtemp())
        info = self._info(home, "/opt/node", "/opt/dsh/lib/bin.js")
        patch_file = home / "hforge.patch.yml"; patch_file.write_text("overlay")
        ui = ForgeUI(API("http://localhost:8080"))
        err = io.StringIO()
        with patch("hforge.main.dsh_runtime_info", return_value=info), \
             patch.dict(os.environ, {"HFORGE_DSH_MCP_PATCH": str(patch_file)}), \
             patch.object(ui.api, "request", return_value={}), \
             patch("hforge.main._ensure_web_brand"), patch("hforge.main.verify_web_profile"), \
             patch("hforge.main.subprocess.Popen") as popen, redirect_stderr(err):
            self.assertEqual(2, ui.run_web(host="0.0.0.0", no_open=True))
        popen.assert_not_called()
        self.assertIn("wildcard", err.getvalue())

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
                 patch("hforge.main.subprocess.Popen") as call, redirect_stderr(err):
                self.assertEqual(2, ui.run_web(host=host, port=port))
            call.assert_not_called()
            self.assertIn(expected, err.getvalue())

    def test_node_version_constraints_are_strict(self):
        self.assertTrue(shell_node_supported((18, 0, 0)))
        self.assertTrue(shell_node_supported((22, 16, 0)))
        self.assertFalse(shell_node_supported((16, 20, 0)))
        self.assertTrue(node_version_supported((24, 22, 3)))
        self.assertTrue(node_version_supported((26, 13, 1)))
        self.assertFalse(node_version_supported((24, 9, 0)))
        self.assertFalse(node_version_supported((25, 0, 0)))

    def test_shell_does_not_install_or_launch_a_dsh_terminal_package(self):
        source = (CLI_ROOT / "hforge" / "main.py").read_text(encoding="utf-8")
        installer = (Path(__file__).resolve().parents[1] / "scripts/install_cli.py").read_text(encoding="utf-8")
        self.assertNotIn("install_tui_profile", source)
        self.assertNotIn("verify_tui_profile", source)
        self.assertNotIn("@gblelis/dsh-tui", installer)

    def test_runtime_info_requires_exact_registered_web_profile_bundle_and_assets(self):
        from hforge.dsh_profile import BRAND_PACKAGE, BRAND_VERSION
        import shutil
        root = Path(tempfile.mkdtemp())
        runtime = root / "dsh-runtime"
        dsh = runtime / "node_modules/@deepseek-ai/dsh/lib/bin.js"
        brand_source = root / "plugins" / BRAND_PACKAGE
        brand_installed = root / "home/profiles/web/node_modules" / BRAND_PACKAGE
        for path in (dsh,):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        (runtime / "node_modules/@deepseek-ai/dsh/package.json").write_text('{"version":"0.2.3-alpha.4"}')
        plugin_source = Path(__file__).resolve().parents[1] / "plugins/dsh-heteroforge-brand"
        shutil.copytree(plugin_source, brand_source)
        shutil.copytree(brand_source, brand_installed)
        profile = root / "home/profiles/web"
        profile.mkdir(parents=True, exist_ok=True)
        (profile / "package.json").write_text(json.dumps({"dsh": {"profile": {"bundles": [BRAND_PACKAGE]}}}))
        env = {
            "HFORGE_DSH_ENTRY": str(dsh),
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
        self.assertNotIn("tui_profile_installed", info)

    def test_main_accepts_web_command_and_rejects_legacy_session(self):
        import hforge.main as module
        ui = ForgeUI(API("http://localhost:8080"))
        with patch.object(module, "ForgeUI", return_value=ui), patch.object(ui, "run_web", return_value=0) as web:
            self.assertEqual(0, main(["web", "--no-open", "--port", "3090"]))
        web.assert_called_once_with(host=None, port=3090, no_open=True, portal_url="http://localhost:8080", standalone=False)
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
