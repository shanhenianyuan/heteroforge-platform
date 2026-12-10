from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__
from .dsh_profile import (
    BRAND_PACKAGE,
    BRAND_VERSION,
    DSH_CLI_VERSION,
    TUI_VERSION,
    embedded_bundle_version,
    install_tui_profile,
    install_web_brand_bundle,
    web_brand_bundle_installed,
    tui_profile_installed,
    verify_tui_profile,
    verify_web_profile,
)

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_WEB_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 3080
CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "hforge"
CONFIG_FILE = CONFIG_DIR / "config.json"


def read_config() -> dict:
    try:
        value = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_config(config: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(config, indent=2), encoding="utf-8")
    try:
        CONFIG_FILE.chmod(0o600)
    except OSError:
        pass


class API:
    def __init__(self, base_url: str, token: str = ""):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def request(self, path: str, method: str = "GET", body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Accept": "application/json", "User-Agent": f"hforge/{__version__}"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as response:
                raw = response.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:1600]
            try:
                detail = json.loads(detail).get("detail", detail)
            except ValueError:
                pass
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Cannot reach {self.base_url}: {exc}") from exc


def node_version_supported(version: tuple[int, int, int] | None) -> bool:
    """Match DSH alpha.4's declared Node range: ^24.22.3 || >=26.13.1."""
    if not version:
        return False
    major, minor, patch = version
    if major == 24:
        return (minor, patch) >= (22, 3)
    if major >= 26:
        return (major, minor, patch) >= (26, 13, 1)
    return False


def _node_version(node: str | None = None) -> tuple[int, int, int] | None:
    node = node or os.environ.get("HFORGE_NODE_BIN") or shutil.which("node")
    if not node:
        return None
    try:
        output = subprocess.check_output([node, "--version"], text=True, stderr=subprocess.DEVNULL).strip()
        match = re.search(r"v?(\d+)\.(\d+)\.(\d+)", output)
        return tuple(map(int, match.groups())) if match else None
    except Exception:
        return None


def _package_version(package_json: Path) -> str | None:
    try:
        payload = json.loads(package_json.read_text(encoding="utf-8"))
        value = payload.get("version")
        return value if isinstance(value, str) else None
    except (OSError, ValueError):
        return None


def dsh_runtime_info() -> dict:
    node = os.environ.get("HFORGE_NODE_BIN") or shutil.which("node")
    version = _node_version(node)
    dsh_entry = Path(os.environ.get("HFORGE_DSH_ENTRY", "")) if os.environ.get("HFORGE_DSH_ENTRY") else None
    tui_entry = Path(os.environ.get("HFORGE_DSH_TUI_ENTRY", "")) if os.environ.get("HFORGE_DSH_TUI_ENTRY") else None
    # Compatibility with the previous launcher layout. It is informational;
    # alpha.4 launch still requires the exact package lib/bin.js entry.
    legacy_dsh = os.environ.get("HFORGE_DSH_BIN")
    if dsh_entry is None and legacy_dsh:
        candidate = Path(legacy_dsh)
        if candidate.name in {"dsh", "dsh.cmd"}:
            package_dir = candidate.parent.parent / "@deepseek-ai" / "dsh"
            dsh_entry = package_dir / "lib" / "bin.js"
    dsh_version = _package_version(dsh_entry.parent.parent / "package.json") if dsh_entry else None
    tui_version = _package_version(tui_entry.parent.parent / "package.json") if tui_entry else None
    runtime_root = next((parent.parent for parent in dsh_entry.parents if parent.name == "node_modules"), None) if dsh_entry else None
    default_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "hforge" / "dsh-home"
    dsh_home = Path(os.environ.get("HFORGE_DSH_HOME", default_data)).expanduser()
    # The branding package is a first-class Web Profile bundle. It must not be
    # installed into the DSH runtime root or loaded as a generic dependency.
    brand_source = runtime_root.parent / "plugins" / BRAND_PACKAGE if runtime_root else None
    brand_root = dsh_home / "profiles" / "web" / "node_modules" / BRAND_PACKAGE
    brand_package_json = brand_root / "package.json"
    brand_version = _package_version(brand_package_json)
    brand_plugin_ready = bool(brand_source and web_brand_bundle_installed(dsh_home, brand_source))
    profile = dsh_home / "profiles" / "tui"
    return {
        "node": node,
        "node_version": ".".join(map(str, version)) if version else None,
        "node_ready": node_version_supported(version),
        "dsh_entry": str(dsh_entry) if dsh_entry and dsh_entry.is_file() else None,
        "dsh_version": dsh_version,
        "dsh_ready": bool(dsh_entry and dsh_entry.is_file() and dsh_version == DSH_CLI_VERSION),
        "tui_entry": str(tui_entry) if tui_entry and tui_entry.is_file() else None,
        "tui_version": tui_version,
        "tui_bundle_version": embedded_bundle_version(tui_entry) if tui_entry and tui_entry.is_file() else None,
        "tui_profile": str(profile),
        "tui_profile_installed": tui_profile_installed(
            dsh_home, embedded_bundle_version(tui_entry) if tui_entry and tui_entry.is_file() else None
        ),
        "dsh_home": str(dsh_home),
        "expected_dsh_version": DSH_CLI_VERSION,
        "expected_tui_version": TUI_VERSION,
        "brand_package": BRAND_PACKAGE,
        "brand_source": str(brand_source) if brand_source else None,
        "brand_plugin_version": brand_version,
        "brand_plugin_ready": brand_plugin_ready,
        "expected_brand_plugin_version": BRAND_VERSION,
    }


def _prepare_environment(api: API, project_id: int | None) -> tuple[dict, Path]:
    env = os.environ.copy()
    env["HFORGE_URL"] = api.base_url
    env["HFORGE_PROJECT_ID"] = str(project_id or "")
    if api.token:
        env["HFORGE_TOKEN"] = api.token
    patch = os.environ.get("HFORGE_DSH_MCP_PATCH")
    if not patch or not Path(patch).is_file():
        raise RuntimeError("HeteroForge DSH MCP overlay is missing. Re-run scripts/install_cli.py.")
    return env, Path(patch)


def _ensure_tui(info: dict, env: dict) -> None:
    if not info["node_ready"]:
        raise RuntimeError(
            "DSH v0.2.3-alpha.4 requires Node.js ^24.22.3 or >=26.13.1; "
            f"detected {info['node_version'] or 'missing'}. Upgrade Node.js and rerun the HeteroForge installer."
        )
    if not info["dsh_ready"]:
        raise RuntimeError(
            f"Pinned DSH runtime {DSH_CLI_VERSION} is missing or mismatched. "
            "Re-run scripts/install_cli.py; HeteroForge will not silently use another DSH version."
        )
    if not info["tui_entry"] or info["tui_version"] != TUI_VERSION:
        raise RuntimeError(f"Pinned {TUI_VERSION} DSH TUI launcher is missing or mismatched; rerun the installer.")
    dsh_home = Path(info["dsh_home"])
    dsh_entry = Path(info["dsh_entry"])
    tui_entry = Path(info["tui_entry"])
    if not tui_profile_installed(dsh_home, info.get("tui_bundle_version")):
        print("Installing/repairing the DSH TUI profile in the shared DSH_HOME...")
        install_tui_profile(str(info["node"]), tui_entry, dsh_entry, dsh_home, env=env)
    verify_tui_profile(str(info["node"]), tui_entry, dsh_entry, dsh_home, env=env)


def _ensure_web_brand(info: dict, env: dict) -> None:
    """Reapply the standalone HeteroForge Web Profile bundle after upgrades."""
    if not info["node_ready"] or not info["dsh_ready"]:
        raise RuntimeError("A supported Node runtime and the pinned DSH CLI are required before installing the Web brand bundle.")
    source_value = info.get("brand_source")
    if not source_value:
        raise RuntimeError("HeteroForge branding bundle source is missing from the managed installation.")
    source = Path(source_value)
    if not source.is_dir():
        raise RuntimeError(f"HeteroForge branding bundle source is missing: {source}")
    dsh_home = Path(info["dsh_home"])
    if not web_brand_bundle_installed(dsh_home, source):
        print("Installing/updating the HeteroForge brand as a DSH Web Profile bundle...")
        install_web_brand_bundle(str(info["node"]), Path(info["dsh_entry"]), dsh_home, source, env=env)
    if not web_brand_bundle_installed(dsh_home, source):
        raise RuntimeError(f"HeteroForge Web brand bundle {BRAND_PACKAGE}@{BRAND_VERSION} is not active in the Web Profile.")
    info["brand_plugin_ready"] = True
    info["brand_plugin_version"] = BRAND_VERSION


class ForgeUI:
    """Launch DSH-native TUI/Web surfaces over the same DSH_HOME and MCP tools."""

    def __init__(self, api: API, project_id: int | None = None):
        self.api = api
        self.project_id = project_id

    def _ready(self) -> tuple[dict, dict, Path]:
        info = dsh_runtime_info()
        env, patch = _prepare_environment(self.api, self.project_id)
        env["DSH_HOME"] = info["dsh_home"]
        try:
            self.api.request("/api/health/ready")
        except Exception as exc:
            raise RuntimeError(f"HeteroForge Agent Server is unavailable: {exc}") from exc
        return info, env, patch

    def run(self, resume: bool = False) -> int:
        try:
            info, env, patch = self._ready()
            _ensure_tui(info, env)
            command = [
                str(info["node"]), str(info["tui_entry"]),
                "--dsh-bin", str(info["dsh_entry"]),
                "--home", str(info["dsh_home"]),
                "--", "--patch", str(patch),
            ]
            if resume:
                command.append("--continue")
            return subprocess.call(command, cwd=os.getcwd(), env=env)
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

    def run_web(self, *, host: str = DEFAULT_WEB_HOST, port: int = DEFAULT_WEB_PORT,
                no_open: bool = False) -> int:
        try:
            info, env, patch = self._ready()
            if not info["node_ready"]:
                raise RuntimeError(
                    "DSH Web UI requires Node.js ^24.22.3 or >=26.13.1; "
                    f"detected {info['node_version'] or 'missing'}."
                )
            if not info["dsh_ready"]:
                raise RuntimeError(f"Pinned DSH runtime {DSH_CLI_VERSION} is missing or mismatched; rerun the installer.")
            try:
                address = ipaddress.ip_address(host)
            except ValueError as exc:
                raise RuntimeError("--host must be one concrete IPv4 or IPv6 address, not a hostname or wildcard") from exc
            if address.is_unspecified:
                raise RuntimeError("DSH Web UI does not accept wildcard --host; bind a concrete IP address")
            if not 1 <= int(port) <= 65535:
                raise RuntimeError("--port must be between 1 and 65535")
            _ensure_web_brand(info, env)
            verify_web_profile(str(info["node"]), Path(info["dsh_entry"]),
                               Path(info["dsh_home"]), patch, env=env)
            command = [
                str(info["node"]), str(info["dsh_entry"]),
                "--profile", "web", "--patch", str(patch),
                "--host", str(address), "--port", str(port),
            ]
            if no_open:
                command.append("--no-open")
            print(f"Starting the official DSH Web UI on {address}:{port} using DSH {DSH_CLI_VERSION}...")
            return subprocess.call(command, cwd=os.getcwd(), env=env)
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(str(exc), file=sys.stderr)
            return 2


def doctor(api: API) -> int:
    try:
        health = api.request("/api/health/ready")
        version = api.request("/api/version")
        capabilities = api.request("/api/agent/capabilities")
        info = dsh_runtime_info()
        patch_path = os.environ.get("HFORGE_DSH_MCP_PATCH", "")
        patch = Path(patch_path) if patch_path else None
        patch_ready = bool(patch and patch.is_file())
        tui_ready = False
        tui_error = None
        web_ready = False
        web_error = None
        if info["dsh_ready"] and info["node_ready"] and patch_ready:
            env = os.environ.copy()
            env["DSH_HOME"] = info["dsh_home"]
            try:
                _ensure_tui(info, env)
                tui_ready = True
            except Exception as exc:
                tui_error = str(exc)
            try:
                _ensure_web_brand(info, env)
                verify_web_profile(info["node"], Path(info["dsh_entry"]),
                                   Path(info["dsh_home"]), patch, env=env)
                web_ready = True
            except Exception as exc:
                web_error = str(exc)
        report = {
            "health": health,
            "version": version,
            "agent_backend": capabilities.get("agent_backend", {}),
            "model_factory_mcp_tools": capabilities.get("mcp_tools", []),
            "dsh_runtime": info,
            "web_brand": {"ready": info.get("brand_plugin_ready", False), "version": info.get("brand_plugin_version"), "expected_version": BRAND_VERSION},
            "tui": {"ready": tui_ready, "profile": "tui", "error": tui_error},
            "web": {"ready": web_ready, "profile": "web", "port_default": DEFAULT_WEB_PORT, "error": web_error},
            "shared_dsh_home": info["dsh_home"],
            "mcp_overlay_ready": patch_ready,
            "model_factory_api_ready": bool(capabilities.get("mcp_tools")),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not (tui_ready and web_ready):
            print("DSH TUI/Web UI is NOT READY. Check the DSH runtime, TUI profile, Web bundle, and MCP overlay.", file=sys.stderr)
            return 2
        return 0
    except Exception as exc:
        print(f"Doctor failed: {exc}", file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hforge", description="HeteroForge — DeepSeek Harness Agent + Model Factory")
    parser.add_argument("--version", action="version", version=f"hforge {__version__}")
    parser.add_argument("--url", help="HeteroForge API base URL")
    parser.add_argument("--project-id", type=int, help="HeteroForge model-factory project context")
    parser.add_argument("--token", help="API token (prefer HFORGE_TOKEN environment variable)")
    parser.add_argument("--resume", action="store_true", help="Continue the latest DSH TUI session")
    parser.add_argument("--session", type=int, help="Legacy HeteroForge server session id; not a DSH local session id")
    parser.add_argument("--host", default=DEFAULT_WEB_HOST, help="DSH Web UI bind IP (concrete IPv4/IPv6 only)")
    parser.add_argument("--port", type=int, default=DEFAULT_WEB_PORT, help="DSH Web UI port (default: 3080)")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser automatically when starting DSH Web UI")
    parser.add_argument("command", nargs="?", choices=["shell", "doctor", "config", "web"])
    args = parser.parse_args(argv)
    if args.session is not None:
        print("--session refers to legacy Agent Server sessions and cannot be resumed by DSH TUI. Use --resume.", file=sys.stderr)
        return 2
    config = read_config()
    url = args.url or os.environ.get("HFORGE_URL") or config.get("url") or DEFAULT_URL
    project_id = args.project_id or config.get("project_id")
    if args.command == "config":
        info = dsh_runtime_info()
        print(f"Server: {url}\nProject: {project_id or 'not selected'}\nDSH: {info['dsh_version'] or 'not installed'}\nTUI: {info['tui_version'] or 'not installed'}\nDSH home: {info['dsh_home']}\nConfig: {CONFIG_FILE}")
        return 0
    token = args.token or os.environ.get("HFORGE_TOKEN", "")
    if not token and sys.stdin.isatty():
        token = getpass.getpass("HeteroForge API token (leave blank if authentication is disabled): ").strip()
    if args.url:
        config["url"] = url
    if args.project_id:
        config["project_id"] = args.project_id
    if args.url or args.project_id:
        write_config(config)
    api = API(url, token)
    if args.command == "doctor":
        return doctor(api)
    ui = ForgeUI(api, project_id)
    if args.command == "web":
        return ui.run_web(host=args.host, port=args.port, no_open=args.no_open)
    return ui.run(resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
