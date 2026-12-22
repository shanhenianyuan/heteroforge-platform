from __future__ import annotations

import argparse
import getpass
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import tempfile
import webbrowser
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__
from .dsh_profile import (
    BRAND_PACKAGE,
    BRAND_VERSION,
    DSH_CLI_VERSION,
    install_web_brand_bundle,
    web_brand_bundle_installed,
    verify_web_profile,
)

DEFAULT_URL = "http://127.0.0.1:8080"
DEFAULT_WEB_PORT = 3080


def _is_local_bind_address(candidate: str) -> bool:
    """Return True only when candidate is a concrete address this host can bind."""
    try:
        address = ipaddress.ip_address(candidate)
        if address.is_unspecified or address.is_multicast or address.is_link_local:
            return False
        family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.bind((str(address), 0))
        return True
    except (ValueError, OSError):
        return False


def _docker_bridge_gateway() -> str | None:
    """Read Docker's configured host-gateway target (normally bridge Gateway)."""
    docker = shutil.which("docker")
    if not docker:
        return None
    try:
        value = subprocess.check_output(
            [docker, "network", "inspect", "bridge", "--format", "{{(index .IPAM.Config 0).Gateway}}"],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).strip()
        ipaddress.ip_address(value)
        return value
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _default_web_host() -> str:
    """Pick a concrete local address reachable by the portal's Docker proxy.

    An explicit HFORGE_DSH_BIND_HOST always wins. On Linux, Docker's bridge
    gateway is preferred because docker-compose maps host.docker.internal to
    the host-gateway address. Otherwise resolve that host alias, then fall
    back to the primary routed interface. The fallback is reported by the
    launcher so operators can align the proxy target explicitly.
    """
    configured = os.environ.get("HFORGE_DSH_BIND_HOST", "").strip()
    if configured:
        if not _is_local_bind_address(configured):
            raise RuntimeError("HFORGE_DSH_BIND_HOST must be a concrete local interface IP that this host can bind")
        return str(ipaddress.ip_address(configured))

    # On Linux the compose host-gateway mapping normally uses the default
    # bridge gateway, which is a local address owned by the host.
    gateway = _docker_bridge_gateway()
    if gateway and _is_local_bind_address(gateway):
        return str(ipaddress.ip_address(gateway))

    # Some desktop Docker implementations resolve the host alias locally.
    try:
        for result in socket.getaddrinfo("host.docker.internal", None, type=socket.SOCK_STREAM):
            candidate = result[4][0].split("%", 1)[0]
            if _is_local_bind_address(candidate):
                return str(ipaddress.ip_address(candidate))
    except OSError:
        pass

    # Last-resort development fallback. On Docker deployments this may need
    # to be overridden with HFORGE_DSH_BIND_HOST / --host.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 80))
        candidate = sock.getsockname()[0]
        if candidate and _is_local_bind_address(candidate):
            return str(ipaddress.ip_address(candidate))
    except OSError:
        pass
    finally:
        sock.close()
    return "127.0.0.1"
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


def shell_node_supported(version: tuple[int, int, int] | None) -> bool:
    """The first-party Native Shell uses Node built-ins and supports Node 18+."""
    return bool(version and version[0] >= 18)


def node_version_supported(version: tuple[int, int, int] | None) -> bool:
    """Match the managed Agent Web runtime's Node range: ^24.22.3 || >=26.13.1."""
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
    """Return managed Agent Runtime and external Web-brand installation state.

    The product Shell is bundled with HeteroForge and intentionally does not
    inspect, install, or depend on any DSH terminal package/profile.
    """
    node = os.environ.get("HFORGE_NODE_BIN") or shutil.which("node")
    version = _node_version(node)
    dsh_entry = Path(os.environ.get("HFORGE_DSH_ENTRY", "")) if os.environ.get("HFORGE_DSH_ENTRY") else None
    legacy_dsh = os.environ.get("HFORGE_DSH_BIN")
    if dsh_entry is None and legacy_dsh:
        candidate = Path(legacy_dsh)
        if candidate.name in {"dsh", "dsh.cmd"}:
            package_dir = candidate.parent.parent / "@deepseek-ai" / "dsh"
            dsh_entry = package_dir / "lib" / "bin.js"
    dsh_version = _package_version(dsh_entry.parent.parent / "package.json") if dsh_entry else None
    runtime_root = next((parent.parent for parent in dsh_entry.parents if parent.name == "node_modules"), None) if dsh_entry else None
    default_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "hforge" / "dsh-home"
    dsh_home = Path(os.environ.get("HFORGE_DSH_HOME", default_data)).expanduser()
    brand_source = runtime_root.parent / "plugins" / BRAND_PACKAGE if runtime_root else None
    brand_root = dsh_home / "profiles" / "web" / "node_modules" / BRAND_PACKAGE
    brand_version = _package_version(brand_root / "package.json")
    brand_plugin_ready = bool(brand_source and web_brand_bundle_installed(dsh_home, brand_source))
    return {
        "node": node,
        "node_version": ".".join(map(str, version)) if version else None,
        "node_ready": node_version_supported(version),
        "dsh_entry": str(dsh_entry) if dsh_entry and dsh_entry.is_file() else None,
        "dsh_version": dsh_version,
        "dsh_ready": bool(dsh_entry and dsh_entry.is_file() and dsh_version == DSH_CLI_VERSION),
        "dsh_home": str(dsh_home),
        "expected_dsh_version": DSH_CLI_VERSION,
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


def managed_patch(patch: Path, env: dict) -> Path:
    """Append the deployment's explicit model route without serializing its key."""
    model = env.get("HETEROFORGE_LLM_MODEL", "").strip()
    base = env.get("HETEROFORGE_LLM_BASE_URL", "").strip()
    if not (model and base) or env.get("HETEROFORGE_LLM_PROVIDER","openai_compatible") != "openai_compatible":
        return patch
    url = urllib.parse.urlsplit(base)
    if not url.hostname or url.scheme not in ("http","https") or url.username or url.password or url.query or url.fragment:
        raise RuntimeError("Invalid model service URL")
    content = patch.read_text(encoding="utf-8").rstrip() + f"""
- id: llm-pi-ai
  name: '@deepseek-ai/dsh-llm-pi-ai'
  config:
    providers:
      hforge:
        apiKeyEnv: HETEROFORGE_LLM_API_KEY
        api: openai-completions
        baseURL: {json.dumps(base)}
        models:
          - id: {json.dumps(model)}
            name: {json.dumps(model)}
            contextWindow: {max(4096,int(env.get('HFORGE_WEB_CONTEXT_WINDOW','32000')))}
            maxTokens: {max(256,int(env.get('HFORGE_WEB_MAX_TOKENS','4096')))}
"""
    home=Path(env["DSH_HOME"])
    with tempfile.NamedTemporaryFile(dir=home,mode="w",encoding="utf-8",delete=False) as stream:
        stream.write(content)
    path=home/"hforge-web.patch.yml"
    os.replace(stream.name,path)
    return path


class ForgeUI:
    """Launch the native HeteroForge Shell and integrated Agent Console."""

    def __init__(self, api: API, project_id: int | None = None):
        self.api = api
        self.project_id = project_id

    def _ready(self) -> tuple[dict, dict, Path]:
        info = dsh_runtime_info()
        env, patch = _prepare_environment(self.api, self.project_id)
        env["DSH_HOME"] = info["dsh_home"]
        env["HFORGE_WORKSPACE_ROOT"] = str(Path(env.get("HFORGE_WORKSPACE_ROOT") or Path.home() / ".heteroforge" / "workspaces").expanduser().resolve())
        try:
            self.api.request("/api/health/ready")
        except Exception as exc:
            raise RuntimeError(f"HeteroForge Agent Server is unavailable: {exc}") from exc
        return info, env, patch

    def run(self, resume: bool = False) -> int:
        """Launch the first-party HeteroForge Shell over the shared Agent Server."""
        try:
            node = os.environ.get("HFORGE_NODE_BIN") or shutil.which("node")
            script = Path(__file__).with_name("tui.mjs")
            if not node or not script.is_file():
                raise RuntimeError("HeteroForge Shell runtime is missing. Re-run the HeteroForge installer.")
            version = _node_version(node)
            if not shell_node_supported(version):
                raise RuntimeError(f"HeteroForge Shell requires Node.js 18 or newer; detected {version or 'missing'}.")
            self.api.request("/api/health/ready")
            command = [str(node), str(script), "--url", self.api.base_url]
            child_env = os.environ.copy()
            if self.api.token:
                # Keep bearer credentials out of the process argument list.
                child_env["HFORGE_TOKEN"] = self.api.token
            if self.project_id:
                command.extend(["--project-id", str(self.project_id)])
            if resume:
                command.append("--resume")
            return subprocess.call(command, cwd=os.getcwd(), env=child_env)
        except KeyboardInterrupt:
            return 130
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(str(exc), file=sys.stderr)
            return 2

    @staticmethod
    def _integrated_portal_url(portal_url: str) -> tuple[str, str]:
        try:
            parsed = urllib.parse.urlsplit(portal_url.strip().rstrip("/"))
            # Accessing .port also validates malformed ports (e.g. :abc or >65535).
            _ = parsed.port
        except ValueError as exc:
            raise RuntimeError("--portal-url contains an invalid authority or port") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise RuntimeError("--portal-url must be a valid http(s) origin, without credentials, query or fragment")
        if parsed.query or parsed.fragment:
            raise RuntimeError("--portal-url must not contain a query string or fragment")
        if parsed.path not in {"", "/"}:
            raise RuntimeError("--portal-url must be an origin only; the integrated Agent Console is mounted at /dsh/")
        origin = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
        trusted_host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        return origin + "/dsh/", parsed.netloc

    @staticmethod
    def _portal_url_with_token(portal_url: str, token: str) -> str:
        parsed = urllib.parse.urlsplit(portal_url.rstrip("/"))
        query = urllib.parse.urlencode({"hforge_dsh_token": token, "hforge_view": "agent_console"})
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/") + "/", query, ""))

    def run_web(self, *, host: str | None = None, port: int = DEFAULT_WEB_PORT,
                no_open: bool = False, portal_url: str = "http://localhost:8080",
                standalone: bool = False, trusted_hosts=()) -> int:
        """Run the managed Agent Web runtime behind the HeteroForge same-origin /dsh/ proxy."""
        try:
            info, env, patch = self._ready()
            if not info["node_ready"]:
                raise RuntimeError("DSH Web UI requires Node.js ^24.22.3 or >=26.13.1; detected "
                                   f"{info['node_version'] or 'missing'}.")
            if not info["dsh_ready"]:
                raise RuntimeError(f"Pinned DSH runtime {DSH_CLI_VERSION} is missing or mismatched; rerun the installer.")
            bind_host = host or _default_web_host()
            try:
                address = ipaddress.ip_address(bind_host)
            except ValueError as exc:
                raise RuntimeError("--host must be a concrete IPv4/IPv6 address") from exc
            if address.is_unspecified:
                raise RuntimeError("Agent Web Runtime requires one concrete local interface IP; wildcard addresses are not supported.")
            if not _is_local_bind_address(str(address)):
                raise RuntimeError("--host must be an IP address assigned to a local interface and available for binding")
            if not 1 <= int(port) <= 65535:
                raise RuntimeError("--port must be between 1 and 65535")
            _ensure_web_brand(info, env)
            if env.get("HFORGE_MANAGED_WEB"):
                print("hf:profile", flush=True)
                patch=managed_patch(patch,env)
            verify_web_profile(str(info["node"]), Path(info["dsh_entry"]), Path(info["dsh_home"]), patch, env=env)
            command = [str(info["node"]), str(info["dsh_entry"]), "--profile", "web", "--patch", str(patch),
                       "--host", str(address), "--port", str(port), "--no-open"]
            public_url = None
            if not standalone:
                public_url, trusted_host = self._integrated_portal_url(portal_url)
                command.extend(["--public-url", public_url, "--trusted-host", trusted_host])
                if address.is_loopback:
                    print("Warning: loopback binding is reachable only by a local reverse proxy. "
                          "For Docker deployments set HFORGE_DSH_BIND_HOST to the host-gateway IP "
                          "or pass --host with an address reachable from the portal container.", file=sys.stderr)
            for authority in trusted_hosts:
                if not re.fullmatch(r"(?:[a-zA-Z0-9.-]+|\[[a-fA-F0-9:]+\])(?::[0-9]{1,5})?",authority):
                    raise RuntimeError("Invalid --trusted-host authority")
                command.extend(["--trusted-host",authority])
            if env.pop("HFORGE_MANAGED_WEB",None)=="1":
                print("hf:runtime",flush=True)
                os.execvpe(command[0],command,env)
            print(f"Starting HeteroForge Agent Console with managed runtime {DSH_CLI_VERSION}...")
            if standalone:
                print(f"Standalone compatibility mode: http://{address}:{port}/")
                return subprocess.call(command, cwd=os.getcwd(), env=env)
            print(f"Integrated mount: {public_url}  ·  Portal: {portal_url}")
            process = subprocess.Popen(command, cwd=os.getcwd(), env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
            launch_state = {"opened": False}
            def forward_logs():
                assert process.stdout is not None
                for line in process.stdout:
                    sys.stdout.write(line); sys.stdout.flush()
                    if launch_state["opened"] or no_open:
                        continue
                    for candidate in re.findall(r"https?://[^\s\"'<>]+", line):
                        try:
                            parsed_url = urllib.parse.urlsplit(candidate.rstrip(".,)"))
                            token = urllib.parse.parse_qs(parsed_url.query).get("token", [""])[0]
                            if token:
                                integrated = self._portal_url_with_token(portal_url, token)
                                print(f"\nHeteroForge portal URL: {integrated}", flush=True)
                                webbrowser.open(integrated)
                                launch_state["opened"] = True
                                break
                        except Exception:
                            continue
            pump = threading.Thread(target=forward_logs, name="hforge-dsh-web-log", daemon=True)
            pump.start()
            code = process.wait()
            pump.join(timeout=2)
            if not launch_state["opened"] and not no_open:
                print("Agent Web runtime did not emit a tokenized launch URL. Check DSH startup logs; the integrated portal remains at the configured URL.", file=sys.stderr)
            return code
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
        shell_version = _node_version(info.get("node"))
        tui_ready = bool(Path(__file__).with_name("tui.mjs").is_file() and shell_node_supported(shell_version))
        tui_error = None if tui_ready else "HeteroForge Shell bundle is missing or Node.js 18+ is unavailable"
        web_ready = False
        web_error = None
        if info["dsh_ready"] and info["node_ready"] and patch_ready:
            env = os.environ.copy()
            env["DSH_HOME"] = info["dsh_home"]
            env["HFORGE_WORKSPACE_ROOT"] = str(Path(env.get("HFORGE_WORKSPACE_ROOT") or Path.home() / ".heteroforge" / "workspaces").expanduser().resolve())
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
            "shell": {"ready": tui_ready, "runtime": "hforge-native", "shared_agent_server": True, "error": tui_error},
            "web": {"ready": web_ready, "profile": "web", "port_default": DEFAULT_WEB_PORT, "error": web_error},
            "shared_dsh_home": info["dsh_home"],
            "mcp_overlay_ready": patch_ready,
            "model_factory_api_ready": bool(capabilities.get("mcp_tools")),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not (tui_ready and web_ready):
            print("HeteroForge Shell or integrated Agent Console is NOT READY. Check the native Shell bundle, Web branding bundle, and MCP overlay.", file=sys.stderr)
            return 2
        return 0
    except Exception as exc:
        print(f"Doctor failed: {exc}", file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hforge", description="HeteroForge — Autonomous Heterogeneous Model Factory")
    parser.add_argument("--version", action="version", version=f"hforge {__version__}")
    parser.add_argument("--url", help="HeteroForge API base URL")
    parser.add_argument("--project-id", type=int, help="HeteroForge model-factory project context")
    parser.add_argument("--token", help="API token (prefer HFORGE_TOKEN environment variable)")
    parser.add_argument("--resume", action="store_true", help="Resume the latest HeteroForge Agent Server session")
    parser.add_argument("--session", type=int, help="Legacy HeteroForge server session id; not a DSH local session id")
    parser.add_argument("--host", default=None, help="Agent Console bind IP (default: detect a concrete host interface; wildcards are not supported)")
    parser.add_argument("--port", type=int, default=DEFAULT_WEB_PORT, help="Agent Console internal port (default: 3080)")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser automatically when starting the integrated Agent Console")
    parser.add_argument("--portal-url", default=os.environ.get("HFORGE_PORTAL_URL", "http://localhost:8080"), help="Public HeteroForge portal origin used for the /dsh/ mount")
    parser.add_argument("--trusted-host", action="append", help="Additional trusted Web authority, repeatable")
    parser.add_argument("--standalone", action="store_true", help="Run the DSH Web UI on its own origin (debug/compatibility only)")
    parser.add_argument("command", nargs="?", choices=["shell", "doctor", "config", "web"])
    args = parser.parse_args(argv)
    if args.session is not None:
        print("--session refers to a legacy local session identifier. Use --resume to continue the latest HeteroForge Agent Server session.", file=sys.stderr)
        return 2
    config = read_config()
    url = args.url or os.environ.get("HFORGE_URL") or config.get("url") or DEFAULT_URL
    project_id = args.project_id or config.get("project_id")
    if args.command == "config":
        info = dsh_runtime_info()
        print(f"Server: {url}\nProject: {project_id or 'not selected'}\nAgent Runtime: {info['dsh_version'] or 'not installed'}\nShell: HeteroForge native\nWeb Brand: {info['brand_plugin_version'] or 'not installed'}\nRuntime home: {info['dsh_home']}\nConfig: {CONFIG_FILE}")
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
        return ui.run_web(host=args.host, port=args.port, no_open=args.no_open, portal_url=args.portal_url, standalone=args.standalone, **({"trusted_hosts":args.trusted_host} if args.trusted_host else {}))
    return ui.run(resume=args.resume)


if __name__ == "__main__":
    raise SystemExit(main())
