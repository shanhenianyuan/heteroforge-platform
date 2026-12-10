"""Install and validate the DSH alpha.4 native TUI profile.

The TUI package is a thin terminal front end over the same DSH runtime and
$DSH_HOME used by the official DSH Web UI.  Always pass the exact DSH
lib/bin.js path: the TUI package's own dependency metadata may contain an older
DSH version, but it must never select that runtime implicitly.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

DSH_CLI_VERSION = "0.2.3-alpha.4"
TUI_PACKAGE = "@gblelis/dsh-tui"
TUI_VERSION = "0.2.2"
BRAND_PACKAGE = "hforge-dsh-web-brand"
BRAND_VERSION = "1.0.5"
IDENTITY_SECTION_NAME = "heteroforge:product-identity"
IDENTITY_SECTION_ORDER = 20000
TUI_PROFILE = "tui"
WEB_PROFILE = "web"


def _run(command: list[str], *, env: dict | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(command, env=env, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        detail = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
        raise subprocess.CalledProcessError(
            result.returncode, command, output=result.stdout, stderr=result.stderr or detail
        )
    return result


def install_tui_profile(node: str, tui_entry: Path, dsh_entry: Path, dsh_home: Path,
                        *, env: dict | None = None) -> None:
    """Install/repair the embedded DSH TUI bundle in the shared DSH_HOME."""
    if not Path(node).is_file():
        raise FileNotFoundError(f"Node.js executable not found: {node}")
    if not tui_entry.is_file():
        raise FileNotFoundError(f"DSH TUI launcher not found: {tui_entry}")
    if not dsh_entry.is_file():
        raise FileNotFoundError(f"Pinned DSH alpha.4 runtime not found: {dsh_entry}")
    dsh_home.mkdir(parents=True, exist_ok=True)
    command = [
        node, str(tui_entry), "install",
        "--dsh-bin", str(dsh_entry),
        "--home", str(dsh_home),
    ]
    _run(command, env=env)


def embedded_bundle_version(tui_entry: Path) -> str | None:
    """Read the embedded bundle version; it need not equal the launcher version."""
    manifest_path = tui_entry.parent.parent / "bundle" / "manifest.json"
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        version = value.get("version") if isinstance(value, dict) else None
        return version if isinstance(version, str) and version else None
    except (OSError, ValueError):
        return None


def tui_profile_installed(dsh_home: Path, bundle_version: str | None = None) -> bool:
    """Check the TUI bundle stamp and package manifest, not just the directory."""
    profile = dsh_home / "profiles" / TUI_PROFILE
    stamp_path = profile / ".dsh-tui" / "stamp.json"
    package_path = profile / "node_modules" / "@gblelis" / "dsh-tui-bundle" / "package.json"
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        package = json.loads(package_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    expected = bundle_version or stamp.get("version")
    return bool(
        expected
        and stamp.get("version") == expected
        and stamp.get("hash")
        and package.get("version") == expected
        and package.get("name") == "@gblelis/dsh-tui-bundle"
    )


def verify_tui_profile(node: str, tui_entry: Path, dsh_entry: Path, dsh_home: Path,
                       *, env: dict | None = None) -> None:
    """Run upstream dsh-tui doctor against the exact runtime and profile."""
    command = [
        node, str(tui_entry), "doctor", "--json",
        "--dsh-bin", str(dsh_entry), "--home", str(dsh_home),
    ]
    result = _run(command, env=env)
    try:
        payload = json.loads(result.stdout)
    except ValueError as exc:
        raise RuntimeError("dsh-tui doctor did not return valid JSON") from exc
    # The upstream doctor is intentionally schema-tolerant across patch
    # releases; any explicit failing row is fatal, and the profile bundle
    # stamp is independently checked below.
    if isinstance(payload, list):
        failures = [row for row in payload if isinstance(row, dict) and row.get("status") == "fail"]
        if failures:
            raise RuntimeError(f"DSH TUI doctor reported failures: {failures}")
    elif isinstance(payload, dict):
        if payload.get("ready") is False or payload.get("status") == "fail":
            raise RuntimeError(f"DSH TUI doctor reported not-ready: {payload}")
    expected_bundle = embedded_bundle_version(tui_entry)
    if not expected_bundle or not tui_profile_installed(dsh_home, expected_bundle):
        raise RuntimeError("DSH TUI profile bundle stamp/package is missing or mismatched with the embedded bundle")


def _web_profile_manifest(dsh_home: Path) -> tuple[Path, dict]:
    profile_dir = dsh_home / "profiles" / WEB_PROFILE
    manifest_path = profile_dir / "package.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return manifest_path, {}
    return manifest_path, manifest if isinstance(manifest, dict) else {}


def _web_identity_prompt_bundle_ready(package_dir: Path) -> bool:
    """Require a host-side system-prompt contributor, not only a visual client plugin."""
    try:
        host_source = (package_dir / "index.js").read_text(encoding="utf-8")
    except OSError:
        return False
    required = (
        "export const inject = ['systemPrompt']",
        "ctx.systemPrompt.section({",
        IDENTITY_SECTION_NAME,
        f"const HFORGE_IDENTITY_SECTION_ORDER = {IDENTITY_SECTION_ORDER}",
        "HETEROFORGE_WEB_IDENTITY_POLICY",
        "HeteroForge 智能模型工厂助手",
        "不是 DeepSeek Harness",
        "不得输出“我是运行在 DeepSeek Harness Web GUI 中的助手”",
    )
    return all(marker in host_source for marker in required)


def web_brand_bundle_installed(dsh_home: Path, source: Path | None = None) -> bool:
    """Require a real DSH Web profile bundle registration and complete package."""
    _, manifest = _web_profile_manifest(dsh_home)
    dsh_meta = manifest.get("dsh", {})
    profile_meta = dsh_meta.get("profile", {}) if isinstance(dsh_meta, dict) else {}
    bundles = profile_meta.get("bundles", []) if isinstance(profile_meta, dict) else []
    if not isinstance(bundles, list) or BRAND_PACKAGE not in bundles:
        return False
    package_dir = dsh_home / "profiles" / WEB_PROFILE / "node_modules" / BRAND_PACKAGE
    try:
        package = json.loads((package_dir / "package.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if package.get("name") != BRAND_PACKAGE or package.get("version") != BRAND_VERSION:
        return False
    plugin_meta = package.get("dsh", {})
    if not isinstance(plugin_meta, dict):
        return False
    bundle_meta = plugin_meta.get("bundle", {})
    client_meta = plugin_meta.get("client", {})
    if not (isinstance(bundle_meta, dict) and bundle_meta.get("patch") == "./cordis.patch.yml"):
        return False
    if not (isinstance(client_meta, dict) and client_meta.get("platform") == "web"):
        return False
    required_files = ("package.json", "README.md", "client.js", "index.js", "cordis.patch.yml", "icon.svg", "locale/zh.json", "locale/en.json")
    for relative in required_files:
        installed_file = package_dir / relative
        if not installed_file.is_file():
            return False
        if source is not None:
            source_file = source / relative
            try:
                if not source_file.is_file() or source_file.read_bytes() != installed_file.read_bytes():
                    return False
            except OSError:
                return False
    if not _web_identity_prompt_bundle_ready(package_dir):
        return False
    return True


def install_web_brand_bundle(node: str, dsh_entry: Path, dsh_home: Path, source: Path,
                             *, env: dict | None = None) -> None:
    """Install the HeteroForge branding package as a first-class DSH Web bundle.

    DSH composes external package patches only when the package is listed in
    dsh.profile.bundles. A root-level node_modules dependency or an arbitrary
    insert patch is not a substitute for this registration.
    """
    if not Path(node).is_file():
        raise FileNotFoundError(f"Node.js executable not found: {node}")
    if not dsh_entry.is_file():
        raise FileNotFoundError(f"Pinned DSH runtime not found: {dsh_entry}")
    if not (source / "package.json").is_file():
        raise FileNotFoundError(f"HeteroForge Web brand bundle not found: {source}")
    dsh_home.mkdir(parents=True, exist_ok=True)
    _, manifest = _web_profile_manifest(dsh_home)
    dsh_meta = manifest.get("dsh", {})
    profile_meta = dsh_meta.get("profile", {}) if isinstance(dsh_meta, dict) else {}
    bundles = profile_meta.get("bundles", []) if isinstance(profile_meta, dict) else []
    listed = isinstance(bundles, list) and BRAND_PACKAGE in bundles
    if web_brand_bundle_installed(dsh_home, source):
        return
    child_env = dict(env or {})
    child_env["DSH_HOME"] = str(dsh_home)
    if listed:
        _run([
            node, str(dsh_entry), "plugin", "--profile", WEB_PROFILE,
            "remove", BRAND_PACKAGE,
        ], env=child_env)
    _run([
        node, str(dsh_entry), "plugin", "--profile", WEB_PROFILE,
        "add", str(source.resolve()),
    ], env=child_env)
    if not web_brand_bundle_installed(dsh_home, source):
        raise RuntimeError(
            f"DSH plugin command returned without registering {BRAND_PACKAGE}@{BRAND_VERSION} "
            "in the Web profile bundle list and profile node_modules."
        )


def verify_web_profile(node: str, dsh_entry: Path, dsh_home: Path, patch_path: Path,
                       *, env: dict | None = None) -> None:
    """Validate the official bundled Web profile config without opening a port."""
    command = [
        node, str(dsh_entry), "--profile", WEB_PROFILE,
        "--patch", str(patch_path), "--dump-config",
    ]
    child_env = dict(env or {})
    child_env["DSH_HOME"] = str(dsh_home)
    result = _run(command, env=child_env)
    output = (result.stdout or "") + (result.stderr or "")
    # Do not treat a few branding keywords as proof that the active prompt is
    # correct. Require the resolved config dump to contain the actual product
    # identity policy, not merely the overlay's key names.
    required_markers = (
        "heteroforge-model-factory-mcp",
        "hforge-web-brand",
        BRAND_PACKAGE,
        "includeHarnessIdentity",
        "personaSuffix",
        "HeteroForge",
        "不得自称 DeepSeek Harness",
    )
    missing = [marker for marker in required_markers if marker not in output]
    try:
        overlay = patch_path.read_text(encoding="utf-8")
    except OSError:
        overlay = ""
    for marker in (
        "personaSuffix", "includeHarnessIdentity: false", "HeteroForge",
        "不得自称 DeepSeek Harness",
    ):
        if marker not in overlay:
            missing.append(f"overlay:{marker}")
    identity_disabled = bool(re.search(
        r"[\"']?includeHarnessIdentity[\"']?\s*[:=]\s*false\b", output, re.IGNORECASE
    ))
    if not identity_disabled:
        missing.append("includeHarnessIdentity=false")
    if not web_brand_bundle_installed(dsh_home):
        missing.append(f"registered Web profile bundle {BRAND_PACKAGE}@{BRAND_VERSION}")
    if missing:
        detail = ", ".join(missing)
        raise RuntimeError(
            "DSH Web profile composition is missing HeteroForge branding or the late-bound "
            "model-facing identity prompt: " + detail
        )
