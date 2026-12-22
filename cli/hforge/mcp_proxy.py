"""Local MCP stdio bridge. All capability work stays on the authenticated HForge API."""
from __future__ import annotations

import json
from . import __version__
import os
import sys
import urllib.error
import urllib.request
from typing import Any

PROTOCOL_VERSIONS = ("2025-06-18", "2024-11-05")


def _http(method: str, path: str, body: dict | None = None) -> dict:
    base = os.environ.get("HFORGE_URL", "").rstrip("/")
    if not base:
        raise RuntimeError("HFORGE_URL is not configured for the DSH MCP bridge")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json", "User-Agent": f"hforge-dsh-mcp/{__version__}"}
    token = os.environ.get("HFORGE_TOKEN", "").strip()
    if token:
        headers["Authorization"] = "Bearer " + token
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            raw = response.read()
            value = json.loads(raw) if raw else {}
            return value if isinstance(value, dict) else {"value": value}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:1200]
        raise RuntimeError(f"HeteroForge API HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"HeteroForge API request failed: {exc}") from exc


def _dispatch(message: dict[str, Any]) -> dict[str, Any] | None:
    method = message.get("method")
    request_id = message.get("id")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    if method in {"notifications/initialized", "notifications/cancelled", "notifications/progress"}:
        return None
    if method == "initialize":
        requested = params.get("protocolVersion")
        selected = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {"jsonrpc": "2.0", "id": request_id, "result": {
            "protocolVersion": selected, "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "heteroforge-model-factory", "version": __version__},
        }}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    if method == "tools/list":
        value = _http("GET", "/api/agent/mcp/tools")
        return {"jsonrpc": "2.0", "id": request_id, "result": {"tools": value.get("tools", [])}}
    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        project_raw = os.environ.get("HFORGE_PROJECT_ID", "").strip()
        project_id = int(project_raw) if project_raw else None
        try:
            value = _http("POST", "/api/agent/mcp/tools/call", {
                "name": name, "arguments": args, "project_id": project_id,
            })
            return {"jsonrpc": "2.0", "id": request_id, "result": value.get("result", {
                "content": [{"type": "text", "text": json.dumps(value, ensure_ascii=False)}],
                "structuredContent": value, "isError": False,
            })}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": request_id, "result": {
                "content": [{"type": "text", "text": str(exc)}], "isError": True,
            }}
    if request_id is not None:
        return {"jsonrpc": "2.0", "id": request_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"}}
    return None


def main() -> int:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
            if not isinstance(message, dict):
                continue
            response = _dispatch(message)
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            print(f"HForge MCP bridge error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            try:
                request_id = json.loads(line).get("id")
            except Exception:
                request_id = None
            if request_id is not None:
                response = {"jsonrpc": "2.0", "id": request_id,
                            "error": {"code": -32603, "message": "HeteroForge MCP bridge error"}}
                sys.stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
