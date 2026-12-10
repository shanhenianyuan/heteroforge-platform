"""Protocol tests for the local DSH -> HeteroForge MCP bridge."""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

CLI_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1] / "cli"
if str(CLI_ROOT) not in sys.path:
    sys.path.insert(0, str(CLI_ROOT))

from hforge import mcp_proxy


def test_initialize_negotiates_only_supported_mcp_protocol():
    result = mcp_proxy._dispatch({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05"},
    })
    assert result["result"]["protocolVersion"] == "2024-11-05"
    assert result["result"]["serverInfo"]["name"] == "heteroforge-model-factory"


def test_tools_list_is_fetched_from_authenticated_hforge_api():
    expected = [{"name": "hforge_get_project_context", "inputSchema": {"type": "object"}}]
    with patch.object(mcp_proxy, "_http", return_value={"tools": expected}) as call:
        result = mcp_proxy._dispatch({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert result["result"]["tools"] == expected
    call.assert_called_once_with("GET", "/api/agent/mcp/tools")


def test_tool_call_forwards_project_context_and_returns_structured_mcp_result(monkeypatch):
    monkeypatch.setenv("HFORGE_PROJECT_ID", "73")
    value = {"name": "hforge_compose_model_factory_pipeline", "result": {
        "content": [{"type": "text", "text": "pipeline plan"}],
        "structuredContent": {"pipeline_id": "inference_optimization"}, "isError": False,
    }}
    with patch.object(mcp_proxy, "_http", return_value=value) as call:
        result = mcp_proxy._dispatch({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
            "name": "hforge_compose_model_factory_pipeline", "arguments": {"pipeline_id": "inference_optimization"},
        }})
    assert result["result"]["structuredContent"] == {"pipeline_id": "inference_optimization"}
    call.assert_called_once_with("POST", "/api/agent/mcp/tools/call", {
        "name": "hforge_compose_model_factory_pipeline",
        "arguments": {"pipeline_id": "inference_optimization"}, "project_id": 73,
    })


def test_tool_call_reports_api_error_as_mcp_tool_error():
    with patch.object(mcp_proxy, "_http", side_effect=RuntimeError("API unavailable")):
        result = mcp_proxy._dispatch({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
            "name": "hforge_get_project_context", "arguments": {},
        }})
    assert result["result"]["isError"] is True
    assert "API unavailable" in result["result"]["content"][0]["text"]


def test_notification_is_not_answered_and_unknown_request_uses_jsonrpc_error():
    assert mcp_proxy._dispatch({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    unknown = mcp_proxy._dispatch({"jsonrpc": "2.0", "id": 9, "method": "tools/unknown"})
    assert unknown["error"]["code"] == -32601


def test_stdio_protocol_reserves_stdout_for_jsonrpc(monkeypatch):
    incoming = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "",
    ])
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(mcp_proxy.sys, "stdin", io.StringIO(incoming))
    with redirect_stdout(stdout), redirect_stderr(stderr):
        assert mcp_proxy.main() == 0
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines == [{"jsonrpc": "2.0", "id": 1, "result": {}}]
    assert stderr.getvalue() == ""
