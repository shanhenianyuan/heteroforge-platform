from pathlib import Path

APP = Path(__file__).parents[1] / "frontend" / "src" / "App.jsx"
CSS = Path(__file__).parents[1] / "frontend" / "src" / "styles.css"
API = Path(__file__).parents[1] / "frontend" / "src" / "api.js"


def source():
    return APP.read_text(encoding="utf-8")


def test_only_two_global_interaction_surfaces_are_exposed():
    text = source()
    assert 'aria-label="桌面交互"' in text
    assert 'aria-label="Agent Shell 终端"' in text
    assert 'hf-global-nav' in text
    assert "平台管控中心" in text
    # Control center is a Desktop mode, not a third global surface.
    assert "desktopMode==='control'" in text


def test_control_center_is_grouped_and_searchable():
    text = source()
    for group in ("指挥与运行", "模型工厂", "资源与资产", "智能体治理", "自动化与扩展"):
        assert group in text
    assert "controlQuery" in text
    assert "filteredGroups" in text
    assert "resourceVersion" not in text or "自定义链路" in text


def test_desktop_agent_is_goal_first_and_uses_existing_agent_runtime():
    text = source()
    assert "描述目标即可" in text
    assert "无需手动组织专家、上传流程或选择工具" in text
    assert "api.agentTurn(sessionId,text.trim())" in text
    assert "api.agentRun(activeRun.id)" in text
    assert "agent.activeRun" in text
    assert "pendingApprovals" in text
    # The default Agent workspace does not render project source upload controls.
    start = text.index("function AgentWorkspace(")
    end = text.index("export default function App()", start)
    agent_ui = text[start:end]
    assert "api.uploadSource" not in agent_ui
    assert "type=\"file\"" not in agent_ui


def test_terminal_is_an_agent_command_surface_not_an_unrestricted_host_shell():
    text = source()
    for command in ("/help", "/status", "/projects", "/project", "/runs", "/new", "/clear", "/desktop", "/control"):
        assert command in text
    assert "agent.send(raw)" in text
    assert "不会执行任意主机命令" in text
    assert "terminalHistory" in text
    assert "hf.terminalHistory" in text and "hf.terminalLines" in text
    assert "ArrowUp" in text and "ArrowDown" in text and "e.key==='Tab'" in text
    assert "Ctrl/⌘ J" in text
    assert "controlSearchRef" in text


def test_project_context_is_restored_and_locked_during_active_run():
    text = source()
    assert "hf.selectedProject" in text
    assert "disabled={agent.busy}" in text
    assert "disabled={agentBusy}" in text
    assert "onBusyChange={setAgentBusy}" in text
    assert "data.active_run?.user_message" in text


def test_frontend_has_responsive_and_accessible_workspace_shell():
    text = source()
    css = CSS.read_text(encoding="utf-8")
    assert "aria-label=\"桌面交互\"" in text
    assert "aria-label=\"Agent Shell 终端\"" in text
    for selector in (".hf-global-rail", ".hf-agent-frame", ".hf-control-layout", ".hf-terminal-window"):
        assert selector in css
    assert "@media(max-width:680px)" in css
    assert "prefers-reduced-motion" not in css or "animation" in css


def test_frontend_api_uses_session_scoped_token_and_agent_session_recovery():
    api = API.read_text(encoding="utf-8")
    assert "sessionStorage.setItem('hf.apiToken'" in api
    assert "agentSessions:" in api
    assert "agentSession:" in api
    assert "agentTurn:" in api
    assert "agentRun:" in api


def test_shared_frontend_helper_components_are_declared_once():
    import re

    text = source()
    for name in ("cx", "statusClass", "Status", "Metric", "Panel", "Empty", "Modal", "Button", "Field"):
        declarations = re.findall(rf"^function\s+{name}\s*\(", text, flags=re.MULTILINE)
        assert len(declarations) == 1, f"{name} must have exactly one top-level declaration"


def test_desktop_shell_and_embedded_agent_console_use_model_factory_api_surface():
    root = Path(__file__).parents[1]
    text = source()
    api = API.read_text(encoding="utf-8")
    cli = (root / "cli" / "hforge" / "main.py").read_text(encoding="utf-8")
    bridge = (root / "cli" / "hforge" / "mcp_proxy.py").read_text(encoding="utf-8")
    docs = (root / "docs-dsh-dual-ui-v1.0.2.md").read_text(encoding="utf-8")
    assert "agentSessionState:" in api
    assert "api.agentSessionState(id)" in text
    assert "factory_campaigns" in text and "code_changes" in text
    assert 'Path(__file__).with_name("tui.mjs")' in cli
    assert '"--profile", "web"' in cli
    assert '"--public-url"' in cli and '"--trusted-host"' in cli
    assert '"--patch", str(patch)' in cli
    assert '"/api/agent/mcp/tools"' in bridge
    assert '"/api/agent/mcp/tools/call"' in bridge
    assert "dsh-tui" in docs and "hforge_compose_model_factory_pipeline" in (root / "backend/app/agent_backends/mcp_server.py").read_text(encoding="utf-8")
    assert "hforge web" in docs and "0.2.3-alpha.4" in docs
    assert not (root / "cli" / "tui").exists()


def test_agent_kernel_has_run_linked_model_factory_campaign_tools():
    tools = (Path(__file__).parents[1] / "backend" / "app" / "agent_kernel" / "tools.py").read_text(encoding="utf-8")
    policy = (Path(__file__).parents[1] / "backend" / "app" / "agent_kernel" / "policy.py").read_text(encoding="utf-8")
    runtime = (Path(__file__).parents[1] / "backend" / "app" / "agent_kernel" / "runtime.py").read_text(encoding="utf-8")
    assert '"create_model_factory_campaign"' in tools
    assert '"get_model_factory_campaign"' in tools
    assert "created_by_run_id=run_id" in tools
    assert "create_model_factory_campaign" in policy
    assert "run_id=run_id" in runtime and "build_registry(db,session_id,session.project_id,run_id=run_id)" in runtime
