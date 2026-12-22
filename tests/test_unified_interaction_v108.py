from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

def test_nginx_mounts_agent_console_on_same_origin_and_preserves_websocket():
    config = (ROOT / "frontend/nginx.conf").read_text(encoding="utf-8")
    assert "location = /dsh" in config
    assert "location ^~ /dsh/" in config
    assert "proxy_pass http://host.docker.internal:3080/;" in config
    assert "proxy_set_header Upgrade $http_upgrade;" in config
    assert "proxy_set_header Connection $connection_upgrade;" in config
    assert "proxy_cookie_path / /dsh/;" in config
    assert "frame-ancestors 'self'" in config
    assert "proxy_buffering off;" in config

def test_compose_provides_host_gateway_for_reverse_proxy():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "host.docker.internal:host-gateway" in compose

def test_frontend_has_first_party_agent_console_entry_and_visual_graph():
    source = (ROOT / "frontend/src/App.jsx").read_text(encoding="utf-8")
    assert "function AgentConsolePage(" in source
    assert 'hforge_embed=1' in source and 'title="HeteroForge Agent Console"' in source
    assert "function KnowledgeGraphCanvas({graph})" in source
    assert "graph.edges" in source
    assert "function CapabilityDimensionMap" in source
    assert "function ModelStructureMap" in source
    assert "Agent 控制台" in source
    assert "请检查 DSH Web Runtime" not in source
    assert "connectConversation" in source and "active={nativeChat}" in source and "回到最新并跟随" in source
    assert "模型原子库" in source
    assert "推理引擎与算子库" in source

def test_vite_dev_proxy_keeps_dsh_mount_same_origin_and_websocket():
    config = (ROOT / "frontend/vite.config.js").read_text(encoding="utf-8")
    assert "'/dsh'" in config
    assert "ws:true" in config
    assert "cookiePathRewrite:'/dsh/'" in config
    assert 'HFORGE_DSH_PROXY_TARGET' in config


def test_web_brand_extension_removes_legacy_brand_from_browser_title():
    client = (ROOT / "plugins/dsh-heteroforge-brand/client.js").read_text(encoding="utf-8")
    assert "深度求索" in client
    assert "DeepSeek\\s+Harness" in client
    assert "nextTitle" in client
    assert "HeteroForge" in client
