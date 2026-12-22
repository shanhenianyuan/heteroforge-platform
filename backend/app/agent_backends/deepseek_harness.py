"""DeepSeek Harness adapter for the HeteroForge Agent Server.

HeteroForge owns its sessions/runs/API contract and Model Factory services. The
actual agent loop, context/history, tool registry, subagents and runtime lifecycle
are delegated to the official DeepSeek Harness SDK runtime (full ``sdk`` profile).
"""
from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import sysconfig
import threading
import time
from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import AgentBackendProtocolError, AgentTurnRequest, AgentTurnResult, AgentBackendUnavailable
from ..config import DATA_DIR

log = logging.getLogger("heteroforge.agent_backend.deepseek_harness")

SYSTEM_PROMPT = """You are the agent runtime operating inside HeteroForge, an intelligent AI model factory.
Understand the user's goal, inspect the project context when available, plan the work, use tools
when they materially help, and report what was actually done. HeteroForge's domain tools expose
atomic capability discovery/matching and composition of four model-factory pipelines: training
optimization, inference optimization, model lightening, and heterogeneous accelerator migration.
Never claim a compile, GPU run, profiler capture, evaluation, or benchmark happened unless a tool
returned execution evidence. Distinguish plans, declared compatibility, and verified hardware
results. Prefer Chinese when the user writes Chinese. Keep the user informed through meaningful
progress and provide a complete final answer.
"""


def _safe_slug(value: str, max_length: int = 36) -> str:
    # DSH/pi-ai provider identifiers use lowercase route ids; avoid underscores
    # and uppercase even though HeteroForge's own ids permit them.
    slug = re.sub(r"[^a-z0-9-]+", "-", str(value or "").lower()).strip("-")
    return (slug or "default")[:max_length]


def _yaml_scalar(value: Any) -> str:
    # JSON strings are valid YAML scalars and avoid hand-rolled quote escaping.
    return json.dumps(str(value), ensure_ascii=False)


def _provider_protocol(provider: str) -> str:
    value = (provider or "").lower()
    if value in {"anthropic", "claude", "anthropic_messages"}:
        return "anthropic-messages"
    if value in {"google", "gemini", "google_generative_ai"}:
        return "google-generative-ai"
    # HeteroForge's openai_compatible and DeepSeek-compatible endpoints use the
    # OpenAI Chat Completions wire protocol unless explicitly declared otherwise.
    return "openai-completions"


def _build_profile_patch(*, route: str, model: str, base_url: str, api_key_env: str,
                          provider: str, context_window: int, max_tokens: int,
                          project_id: int | None) -> str:
    protocol = _provider_protocol(provider)
    app_root = os.getenv("HETEROFORGE_APP_ROOT") or str(Path(__file__).resolve().parents[2])
    lines = [
        "- id: llm-pi-ai",
        "  name: '@deepseek-ai/dsh-llm-pi-ai'",
        "  config:",
        "    providers:",
        f"      {route}:",
    ]
    if api_key_env:
        lines.append(f"        apiKeyEnv: {_yaml_scalar(api_key_env)}")
    lines.extend([
        f"        api: {_yaml_scalar(protocol)}",
        f"        baseURL: {_yaml_scalar(base_url)}",
        "        models:",
        f"          - id: {_yaml_scalar(model)}",
        f"            name: {_yaml_scalar(model)}",
        f"            contextWindow: {max(4096, int(context_window or 16000))}",
        f"            maxTokens: {max(256, int(max_tokens or 4096))}",
        "- insert:",
        "    - id: heteroforge-model-factory-mcp",
        "      name: '@deepseek-ai/dsh-mcp-client'",
        "      config:",
        "        serverName: heteroforge",
        "        transport: stdio",
        f"        command: {_yaml_scalar(sys.executable)}",
        "        args: ['-m', 'app.agent_backends.mcp_server']",
        f"        cwd: {_yaml_scalar(app_root)}",
        "        env:",
        f"          HETEROFORGE_DATA_DIR: {_yaml_scalar(Path(DATA_DIR).resolve())}",
        *(f"          {name}: !!js process.env.{name}" for name in
          ("HETEROFORGE_DATABASE_URL", "HETEROFORGE_LOAD_ATOMIC_PLUGINS") if os.environ.get(name)),
        f"          HFORGE_DSH_PROJECT_ID: {_yaml_scalar(project_id or 0)}",
        "        startupTimeoutMs: 30000",
        "        toolCallTimeoutMs: 90000",
        "        failOnStartupError: true",
        "- id: agent-team",
        "  config:",
        "    defaultEnabled: true",
    ])
    return "\n".join(lines) + "\n"


def _json_obj(raw: str | None) -> dict[str, Any]:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _plain(getattr(value, item.name)) for item in dataclass_fields(value)}
    if hasattr(value, "model_dump"):
        try:
            return _plain(value.model_dump(mode="json"))
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return _plain(value.dict())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return _plain({k: v for k, v in vars(value).items() if not k.startswith("_")})
    return str(value)


def _notification_dict(notification: Any) -> dict[str, Any]:
    value = _plain(notification)
    return value if isinstance(value, dict) else {"value": value}


def _extract_event(notification: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Normalize SDK notifications across JSON-RPC and typed SDK event wrappers.

    DSH SDK revisions have exposed the notification envelope as either
    ``params`` (JSON-RPC shape) or ``payload`` (typed notification shape).  The
    nested event is the meaningful execution event; retaining the outer method
    as its name hides tool/message events from the shared Agent Server timeline.
    """
    method = str(notification.get("method") or notification.get("type") or "harness_notification")
    envelope = notification.get("params")
    if not isinstance(envelope, dict):
        envelope = notification.get("payload")
    if not isinstance(envelope, dict):
        envelope = notification

    event = envelope.get("event") if isinstance(envelope, dict) else None
    if isinstance(event, dict):
        name = str(event.get("type") or event.get("eventType") or method)
        data = event.get("data") if isinstance(event.get("data"), dict) else event
    else:
        # Some SDK notifications directly expose {method, params:{...}} without
        # a nested event object. Preserve the method while retaining its payload.
        name = str(envelope.get("type") or envelope.get("eventType") or method)
        data = envelope.get("data") if isinstance(envelope.get("data"), dict) else envelope
    return name[:120], data if isinstance(data, dict) else {"data": data}


def _status_for_event(name: str) -> str:
    lowered = name.lower()
    if any(token in lowered for token in ("failed", "error", "rejected")):
        return "failed"
    if any(token in lowered for token in ("completed", "finished", "turn/end", "done")):
        return "completed"
    if any(token in lowered for token in ("start", "begin", "call", "running", "progress")):
        return "running"
    return "ok"


def _event_type_for(name: str) -> str:
    lowered = name.lower()
    if "tool" in lowered or "mcp" in lowered:
        return "tool"
    if "assistant" in lowered or "message" in lowered:
        return "assistant"
    if "status" in lowered or "state" in lowered:
        return "status"
    return "agent_runtime"


def _text_from_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks: list[str] = []
        for item in value:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunks)
    if isinstance(value, dict):
        for key in ("text", "content", "output_text", "final_response"):
            text = _text_from_content(value.get(key))
            if text:
                return text
    return ""


@dataclass
class _RuntimeEntry:
    harness: Any
    sessions: dict[str, Any] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)
    created_at: float = field(default_factory=time.monotonic)


_RUNTIME_POOL: dict[str, _RuntimeEntry] = {}
_RUNTIME_POOL_LOCK = threading.RLock()


def close_runtime_pool() -> None:
    with _RUNTIME_POOL_LOCK:
        entries = list(_RUNTIME_POOL.values())
        _RUNTIME_POOL.clear()
    for entry in entries:
        try:
            entry.harness.close()
        except Exception:
            log.exception("Failed to close DeepSeek Harness runtime")


atexit.register(close_runtime_pool)


class DeepSeekHarnessBackend:
    backend_id = "deepseek_harness"
    sdk_distribution = "deepseek-harness-sdk"
    sdk_version = "0.2.3a3"

    def health(self) -> dict[str, Any]:
        profile = os.getenv("HETEROFORGE_DSH_PROFILE", "sdk").strip()
        if profile != "sdk":
            return {"available": False, "backend": self.backend_id,
                    "reason": f"Production Agent backend requires the full 'sdk' profile; got {profile!r}.",
                    "required_sdk": self.sdk_version, "profile": profile}
        try:
            import importlib.metadata as metadata
            import deepseek_harness
            sdk_type = getattr(deepseek_harness, "DeepSeekHarness", None)
            if sdk_type is None or not all(callable(getattr(sdk_type, method, None))
                                           for method in ("start_session", "resume_session", "close")):
                raise RuntimeError("installed SDK does not expose the required DeepSeekHarness session API")
            version = metadata.version(self.sdk_distribution)
            runtime_version = metadata.version("deepseek-harness-runtime-bin")
            pydantic_version = metadata.version("pydantic")
            try:
                pydantic_parts = tuple(int(part) for part in pydantic_version.split(".")[:2])
            except (TypeError, ValueError):
                raise RuntimeError(f"could not parse installed Pydantic version {pydantic_version!r}")
            if len(pydantic_parts) < 2 or pydantic_parts < (2, 12) or pydantic_parts[0] >= 3:
                raise RuntimeError(
                    f"DeepSeek Harness SDK requires pydantic>=2.12,<3; installed {pydantic_version}"
                )
            if version != self.sdk_version:
                raise RuntimeError(f"SDK version mismatch: required {self.sdk_version}, installed {version}")
            if runtime_version != self.sdk_version:
                raise RuntimeError(
                    f"runtime wheel version mismatch: required {self.sdk_version}, installed {runtime_version}"
                )
            dsh_executable = shutil.which("dsh", path=sysconfig.get_path("scripts")) or shutil.which("dsh")
            if not dsh_executable:
                raise RuntimeError("the matching deepseek-harness-runtime-bin did not install the dsh executable")
        except Exception as exc:
            return {"available": False, "backend": self.backend_id,
                    "reason": f"DeepSeek Harness Python SDK unavailable/incompatible: {type(exc).__name__}: {exc}"[:1000],
                    "required_sdk": self.sdk_version, "profile": "sdk"}
        return {"available": True, "backend": self.backend_id, "sdk_version": version,
                "runtime_version": runtime_version, "pydantic_version": pydantic_version,
                "dsh_executable": dsh_executable,
                "profile": "sdk", "runtime": "official bundled dsh subprocess", "mode": "external-agent-runtime",
                "features": ["native_agent_loop", "durable_sessions", "tool_registry", "agent_teams", "subagents", "mcp"]}

    def _workspace(self, request: AgentTurnRequest) -> Path:
        root = (Path(DATA_DIR) / "deepseek-harness-workspaces").resolve()
        root.mkdir(parents=True, exist_ok=True)
        project_key = f"project-{request.project_id}" if request.project_id else "project-global"
        destination = (root / project_key / f"session-{request.session_id}").resolve()
        destination.relative_to(root)
        marker = destination / ".heteroforge-dsh-workspace.json"
        if destination.exists():
            if marker.is_file():
                try:
                    saved = json.loads(marker.read_text(encoding="utf-8"))
                except Exception as exc:
                    raise AgentBackendUnavailable(f"DeepSeek Harness workspace marker is unreadable: {destination}") from exc
                if saved.get("session_id") != request.session_id or saved.get("project_id") != request.project_id:
                    raise AgentBackendUnavailable("DeepSeek Harness workspace identity mismatch; refusing unsafe reuse")
                if saved.get("source_hash", "") != request.source_hash:
                    raise AgentBackendUnavailable(
                        "Project source version changed after this Harness session was created. "
                        "Create a new Agent session to use the updated source snapshot."
                    )
                return destination
            if any(destination.iterdir()):
                raise AgentBackendUnavailable(f"Unmarked DeepSeek Harness workspace is not safe to reuse: {destination}")

        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.parent / f".staging-session-{request.session_id}-{os.urandom(4).hex()}"
        try:
            if request.workspace_path and os.getenv("HETEROFORGE_DSH_PROJECT_WORKSPACE_ENABLED", "true").lower() in {"1", "true", "yes", "on"}:
                source = Path(request.workspace_path).resolve()
                if not source.is_dir():
                    raise AgentBackendUnavailable(f"Agent Server project workspace is missing: {source}")
                shutil.copytree(source, staging, symlinks=False,
                                ignore=shutil.ignore_patterns(".heteroforge-dsh-workspace.json"))
                source_marker = staging / ".heteroforge-workspace.json"
                if source_marker.exists():
                    source_marker.unlink()
            else:
                staging.mkdir(parents=True, exist_ok=False)
            (staging / ".heteroforge-dsh-workspace.json").write_text(json.dumps({
                "session_id": request.session_id, "project_id": request.project_id,
                "source_hash": request.source_hash, "workspace_kind": "per_session_disposable_snapshot",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(staging, destination)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return destination

    def _runtime(self, route: dict[str, Any], request: AgentTurnRequest, workspace: Path) -> _RuntimeEntry:
        try:
            from deepseek_harness import DeepSeekHarness
        except Exception as exc:
            raise AgentBackendUnavailable(
                "DeepSeek Harness SDK 未安装。请在 Agent Worker 镜像中安装 "
                f"deepseek-harness-sdk=={self.sdk_version}: {exc}"
            ) from exc

        endpoint_id = route.get("endpoint_id") or "env"
        project_id = request.project_id or 0
        key_material = json.dumps({
            "project_id": project_id, "endpoint_id": endpoint_id,
            "base_url": route["base_url"], "model": route["model"],
            "provider": route["provider"], "workspace": str(workspace),
            "profile": os.getenv("HETEROFORGE_DSH_PROFILE", "sdk"),
        }, sort_keys=True, ensure_ascii=False)
        pool_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
        with _RUNTIME_POOL_LOCK:
            cached = _RUNTIME_POOL.get(pool_key)
            if cached:
                return cached

            route_name = f"hforge-{_safe_slug(str(project_id), 8)}-{_safe_slug(str(endpoint_id), 12)}"
            dsh_home = Path(os.getenv("HETEROFORGE_DSH_HOME", str(Path(DATA_DIR) / "deepseek-harness")))
            dsh_home = (dsh_home / f"project-{project_id}" / f"endpoint-{_safe_slug(str(endpoint_id), 16)}"
                        / f"session-{int(request.session_id)}").resolve()
            dsh_home.mkdir(parents=True, exist_ok=True)

            patch_text = _build_profile_patch(
                route=route_name, model=route["model"], base_url=route["base_url"],
                api_key_env=route.get("api_key_env", ""), provider=route["provider"],
                context_window=route.get("context_window", 32000),
                max_tokens=route.get("max_output_tokens", 8192), project_id=request.project_id,
            )
            patch_hash = hashlib.sha256(patch_text.encode("utf-8")).hexdigest()[:20]
            patch_dir = Path(DATA_DIR) / "deepseek-harness-patches"
            patch_dir.mkdir(parents=True, exist_ok=True)
            patch_path = patch_dir / f"{patch_hash}.cordis.patch.yml"
            if not patch_path.exists() or patch_path.read_text(encoding="utf-8") != patch_text:
                temporary = patch_path.with_suffix(patch_path.suffix + ".tmp")
                temporary.write_text(patch_text, encoding="utf-8")
                os.replace(temporary, patch_path)

            # The official Python SDK launches the matching bundled dsh runtime.
            # No host Node.js installation or second HeteroForge Agent loop is used.
            os.environ.setdefault("DSH_SYSTEM_PROMPT", SYSTEM_PROMPT)
            harness = DeepSeekHarness(
                dsh_home=str(dsh_home),
                cwd=str(workspace),
                profile=os.getenv("HETEROFORGE_DSH_PROFILE", "sdk"),
                provider=route_name,
                model=route["model"],
                max_tokens=max(256, int(route.get("max_output_tokens") or os.getenv("HETEROFORGE_DSH_MAX_TOKENS", "8192"))),
                patches=(str(patch_path),),
                initialize_timeout_seconds=float(os.getenv("HETEROFORGE_DSH_INITIALIZE_TIMEOUT_SECONDS", "45")),
                request_timeout_seconds=float(os.getenv("HETEROFORGE_DSH_REQUEST_TIMEOUT_SECONDS", "30")),
                env={
                    # DSH's built-in file and shell tools are confined to the disposable
                    # project workspace rather than the original uploaded source tree.
                    "DSH_PERMISSION_MODE": os.getenv("HETEROFORGE_DSH_PERMISSION_MODE", "workspace-write"),
                    "DSH_TELEMETRY_MODE": os.getenv("HETEROFORGE_DSH_TELEMETRY_MODE", "DISABLED"),
                },
            )
            entry = _RuntimeEntry(harness=harness)
            _RUNTIME_POOL[pool_key] = entry
            log.info("Initialized DeepSeek Harness SDK runtime: profile=sdk project_id=%s endpoint_id=%s model=%s",
                     project_id, endpoint_id, route["model"])
            return entry

    def _session_handle(self, entry: _RuntimeEntry, dsh_session_id: str, initialized: bool):
        with entry.lock:
            active = entry.sessions.get(dsh_session_id)
            if active is not None:
                return active
            if initialized:
                # Resume restores DSH's event-sourced conversation. It fails closed
                # for missing/incompatible sessions; we never silently start a blank one.
                handle = entry.harness.resume_session(dsh_session_id)
            else:
                handle = entry.harness.start_session(dsh_session_id)
            entry.sessions[dsh_session_id] = handle
            return handle

    def _notification_event(self, notification: Any, *, dsh_session_id: str) -> dict[str, Any]:
        payload = _notification_dict(notification)
        name, data = _extract_event(payload)
        details = {
            "backend": self.backend_id,
            "dsh_session_id": dsh_session_id,
            "notification": payload,
            "data": data,
        }
        encoded = json.dumps(details, ensure_ascii=False, default=str)
        if len(encoded) > 24000:
            details = {"backend": self.backend_id, "dsh_session_id": dsh_session_id,
                       "notification": {"truncated": True, "preview": encoded[:22000]}}
        return {
            "event_type": _event_type_for(name),
            "name": name[:120],
            "status": _status_for_event(name),
            "details": details,
        }

    def run_turn(self, request: AgentTurnRequest, emit_event) -> AgentTurnResult:
        turn_started = time.perf_counter()
        route = dict(request.model_route or {})
        if not route.get("base_url") or not route.get("model"):
            raise AgentBackendUnavailable("Agent Server did not provide a resolved model route to DeepSeek Harness")

        workspace = self._workspace(request)
        entry = self._runtime(route, request, workspace)
        context = dict(request.session_context or {})
        backend_state = context.get("deepseek_harness") if isinstance(context.get("deepseek_harness"), dict) else {}
        initialized = bool(backend_state.get("initialized"))
        dsh_session_id = str(backend_state.get("session_id") or f"hforge-session-{request.session_id}")

        try:
            # Serialize prompts within a single HeteroForge session. DSH owns its
            # native agent loop/history; the Agent Server owns its public Run log.
            with entry.lock:
                dsh_session = self._session_handle(entry, dsh_session_id, initialized)
                emit_event({
                    "event_type": "agent_runtime",
                    "name": "deepseek_harness_session_initialized",
                    "status": "ok",
                    "details": {"backend": self.backend_id, "dsh_session_id": dsh_session_id},
                })
                on_notification = lambda notification: emit_event(
                    self._notification_event(notification, dsh_session_id=dsh_session_id)
                )
                result = dsh_session.run(request.user_message, on_notification=on_notification)
        except Exception as exc:
            emit_event({
                "event_type": "agent_runtime", "name": "deepseek_harness_run_failed", "status": "failed",
                "details": {"error_type": type(exc).__name__, "detail": str(exc)[:2000]},
            })
            raise AgentBackendProtocolError(f"DeepSeek Harness turn failed: {type(exc).__name__}: {exc}") from exc

        reply = str(getattr(result, "final_response", "") or "").strip()
        result_events = _plain(getattr(result, "events", []) or [])
        if not reply and isinstance(result_events, list):
            for item in reversed(result_events):
                if isinstance(item, dict):
                    candidate = _text_from_content(item)
                    if candidate:
                        reply = candidate.strip()
                        break
        if not reply:
            finish_reason = str(getattr(result, "finish_reason", "unknown"))
            raise AgentBackendProtocolError(
                f"DeepSeek Harness completed without assistant text (finish_reason={finish_reason})."
            )

        session_state = {
            "deepseek_harness": {
                "backend": self.backend_id,
                "session_id": dsh_session_id,
                "initialized": True,
                "profile": os.getenv("HETEROFORGE_DSH_PROFILE", "sdk"),
                "provider": route["provider"],
                "model": route["model"],
                "updated_at": time.time(),
            }
        }
        tool_events: list[dict[str, Any]] = []
        if isinstance(result_events, list):
            for item in result_events:
                if isinstance(item, dict):
                    name = str(item.get("type") or item.get("eventType") or "")
                    if "tool" in name.lower() or "mcp" in name.lower():
                        tool_events.append(item)
        duration_ms = max(0.0, (time.perf_counter() - turn_started) * 1000)
        return AgentTurnResult(
            reply=reply,
            backend=self.backend_id,
            provider=str(route["provider"]),
            model=str(route["model"]),
            events=tool_events,
            session_state=session_state,
            metadata={"endpoint_id": route.get("endpoint_id"), "dsh_session_id": dsh_session_id,
                      "profile": os.getenv("HETEROFORGE_DSH_PROFILE", "sdk"), "duration_ms": duration_ms},
        )

