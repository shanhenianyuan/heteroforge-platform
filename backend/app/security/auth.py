from __future__ import annotations

import hashlib
import hmac
import os
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Principal:
    role: str
    subject: str
    token_fingerprint: str


_ROLE_ORDER = {"viewer": 10, "operator": 20, "admin": 30}
_ADMIN_ONLY = (
    re.compile(r"^/api/model-intelligence/execution-atoms/(?:proposals/\d+/review|evidence)$"),
    re.compile(r"^/api/agent/(?:memory/.+/forget|memory/.+/decision|skills/.+/promote|skills/deployments/.+/(?:promote|rollback)|experiences/.+/promote|approvals/.+/decision|rsi-proposals/.+/decision)$"),
    re.compile(r"^/api/plugins(?:/.*)?$"),
    re.compile(r"^/api/platform/(?:settings|secrets|maintenance)(?:/.*)?$"),
    re.compile(r"^/api/workflow-runs/.+/nodes/.+/approve$"),
)


def _token_map() -> dict[str, tuple[str, str]]:
    """Build process-local token digest lookup; plaintext tokens are never persisted."""
    result: dict[str, tuple[str, str]] = {}
    configured = False
    for role in ("viewer", "operator", "admin"):
        raw = os.getenv(f"HETEROFORGE_{role.upper()}_TOKEN", "").strip()
        if not raw:
            continue
        configured = True
        if len(raw) < 32:
            raise RuntimeError(f"{role} API token must contain at least 32 characters")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if digest in result:
            raise RuntimeError("API role tokens must be distinct")
        result[digest] = (role, f"env:{role}")
    app_env = os.getenv("HETEROFORGE_ENV", "development").lower()
    auth_enabled = os.getenv("HETEROFORGE_AUTH_ENABLED", "true" if app_env == "production" else "false").lower() in {"1", "true", "yes", "on"}
    if app_env == "production" and auth_enabled and not configured:
        raise RuntimeError("Production API authentication is enabled but no role tokens are configured")
    if app_env == "production" and not auth_enabled:
        raise RuntimeError("HETEROFORGE_AUTH_ENABLED=false is forbidden in production")
    return result


TOKENS = _token_map()
AUTH_ENABLED = os.getenv("HETEROFORGE_AUTH_ENABLED", "true" if os.getenv("HETEROFORGE_ENV", "development").lower() == "production" else "false").lower() in {"1", "true", "yes", "on"}


def authenticate_header(value: Optional[str]) -> Principal | None:
    if not AUTH_ENABLED:
        return Principal("admin", "development-bypass", "dev")
    if not value or not value.startswith("Bearer "):
        return None
    raw = value[7:].strip()
    if not raw:
        return None
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    # Compare against every configured digest to avoid early-exit timing leaks.
    match: tuple[str, str] | None = None
    for known, principal in TOKENS.items():
        if hmac.compare_digest(digest, known):
            match = principal
    if match is None:
        return None
    role, subject = match
    return Principal(role=role, subject=subject, token_fingerprint=digest[:12])


def authorize(principal: Principal, method: str, path: str) -> bool:
    if path in {"/api/health", "/api/health/live", "/api/health/ready", "/api/version"}:
        return True
    if not path.startswith("/api/"):
        return True
    method = method.upper()
    if method in {"GET", "HEAD", "OPTIONS"}:
        return True
    # The MCP endpoint is an allow-listed, read/planning-only surface:
    # project context, capability catalog/matching and DAG composition.
    # It accepts POST only because arguments are structured JSON. Mutating or
    # executing capabilities must use separate operator-gated endpoints.
    if method == "POST" and path == "/api/agent/mcp/tools/call":
        return True
    if method == "DELETE":
        return principal.role == "admin"
    if principal.role == "viewer":
        return False
    if any(pattern.match(path) for pattern in _ADMIN_ONLY):
        return principal.role == "admin"
    return principal.role in {"operator", "admin"}


class ProcessRateLimiter:
    """Best-effort per-process token bucket. Put a gateway limiter in front for cluster-wide limits."""
    def __init__(self, rpm: int = 0):
        self.rpm = max(0, min(100000, int(rpm)))
        self._events: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> tuple[bool, int]:
        if self.rpm <= 0:
            return True, 0
        now = time.monotonic()
        window = 60.0
        events = self._events[key]
        while events and now - events[0] >= window:
            events.popleft()
        if len(events) >= self.rpm:
            retry = max(1, int(window - (now - events[0])))
            return False, retry
        events.append(now)
        if len(self._events) > 10000:
            for k in list(self._events)[:1000]:
                if not self._events[k] or now - self._events[k][-1] > window:
                    self._events.pop(k, None)
        return True, 0
