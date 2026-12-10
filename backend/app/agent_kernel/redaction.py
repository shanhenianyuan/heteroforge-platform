from __future__ import annotations
import json
import re
from typing import Any

_SECRET_ASSIGNMENT = re.compile(
    r'(?i)(["\']?(?:api[_-]?key|access[_-]?key|secret|password|passwd|token|authorization|client_secret|private_key)["\']?\s*[:=]\s*["\']?)([^\s,;"\']{6,})'
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_KNOWN_TOKEN = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
_PRIVATE_KEY = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")
_URL_SECRET = re.compile(r"(?i)([?&](?:token|access_token|api_key|key|secret)=)[^&#\s]+")


def redact_text(value: str, replacement: str = "[REDACTED]") -> str:
    text = value or ""
    text = _PRIVATE_KEY.sub(replacement, text)
    text = _BEARER.sub("Bearer " + replacement, text)
    text = _KNOWN_TOKEN.sub(replacement, text)
    text = _SECRET_ASSIGNMENT.sub(lambda m: m.group(1) + replacement, text)
    text = _URL_SECRET.sub(lambda m: m.group(1) + replacement, text)
    return text


def redact_payload(value: Any) -> Any:
    """Redact obvious credential-bearing keys and common token formats before telemetry persistence/export."""
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            normalized = str(key).lower().replace("-", "_")
            if any(part in normalized for part in ("api_key", "access_key", "secret", "password", "passwd", "authorization", "private_key")):
                cleaned[str(key)] = "[REDACTED]"
            else:
                cleaned[str(key)] = redact_payload(item)
        return cleaned
    if isinstance(value, list):
        return [redact_payload(x) for x in value[:500]]
    if isinstance(value, str):
        return redact_text(value)
    return value


def safe_json(value: Any, max_chars: int = 12000) -> str:
    return json.dumps(redact_payload(value), ensure_ascii=False, default=str)[:max_chars]
