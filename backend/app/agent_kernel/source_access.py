"""Read-only, bounded access to uploaded model source for the Agent Kernel.

Uploaded files are treated as untrusted text. This module never imports or executes them.
"""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any

from ..config import UPLOAD_DIR
from ..models import Project

TEXT_SUFFIXES = {
    ".py", ".pyi", ".cpp", ".cc", ".c", ".cu", ".cuh", ".h", ".hpp",
    ".yaml", ".yml", ".toml", ".txt", ".md", ".cmake", ".cfg", ".ini", ".json",
    ".sh", ".bash", ".xml", ".jinja", ".j2",
}
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", "dist", "build"}
SENSITIVE_NAMES = {".env", ".env.local", ".env.production", "id_rsa", "id_ed25519", "credentials.json", "secrets.json", "service-account.json"}
MAX_FILE_BYTES = 1_000_000
MAX_SEARCH_FILES = 2500
MAX_SEARCH_MATCHES = 40
MAX_READ_LINES = 120
MAX_OUTPUT_CHARS = 18000

_SECRET_PATTERNS = [
    re.compile(r"(?i)([\"']?[A-Z0-9_.-]*(?:API[_-]?KEY|TOKEN|SECRET|PASSWORD|PASSWD|AUTHORIZATION)[A-Z0-9_.-]*[\"']?\s*[:=]\s*[\"']?)([^\"'\s,;}{]{6,})"),
    re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{16,})\b"),
]


def redact_secrets(text: str) -> str:
    redacted = text
    redacted = _SECRET_PATTERNS[1].sub(lambda m: f"{m.group(1)}[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[0].sub(lambda m: f"{m.group(1)}[REDACTED]", redacted)
    redacted = _SECRET_PATTERNS[2].sub("[REDACTED PRIVATE KEY]", redacted)
    redacted = _SECRET_PATTERNS[3].sub("[REDACTED TOKEN]", redacted)
    return redacted


def _safe_root(project: Project) -> Path | None:
    if not project.source_path:
        return None
    try:
        root = Path(project.source_path).resolve(strict=True)
        uploads = UPLOAD_DIR.resolve(strict=True)
        root.relative_to(uploads)
        if not root.is_dir() or root.is_symlink():
            return None
        return root
    except (OSError, ValueError):
        return None


def _iter_safe_files(root: Path):
    count = 0
    for path in sorted(root.rglob("*")):
        if count >= MAX_SEARCH_FILES:
            break
        try:
            relative = path.relative_to(root)
            if any(part in SKIP_DIRS for part in relative.parts):
                continue
            lowered_name = path.name.lower()
            if path.is_symlink() or not path.is_file() or lowered_name in SENSITIVE_NAMES:
                continue
            if lowered_name.startswith(".env") or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx", ".keystore"}:
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES and path.name.lower() not in {"dockerfile", "makefile"}:
                continue
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            count += 1
            yield path, relative.as_posix()
        except OSError:
            continue


def search_project_source(project: Project | None, query: str, file_pattern: str = "") -> dict[str, Any]:
    if not project:
        return {"error": "project_not_found"}
    root = _safe_root(project)
    if not root:
        return {"error": "project_source_unavailable", "message": "项目未上传安全可读的源码目录。"}
    needle = query.strip().lower()
    if len(needle) < 2 or len(needle) > 200:
        return {"error": "invalid_query", "message": "搜索词长度必须在 2 到 200 个字符之间。"}
    pattern = file_pattern.strip().lower()
    matches = []
    scanned = 0
    for path, relative in _iter_safe_files(root):
        if pattern and pattern not in relative.lower():
            continue
        scanned += 1
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line_number, line in enumerate(content.splitlines(), 1):
            if needle in line.lower():
                matches.append({"file_path": relative, "line_number": line_number, "line": redact_secrets(line[:600])})
                if len(matches) >= MAX_SEARCH_MATCHES:
                    return {"project_id": project.id, "query": query, "files_scanned": scanned, "match_count": len(matches), "truncated": True, "is_untrusted_data": True, "executed": False, "matches": matches}
    return {"project_id": project.id, "query": query, "files_scanned": scanned, "match_count": len(matches), "truncated": False, "is_untrusted_data": True, "executed": False, "matches": matches}


def read_project_source_file(project: Project | None, file_path: str, start_line: int = 1, end_line: int | None = None) -> dict[str, Any]:
    if not project:
        return {"error": "project_not_found"}
    root = _safe_root(project)
    if not root:
        return {"error": "project_source_unavailable", "message": "项目未上传安全可读的源码目录。"}
    raw = file_path.replace("\\", "/").strip()
    relative = PurePosixPath(raw)
    if not raw or relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        return {"error": "unsafe_source_path"}
    try:
        path = root.joinpath(*relative.parts)
        if path.is_symlink():
            return {"error": "unsafe_source_path"}
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
        lowered_name = resolved.name.lower()
        if not resolved.is_file() or lowered_name in SENSITIVE_NAMES or lowered_name.startswith(".env") or resolved.suffix.lower() in {".pem", ".key", ".p12", ".pfx", ".keystore"}:
            return {"error": "source_file_not_readable"}
        if resolved.suffix.lower() not in TEXT_SUFFIXES and resolved.name.lower() not in {"dockerfile", "makefile"}:
            return {"error": "unsupported_source_file_type"}
        if resolved.stat().st_size > MAX_FILE_BYTES:
            return {"error": "source_file_too_large", "max_bytes": MAX_FILE_BYTES}
        content = resolved.read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return {"error": "source_file_not_found_or_out_of_scope"}
    lines = content.splitlines()
    start = max(1, int(start_line or 1))
    end = min(len(lines), int(end_line) if end_line is not None else start + MAX_READ_LINES - 1)
    if end < start:
        return {"error": "invalid_line_range"}
    if end - start + 1 > MAX_READ_LINES:
        end = start + MAX_READ_LINES - 1
    excerpt = "\n".join(f"{i}: {redact_secrets(lines[i-1])}" for i in range(start, end + 1))
    if len(excerpt) > MAX_OUTPUT_CHARS:
        excerpt = excerpt[:MAX_OUTPUT_CHARS] + "\n…[truncated]"
    return {"project_id": project.id, "file_path": relative.as_posix(), "start_line": start, "end_line": end, "total_lines": len(lines), "content": excerpt, "is_untrusted_data": True, "executed": False}
