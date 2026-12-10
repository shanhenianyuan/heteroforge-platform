"""Isolated, hash-pinned project workspaces and reviewable file edits."""
from __future__ import annotations

import difflib
import io
import zipfile
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from ..config import DATA_DIR, UPLOAD_DIR
from ..models import AgentApproval, AgentCodeChange, Project
from .redaction import redact_text

MAX_WORKSPACE_FILES = 4000
MAX_WORKSPACE_BYTES = 300 * 1024 * 1024
MAX_TEXT_FILE_BYTES = 2 * 1024 * 1024
MAX_EDIT_BYTES = 256 * 1024
ALLOWED_SUFFIXES = {".py", ".md", ".rst", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".txt", ".sh", ".ps1", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".triton", ".cmake", ".xml", ".html", ".css", ".js", ".jsx", ".ts", ".tsx"}
BLOCKED_NAMES = {".env", ".env.local", ".env.production", ".npmrc", ".pypirc", ".netrc", ".dockercfg",
                 "id_rsa", "id_ed25519", "credentials", "secrets.json", "service-account.json", "kubeconfig"}
BLOCKED_DIRS = {".aws", ".azure", ".gcloud", ".kube", ".ssh", "secrets", "credentials"}
BLOCKED_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".secret", ".token", ".safetensors", ".pt", ".pth", ".bin", ".onnx", ".engine", ".plan", ".ckpt", ".gguf"}
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)(?:api[_-]?key|secret|password|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b"),
]


def _sha(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()


def _safe_relative(raw: str) -> str:
    normalized = (raw or "").replace("\\", "/")
    pure = PurePosixPath(normalized)
    if not normalized or pure.is_absolute() or any(x in {"", ".", ".."} for x in pure.parts) or (pure.parts and ":" in pure.parts[0]):
        raise ValueError("file path must be a safe project-relative path")
    if any(part.lower() in (BLOCKED_NAMES | BLOCKED_DIRS) for part in pure.parts):
        raise ValueError("sensitive files are excluded from Agent workspaces")
    suffix = Path(pure.name).suffix.lower()
    if pure.name.lower() not in {"makefile", "dockerfile", "cmakelists.txt"} and suffix not in ALLOWED_SUFFIXES:
        raise ValueError(f"file type is not editable/readable by the code workspace: {suffix or '<none>'}")
    if suffix in BLOCKED_SUFFIXES:
        raise ValueError("binary weights, credentials and deployment artifacts are excluded")
    return pure.as_posix()


def _source_root(project: Project) -> Path:
    if not project.source_path:
        raise ValueError("project has no uploaded source package")
    source = Path(project.source_path).resolve()
    uploads = Path(UPLOAD_DIR).resolve()
    try:
        source.relative_to(uploads)
    except ValueError as exc:
        raise ValueError("project source path is outside the managed upload directory") from exc
    if not source.is_dir():
        raise ValueError("project source directory does not exist")
    return source


def workspace_path(project: Project) -> Path:
    if not project.source_hash:
        raise ValueError("project source hash is required to create a pinned workspace")
    return (Path(DATA_DIR) / "workspaces" / f"project-{project.id}-{project.source_hash[:16]}").resolve()


def ensure_workspace(project: Project) -> Path:
    """Create a disposable copy; never write into the uploaded source directory."""
    source = _source_root(project)
    destination = workspace_path(project)
    root = (Path(DATA_DIR) / "workspaces").resolve()
    destination.relative_to(root)
    marker = destination / ".heteroforge-workspace.json"
    if marker.is_file():
        try:
            if json.loads(marker.read_text(encoding="utf-8")).get("source_hash") == project.source_hash:
                return destination
        except Exception:
            pass
        shutil.rmtree(destination, ignore_errors=True)
    staging = root / f".staging-{project.id}-{os.urandom(5).hex()}"
    staging.mkdir(parents=True, exist_ok=False)
    count = total = 0
    excluded_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build", "checkpoints", "weights", "models"} | BLOCKED_DIRS
    try:
        for current, dirs, files in os.walk(source, followlinks=False):
            current_path = Path(current)
            dirs[:] = [d for d in dirs if d.lower() not in excluded_dirs and not (current_path / d).is_symlink()]
            rel_dir = current_path.relative_to(source)
            for filename in files:
                src = current_path / filename
                if src.is_symlink() or filename.lower() in BLOCKED_NAMES or src.suffix.lower() in BLOCKED_SUFFIXES:
                    continue
                if src.name.lower().startswith(".env") or any(x in src.name.lower() for x in ("credential", "secret", "private_key")):
                    continue
                try:
                    size = src.stat().st_size
                except OSError:
                    continue
                if size > MAX_TEXT_FILE_BYTES or count >= MAX_WORKSPACE_FILES or total + size > MAX_WORKSPACE_BYTES:
                    continue
                rel = rel_dir / filename
                target = staging / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, target)
                count += 1
                total += size
        (staging / ".heteroforge-workspace.json").write_text(json.dumps({
            "project_id": project.id, "source_hash": project.source_hash,
            "created_at": datetime.now(timezone.utc).isoformat(), "file_count": count, "bytes": total,
            "workspace_kind": "disposable_copy_not_original_source"
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            shutil.rmtree(destination, ignore_errors=True)
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def list_workspace_files(project: Project, limit: int = 500) -> dict[str, Any]:
    root = ensure_workspace(project)
    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == ".heteroforge-workspace.json":
            continue
        rel = path.relative_to(root).as_posix()
        try:
            _safe_relative(rel)
            size = path.stat().st_size
        except (ValueError, OSError):
            continue
        entries.append({"path": rel, "size_bytes": size, "sha256": _sha(path.read_bytes()) if size <= MAX_TEXT_FILE_BYTES else None})
        if len(entries) >= max(1, min(2000, limit)):
            break
    marker = json.loads((root / ".heteroforge-workspace.json").read_text(encoding="utf-8"))
    return {"project_id": project.id, "workspace": str(root), "source_hash": project.source_hash,
            "workspace_kind": "disposable_copy_not_original_source", "file_count": len(entries), "files": entries,
            "limits": {"max_files": MAX_WORKSPACE_FILES, "max_file_bytes": MAX_TEXT_FILE_BYTES,
                       "excluded": ["secrets", "weights", ".git", "venvs", "node_modules"]}}


def read_workspace_file(project: Project, relative_path: str, start_line: int = 1, end_line: int | None = None) -> dict[str, Any]:
    rel = _safe_relative(relative_path)
    root = ensure_workspace(project)
    target = (root / rel).resolve()
    target.relative_to(root)
    if not target.is_file():
        raise FileNotFoundError(rel)
    if target.stat().st_size > MAX_TEXT_FILE_BYTES:
        raise ValueError("file exceeds the text workspace read limit")
    raw = target.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    start = max(1, int(start_line or 1))
    finish = min(len(lines), int(end_line or min(len(lines), start + 400)))
    if finish < start or finish - start > 500:
        raise ValueError("requested line range must be <= 500 lines")
    text = "\n".join(f"{index + 1}: {line}" for index, line in enumerate(lines[start - 1:finish], start - 1))
    return {"path": rel, "sha256": _sha(raw), "start_line": start, "end_line": finish,
            "total_lines": len(lines), "content": redact_text(text), "trusted": False}


def _contains_secret(text: str) -> bool:
    return any(pattern.search(text or "") for pattern in SECRET_PATTERNS)


def propose_file_change(db, project: Project, session_id: int, run_id: int | None, relative_path: str,
                        new_content: str, expected_sha256: str) -> dict[str, Any]:
    rel = _safe_relative(relative_path)
    if not isinstance(new_content, str) or len(new_content.encode("utf-8")) > MAX_EDIT_BYTES:
        raise ValueError("new file content exceeds 256 KB or is not text")
    if _contains_secret(new_content):
        raise ValueError("proposed content appears to contain a credential/private key; remove it before staging")
    root = ensure_workspace(project)
    target = (root / rel).resolve()
    target.relative_to(root)
    before = target.read_text(encoding="utf-8") if target.is_file() else ""
    before_hash = _sha(before) if target.is_file() else ""
    if (expected_sha256 or "") != before_hash:
        raise ValueError("stale_file_hash: workspace file changed since it was read; re-read before proposing an edit")
    if target.exists() and target.stat().st_size > MAX_TEXT_FILE_BYTES:
        raise ValueError("target file exceeds the code workspace size limit")
    diff = "\n".join(difflib.unified_diff(before.splitlines(), new_content.splitlines(),
                                          fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm=""))
    change = AgentCodeChange(project_id=project.id, session_id=session_id, run_id=run_id,
        relative_path=rel, before_hash=before_hash, after_hash=_sha(new_content), before_content=before,
        proposed_content=new_content, diff_text=diff, status="pending")
    db.add(change)
    db.flush()
    approval = AgentApproval(session_id=session_id, action_type="apply_code_change",
        title=f"审核代码变更：{rel}", payload_json=json.dumps({"project_id": project.id, "change_id": change.id,
            "file_path": rel, "before_hash": before_hash, "after_hash": change.after_hash,
            "diff_preview": diff[:12000], "workspace_kind": "disposable_copy_not_original_source"}, ensure_ascii=False),
        run_id=run_id, status="pending")
    db.add(approval)
    db.commit()
    db.refresh(change); db.refresh(approval)
    return {"change_id": change.id, "approval_id": approval.id, "status": "pending_approval",
            "file_path": rel, "before_hash": before_hash, "after_hash": change.after_hash,
            "diff": diff[:12000], "workspace_kind": "disposable_copy_not_original_source"}


def apply_file_change(db, change_id: int) -> dict[str, Any]:
    change = db.get(AgentCodeChange, change_id)
    if not change:
        raise ValueError("code change not found")
    project = db.get(Project, change.project_id)
    if not project:
        raise ValueError("project not found")
    root = ensure_workspace(project)
    rel = _safe_relative(change.relative_path)
    target = (root / rel).resolve()
    target.relative_to(root)
    current = target.read_text(encoding="utf-8") if target.is_file() else ""
    current_hash = _sha(current) if target.is_file() else ""
    if current_hash == change.after_hash:
        change.status = "applied"
        change.applied_at = change.applied_at or datetime.now(timezone.utc)
        db.flush()
        return {"change_id": change.id, "status": "already_applied", "after_hash": change.after_hash}
    if current_hash != change.before_hash:
        change.status = "conflict"
        db.flush()
        raise ValueError("workspace_conflict: current file hash no longer matches approved before_hash")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".hf-edit-", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(change.proposed_content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except Exception:
        try: os.unlink(temp_name)
        except OSError: pass
        raise
    change.status = "applied"
    change.applied_at = datetime.now(timezone.utc)
    db.flush()
    return {"change_id": change.id, "status": "applied", "file_path": rel,
            "before_hash": change.before_hash, "after_hash": change.after_hash,
            "workspace_kind": "disposable_copy_not_original_source"}


def code_change_dict(row: AgentCodeChange) -> dict[str, Any]:
    return {"id": row.id, "project_id": row.project_id, "session_id": row.session_id, "run_id": row.run_id,
            "relative_path": row.relative_path, "before_hash": row.before_hash, "after_hash": row.after_hash,
            "diff": row.diff_text, "status": row.status, "created_at": row.created_at.isoformat() if row.created_at else None,
            "applied_at": row.applied_at.isoformat() if row.applied_at else None}



def export_workspace_zip(project: Project, *, max_bytes: int = 100 * 1024 * 1024) -> tuple[bytes, dict[str, Any]]:
    """Export the safe disposable workspace, never the original upload or excluded secrets/weights."""
    root = ensure_workspace(project)
    buffer = io.BytesIO()
    file_count = 0
    total_bytes = 0
    manifest_files = []
    redacted_file_count = 0
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for current, dirs, files in os.walk(root, followlinks=False):
            current_path = Path(current)
            dirs[:] = [name for name in dirs if name.lower() not in ({".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build", "checkpoints", "weights", "models"} | BLOCKED_DIRS)
                      and not (current_path / name).is_symlink()]
            for filename in files:
                source = current_path / filename
                if source.is_symlink() or filename == ".heteroforge-workspace.json":
                    continue
                if filename.lower() in BLOCKED_NAMES or filename.lower().startswith(".env"):
                    continue
                if source.suffix.lower() in BLOCKED_SUFFIXES or any(token in filename.lower() for token in ("credential", "secret", "private_key")):
                    continue
                if filename.lower() not in {"makefile", "dockerfile", "cmakelists.txt"} and source.suffix.lower() not in ALLOWED_SUFFIXES:
                    continue
                try:
                    raw = source.read_bytes()
                except OSError:
                    continue
                size = len(raw)
                if total_bytes + size > max_bytes:
                    raise ValueError(f"workspace export exceeds the {max_bytes // (1024 * 1024)} MB export limit")
                relative = source.relative_to(root).as_posix()
                pure = PurePosixPath(relative)
                if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
                    continue
                try:
                    original_text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                sanitized_text = redact_text(original_text)
                sanitized = sanitized_text.encode("utf-8")
                was_redacted = sanitized != raw
                if was_redacted:
                    redacted_file_count += 1
                archive.writestr(relative, sanitized)
                file_count += 1
                total_bytes += size
                manifest_files.append({"path": relative, "size_bytes": len(sanitized),
                                       "original_sha256": _sha(raw), "exported_sha256": _sha(sanitized),
                                       "secrets_redacted": was_redacted})
        manifest = {"project_id": project.id, "source_hash": project.source_hash,
                    "workspace_kind": "disposable_copy_not_original_source", "file_count": file_count,
                    "total_bytes": total_bytes, "redacted_file_count": redacted_file_count,
                    "contains_original_upload": False,
                    "exclusions": ["credentials", "private keys", "environment files", "cloud/ssh/kubernetes secret directories", "model weights", "git metadata", "virtual environments", "unsupported binary files"],
                    "inline_secret_policy": "recognized patterns are redacted before export; review exported sources and use a secret manager",
                    "files": manifest_files}
        archive.writestr("heteroforge-export-manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    return buffer.getvalue(), manifest

def propose_file_change_batch(db, project: Project, session_id: int, run_id: int | None,
                              edits: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage up to 20 related file edits behind one reviewable, project-scoped approval."""
    if not isinstance(edits, list) or not edits or len(edits) > 20:
        raise ValueError("a code change batch must contain between 1 and 20 file edits")
    root = ensure_workspace(project)
    prepared = []
    seen = set()
    total_bytes = 0
    for item in edits:
        if not isinstance(item, dict):
            raise ValueError("each code edit must be an object")
        rel = _safe_relative(str(item.get("file_path") or ""))
        if rel in seen:
            raise ValueError(f"duplicate file in change batch: {rel}")
        seen.add(rel)
        content = item.get("new_content")
        if not isinstance(content, str):
            raise ValueError(f"new content for {rel} must be text")
        size = len(content.encode("utf-8"))
        if size > MAX_EDIT_BYTES:
            raise ValueError(f"new content for {rel} exceeds 256 KB")
        total_bytes += size
        if total_bytes > 2 * 1024 * 1024:
            raise ValueError("combined change batch exceeds 2 MB")
        if _contains_secret(content):
            raise ValueError(f"proposed content for {rel} appears to contain a credential/private key")
        target = (root / rel).resolve()
        target.relative_to(root)
        before = target.read_text(encoding="utf-8") if target.is_file() else ""
        before_hash = _sha(before) if target.is_file() else ""
        if (item.get("expected_sha256") or "") != before_hash:
            raise ValueError(f"stale_file_hash: {rel} changed since it was read; re-read before proposing")
        if target.exists() and target.stat().st_size > MAX_TEXT_FILE_BYTES:
            raise ValueError(f"target file {rel} exceeds the workspace size limit")
        diff = "\n".join(difflib.unified_diff(before.splitlines(), content.splitlines(),
                                              fromfile=f"a/{rel}", tofile=f"b/{rel}", lineterm=""))
        prepared.append((rel, before, before_hash, content, _sha(content), diff))
    rows = []
    for rel, before, before_hash, content, after_hash, diff in prepared:
        row = AgentCodeChange(project_id=project.id, session_id=session_id, run_id=run_id,
            relative_path=rel, before_hash=before_hash, after_hash=after_hash,
            before_content=before, proposed_content=content, diff_text=diff, status="pending")
        db.add(row)
        rows.append(row)
    db.flush()
    approval = AgentApproval(session_id=session_id, action_type="apply_code_change_batch",
        title=f"批准代码变更集：{len(rows)} 个文件",
        payload_json=json.dumps({"project_id": project.id, "change_ids": [x.id for x in rows],
                                 "files": [x.relative_path for x in rows],
                                 "workspace_kind": "disposable_copy_not_original_source"}, ensure_ascii=False),
        run_id=run_id, status="pending")
    db.add(approval)
    db.commit()
    for row in rows:
        db.refresh(row)
    db.refresh(approval)
    return {"status": "pending_approval", "approval_id": approval.id,
            "change_ids": [x.id for x in rows], "file_count": len(rows),
            "diffs": [{"file_path": x.relative_path, "before_hash": x.before_hash,
                       "after_hash": x.after_hash, "diff": x.diff_text[:12000]} for x in rows],
            "workspace_kind": "disposable_copy_not_original_source"}


def apply_file_change_batch(db, change_ids: list[int]) -> dict[str, Any]:
    """Apply a multi-file patch atomically after preflighting every SHA256 precondition."""
    if not isinstance(change_ids, list) or not change_ids or len(change_ids) > 20:
        raise ValueError("invalid code change batch")
    ids = [int(x) for x in change_ids]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate change IDs in batch")
    rows = db.query(AgentCodeChange).filter(AgentCodeChange.id.in_(ids)).all()
    by_id = {x.id: x for x in rows}
    if len(rows) != len(ids):
        raise ValueError("one or more code changes do not exist")
    ordered = [by_id[x] for x in ids]
    project_ids = {x.project_id for x in ordered}
    if len(project_ids) != 1:
        raise ValueError("all changes in a batch must belong to one project")
    project = db.get(Project, ordered[0].project_id)
    if not project:
        raise ValueError("project not found")
    root = ensure_workspace(project)
    prepared = []
    for row in ordered:
        rel = _safe_relative(row.relative_path)
        target = (root / rel).resolve()
        target.relative_to(root)
        current_exists = target.is_file()
        current = target.read_text(encoding="utf-8") if current_exists else ""
        current_hash = _sha(current) if current_exists else ""
        if current_hash == row.after_hash:
            prepared.append({"row": row, "target": target, "skip": True, "old": current, "old_exists": True})
            continue
        if current_hash != row.before_hash:
            raise ValueError(f"workspace_conflict: {rel} no longer matches the approved before_hash; no files were changed")
        prepared.append({"row": row, "target": target, "skip": False, "old": current, "old_exists": current_exists})
    temp_files = []
    replaced = []
    try:
        for item in prepared:
            if item["skip"]:
                continue
            target = item["target"]
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=".hf-batch-edit-", dir=str(target.parent))
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                stream.write(item["row"].proposed_content)
                stream.flush()
                os.fsync(stream.fileno())
            item["temp"] = temp_name
            temp_files.append(temp_name)
        for item in prepared:
            if item["skip"]:
                continue
            os.replace(item["temp"], item["target"])
            replaced.append(item)
        now = datetime.now(timezone.utc)
        for item in prepared:
            item["row"].status = "applied"
            item["row"].applied_at = item["row"].applied_at or now
        db.flush()
    except Exception:
        # Restore files already replaced if any later operation fails.
        for item in reversed(replaced):
            target = item["target"]
            if item["old_exists"]:
                fd, restore_name = tempfile.mkstemp(prefix=".hf-batch-restore-", dir=str(target.parent))
                with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
                    stream.write(item["old"]); stream.flush(); os.fsync(stream.fileno())
                os.replace(restore_name, target)
            else:
                try: target.unlink()
                except OSError: pass
        for item in prepared:
            if not item["skip"]:
                item["row"].status = "pending"
                item["row"].applied_at = None
        db.flush()
        raise
    finally:
        for temp_name in temp_files:
            try: os.unlink(temp_name)
            except OSError: pass
    return {"status": "applied", "file_count": len(ordered),
            "changes": [{"change_id": x.id, "file_path": x.relative_path, "after_hash": x.after_hash} for x in ordered],
            "workspace_kind": "disposable_copy_not_original_source", "atomic_preflight": True}
