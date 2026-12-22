"""Worker-local, ephemeral patch staging. Never import patched code into the API."""

import hashlib
import shutil
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ..services.inference_plugins import Patch, digest, parse, privileged_hook


def file_hash(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def tree_hash(root):
    files = {}
    size = 0
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a clean source directory")
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("linked or special file")
        if path.is_file():
            size += path.stat().st_size
            if len(files) >= 100000 or size > 4 * 1024**3:
                raise ValueError("source exceeds staging budget")
            files[path.relative_to(root).as_posix()] = file_hash(path)
    return digest(files)


@contextmanager
def overlay(source, patch):
    p = Patch.model_validate(patch)
    root = Path(source).absolute()
    if root.resolve(strict=True) != root or tree_hash(root) != p.tree:
        raise ValueError("unexpected source tree")
    with tempfile.TemporaryDirectory(prefix="hf-overlay-") as tmp:
        target = Path(tmp) / "src"
        if target.is_relative_to(root):
            raise ValueError("staging must be outside source")
        shutil.copytree(root, target, symlinks=True)
        if tree_hash(target) != p.tree:
            raise ValueError("source changed while staging")
        f = target / p.file
        if not f.is_file() or f.stat().st_size > 16 * 1024**2 or file_hash(f) != p.before:
            raise ValueError("unexpected patch target")
        data = f.read_bytes().decode("utf8")
        if data.count(p.find) != 1:
            raise ValueError("ambiguous patch")
        result = data.replace(p.find, p.replace, 1).encode()
        if hashlib.sha256(result).hexdigest() != p.after or p.after == p.before:
            raise ValueError("patch postcondition failed")
        f.chmod(0o600)
        f.write_bytes(result)
        yield target


@contextmanager
def plugin_session(contract, adapter):
    stack = contract["evolution"]["runtime"].get("plugins", [])
    if not stack:
        yield adapter
        return
    ids = []
    patch = None
    for entry in stack:
        m = parse(entry["manifest"])
        key = digest(m)
        if key != entry["digest"] or key in ids or not set(m["depends"]) <= set(ids):
            raise ValueError("invalid plugin chain")
        ids.append(key)
        e = m["effect"]
        privileged = "patch" in m or privileged_hook(e)
        if privileged and key not in getattr(adapter, "approved_hooks", ()):
            raise ValueError("hook not approved by Worker")
        if "patch" in m:
            if patch or m["scope"]["versions"] != "==" + adapter.engine_version:
                raise ValueError("patch needs exact installed version")
            patch = m["patch"]
    if not hasattr(adapter, "plugin_context"):
        raise ValueError("missing isolated plugin adapter")
    with ExitStack() as resources:
        stage = resources.enter_context(overlay(adapter.source_root, patch)) if patch else None
        with adapter.plugin_context(stack, stage) as session:
            if session.applied != ids or (stage and session.loaded_root != stage):
                raise ValueError("adapter did not load reviewed assets")
            yield session
        if (
            session.removed != ids[::-1]
            or session.restored_hash != contract["workload"]["engine_config_hash"]
        ):
            raise ValueError("adapter rollback not verified")
