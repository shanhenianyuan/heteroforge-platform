"""Progressive-disclosure skill catalog inspired by modern coding-agent harnesses."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parent / "skills"
MANIFEST_PATH = SKILL_DIR / "manifest.json"


def _manifest() -> dict[str, Any]:
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"skills": []}
    except (OSError, json.JSONDecodeError):
        return {"skills": []}


def discover_skills(query: str = "", limit: int = 12, db=None, project_id: int | None = None) -> list[dict[str, Any]]:
    """Return small metadata cards; full skill bodies are only loaded on demand."""
    terms = {x.lower() for x in (query or "").replace("/", " ").replace("_", " ").split() if len(x) > 1}
    items = []
    for skill in _manifest().get("skills", []):
        name = str(skill.get("name", ""))
        description = str(skill.get("description", ""))
        tags = [str(x) for x in skill.get("tags", [])]
        haystack = " ".join([name, description, *tags]).lower()
        score = sum(2 if term in name.lower() else 1 for term in terms if term in haystack)
        if terms and score == 0:
            continue
        path = SKILL_DIR / str(skill.get("file", ""))
        if not path.is_file() or path.parent != SKILL_DIR:
            continue
        items.append({"name": name, "description": description, "tags": tags,
                      "version": str(skill.get("version", "1.0.0")),
                      "tools": list(skill.get("tools", [])), "estimated_tokens": int(skill.get("estimated_tokens", 0)),
                      "match_score": score})
    if db is not None:
        try:
            from ..models import AgentSkillCandidate
            q = db.query(AgentSkillCandidate).filter(AgentSkillCandidate.status == "active")
            q = q.filter((AgentSkillCandidate.project_id == project_id) | (AgentSkillCandidate.project_id.is_(None))) if project_id else q.filter(AgentSkillCandidate.project_id.is_(None))
            for row in q.order_by(AgentSkillCandidate.updated_at.desc()).all():
                haystack = " ".join([row.name, row.description]).lower()
                score = sum(2 if term in row.name.lower() else 1 for term in terms if term in haystack)
                if terms and score == 0: continue
                items.append({"name": row.name, "description": row.description, "tags": ["promoted", "project" if row.project_id else "workspace"],
                    "version": row.version, "tools": [], "estimated_tokens": max(1, len(row.content)//4), "match_score": score,
                    "source": "promoted_database_skill", "skill_id": row.id})
        except Exception:
            pass
    # Prefer promoted DB releases over same-named built-in skills at equal relevance.
    return sorted(items, key=lambda x: (-x["match_score"], 0 if x.get("source")=="promoted_database_skill" else 1, x["name"]))[:max(1, min(30, limit))]


def load_skill(name: str, max_chars: int = 16000, db=None, project_id: int | None = None) -> dict[str, Any]:
    if db is not None:
        try:
            from ..models import AgentSkillCandidate
            q = db.query(AgentSkillCandidate).filter(AgentSkillCandidate.name == name, AgentSkillCandidate.status == "active")
            q = q.filter((AgentSkillCandidate.project_id == project_id) | (AgentSkillCandidate.project_id.is_(None))) if project_id else q.filter(AgentSkillCandidate.project_id.is_(None))
            row = q.order_by(AgentSkillCandidate.updated_at.desc()).first()
            if row:
                content = row.content[:max(1000, min(24000, int(max_chars)))]
                return {"name": row.name, "version": row.version, "description": row.description, "content": content,
                    "content_sha256": hashlib.sha256(content.encode()).hexdigest(), "truncated": len(row.content)>len(content),
                    "original_chars": len(row.content), "loading_strategy": "progressive_disclosure", "source": "promoted_database_skill", "skill_id": row.id}
        except Exception:
            pass
    catalog = {x["name"]: x for x in _manifest().get("skills", [])}
    skill = catalog.get(name)
    if not skill:
        raise KeyError(f"skill not found: {name}")
    path = SKILL_DIR / str(skill.get("file", ""))
    if not path.is_file() or path.parent != SKILL_DIR:
        raise ValueError("skill manifest path is invalid")
    content = path.read_text(encoding="utf-8")
    original_chars = len(content)
    content = content[:max(1000, min(24000, int(max_chars)))]
    return {"name": name, "version": skill.get("version", "1.0.0"), "description": skill.get("description", ""),
            "content": content, "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "truncated": original_chars > len(content), "original_chars": original_chars,
            "loading_strategy": "progressive_disclosure", "source": "versioned_platform_skill"}
