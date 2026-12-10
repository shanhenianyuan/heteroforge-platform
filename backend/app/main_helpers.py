import json
from sqlalchemy.orm import Session
from .models import Finding


def finding_dicts_for_project(db: Session, project_id: int):
    rows = db.query(Finding).filter(Finding.project_id == project_id).order_by(Finding.id.asc()).all()
    return [{
        "id": f.id, "code": f.code, "severity": f.severity, "category": f.category, "title": f.title,
        "detail": f.detail, "file_path": f.file_path, "line_number": f.line_number,
        "recommendation": f.recommendation, "status": f.status,
        "evidence": json.loads(f.evidence_json or "{}")
    } for f in rows]
