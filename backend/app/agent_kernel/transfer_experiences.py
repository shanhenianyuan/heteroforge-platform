"""Subtask-oriented cross-model experience distillation and retrieval."""
from __future__ import annotations
import hashlib, json, math, re
from ..models import AgentSkillCandidate, AgentTransferExperience, AgentTransferUsage
from .model_router import classify_task

STOP={"the","and","for","with","from","this","that","任务","需要","通过","以及","进行","可以","能力","系统"}

def terms(text: str):
    return {x for x in re.findall(r"[a-z][a-z0-9_+-]{1,}|[\u4e00-\u9fff]{2,}", (text or "").lower()) if x not in STOP}

def derive_experience(db, skill_id: int) -> AgentTransferExperience:
    skill=db.get(AgentSkillCandidate,skill_id)
    if not skill or skill.status != "verified": raise ValueError("experience extraction requires a cross-model verified Skill")
    validation=json.loads(skill.validation_json or "{}")
    endpoints=validation.get("endpoint_ids") or validation.get("verified_endpoint_ids") or []
    if len(set(int(x) for x in endpoints if str(x).isdigit())) < 2 or int(validation.get("case_count",0)) < 3:
        raise ValueError("cross-model transfer requires at least 3 independent cases and 2 model endpoints")
    content=skill.content.strip()
    if len(content)<100: raise ValueError("skill content is too short for a reusable subtask procedure")
    code_ratio=(content.count("```python")+content.count("```bash")+content.count("```sh"))/max(1,content.count("```"))
    if code_ratio > 0.5: raise ValueError("code-heavy Skills must first be decomposed into a verified text subtask procedure")
    desc=skill.description or skill.name
    spec_terms=terms(desc+" "+content[:2000])
    cases=max(3,int(validation.get("case_count",3)))
    # Evidence-based estimate: specific instructions with measurable coverage, not arbitrary genericity.
    specificity=min(1.0,len(spec_terms)/max(12, min(40, len(terms(content)))))
    abstractness=min(1.0, cases/6.0) * min(1.0, len(terms(content))/max(1,len(spec_terms)*1.5))
    utility=math.sqrt(max(0.0,specificity*abstractness))
    row=AgentTransferExperience(project_id=skill.project_id,source_skill_id=skill.id,
        task_category=classify_task(desc+" "+content[:1000]),subtask_type="text_procedure",name=skill.name,
        description=desc[:500],content=content,content_sha256=hashlib.sha256(content.encode()).hexdigest(),
        specificity_score=round(specificity,4),abstractness_score=round(abstractness,4),utility_score=round(utility,4),
        verified_endpoint_ids_json=json.dumps(sorted(set(int(x) for x in endpoints if str(x).isdigit()))),
        status="candidate")
    db.add(row); db.flush(); return row

def retrieve_experiences(db, project_id: int | None, prompt: str, task_category: str, limit: int=3):
    q=db.query(AgentTransferExperience).filter(AgentTransferExperience.status=="active",
        AgentTransferExperience.task_category==task_category)
    q=q.filter((AgentTransferExperience.project_id==project_id)|(AgentTransferExperience.project_id.is_(None))) if project_id else q.filter(AgentTransferExperience.project_id.is_(None))
    prompt_terms=terms(prompt)
    rows=[]
    for row in q.order_by(AgentTransferExperience.utility_score.desc(),AgentTransferExperience.success_count.desc()).limit(50).all():
        content_terms=terms(row.description+" "+row.content[:1800])
        overlap=len(prompt_terms & content_terms)/max(1,len(prompt_terms|content_terms))
        score=0.55*float(row.utility_score or 0)+0.35*overlap+0.10*(row.success_count/(row.success_count+row.failure_count+2))
        if overlap >= 0.025 or not prompt_terms: rows.append((score,row))
    rows.sort(key=lambda x:x[0],reverse=True)
    return [{"id":row.id,"name":row.name,"description":row.description,"content":row.content,
             "score":round(score,4),"content_sha256":row.content_sha256} for score,row in rows[:max(1,min(5,limit))]]

def record_usage(db, experience_id: int, run_id: int, endpoint_id: int | None):
    prior=db.query(AgentTransferUsage).filter_by(experience_id=experience_id,run_id=run_id).first()
    if prior:
        if endpoint_id is not None: prior.endpoint_id=endpoint_id
        db.flush(); return prior
    row=AgentTransferUsage(experience_id=experience_id,run_id=run_id,endpoint_id=endpoint_id,outcome="pending")
    db.add(row);db.flush();return row

def bind_run_endpoint(db, run_id: int, endpoint_id: int | None) -> int:
    """Attach experience usage to the actual selected executor model endpoint."""
    if not endpoint_id: return 0
    rows=db.query(AgentTransferUsage).filter_by(run_id=run_id).all()
    for usage in rows: usage.endpoint_id=int(endpoint_id)
    db.flush(); return len(rows)

def record_feedback(db, run_id: int, score: float):
    rows=db.query(AgentTransferUsage).filter_by(run_id=run_id).all()
    for usage in rows:
        exp=db.get(AgentTransferExperience,usage.experience_id)
        if not exp:continue
        normalized=max(0.0,min(1.0,float(score)))
        next_outcome="positive" if normalized>=0.75 else "negative" if normalized<=0.4 else "neutral"
        prior_outcome=usage.outcome
        if prior_outcome != next_outcome:
            if prior_outcome == "positive": exp.success_count=max(0,int(exp.success_count or 0)-1)
            elif prior_outcome == "negative": exp.failure_count=max(0,int(exp.failure_count or 0)-1)
            if next_outcome == "positive": exp.success_count+=1
            elif next_outcome == "negative": exp.failure_count+=1
        usage.score=normalized
        usage.outcome=next_outcome
    db.flush();return len(rows)
