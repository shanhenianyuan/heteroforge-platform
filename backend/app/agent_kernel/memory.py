from __future__ import annotations
import hashlib, json, math, re
from datetime import datetime, timezone, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import or_
from ..models import AgentMemory, AgentRun, AgentSession
from .redaction import redact_text, redact_payload

WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_./:-]{1,}|[\u4e00-\u9fff]{2,}")
STOP = {"的","了","以及","进行","这个","一个","需要","当前","通过","可以","我们","进行","模型","平台","任务","能够","是否","然后","this","that","with","from","into","have","will","your","agent"}

def _now(): return datetime.now(timezone.utc)

def _aware(value: datetime | None) -> datetime:
    if value is None: return _now()
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value
def terms(text: str) -> set[str]:
    return {x.lower() for x in WORD_RE.findall(text or "") if x.lower() not in STOP}
def estimate_tokens(text: str) -> int:
    return max(0, math.ceil(len((text or "").encode("utf-8")) / 3.2))
def _json(v, default):
    try: return json.loads(v) if v else default
    except Exception: return default

def create_memory(db: Session, *, scope: str, scope_id: int | None, project_id: int | None, session_id: int | None,
                  memory_type: str, key: str, content: str, tags: list[str] | None = None,
                  confidence: float = 0.6, importance: float = 0.5, source_run_id: int | None = None,
                  provenance: dict | None = None, status: str = "candidate",
                  expires_at: datetime | None = None) -> AgentMemory:
    if scope not in {"session", "project", "workspace"}: raise ValueError("invalid memory scope")
    if memory_type not in {"working", "episodic", "semantic", "procedural"}: raise ValueError("invalid memory type")
    if status not in {"candidate", "active"}: raise ValueError("invalid initial memory status")
    content = redact_text((content or "").strip())
    if not content: raise ValueError("memory content is required")
    if len(content) > 16000: raise ValueError("memory content exceeds 16000 characters")
    key = (key or "").strip()[:240]
    tags = sorted({str(x).strip().lower()[:48] for x in (tags or []) if str(x).strip()})[:32]
    confidence = max(0.0, min(1.0, float(confidence)))
    importance = max(0.0, min(1.0, float(importance)))
    filters = [AgentMemory.scope == scope, AgentMemory.scope_id == scope_id,
               AgentMemory.memory_type == memory_type, AgentMemory.status.in_(["candidate", "active"])]
    if key: filters.append(AgentMemory.key == key)
    previous = db.query(AgentMemory).filter(*filters).order_by(AgentMemory.version.desc()).first() if key else None
    if previous and previous.content.strip() == content:
        previous.importance = max(previous.importance, importance)
        previous.confidence = max(previous.confidence, confidence)
        previous.source_run_id = source_run_id or previous.source_run_id
        if expires_at is not None: previous.expires_at = expires_at
        previous.updated_at = _now()
        db.flush()
        return previous
    provenance = redact_payload(dict(provenance or {}))
    if previous:
        provenance["supersedes_id"] = previous.id
        # Working memory is a rolling session state, not an append-only pile.
        if memory_type == "working" and status == "active":
            previous.status = "superseded"
            previous.updated_at = _now()
    row = AgentMemory(scope=scope, scope_id=scope_id, project_id=project_id, session_id=session_id,
        memory_type=memory_type, key=key, content=content, summary=content[:1000], tags_json=json.dumps(tags, ensure_ascii=False),
        provenance_json=json.dumps(provenance, ensure_ascii=False, default=str), source_run_id=source_run_id,
        status=status, confidence=confidence, importance=importance, version=(previous.version + 1 if previous else 1),
        expires_at=expires_at)
    db.add(row); db.flush()
    return row


def expire_memories(db: Session) -> int:
    """Transition TTL-expired records out of the active retrieval corpus."""
    now = _now()
    rows = db.query(AgentMemory).filter(AgentMemory.status == "active", AgentMemory.expires_at.is_not(None), AgentMemory.expires_at <= now).all()
    for row in rows:
        row.status = "expired"
        row.updated_at = now
    if rows:
        db.flush()
    return len(rows)

def recall_memories(db: Session, query: str, *, session_id: int | None, project_id: int | None,
                    limit: int = 6, include_candidates: bool = False) -> list[dict]:
    expire_memories(db)
    statuses = ["active", "candidate"] if include_candidates else ["active"]
    q = db.query(AgentMemory).filter(AgentMemory.status.in_(statuses))
    scopes = []
    if session_id: scopes.append((AgentMemory.scope == "session") & (AgentMemory.scope_id == session_id))
    if project_id: scopes.append((AgentMemory.scope == "project") & (AgentMemory.scope_id == project_id))
    scopes.append(AgentMemory.scope == "workspace")
    q = q.filter(or_(*scopes))
    records = q.order_by(AgentMemory.updated_at.desc()).limit(500).all()
    query_terms = terms(query)
    now = _now()
    # Lightweight BM25-style term weighting; no embedding dependency is required.
    document_terms = [terms(" ".join([r.key, r.content, " ".join(_json(r.tags_json, []))])) for r in records]
    doc_freq = {term: sum(term in terms_set for terms_set in document_terms) for term in query_terms}
    average_length = sum(max(1, len(x)) for x in document_terms) / max(1, len(document_terms))
    ranked = []
    for row, body_terms in zip(records, document_terms):
        tags = set(_json(row.tags_json, []))
        overlap = len(query_terms & body_terms) / max(1, len(query_terms))
        tag_hits = sum(term in tags or any(tag.endswith(":" + term) for tag in tags) for term in query_terms)
        phrase = 1.0 if query and query.strip().lower() in (row.content or "").lower() else 0.0
        bm25 = 0.0
        length_norm = 0.75 + 0.25 * (len(body_terms) / max(1.0, average_length))
        for term in query_terms & body_terms:
            inverse = math.log(1.0 + (len(records) - doc_freq.get(term, 0) + 0.5) / (doc_freq.get(term, 0) + 0.5))
            bm25 += inverse * 2.2 / (1.2 * length_norm + 1.0)
        lexical = min(1.0, bm25 / max(1.0, len(query_terms)))
        age_days = max(0.0, (now - _aware(row.last_accessed_at or row.updated_at or row.created_at)).total_seconds() / 86400)
        recency = math.exp(-age_days / (12.0 if row.memory_type == "working" else 45.0))
        candidate_penalty = 0.25 if row.status == "candidate" else 1.0
        type_weight = {"working":1.12, "procedural":1.10, "semantic":1.04, "episodic":0.96}.get(row.memory_type, 1.0)
        scope_weight = {"session":1.08, "project":1.04, "workspace":0.96}.get(row.scope, 1.0)
        score = candidate_penalty * type_weight * scope_weight * (0.30 * overlap + 0.23 * lexical + 0.12 * min(1.0, tag_hits/max(1,len(query_terms))) + 0.10 * phrase + 0.13 * row.confidence + 0.08 * row.importance + 0.04 * recency)
        if not query_terms: score = candidate_penalty * (0.5 * row.importance + 0.3 * row.confidence + 0.2 * recency)
        if score <= 0.02: continue
        ranked.append((score, row))
    ranked.sort(key=lambda x: (-x[0], -x[1].importance, -x[1].updated_at.timestamp()))
    output=[]
    for score,row in ranked[:max(1,min(20,limit))]:
        row.access_count += 1; row.last_accessed_at = now
        output.append({"id":row.id,"scope":row.scope,"memory_type":row.memory_type,"key":row.key,"content":row.content[:1800],
            "tags":_json(row.tags_json,[]),"confidence":row.confidence,"importance":row.importance,"status":row.status,
            "score":round(score,4),"version":row.version,"source_run_id":row.source_run_id})
    db.flush()
    return output

def record_working_memory(db: Session, session_id: int, run_id: int, user_goal: str, project_id: int | None = None, ttl_hours: int = 36) -> AgentMemory | None:
    """Maintain one expiring, session-scoped working-memory entry for continuity."""
    session = db.get(AgentSession, session_id)
    if not session: return None
    goal = redact_text((user_goal or "").strip())[:3000]
    if not goal: return None
    return create_memory(db, scope="session", scope_id=session_id, project_id=project_id, session_id=session_id,
        memory_type="working", key="active_task_context", content=f"最近任务目标：\n{goal}",
        tags=["short_term", "active_task"], confidence=.98, importance=.95, source_run_id=run_id,
        provenance={"kind":"rolling_working_memory", "ttl_hours":ttl_hours}, status="active",
        expires_at=_now()+timedelta(hours=max(1,min(168,int(ttl_hours)))))

def record_episode(db: Session, session_id: int, run_id: int, user_goal: str, outcome: str, tool_events: list[dict], provider: str) -> AgentMemory | None:
    session = db.get(AgentSession, session_id)
    if not session: return None
    events = tool_events[:24]
    tools = [str(x.get("tool")) for x in events if x.get("tool")]
    tags = ["agent_run", f"provider:{provider[:32]}"] + [f"tool:{x}" for x in sorted(set(tools))[:10]]
    failures = sum(1 for x in events if isinstance(x.get("result"),dict) and x["result"].get("error"))
    sequence = tools[:16]
    goal_terms = sorted(terms(user_goal))[:16]
    outcome_class = "fallback" if provider == "rule_based_fallback" else ("tool_errors" if failures else ("tool_workflow" if tools else "analysis"))
    content = redact_text(f"目标：{user_goal[:2000]}\n结果：{outcome[:4500]}\n执行工具：{', '.join(tools) if tools else '无'}\n提供方：{provider}")
    scope = "project" if session.project_id else "session"
    scope_id = session.project_id if session.project_id else session.id
    digest = hashlib.sha256((str(run_id) + content).encode()).hexdigest()[:20]
    return create_memory(db, scope=scope, scope_id=scope_id, project_id=session.project_id, session_id=session_id,
        memory_type="episodic", key=f"run:{run_id}:{digest}", content=content, tags=tags + [f"goal:{x}" for x in goal_terms[:8]],
        confidence=0.55 if not failures else 0.35, importance=0.45, source_run_id=run_id,
        provenance={"kind":"auto_episode", "provider":provider, "tool_count":len(tools),
                    "tool_sequence":sequence, "tool_failures":failures, "goal_terms":goal_terms, "outcome_class":outcome_class},
        status="active" if provider != "rule_based_fallback" else "candidate")

def consolidate_episodes(db: Session, *, project_id: int | None, session_id: int | None = None) -> dict:
    """Create procedural candidates only from repeated, error-free, identical tool sequences.

    This is deliberately conservative: it does not infer a successful procedure from
    tool popularity alone. Candidates still require human review before normal recall.
    """
    q=db.query(AgentMemory).filter(AgentMemory.memory_type=="episodic", AgentMemory.status=="active")
    if project_id: q=q.filter(AgentMemory.project_id==project_id)
    elif session_id: q=q.filter(AgentMemory.session_id==session_id)
    rows=q.order_by(AgentMemory.created_at.desc()).limit(300).all()
    groups: dict[tuple[str,...], list[tuple[AgentMemory,dict]]] = {}
    for row in rows:
        provenance=_json(row.provenance_json,{})
        sequence=tuple(str(x) for x in provenance.get("tool_sequence",[])[:16])
        if len(sequence)<2 or provenance.get("tool_failures",0)>0 or provenance.get("outcome_class") not in {"tool_workflow","analysis"}:
            continue
        groups.setdefault(sequence,[]).append((row,provenance))
    candidates=[]
    for sequence, evidence in groups.items():
        distinct_runs={row.source_run_id for row,_ in evidence if row.source_run_id is not None}
        if len(distinct_runs)>=3:
            candidates.append((len(distinct_runs),sequence,evidence))
    if not candidates:
        return {"created":0,"message":"尚无足够的重复成功工具链；需要至少 3 次无工具错误且工具序列一致的可追溯经历。"}
    candidates.sort(key=lambda x:(-x[0],x[1]))
    count,sequence,evidence=candidates[0]
    key="consolidated:tool-chain:"+"->".join(sequence)
    sample_goals=[]
    for row,prov in evidence[:5]:
        goal_terms=prov.get("goal_terms") or []
        if goal_terms: sample_goals.append("/".join(goal_terms[:6]))
    body=("从重复、无工具错误的 Agent 研发经历中提取的待审核程序性经验：\n"
          + "推荐工具顺序：" + " → ".join(sequence) + "\n"
          + f"独立运行次数：{count}\n"
          + "目标特征样本：" + "；".join(sample_goals[:5]))
    existing=db.query(AgentMemory).filter(AgentMemory.key==key,AgentMemory.scope==("project" if project_id else "session"),
        AgentMemory.scope_id==(project_id or session_id),AgentMemory.status.in_(["candidate","active"])).first()
    if existing and existing.content==body: return {"created":0,"memory_id":existing.id,"message":"相同工具链经验已存在。"}
    row=create_memory(db,scope="project" if project_id else "session",scope_id=project_id or session_id,
        project_id=project_id,session_id=session_id,memory_type="procedural",key=key,content=body,
        tags=["consolidated","verified_tool_chain"]+[f"tool:{x}" for x in sequence],
        confidence=min(.94,.65+count/30),importance=.85,
        provenance={"episode_ids":[x.id for x,_ in evidence[:100]],"source_run_ids":sorted(distinct_runs),
                    "evidence_count":count,"tool_sequence":list(sequence),"promotion_policy":"human_review_required"},status="candidate")
    return {"created":1,"memory_id":row.id,"status":"candidate","evidence_count":count,
            "message":"已生成程序性记忆候选；它只总结重复且无工具错误的执行序列，审核通过后才进入正式经验库。"}

def decide_memory(db: Session, memory_id: int, decision: str, note: str = "") -> AgentMemory:
    row=db.get(AgentMemory,memory_id)
    if not row: raise ValueError("memory not found")
    if row.status!="candidate": raise ValueError("only candidate memories can be reviewed")
    if decision not in {"approve","reject"}: raise ValueError("decision must be approve or reject")
    if decision=="reject": row.status="rejected"
    else:
        provenance=_json(row.provenance_json,{})
        supersedes=provenance.get("supersedes_id")
        if supersedes:
            old=db.get(AgentMemory,int(supersedes))
            if old and old.status=="active": old.status="superseded"
        row.status="active"; row.confidence=max(row.confidence,.8)
    provenance=_json(row.provenance_json,{})
    provenance["review"]={"decision":decision,"note":note[:1000],"at":_now().isoformat()}
    row.provenance_json=json.dumps(provenance,ensure_ascii=False)
    row.updated_at=_now();db.flush();return row

def forget_memory(db: Session, memory_id: int) -> AgentMemory:
    row=db.get(AgentMemory,memory_id)
    if not row: raise ValueError("memory not found")
    row.status="forgotten"; row.updated_at=_now();db.flush();return row


def memory_dict(row: AgentMemory) -> dict:
    return {"id":row.id,"scope":row.scope,"scope_id":row.scope_id,"project_id":row.project_id,"session_id":row.session_id,
        "memory_type":row.memory_type,"key":row.key,"content":row.content,"summary":row.summary,"tags":_json(row.tags_json,[]),
        "provenance":_json(row.provenance_json,{}),"source_run_id":row.source_run_id,"status":row.status,
        "confidence":row.confidence,"importance":row.importance,"version":row.version,"access_count":row.access_count,
        "created_at":row.created_at.isoformat() if row.created_at else None,"updated_at":row.updated_at.isoformat() if row.updated_at else None,
        "last_accessed_at":row.last_accessed_at.isoformat() if row.last_accessed_at else None,
        "expires_at":row.expires_at.isoformat() if row.expires_at else None}
