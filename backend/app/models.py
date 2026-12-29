from datetime import datetime, timezone
from sqlalchemy import String, Integer, Float, Text, DateTime, ForeignKey, Boolean, UniqueConstraint, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship
from .db import Base

def now_utc():
    return datetime.now(timezone.utc)

class Project(Base):
    __tablename__ = "projects"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    model_name: Mapped[str] = mapped_column(String(160), default="Unspecified model")
    description: Mapped[str] = mapped_column(Text, default="")
    source_path: Mapped[str] = mapped_column(Text, default="")
    source_hash: Mapped[str] = mapped_column(String(64), default="")
    source_manifest_json: Mapped[str] = mapped_column(Text, default="{}")
    model_profile_json: Mapped[str] = mapped_column(Text, default="{}")
    last_diagnosed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), default="none")
    reference_hardware: Mapped[str] = mapped_column(String(80), default="NVIDIA")
    target_hardware_id: Mapped[int | None] = mapped_column(ForeignKey("hardware.id"), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="created")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)
    findings = relationship("Finding", back_populates="project", cascade="all, delete-orphan")
    tasks = relationship("Task", back_populates="project", cascade="all, delete-orphan")

class Hardware(Base):
    __tablename__ = "hardware"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vendor: Mapped[str] = mapped_column(String(80), nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    device_type: Mapped[str] = mapped_column(String(32), default="GPU")
    architecture: Mapped[str] = mapped_column(String(120), default="Unknown")
    sdk_name: Mapped[str] = mapped_column(String(120), default="Unknown")
    sdk_version: Mapped[str] = mapped_column(String(80), default="Unknown")
    driver_version: Mapped[str] = mapped_column(String(80), default="Unknown")
    memory_gb: Mapped[float] = mapped_column(Float, default=0)
    status: Mapped[str] = mapped_column(String(32), default="registered")
    is_demo: Mapped[bool] = mapped_column(Boolean, default=True)
    capabilities_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

class Finding(Base):
    __tablename__ = "findings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), nullable=False)
    code: Mapped[str] = mapped_column(String(40), nullable=False)
    severity: Mapped[str] = mapped_column(String(20), default="medium")
    category: Mapped[str] = mapped_column(String(80), default="compatibility")
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    detail: Mapped[str] = mapped_column(Text, default="")
    file_path: Mapped[str] = mapped_column(Text, default="")
    line_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    recommendation: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(24), default="open")
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    project = relationship("Project", back_populates="findings")

class Task(Base):
    __tablename__ = "tasks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id"), nullable=True)
    hardware_id: Mapped[int | None] = mapped_column(ForeignKey("hardware.id"), nullable=True)
    task_type: Mapped[str] = mapped_column(String(40), nullable=False)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="queued")
    progress: Mapped[int] = mapped_column(Integer, default=0)
    stage: Mapped[str] = mapped_column(String(120), default="Queued")
    logs_json: Mapped[str] = mapped_column(Text, default="[]")
    input_json: Mapped[str] = mapped_column(Text, default="{}")
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    checkpoint_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    project = relationship("Project", back_populates="tasks")

class Kernel(Base):
    __tablename__ = "kernels"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(180), nullable=False)
    operator: Mapped[str] = mapped_column(String(100), nullable=False)
    vendor: Mapped[str] = mapped_column(String(80), default="Portable")
    hardware: Mapped[str] = mapped_column(String(160), default="Any")
    language: Mapped[str] = mapped_column(String(80), default="Python")
    dtype: Mapped[str] = mapped_column(String(80), default="FP16")
    source_code: Mapped[str] = mapped_column(Text, default="")
    shape_profile: Mapped[str] = mapped_column(Text, default="General")
    correctness: Mapped[str] = mapped_column(String(24), default="unverified")
    latency_us: Mapped[float | None] = mapped_column(Float, nullable=True)
    version: Mapped[str] = mapped_column(String(40), default="0.1.0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id"), nullable=True)
    task_id: Mapped[int | None] = mapped_column(ForeignKey("tasks.id"), nullable=True)
    category: Mapped[str] = mapped_column(String(40), default="benchmark")
    name: Mapped[str] = mapped_column(String(180), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

class AgentSession(Base):
    __tablename__ = "agent_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id"), nullable=True)
    title: Mapped[str] = mapped_column(String(240), default="New agentic workspace")
    status: Mapped[str] = mapped_column(String(24), default="active")
    context_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)

class AgentMessage(Base):
    __tablename__ = "agent_messages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    role: Mapped[str] = mapped_column(String(24), nullable=False)
    content: Mapped[str] = mapped_column(Text, default="")
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

class AgentRun(Base):
    __tablename__ = "agent_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    user_message: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    checkpoint_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str] = mapped_column(Text, default="")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    model_endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="SET NULL"), nullable=True)
    model_task_category: Mapped[str] = mapped_column(String(48), default="general")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class AgentApproval(Base):
    __tablename__ = "agent_approvals"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, default="{}")
    run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, unique=True)
    status: Mapped[str] = mapped_column(String(24), default="pending")
    decision_note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AgentTraceEvent(Base):
    __tablename__ = "agent_trace_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(120), default="")
    status: Mapped[str] = mapped_column(String(24), default="ok")
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)

class AgentMemory(Base):
    """Governed long-term memory; original conversations remain immutable evidence."""
    __tablename__ = "agent_memories"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scope: Mapped[str] = mapped_column(String(24), default="project", index=True)  # session/project/workspace
    scope_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id"), nullable=True, index=True)
    session_id: Mapped[int | None] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=True, index=True)
    memory_type: Mapped[str] = mapped_column(String(24), default="episodic", index=True)  # working/episodic/semantic/procedural
    key: Mapped[str] = mapped_column(String(240), default="", index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[str] = mapped_column(Text, default="")
    tags_json: Mapped[str] = mapped_column(Text, default="[]")
    entities_json: Mapped[str] = mapped_column(Text, default="[]")
    provenance_json: Mapped[str] = mapped_column(Text, default="{}")
    source_run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(24), default="candidate", index=True)  # candidate/active/superseded/rejected/forgotten
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    importance: Mapped[float] = mapped_column(Float, default=0.5)
    version: Mapped[int] = mapped_column(Integer, default=1)
    access_count: Mapped[int] = mapped_column(Integer, default=0)
    last_accessed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentContextSnapshot(Base):
    __tablename__ = "agent_context_snapshots"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    strategy: Mapped[str] = mapped_column(String(40), default="evidence_preserving_compaction")
    summary: Mapped[str] = mapped_column(Text, default="")
    source_message_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    source_digest: Mapped[str] = mapped_column(String(64), default="")
    original_tokens: Mapped[int] = mapped_column(Integer, default=0)
    compressed_tokens: Mapped[int] = mapped_column(Integer, default=0)
    compression_ratio: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentSpan(Base):
    __tablename__ = "agent_spans"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    trace_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    span_id: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    parent_span_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), default="internal", index=True)
    status: Mapped[str] = mapped_column(String(24), default="running", index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    input_summary: Mapped[str] = mapped_column(Text, default="")
    output_summary: Mapped[str] = mapped_column(Text, default="")
    attributes_json: Mapped[str] = mapped_column(Text, default="{}")
    tokens_input: Mapped[int] = mapped_column(Integer, default=0)
    tokens_output: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)


class AgentEvaluation(Base):
    __tablename__ = "agent_evaluations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    dimension: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    evaluator: Mapped[str] = mapped_column(String(48), default="human")
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentModelEndpoint(Base):
    """Project-scoped model endpoint profile; credentials are referenced by env name only."""
    __tablename__ = "agent_model_endpoints"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), default="openai_compatible")
    base_url: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    api_key_env: Mapped[str] = mapped_column(String(128), default="")
    context_window: Mapped[int] = mapped_column(Integer, default=16000)
    max_output_tokens: Mapped[int] = mapped_column(Integer, default=4096)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    task_types_json: Mapped[str] = mapped_column(Text, default='["*"]')
    capabilities_json: Mapped[str] = mapped_column(Text, default="{}")
    verified_capabilities_json: Mapped[str] = mapped_column(Text, default="{}")
    stats_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentCodeChange(Base):
    """Reviewable code edit staged against a disposable project workspace."""
    __tablename__ = "agent_code_changes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    relative_path: Mapped[str] = mapped_column(Text, nullable=False)
    before_hash: Mapped[str] = mapped_column(String(64), default="")
    after_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    before_content: Mapped[str] = mapped_column(Text, default="")
    proposed_content: Mapped[str] = mapped_column(Text, nullable=False)
    diff_text: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentModelProbe(Base):
    """Asynchronous smoke-probe job executed only by the secret-bearing Agent Worker."""
    __tablename__ = "agent_model_probes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    endpoint_id: Mapped[int] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="CASCADE"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AgentReplaySuite(Base):
    """Versioned, project-scoped deterministic evaluation dataset for agent behavior."""
    __tablename__ = "agent_replay_suites"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(180), nullable=False)
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentReplayCase(Base):
    __tablename__ = "agent_replay_cases"
    __table_args__ = (UniqueConstraint("suite_id", "case_key", name="uq_replay_suite_case_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    suite_id: Mapped[int] = mapped_column(ForeignKey("agent_replay_suites.id", ondelete="CASCADE"), nullable=False, index=True)
    case_key: Mapped[str] = mapped_column(String(120), nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    assertions_json: Mapped[str] = mapped_column(Text, default="{}")
    tags_json: Mapped[str] = mapped_column(Text, default="[]")
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentBenchmarkRun(Base):
    __tablename__ = "agent_benchmark_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    suite_id: Mapped[int] = mapped_column(ForeignKey("agent_replay_suites.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    endpoint_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    skill_candidate_id: Mapped[int | None] = mapped_column(ForeignKey("agent_skill_candidates.id", ondelete="SET NULL"), nullable=True, index=True)
    # Immutable replay dataset captured at enqueue time; prevents queued evaluations
    # from silently changing when an operator edits the source suite.
    snapshot_json: Mapped[str] = mapped_column(Text, default="{}")
    evaluation_mode: Mapped[str] = mapped_column(String(24), default="strict", index=True)  # strict/triage
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str] = mapped_column(Text, default="")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AgentBenchmarkResult(Base):
    __tablename__ = "agent_benchmark_results"
    __table_args__ = (UniqueConstraint("benchmark_run_id", "case_id", "endpoint_id", "variant", name="uq_benchmark_case_endpoint_variant"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    benchmark_run_id: Mapped[int] = mapped_column(ForeignKey("agent_benchmark_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("agent_replay_cases.id", ondelete="CASCADE"), nullable=False, index=True)
    endpoint_id: Mapped[int] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="CASCADE"), nullable=False, index=True)
    variant: Mapped[str] = mapped_column(String(24), default="baseline")
    agent_run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    tool_count: Mapped[int] = mapped_column(Integer, default=0)
    checks_json: Mapped[str] = mapped_column(Text, default="{}")
    response_digest: Mapped[str] = mapped_column(String(64), default="")
    provider: Mapped[str] = mapped_column(String(160), default="")
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentModelCapabilityProfile(Base):
    __tablename__ = "agent_model_capability_profiles"
    __table_args__ = (UniqueConstraint("endpoint_id", "task_category", name="uq_endpoint_task_capability_profile"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    endpoint_id: Mapped[int] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="CASCADE"), nullable=False, index=True)
    task_category: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    score: Mapped[float] = mapped_column(Float, default=0.0)
    success_rate: Mapped[float] = mapped_column(Float, default=0.0)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    latency_p50_ms: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_level: Mapped[str] = mapped_column(String(16), default="low")
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentStrategyExperiment(Base):
    __tablename__ = "agent_strategy_experiments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(180), nullable=False)
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    baseline_config_json: Mapped[str] = mapped_column(Text, default="{}")
    candidate_config_json: Mapped[str] = mapped_column(Text, default="{}")
    candidate_pct: Mapped[int] = mapped_column(Integer, default=50)
    status: Mapped[str] = mapped_column(String(24), default="draft", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentStrategyAssignment(Base):
    __tablename__ = "agent_strategy_assignments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("agent_strategy_experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    variant: Mapped[str] = mapped_column(String(24), nullable=False)
    endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="SET NULL"), nullable=True)
    outcome_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    outcome_status: Mapped[str] = mapped_column(String(24), default="pending")
    assignment_key: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentStrategyPolicyStat(Base):
    """Pre-aggregated UCB statistics; read by Agent workers, written by policy workers."""
    __tablename__ = "agent_strategy_policy_stats"
    __table_args__ = (UniqueConstraint("experiment_id", "difficulty", "variant", name="uq_strategy_policy_stat_arm"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("agent_strategy_experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    difficulty: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    variant: Mapped[str] = mapped_column(String(24), nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    reward_sum: Mapped[float] = mapped_column(Float, default=0.0)
    reward_square_sum: Mapped[float] = mapped_column(Float, default=0.0)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentStrategyFeedbackEvent(Base):
    """Asynchronous strategy-learning inbox, coalesced to one event per Run."""
    __tablename__ = "agent_strategy_feedback_events"
    __table_args__ = (
        Index("ix_policy_feedback_claim", "status", "next_attempt_at", "created_at", "id"),
        Index("ix_policy_feedback_versions", "requested_version", "processed_version", "status"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    requested_version: Mapped[int] = mapped_column(Integer, default=1)
    processed_version: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    next_attempt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    last_error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentPolicyWorkerState(Base):
    """Small durable worker state for one-time legacy-stat bootstrap and observability."""
    __tablename__ = "agent_policy_worker_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    state_key: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)
    state_value: Mapped[str] = mapped_column(Text, default="{}")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentPolicySnapshot(Base):
    """Immutable, versioned policy payload. The state row stores only its small pointer."""
    __tablename__ = "agent_policy_snapshots"
    __table_args__ = (UniqueConstraint("snapshot_version", name="uq_agent_policy_snapshot_version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    snapshot_version: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)


class AgentSkillCandidate(Base):
    __tablename__ = "agent_skill_candidates"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    version: Mapped[str] = mapped_column(String(40), default="0.1.0")
    description: Mapped[str] = mapped_column(String(500), default="")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="draft", index=True)
    source_run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True)
    validation_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentTaskAssessment(Base):
    """Deterministic task difficulty assessment captured before an Agent run."""
    __tablename__ = "agent_task_assessments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    difficulty: Mapped[str] = mapped_column(String(24), default="standard", index=True)
    difficulty_score: Mapped[float] = mapped_column(Float, default=0.0)
    features_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentFailureCluster(Base):
    """Project-scoped recurring failure signature used to schedule evidence-preserving triage replay."""
    __tablename__ = "agent_failure_clusters"
    __table_args__ = (UniqueConstraint("project_id", "fingerprint", name="uq_agent_failure_project_fingerprint"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    difficulty: Mapped[str] = mapped_column(String(24), default="standard")
    error_family: Mapped[str] = mapped_column(String(64), default="runtime_error", index=True)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    signature_text: Mapped[str] = mapped_column(Text, default="")
    sample_count: Mapped[int] = mapped_column(Integer, default=0)
    replay_count: Mapped[int] = mapped_column(Integer, default=0)
    last_replay_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="open", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentFailureCase(Base):
    __tablename__ = "agent_failure_cases"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cluster_id: Mapped[int] = mapped_column(ForeignKey("agent_failure_clusters.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    error_text: Mapped[str] = mapped_column(Text, default="")
    tool_events_json: Mapped[str] = mapped_column(Text, default="[]")
    trace_digest: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentSkillDeployment(Base):
    """Skill deployment state supports deterministic canary assignment and rollback."""
    __tablename__ = "agent_skill_deployments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    skill_candidate_id: Mapped[int] = mapped_column(ForeignKey("agent_skill_candidates.id", ondelete="CASCADE"), nullable=False, index=True)
    baseline_skill_id: Mapped[int | None] = mapped_column(ForeignKey("agent_skill_candidates.id", ondelete="SET NULL"), nullable=True)
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    status: Mapped[str] = mapped_column(String(24), default="canary", index=True)
    rollout_pct: Mapped[int] = mapped_column(Integer, default=5)
    min_sample_count: Mapped[int] = mapped_column(Integer, default=20)
    max_regression_tolerance: Mapped[float] = mapped_column(Float, default=0.02)
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentSkillDeploymentAssignment(Base):
    __tablename__ = "agent_skill_deployment_assignments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    deployment_id: Mapped[int] = mapped_column(ForeignKey("agent_skill_deployments.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    variant: Mapped[str] = mapped_column(String(24), default="control")
    endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="SET NULL"), nullable=True)
    outcome_status: Mapped[str] = mapped_column(String(24), default="pending")
    outcome_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentTransferExperience(Base):
    """Subtask-level reusable experience distilled for cross-model transfer."""
    __tablename__ = "agent_transfer_experiences"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    source_skill_id: Mapped[int | None] = mapped_column(ForeignKey("agent_skill_candidates.id", ondelete="SET NULL"), nullable=True)
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    subtask_type: Mapped[str] = mapped_column(String(64), default="general")
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(String(500), default="")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    specificity_score: Mapped[float] = mapped_column(Float, default=0.0)
    abstractness_score: Mapped[float] = mapped_column(Float, default=0.0)
    utility_score: Mapped[float] = mapped_column(Float, default=0.0)
    verified_endpoint_ids_json: Mapped[str] = mapped_column(Text, default="[]")
    success_count: Mapped[int] = mapped_column(Integer, default=0)
    failure_count: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(24), default="candidate", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentTransferUsage(Base):
    __tablename__ = "agent_transfer_usages"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    experience_id: Mapped[int] = mapped_column(ForeignKey("agent_transfer_experiences.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="SET NULL"), nullable=True)
    outcome: Mapped[str] = mapped_column(String(24), default="pending")
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentKernelBenchmarkBaseline(Base):
    __tablename__ = "agent_kernel_benchmark_baselines"
    __table_args__ = (UniqueConstraint("hardware_id", "kernel_key", "workload_hash", "fingerprint_key", name="uq_kernel_baseline_identity"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    hardware_id: Mapped[int] = mapped_column(ForeignKey("hardware.id", ondelete="CASCADE"), nullable=False, index=True)
    kernel_key: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    workload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    fingerprint_key: Mapped[str] = mapped_column(String(64), nullable=False)
    hardware_fingerprint_json: Mapped[str] = mapped_column(Text, default="{}")
    p50_us: Mapped[float] = mapped_column(Float, default=0.0)
    p95_us: Mapped[float] = mapped_column(Float, default=0.0)
    repetitions: Mapped[int] = mapped_column(Integer, default=0)
    raw_artifact_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="candidate", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AgentKernelBenchmarkRecord(Base):
    __tablename__ = "agent_kernel_benchmark_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("hardware_execution_jobs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    baseline_id: Mapped[int | None] = mapped_column(ForeignKey("agent_kernel_benchmark_baselines.id", ondelete="SET NULL"), nullable=True)
    hardware_id: Mapped[int] = mapped_column(ForeignKey("hardware.id", ondelete="CASCADE"), nullable=False, index=True)
    kernel_key: Mapped[str] = mapped_column(String(160), nullable=False)
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    workload_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    p50_us: Mapped[float] = mapped_column(Float, default=0.0)
    p95_us: Mapped[float] = mapped_column(Float, default=0.0)
    repetitions: Mapped[int] = mapped_column(Integer, default=0)
    regression_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    gate_status: Mapped[str] = mapped_column(String(24), default="unbaselined", index=True)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    hardware_fingerprint_json: Mapped[str] = mapped_column(Text, default="{}")
    raw_artifact_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class HardwareExecutionJob(Base):
    __tablename__ = "hardware_execution_jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    hardware_id: Mapped[int] = mapped_column(ForeignKey("hardware.id", ondelete="RESTRICT"), nullable=False, index=True)
    task_id: Mapped[int | None] = mapped_column(ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True, index=True)
    operation: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    request_json: Mapped[str] = mapped_column(Text, default="{}")
    request_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    worker_id: Mapped[str] = mapped_column(String(120), default="")
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AgentControlPlaneRun(Base):
    """Central SuperAgent control record coordinating parallel run lanes."""
    __tablename__ = "agent_control_plane_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("agent_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    controller_version: Mapped[str] = mapped_column(String(32), default="super-agent-1.0")
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    difficulty: Mapped[str] = mapped_column(String(24), default="standard")
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)
    lane_states_json: Mapped[str] = mapped_column(Text, default='{"runtime":"active","oversight":"watching","rsi":"listening","coevolution":"ready"}')
    budgets_json: Mapped[str] = mapped_column(Text, default="{}")
    plan_json: Mapped[str] = mapped_column(Text, default="{}")
    latest_decision_json: Mapped[str] = mapped_column(Text, default="{}")
    last_review_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentOversightRecord(Base):
    """Supervisor observations and corrective recommendations over a Run."""
    __tablename__ = "agent_oversight_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    control_plane_id: Mapped[int] = mapped_column(ForeignKey("agent_control_plane_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    event_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    lane: Mapped[str] = mapped_column(String(24), default="oversight")
    severity: Mapped[str] = mapped_column(String(16), default="info", index=True)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(48), default="observe")
    status: Mapped[str] = mapped_column(String(24), default="observed", index=True)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    detail: Mapped[str] = mapped_column(Text, default="")
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    recommendation_json: Mapped[str] = mapped_column(Text, default="{}")
    rsi_processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    __table_args__ = (UniqueConstraint("run_id", "event_key", name="uq_oversight_run_event_key"),)


class AgentRuntimeDirective(Base):
    """Bounded supervisory hints consumed only at safe Agent loop boundaries."""
    __tablename__ = "agent_runtime_directives"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    oversight_record_id: Mapped[int | None] = mapped_column(ForeignKey("agent_oversight_records.id", ondelete="SET NULL"), nullable=True, index=True)
    directive_kind: Mapped[str] = mapped_column(String(32), default="hint")
    priority: Mapped[int] = mapped_column(Integer, default=50)
    instruction: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AgentRSIProposal(Base):
    """Evidence-backed self-improvement proposals; candidates never self-deploy."""
    __tablename__ = "agent_rsi_proposals"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    source_run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    source_oversight_id: Mapped[int | None] = mapped_column(ForeignKey("agent_oversight_records.id", ondelete="SET NULL"), nullable=True, unique=True)
    target_lane: Mapped[str] = mapped_column(String(32), default="runtime", index=True)
    proposal_type: Mapped[str] = mapped_column(String(48), default="execution_strategy")
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    hypothesis: Mapped[str] = mapped_column(Text, default="")
    proposal_json: Mapped[str] = mapped_column(Text, default="{}")
    evaluation_plan_json: Mapped[str] = mapped_column(Text, default="{}")
    evidence_digest: Mapped[str] = mapped_column(String(64), default="")
    status: Mapped[str] = mapped_column(String(24), default="candidate", index=True)
    decision_note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class AgentCoEvolutionTransfer(Base):
    """Central-supervised cross-model experience transfer and outcome record."""
    __tablename__ = "agent_coevolution_transfers"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    experience_id: Mapped[int] = mapped_column(ForeignKey("agent_transfer_experiences.id", ondelete="CASCADE"), nullable=False, index=True)
    source_endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="SET NULL"), nullable=True)
    target_endpoint_id: Mapped[int | None] = mapped_column(ForeignKey("agent_model_endpoints.id", ondelete="SET NULL"), nullable=True)
    task_category: Mapped[str] = mapped_column(String(48), default="general", index=True)
    transfer_mode: Mapped[str] = mapped_column(String(32), default="procedure")
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    outcome_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)
    __table_args__ = (UniqueConstraint("run_id", "experience_id", "target_endpoint_id", name="uq_coevolution_run_experience_target"),)


class ModelFactoryOptimizationJob(Base):
    """Domain-level optimization campaign owned by the Model Factory layer."""
    __tablename__ = "model_factory_optimization_jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    hardware_id: Mapped[int | None] = mapped_column(ForeignKey("hardware.id", ondelete="SET NULL"), nullable=True, index=True)
    created_by_run_id: Mapped[int | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"), nullable=True, index=True)
    module_type: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    objective: Mapped[str] = mapped_column(String(80), default="latency")
    status: Mapped[str] = mapped_column(String(24), default="proposed", index=True)
    workload_json: Mapped[str] = mapped_column(Text, default="{}")
    constraints_json: Mapped[str] = mapped_column(Text, default="{}")
    plan_json: Mapped[str] = mapped_column(Text, default="{}")
    baseline_json: Mapped[str] = mapped_column(Text, default="{}")
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    hardware_job_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class ModelFactoryOptimizationTrial(Base):
    __tablename__ = "model_factory_optimization_trials"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("model_factory_optimization_jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    candidate_key: Mapped[str] = mapped_column(String(120), nullable=False)
    config_json: Mapped[str] = mapped_column(Text, default="{}")
    correctness_json: Mapped[str] = mapped_column(Text, default="{}")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    evidence_digest: Mapped[str] = mapped_column(String(64), default="")
    gate_status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    __table_args__ = (UniqueConstraint("job_id", "candidate_key", name="uq_factory_job_candidate"),)


class WorkflowDefinition(Base):
    """Declarative, versioned workflow resource inspired by Kubernetes API objects."""
    __tablename__ = "workflow_definitions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    namespace: Mapped[str] = mapped_column(String(96), default="default", index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    display_name: Mapped[str] = mapped_column(String(240), default="")
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True)
    generation: Mapped[int] = mapped_column(Integer, default=1)
    resource_version: Mapped[int] = mapped_column(Integer, default=1)
    desired_state: Mapped[str] = mapped_column(String(24), default="present", index=True)
    spec_json: Mapped[str] = mapped_column(Text, default="{}")
    status: Mapped[str] = mapped_column(String(24), default="active", index=True)
    observed_generation: Mapped[int] = mapped_column(Integer, default=0)
    conditions_json: Mapped[str] = mapped_column(Text, default="[]")
    labels_json: Mapped[str] = mapped_column(Text, default="{}")
    annotations_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)
    __table_args__ = (UniqueConstraint("namespace", "name", name="uq_workflow_namespace_name"),)


class WorkflowRun(Base):
    """Immutable workflow run spec snapshot; execution is at-least-once and idempotency-keyed."""
    __tablename__ = "workflow_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    workflow_id: Mapped[int] = mapped_column(ForeignKey("workflow_definitions.id", ondelete="RESTRICT"), nullable=False, index=True)
    workflow_generation: Mapped[int] = mapped_column(Integer, nullable=False)
    namespace: Mapped[str] = mapped_column(String(96), default="default", index=True)
    status: Mapped[str] = mapped_column(String(24), default="queued", index=True)
    spec_snapshot_json: Mapped[str] = mapped_column(Text, default="{}")
    context_json: Mapped[str] = mapped_column(Text, default="{}")
    result_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str] = mapped_column(Text, default="")
    controller_owner: Mapped[str] = mapped_column(String(160), default="")
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class WorkflowNodeRun(Base):
    """Per-node reconciliation state; unique key prevents duplicate child tasks."""
    __tablename__ = "workflow_node_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    workflow_run_id: Mapped[int] = mapped_column(ForeignKey("workflow_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    node_id: Mapped[str] = mapped_column(String(64), nullable=False)
    node_type: Mapped[str] = mapped_column(String(96), nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="pending", index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    child_task_id: Mapped[int | None] = mapped_column(ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True, index=True)
    output_json: Mapped[str] = mapped_column(Text, default="{}")
    error: Mapped[str] = mapped_column(Text, default="")
    idempotency_key: Mapped[str] = mapped_column(String(160), nullable=False, unique=True)
    lease_owner: Mapped[str] = mapped_column(String(160), default="")
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)
    __table_args__ = (UniqueConstraint("workflow_run_id", "node_id", name="uq_workflow_run_node"),)


class WorkflowControllerState(Base):
    __tablename__ = "workflow_controller_state"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    controller_name: Mapped[str] = mapped_column(String(96), unique=True, nullable=False)
    instance_id: Mapped[str] = mapped_column(String(160), default="")
    status: Mapped[str] = mapped_column(String(24), default="starting")
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_reconcile_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    processed_total: Mapped[int] = mapped_column(Integer, default=0)
    error_total: Mapped[int] = mapped_column(Integer, default=0)
    details_json: Mapped[str] = mapped_column(Text, default="{}")


class AuditEvent(Base):
    """Security-relevant API audit trail; bearer credentials are never recorded."""
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    actor_role: Mapped[str] = mapped_column(String(24), default="anonymous", index=True)
    actor_fingerprint: Mapped[str] = mapped_column(String(24), default="")
    method: Mapped[str] = mapped_column(String(12), nullable=False)
    path: Mapped[str] = mapped_column(String(500), nullable=False, index=True)
    status_code: Mapped[int] = mapped_column(Integer, nullable=False)
    action_class: Mapped[str] = mapped_column(String(32), default="read")
    remote_addr_hash: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, index=True)

# Model-atom and inference-engine knowledge base. These tables store reviewed
# architecture units, upstream engine metadata, operator bindings and evidence edges.
class ModelAtomProfile(Base):
    __tablename__ = "model_atom_profiles"
    __table_args__ = (
        UniqueConstraint("atom_key", name="uq_model_atom_key"),
        UniqueConstraint("fingerprint", name="uq_model_atom_fingerprint"),
        Index("ix_model_atom_category_status", "category", "status"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    atom_key: Mapped[str] = mapped_column(String(120), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(180), nullable=False)
    category: Mapped[str] = mapped_column(String(60), nullable=False)
    fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    profile_json: Mapped[str] = mapped_column(Text, default="{}")
    aliases_json: Mapped[str] = mapped_column(Text, default="[]")
    source_refs_json: Mapped[str] = mapped_column(Text, default="[]")
    verification_status: Mapped[str] = mapped_column(String(32), default="pending_review")
    status: Mapped[str] = mapped_column(String(24), default="active")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class InferenceEngineProfile(Base):
    __tablename__ = "inference_engine_profiles"
    __table_args__ = (UniqueConstraint("engine_key", name="uq_inference_engine_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    engine_key: Mapped[str] = mapped_column(String(100), nullable=False)
    name: Mapped[str] = mapped_column(String(180), nullable=False)
    repository_url: Mapped[str] = mapped_column(Text, default="")
    documentation_url: Mapped[str] = mapped_column(Text, default="")
    license_id: Mapped[str] = mapped_column(String(80), default="see_upstream")
    profile_json: Mapped[str] = mapped_column(Text, default="{}")
    source_refs_json: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(24), default="catalogued")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class InferenceOperatorProfile(Base):
    __tablename__ = "inference_operator_profiles"
    __table_args__ = (UniqueConstraint("operator_key", name="uq_inference_operator_key"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    operator_key: Mapped[str] = mapped_column(String(120), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(180), nullable=False)
    category: Mapped[str] = mapped_column(String(60), nullable=False)
    profile_json: Mapped[str] = mapped_column(Text, default="{}")
    source_refs_json: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(24), default="catalogued")


class EngineOperatorBinding(Base):
    __tablename__ = "engine_operator_bindings"
    __table_args__ = (
        UniqueConstraint("engine_key", "operator_key", name="uq_engine_operator_binding"),
        Index("ix_engine_operator_binding_operator", "operator_key"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    engine_key: Mapped[str] = mapped_column(String(100), nullable=False)
    operator_key: Mapped[str] = mapped_column(String(120), nullable=False)
    support_status: Mapped[str] = mapped_column(String(40), default="documented")
    constraints_json: Mapped[str] = mapped_column(Text, default="{}")
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")


class ModelIntelligenceSnapshot(Base):
    __tablename__ = "model_intelligence_snapshots"
    __table_args__ = (
        UniqueConstraint("repository_id", "revision", "config_sha256", name="uq_model_intelligence_snapshot"),
        Index("ix_model_intelligence_snapshot_model", "model_id"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[str] = mapped_column(String(180), nullable=False)
    model_name: Mapped[str] = mapped_column(String(240), default="")
    repository_id: Mapped[str] = mapped_column(String(240), nullable=False)
    revision: Mapped[str] = mapped_column(String(160), nullable=False)
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    profile_json: Mapped[str] = mapped_column(Text, default="{}")
    extracted_atoms_json: Mapped[str] = mapped_column(Text, default="[]")
    source_refs_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class ModelKnowledgeRelation(Base):
    __tablename__ = "model_knowledge_relations"
    __table_args__ = (
        UniqueConstraint("source_type", "source_key", "relation", "target_type", "target_key", name="uq_model_knowledge_edge"),
        Index("ix_model_knowledge_edge_source", "source_type", "source_key"),
        Index("ix_model_knowledge_edge_target", "target_type", "target_key"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_type: Mapped[str] = mapped_column(String(48), nullable=False)
    source_key: Mapped[str] = mapped_column(String(240), nullable=False)
    relation: Mapped[str] = mapped_column(String(64), nullable=False)
    target_type: Mapped[str] = mapped_column(String(48), nullable=False)
    target_key: Mapped[str] = mapped_column(String(240), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    evidence_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

class KernelRSIEpisode(Base):
    __tablename__ = 'kernel_rsi_episodes'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey('projects.id'), index=True)
    hardware_id: Mapped[int] = mapped_column(ForeignKey('hardware.id'))
    contract_json: Mapped[str] = mapped_column(Text)
    budget: Mapped[int] = mapped_column(Integer)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)

class KernelRSITrial(Base):
    __tablename__ = 'kernel_rsi_trials'
    __table_args__ = (UniqueConstraint('episode_id','fingerprint'), UniqueConstraint('episode_id','ordinal'))
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    episode_id: Mapped[int] = mapped_column(ForeignKey('kernel_rsi_episodes.id'), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    fingerprint: Mapped[str] = mapped_column(String(64))
    hypothesis_json: Mapped[str] = mapped_column(Text)
    jobs_json: Mapped[str] = mapped_column(Text, default='{}')
    status: Mapped[str] = mapped_column(String(24), default='proposed')
    report_json: Mapped[str] = mapped_column(Text, default='{}')

class InferenceStrategyRevision(Base):
    __tablename__ = 'inference_strategy_revisions'
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey('projects.id', ondelete='CASCADE'), index=True)
    object_name: Mapped[str] = mapped_column(String(64))
    domain_json: Mapped[str] = mapped_column(Text)
    digest: Mapped[str] = mapped_column(String(64))
    parent_id: Mapped[int | None] = mapped_column(ForeignKey('inference_strategy_revisions.id'), nullable=True)
    evidence_job_id: Mapped[int | None] = mapped_column(ForeignKey('hardware_execution_jobs.id'), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    __table_args__ = (UniqueConstraint('project_id','digest',name='uq_inference_strategy_revision'),)


class ExecutionAtomProposal(Base):
    """Durable custom semantic selectors; published definitions are immutable."""
    __tablename__ = "execution_atom_proposals"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    atom_key: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    selector_key: Mapped[str] = mapped_column(String(260), unique=True, nullable=False)
    definition_json: Mapped[str] = mapped_column(Text, nullable=False)
    digest: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="candidate", index=True)
    review_note: Mapped[str] = mapped_column(Text, default="")
    reviewed_by: Mapped[str] = mapped_column(String(120), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ExecutionAtomEvidence(Base):
    """Link an existing source asset to a previously accepted, scoped RSI trial."""
    __tablename__ = "execution_atom_evidence"
    __table_args__ = (
        UniqueConstraint("trial_id", "kernel_id", "contract_digest", name="uq_execution_atom_evidence"),
        Index("ix_execution_atom_evidence_lookup", "contract_digest", "hardware_id"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    atom_key: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    atom_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    kernel_id: Mapped[int] = mapped_column(ForeignKey("kernels.id"), nullable=False)
    trial_id: Mapped[int] = mapped_column(ForeignKey("kernel_rsi_trials.id"), nullable=False)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), nullable=False)
    hardware_id: Mapped[int] = mapped_column(ForeignKey("hardware.id"), nullable=False)
    contract_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AlgorithmCandidate(Base):
    """Immutable selected joint-search contract and its scoped validation campaign."""
    __tablename__ = "algorithm_candidates"
    __table_args__ = (UniqueConstraint("project_id", "digest", name="uq_algorithm_candidate_identity"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True)
    hardware_id: Mapped[int] = mapped_column(ForeignKey("hardware.id"), nullable=False, index=True)
    digest: Mapped[str] = mapped_column(String(64), nullable=False)
    contract_json: Mapped[str] = mapped_column(Text, nullable=False)
    campaign_id: Mapped[int] = mapped_column(ForeignKey("model_factory_optimization_jobs.id"), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AlgorithmEvolutionRun(Base):
    __tablename__ = "algorithm_evolution_runs"
    __table_args__ = (UniqueConstraint("project_id","identity",name="uq_evolution_plan"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    identity: Mapped[str] = mapped_column(String(64))
    plan_json: Mapped[str] = mapped_column(Text)
    rounds_json: Mapped[str] = mapped_column(Text, default="[]")
    revision: Mapped[int] = mapped_column(default=1)
    __mapper_args__ = {"version_id_col":revision}
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now_utc)


class AlgorithmKnowledge(Base):
    __tablename__ = "algorithm_knowledge"
    digest: Mapped[str] = mapped_column(String(64),primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("algorithm_evolution_runs.id"),index=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("algorithm_candidates.id"))
    manifest_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),default=now_utc)


class InferencePlugin(Base):
    __tablename__ = "inference_plugins"
    __table_args__ = (UniqueConstraint("project_id","name","version",name="uq_inference_plugin_version"),)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), primary_key=True)
    digest: Mapped[str] = mapped_column(String(64),primary_key=True)
    name: Mapped[str] = mapped_column(String(96))
    version: Mapped[str] = mapped_column(String(40))
    manifest_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),default=now_utc)


class WorkloadSlice(Base):
    __tablename__ = "workload_slices"
    __table_args__ = (
        UniqueConstraint("project_id", "stream", "packet", name="uq_workload_packet"),
        Index("ix_workload_window", "project_id", "stream", "observed"),
        Index("ix_workload_retention", "observed"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    stream: Mapped[str] = mapped_column(String(64))
    packet: Mapped[str] = mapped_column(String(64))
    fingerprint: Mapped[str] = mapped_column(String(64))
    observed: Mapped[int] = mapped_column(Integer)
    identity: Mapped[str] = mapped_column(Text)
    counters: Mapped[str] = mapped_column(Text)


class OptimizationBudget(Base):
    __tablename__ = "optimization_budgets"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"),index=True)
    identity: Mapped[str] = mapped_column(String(64),unique=True)
    config_json: Mapped[str] = mapped_column(Text)
    ledger_json: Mapped[str] = mapped_column(Text,default="[]")
    revision: Mapped[int] = mapped_column(default=1)
    __mapper_args__ = {"version_id_col":revision}


class BudgetMember(Base):
    __tablename__ = "optimization_budget_members"
    run_id: Mapped[int] = mapped_column(ForeignKey("algorithm_evolution_runs.id"),primary_key=True)
    budget_id: Mapped[int] = mapped_column(ForeignKey("optimization_budgets.id"),index=True)


class ExperimentHub(Base):
    """One active, bounded experiment campaign per project. Preserve closed journals."""
    __tablename__ = "rsi_experiment_hubs"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), index=True)
    active_project: Mapped[int | None] = mapped_column(unique=True)
    journal: Mapped[str] = mapped_column(Text)
    revision: Mapped[int] = mapped_column(default=1)
    __mapper_args__ = {"version_id_col": revision}


class ExperimentDevice(Base):
    __tablename__ = "rsi_experiment_devices"
    device: Mapped[str] = mapped_column(String(144), primary_key=True)
    owner: Mapped[str] = mapped_column(String(64))
    hub_id: Mapped[int] = mapped_column(ForeignKey("rsi_experiment_hubs.id"), index=True)
    state: Mapped[str] = mapped_column(Text)
    revision: Mapped[int] = mapped_column(default=1)
    __mapper_args__ = {"version_id_col": revision}

class ServingMonitor(Base):
    __tablename__ = "serving_monitors"
    __table_args__ = (UniqueConstraint("project_id","name"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"),index=True)
    name: Mapped[str] = mapped_column(String(80))
    config: Mapped[str] = mapped_column(Text)
    history: Mapped[str] = mapped_column(Text,default="[]")
    due: Mapped[float] = mapped_column(Float,default=0,index=True)
    revision: Mapped[int] = mapped_column(default=1)
    __mapper_args__ = {"version_id_col": revision}

class FailureObservation(Base):
    """Append-only outcome of one hardware attempt or fenced lab ticket."""
    __tablename__ = "failure_observations"
    __table_args__ = (
        UniqueConstraint("project_id", "source"),
        Index("ix_failure_scope", "project_id", "scope", "id"),
        Index("ix_failure_recent", "project_id", "id"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id",ondelete="CASCADE"))
    scope: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(150))
    kind: Mapped[str] = mapped_column(String(32))
    payload: Mapped[str] = mapped_column(Text)
    checksum: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),default=now_utc)
