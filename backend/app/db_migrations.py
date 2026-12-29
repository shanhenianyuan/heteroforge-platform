"""Single-writer schema migration entrypoint.

API/Worker processes never run DDL in production. The Compose migrate service runs
this command once before application services become ready.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection

from .db import Base, engine
from . import models as _models  # noqa: F401 - register all mapped tables

SCHEMA_VERSION = "1.0.34"
FAILURE_REVISION = "2026-12-29-0013-failure-observations"
FAILURE_CHECKSUM = hashlib.sha256(FAILURE_REVISION.encode()).hexdigest()
MONITOR_REVISION = "2026-12-25-0012-serving-monitor"
MONITOR_CHECKSUM = hashlib.sha256(MONITOR_REVISION.encode()).hexdigest()
HUB_REVISION = "2026-12-25-0011-rsi-resource-hub"
HUB_CHECKSUM = hashlib.sha256((HUB_REVISION+"-v1").encode()).hexdigest()
BUDGET_REVISION = "2026-12-22-0010-global-optimization-budget"
BUDGET_CHECKSUM = hashlib.sha256((BUDGET_REVISION+"-v1").encode()).hexdigest()
WORKLOAD_REVISION = "2026-12-22-0009-workload-slices"
WORKLOAD_CHECKSUM = hashlib.sha256((WORKLOAD_REVISION+"-v1").encode()).hexdigest()
PLUGIN_REVISION = "2026-12-21-0008-inference-plugins"
PLUGIN_CHECKSUM = hashlib.sha256((PLUGIN_REVISION+"-immutable-manifests-v1").encode()).hexdigest()
PREVIOUS_REVISION = "2026-12-03-0002-production-reconciliation-hardening"
PREVIOUS_REVISION_PLAN = (
    "workflow-definition-generation-reconciliation",
    "graceful-workflow-deletion-finalizer",
    "completed-with-errors-terminal-state",
    "control-plane-operational-indexes",
)
PREVIOUS_REVISION_CHECKSUM = hashlib.sha256(
    (PREVIOUS_REVISION + "\n" + "\n".join(PREVIOUS_REVISION_PLAN)).encode("utf-8")
).hexdigest()
REVISION = "2026-12-10-0003-model-atom-engine-knowledge-graph"
MIGRATION_PLAN = (
    "persistent-model-atom-profiles-with-semantic-deduplication",
    "persistent-inference-engine-and-operator-catalog",
    "immutable-model-intelligence-snapshots",
    "evidence-bearing-model-hardware-engine-knowledge-relations",
)
REVISION_CHECKSUM = hashlib.sha256(
    (REVISION + "\n" + "\n".join(MIGRATION_PLAN)).encode("utf-8")
).hexdigest()


RSI_REVISION = "2026-12-15-0004-kernel-rsi"
RSI_CHECKSUM = hashlib.sha256((RSI_REVISION + "\nepisode-trial-ledger").encode()).hexdigest()
EXECUTION_ATOM_REVISION = "2026-12-16-0005-execution-atoms"
EXECUTION_ATOM_CHECKSUM = hashlib.sha256((EXECUTION_ATOM_REVISION + "\nreviewed-selectors\nsigned-kernel-history").encode()).hexdigest()


ALGORITHM_ATOM_REVISION = "2026-12-17-0006-algorithm-atoms"
ALGORITHM_ATOM_CHECKSUM = hashlib.sha256((ALGORITHM_ATOM_REVISION + "\nimmutable-joint-candidate-campaign-binding").encode()).hexdigest()


EVOLUTION_REVISION = "2026-12-18-0007-algorithm-evolution"
EVOLUTION_CHECKSUM = hashlib.sha256((EVOLUTION_REVISION+"-runs-knowledge-v1").encode()).hexdigest()


def _apply_legacy_additions(conn: Connection) -> None:
    inspector = inspect(conn)
    tables = set(inspector.get_table_names())
    if "projects" not in tables:
        return
    columns = {c["name"] for c in inspector.get_columns("projects")}
    timestamp_type = "TIMESTAMP WITH TIME ZONE NULL" if conn.dialect.name == "postgresql" else "TIMESTAMP NULL"
    additions = {
        "source_hash": "VARCHAR(64) NOT NULL DEFAULT ''",
        "source_manifest_json": "TEXT NOT NULL DEFAULT '{}'",
        "model_profile_json": "TEXT NOT NULL DEFAULT '{}'",
        "last_diagnosed_at": timestamp_type,
    }
    for name, ddl in additions.items():
        if name not in columns:
            conn.execute(text(f"ALTER TABLE projects ADD COLUMN {name} {ddl}"))

    for table_name in ("agent_messages", "agent_approvals", "agent_runs"):
        if table_name not in tables:
            continue
        existing = {c["name"] for c in inspect(conn).get_columns(table_name)}
        if table_name in {"agent_messages", "agent_approvals"} and "run_id" not in existing:
            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN run_id INTEGER NULL"))
        if table_name == "agent_runs":
            if "heartbeat_at" not in existing:
                conn.execute(text(f"ALTER TABLE agent_runs ADD COLUMN heartbeat_at {timestamp_type}"))
            if "checkpoint_json" not in existing:
                conn.execute(text("ALTER TABLE agent_runs ADD COLUMN checkpoint_json TEXT NOT NULL DEFAULT '{}'"))
            if "model_endpoint_id" not in existing:
                conn.execute(text("ALTER TABLE agent_runs ADD COLUMN model_endpoint_id INTEGER NULL"))
            if "model_task_category" not in existing:
                conn.execute(text("ALTER TABLE agent_runs ADD COLUMN model_task_category VARCHAR(48) NOT NULL DEFAULT 'general'"))
    indexes = [
        "CREATE INDEX IF NOT EXISTS ix_agent_messages_run_id ON agent_messages (run_id)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_approvals_run_id ON agent_approvals (run_id) WHERE run_id IS NOT NULL",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_replay_suite_case_key ON agent_replay_cases (suite_id, case_key)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_benchmark_case_endpoint_variant ON agent_benchmark_results (benchmark_run_id, case_id, endpoint_id, variant)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_endpoint_task_capability_profile ON agent_model_capability_profiles (endpoint_id, task_category)",
    ]
    for statement in indexes:
        # Index target may not exist in databases created by very old versions.
        try:
            conn.execute(text(statement))
        except Exception:
            # Do not silently ignore an index failure on tables that do exist.
            target = statement.split(" ON ", 1)[1].split(" ", 1)[0] if " ON " in statement else ""
            if target and target in set(inspect(conn).get_table_names()):
                raise

    if "agent_benchmark_runs" in tables:
        cols = {c["name"] for c in inspect(conn).get_columns("agent_benchmark_runs")}
        if "snapshot_json" not in cols:
            conn.execute(text("ALTER TABLE agent_benchmark_runs ADD COLUMN snapshot_json TEXT NOT NULL DEFAULT '{}'"))
        if "evaluation_mode" not in cols:
            conn.execute(text("ALTER TABLE agent_benchmark_runs ADD COLUMN evaluation_mode VARCHAR(24) NOT NULL DEFAULT 'strict'"))


def upgrade() -> dict:
    lock_acquired = False
    with engine.connect() as connection:
        if connection.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_lock(817263501)"))
            connection.commit()
            lock_acquired = True
        try:
            # Verify any known prior revision before DDL. A changed historical
            # migration must never be silently treated as compatible.
            existing_tables = set(inspect(connection).get_table_names())
            if "schema_migrations" in existing_tables:
                known = dict(connection.execute(text("SELECT revision, checksum FROM schema_migrations")).all())
                previous_checksum = known.get(PREVIOUS_REVISION)
                if previous_checksum and previous_checksum != PREVIOUS_REVISION_CHECKSUM:
                    raise RuntimeError("previous schema migration checksum mismatch; refuse to continue")
                if RSI_REVISION in known and known[RSI_REVISION] != RSI_CHECKSUM:
                    raise RuntimeError("RSI migration checksum mismatch")
                if EXECUTION_ATOM_REVISION in known and known[EXECUTION_ATOM_REVISION] != EXECUTION_ATOM_CHECKSUM:
                    raise RuntimeError("Execution atom migration checksum mismatch")
                if ALGORITHM_ATOM_REVISION in known and known[ALGORITHM_ATOM_REVISION] != ALGORITHM_ATOM_CHECKSUM:
                    raise RuntimeError("Algorithm atom migration checksum mismatch")
                if known.get(EVOLUTION_REVISION, EVOLUTION_CHECKSUM) != EVOLUTION_CHECKSUM:
                    raise RuntimeError("Evolution migration checksum mismatch")
                if known.get(PLUGIN_REVISION,PLUGIN_CHECKSUM)!=PLUGIN_CHECKSUM:
                    raise RuntimeError("Plugin migration checksum mismatch")
                if known.get(WORKLOAD_REVISION,WORKLOAD_CHECKSUM)!=WORKLOAD_CHECKSUM:
                    raise RuntimeError("Workload migration checksum mismatch")
                if known.get(FAILURE_REVISION,FAILURE_CHECKSUM)!=FAILURE_CHECKSUM:
                    raise RuntimeError("failure observation migration checksum mismatch")
                if known.get(MONITOR_REVISION,MONITOR_CHECKSUM)!=MONITOR_CHECKSUM:
                    raise RuntimeError("Serving monitor migration checksum mismatch")
                if known.get(HUB_REVISION,HUB_CHECKSUM)!=HUB_CHECKSUM:
                    raise RuntimeError("Experiment hub migration checksum mismatch")
                if known.get(BUDGET_REVISION,BUDGET_CHECKSUM)!=BUDGET_CHECKSUM:
                    raise RuntimeError("Budget migration checksum mismatch")
                current_checksum = known.get(REVISION)
                if current_checksum and current_checksum != REVISION_CHECKSUM:
                    raise RuntimeError("current schema migration checksum mismatch; refuse to continue")
            # create_all creates new tables but does not mutate existing table columns.
            Base.metadata.create_all(bind=connection)
            connection.commit()
            with connection.begin():
                connection.execute(text("CREATE TABLE IF NOT EXISTS schema_migrations (revision VARCHAR(128) PRIMARY KEY, checksum VARCHAR(64) NOT NULL, applied_at TIMESTAMP WITH TIME ZONE NOT NULL)" if connection.dialect.name == "postgresql" else "CREATE TABLE IF NOT EXISTS schema_migrations (revision VARCHAR(128) PRIMARY KEY, checksum VARCHAR(64) NOT NULL, applied_at TIMESTAMP NOT NULL)"))
                existing = connection.execute(text("SELECT checksum FROM schema_migrations WHERE revision=:revision"), {"revision": REVISION}).scalar_one_or_none()
                if existing and existing != REVISION_CHECKSUM:
                    raise RuntimeError("schema migration checksum mismatch; refuse to continue")
                if not existing:
                    _apply_legacy_additions(connection)
                    connection.execute(text("INSERT INTO schema_migrations (revision, checksum, applied_at) VALUES (:revision,:checksum,:applied_at)"),
                                       {"revision": REVISION, "checksum": REVISION_CHECKSUM, "applied_at": datetime.now(timezone.utc)})
                rsi = connection.execute(text("SELECT checksum FROM schema_migrations WHERE revision=:revision"), {"revision": RSI_REVISION}).scalar_one_or_none()
                if not rsi:
                    connection.execute(text("INSERT INTO schema_migrations (revision, checksum, applied_at) VALUES (:revision,:checksum,:applied_at)"), {"revision":RSI_REVISION,"checksum":RSI_CHECKSUM,"applied_at":datetime.now(timezone.utc)})
                current = connection.execute(text("SELECT checksum FROM schema_migrations WHERE revision=:revision"), {"revision":EXECUTION_ATOM_REVISION}).scalar_one_or_none()
                if not current:
                    connection.execute(text("INSERT INTO schema_migrations (revision, checksum, applied_at) VALUES (:revision, :checksum, :applied_at)"), {"revision":EXECUTION_ATOM_REVISION,"checksum":EXECUTION_ATOM_CHECKSUM,"applied_at":datetime.now(timezone.utc)})
                current = connection.execute(text("SELECT checksum FROM schema_migrations WHERE revision=:revision"), {"revision":ALGORITHM_ATOM_REVISION}).scalar_one_or_none()
                if not current:
                    connection.execute(text("INSERT INTO schema_migrations (revision, checksum, applied_at) VALUES (:revision, :checksum, :applied_at)"), {"revision":ALGORITHM_ATOM_REVISION,"checksum":ALGORITHM_ATOM_CHECKSUM,"applied_at":datetime.now(timezone.utc)})
                if not connection.execute(text("SELECT 1 FROM schema_migrations WHERE revision=:r"),{"r":EVOLUTION_REVISION}).scalar():
                    connection.execute(text("INSERT INTO schema_migrations (revision,checksum,applied_at) VALUES (:r,:c,:t)"),{"r":EVOLUTION_REVISION,"c":EVOLUTION_CHECKSUM,"t":datetime.now(timezone.utc)})
                if not connection.execute(text("SELECT 1 FROM schema_migrations WHERE revision=:r"),{"r":PLUGIN_REVISION}).scalar():
                    connection.execute(text("INSERT INTO schema_migrations (revision,checksum,applied_at) VALUES (:r,:c,:t)"),{"r":PLUGIN_REVISION,"c":PLUGIN_CHECKSUM,"t":datetime.now(timezone.utc)})
                if not connection.execute(text("SELECT 1 FROM schema_migrations WHERE revision=:r"),{"r":WORKLOAD_REVISION}).scalar():
                    connection.execute(text("INSERT INTO schema_migrations (revision,checksum,applied_at) VALUES (:r,:c,:t)"),{"r":WORKLOAD_REVISION,"c":WORKLOAD_CHECKSUM,"t":datetime.now(timezone.utc)})
                if not connection.execute(text("SELECT 1 FROM schema_migrations WHERE revision=:r"),{"r":BUDGET_REVISION}).scalar():
                    connection.execute(text("INSERT INTO schema_migrations (revision,checksum,applied_at) VALUES (:r,:c,:t)"),{"r":BUDGET_REVISION,"c":BUDGET_CHECKSUM,"t":datetime.now(timezone.utc)})
                if not connection.execute(text("SELECT 1 FROM schema_migrations WHERE revision=:r"),{"r":HUB_REVISION}).scalar():
                    connection.execute(text("INSERT INTO schema_migrations (revision,checksum,applied_at) VALUES (:r,:c,:t)"),{"r":HUB_REVISION,"c":HUB_CHECKSUM,"t":datetime.now(timezone.utc)})
                if not connection.execute(text("SELECT 1 FROM schema_migrations WHERE revision=:r"),{"r":MONITOR_REVISION}).scalar():
                    connection.execute(text("INSERT INTO schema_migrations (revision,checksum,applied_at) VALUES (:r,:c,:t)"),{"r":MONITOR_REVISION,"c":MONITOR_CHECKSUM,"t":datetime.now(timezone.utc)})
                if not connection.execute(text("SELECT 1 FROM schema_migrations WHERE revision=:r"),{"r":FAILURE_REVISION}).scalar():
                    connection.execute(text("INSERT INTO schema_migrations (revision,checksum,applied_at) VALUES (:r,:c,:t)"),{"r":FAILURE_REVISION,"c":FAILURE_CHECKSUM,"t":datetime.now(timezone.utc)})
            return {"schema_version": SCHEMA_VERSION, "revision": FAILURE_REVISION, "status": "upgraded"}
        finally:
            if lock_acquired:
                connection.execute(text("SELECT pg_advisory_unlock(817263501)"))
                connection.commit()


def assert_current() -> dict:
    inspector = inspect(engine)
    if "schema_migrations" not in inspector.get_table_names():
        raise RuntimeError("Database schema is not initialized; run `python -m app.migrate` first")
    with engine.connect() as connection:
        rows = connection.execute(text("SELECT revision, checksum FROM schema_migrations")).all()
    known = dict(rows)
    if PREVIOUS_REVISION in known and known[PREVIOUS_REVISION] != PREVIOUS_REVISION_CHECKSUM:
        raise RuntimeError(f"Database schema migration {PREVIOUS_REVISION} checksum mismatch")
    if REVISION in known and known[REVISION] != REVISION_CHECKSUM:
        raise RuntimeError(f"Database schema migration {REVISION} checksum mismatch")
    if known.get(RSI_REVISION) != RSI_CHECKSUM:
        raise RuntimeError("Kernel RSI schema migration required")
    if known.get(EXECUTION_ATOM_REVISION) != EXECUTION_ATOM_CHECKSUM:
        raise RuntimeError("Execution atom schema migration required")
    if not {"execution_atom_proposals", "execution_atom_evidence"}.issubset(inspector.get_table_names()):
        raise RuntimeError("Execution atom schema tables missing")
    if known.get(ALGORITHM_ATOM_REVISION) != ALGORITHM_ATOM_CHECKSUM or "algorithm_candidates" not in inspector.get_table_names():
        raise RuntimeError("Algorithm atom schema migration required")
    if known.get(EVOLUTION_REVISION)!=EVOLUTION_CHECKSUM or not {"algorithm_evolution_runs","algorithm_knowledge"}.issubset(inspector.get_table_names()):
        raise RuntimeError("Evolution schema migration required")
    if known.get(PLUGIN_REVISION)!=PLUGIN_CHECKSUM or "inference_plugins" not in inspector.get_table_names():
        raise RuntimeError("Plugin migration required")
    if known.get(WORKLOAD_REVISION)!=WORKLOAD_CHECKSUM or "workload_slices" not in inspector.get_table_names():
        raise RuntimeError("Workload migration required")
    if known.get(BUDGET_REVISION)!=BUDGET_CHECKSUM or not {"optimization_budgets","optimization_budget_members"}.issubset(inspector.get_table_names()):
        raise RuntimeError("Budget migration required")
    if known.get(FAILURE_REVISION)!=FAILURE_CHECKSUM or "failure_observations" not in inspector.get_table_names():
        raise RuntimeError("failure observation migration required")
    if known.get(MONITOR_REVISION)!=MONITOR_CHECKSUM or "serving_monitors" not in inspector.get_table_names():
        raise RuntimeError("Serving monitor migration required")
    if known.get(HUB_REVISION)!=HUB_CHECKSUM or not {"rsi_experiment_hubs","rsi_experiment_devices"}.issubset(inspector.get_table_names()):
        raise RuntimeError("RSI resource hub migration required")
    matched = {revision for revision, checksum in rows if revision == REVISION and checksum == REVISION_CHECKSUM}
    if not matched:
        raise RuntimeError(f"Database schema is not at required revision {REVISION}; run migrations")
    return {"schema_version": SCHEMA_VERSION, "revision": FAILURE_REVISION, "status": "ready"}
