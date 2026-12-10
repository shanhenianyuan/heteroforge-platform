#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
(cd "$ROOT/backend" && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000) &
API_PID=$!
(cd "$ROOT/backend" && python -m app.worker) &
WORKER_PID=$!
(cd "$ROOT/backend" && python -m app.agent_worker) &
AGENT_WORKER_PID=$!
(cd "$ROOT/backend" && python -m app.policy_worker) &
POLICY_WORKER_PID=$!
cleanup() {
  kill "$API_PID" "$WORKER_PID" "$AGENT_WORKER_PID" "$POLICY_WORKER_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
(cd "$ROOT/frontend" && npm install && npm run dev)
