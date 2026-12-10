#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
echo "== Docker services =="
docker compose ps
printf '\n== API liveness ==\n'
curl -fsS http://127.0.0.1:8080/api/health/live || true
printf '\n\n== API readiness ==\n'
curl -fsS http://127.0.0.1:8080/api/health/ready || true
printf '\n\n== Agent Worker execution readiness ==\n'
curl -fsS -H "Authorization: Bearer $(sed -n 's/^HETEROFORGE_VIEWER_TOKEN=//p' .env | head -n1)" http://127.0.0.1:8080/api/agent/worker/status || true
printf '\n\n== Workflow controller ==\n'
curl -fsS -H "Authorization: Bearer $(sed -n 's/^HETEROFORGE_VIEWER_TOKEN=//p' .env | head -n1)" http://127.0.0.1:8080/api/workflow-controller/status || true
printf '\n\n== Recent backend and Agent Worker logs ==\n'
docker compose logs --tail=80 backend agent-worker workflow-controller || true

printf '\n== DSH TUI / Web profile readiness ==\n'
VIEWER_TOKEN="$(sed -n 's/^HETEROFORGE_VIEWER_TOKEN=//p' .env | head -n1)"
HFORGE_TOKEN="$VIEWER_TOKEN" hforge doctor || true
