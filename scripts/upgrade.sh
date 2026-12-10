#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v docker >/dev/null && docker compose version >/dev/null 2>&1 || { echo "Docker Compose v2 is required." >&2; exit 1; }
command -v python3 >/dev/null || { echo "Python 3 is required for preflight/migration helpers." >&2; exit 1; }

# Preserve legacy DB credentials, add missing API role secrets, then bring up only
# PostgreSQL so a consistent backup exists before any schema or password changes.
python3 scripts/prepare_upgrade.py
docker compose config --quiet
docker compose up -d postgres
DB_READY=0
for _ in $(seq 1 60); do
  if docker compose exec -T postgres pg_isready -U heteroforge -d heteroforge >/dev/null 2>&1; then DB_READY=1; break; fi
  sleep 2
done
if [[ "$DB_READY" != "1" ]]; then echo "PostgreSQL is not ready; no migration or credential rotation was attempted." >&2; exit 1; fi
scripts/backup.sh
python3 scripts/rotate_postgres_password.py
python3 scripts/production_preflight.py

echo "Building the migration image and applying database migrations..."
docker compose build migrate
docker compose run --rm migrate

echo "Updating application services..."
if grep -q '^HETEROFORGE_DOMAIN=.' .env; then
  docker compose --profile tls up -d --build --remove-orphans
else
  docker compose up -d --build --remove-orphans
fi

echo "Waiting for readiness..."
API_READY=0
for _ in $(seq 1 90); do
  if curl -fsS http://127.0.0.1:8080/api/health/ready >/dev/null 2>&1; then API_READY=1; break; fi
  sleep 3
done
if [[ "$API_READY" != "1" ]]; then
  echo "Upgrade API did not become ready. Preserve backups and inspect docker compose logs backend migrate." >&2
  exit 1
fi
VIEWER_TOKEN="$(sed -n 's/^HETEROFORGE_VIEWER_TOKEN=//p' .env | head -n1)"
WORKER_READY=0
for _ in $(seq 1 60); do
  WORKER_STATUS="$(curl -fsS -H "Authorization: Bearer ${VIEWER_TOKEN}" http://127.0.0.1:8080/api/agent/worker/status 2>/dev/null || true)"
  if printf '%s' "$WORKER_STATUS" | python3 -c 'import json,sys; d=json.load(sys.stdin); raise SystemExit(0 if d.get("available") else 1)' 2>/dev/null; then WORKER_READY=1; break; fi
  sleep 2
done
if [[ "$WORKER_READY" != "1" ]]; then
  echo "Upgrade API is ready but Agent Worker is unavailable. Inspect docker compose ps agent-worker and docker compose logs agent-worker." >&2
  exit 1
fi
if ! printf '%s' "$WORKER_STATUS" | python3 -c 'import json,sys; d=json.load(sys.stdin); m=d.get("model_runtime",{}); raise SystemExit(0 if m.get("ready") or int(m.get("active_project_endpoint_count",0)) > 0 else 1)' 2>/dev/null; then
  echo "WARNING: Agent Worker is online, but no global LLM or active project model endpoint was detected. ForgeShell will use explicit rule-based fallback until a model endpoint is configured."
fi
# Refresh the host command only after API and asynchronous Agent execution are healthy.
python3 scripts/install_cli.py
echo "Upgrade complete. API and Agent Worker are ready. Run scripts/doctor.sh for diagnostics."
exit 0
