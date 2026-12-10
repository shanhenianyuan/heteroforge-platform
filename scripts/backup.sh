#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v docker >/dev/null || { echo "Docker is required." >&2; exit 1; }
mkdir -p backups
chmod 700 backups
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DB_FILE="backups/heteroforge-db-${STAMP}.dump"
DATA_FILE="backups/heteroforge-data-${STAMP}.tar.gz"
echo "Backing up PostgreSQL..."
docker compose exec -T postgres pg_dump -U heteroforge -d heteroforge -Fc > "$DB_FILE"
echo "Backing up uploads, artifacts and shared data..."
docker compose exec -T backend tar -C /var/lib/heteroforge -czf - . > "$DATA_FILE"
chmod 600 "$DB_FILE" "$DATA_FILE"
sha256sum "$DB_FILE" "$DATA_FILE" > "backups/heteroforge-backup-${STAMP}.sha256"
echo "Backup complete: $DB_FILE and $DATA_FILE"
