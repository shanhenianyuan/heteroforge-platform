#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/sync_version.py --check
test -s frontend/dist/index.html || { echo "Missing frontend/dist, use a release archive or run npm ci && npm run build in frontend"; exit 1; }
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m pip install --no-deps -r backend/agent-requirements.txt
python -m pip check
PYTHONPATH=backend python - <<'PY'
from app.agent_backends.deepseek_harness import DeepSeekHarnessBackend
health=DeepSeekHarnessBackend().health()
if not health['available']:
    raise SystemExit(health['reason'])
print('Agent SDK and native runtime verified',health['sdk_version'])
PY
python scripts/install_cli.py --scope user
