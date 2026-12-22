#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export HFORGE_CLI="${HFORGE_CLI:-$HOME/.local/bin/hforge}"
export PYTHONPATH="$PWD/backend"
export HETEROFORGE_DATA_DIR="${HETEROFORGE_DATA_DIR:-$HOME/.local/share/heteroforge/data}"
[[ -x "$HFORGE_CLI" ]] || { echo "Run bash scripts/install_portal.sh first"; exit 1; }
python scripts/portal.py "$@" &
portal=$!
worker=""
cleanup(){
  if [[ -n "$worker" ]]; then kill "$worker" 2>/dev/null || true; fi
  kill "$portal" 2>/dev/null || true
  wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
python - "$@" <<'PY'
import urllib.request,sys,time
port=sys.argv[sys.argv.index("--port")+1] if "--port" in sys.argv else "7862"
for attempt in range(90):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health/ready",timeout=2) as response:
            if response.status==200: break
    except OSError: pass
    time.sleep(1)
else: raise SystemExit("API readiness timed out")
PY
kill -0 "$portal"
python -m app.agent_worker &
worker=$!
wait -n "$worker" "$portal"
