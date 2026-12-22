"""Local unified launch. Use a TLS reverse proxy with --origin for remote access."""

import argparse
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def main():
    from app.main import app
    from app.portal import Console, load_key
    from app.config import DATA_DIR
    from app.security.auth import AUTH_ENABLED

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--web-port", type=int, default=3080)
    parser.add_argument("--origin", default=os.getenv("HFORGE_PORTAL_URL"))
    args = parser.parse_args()
    api = f"http://127.0.0.1:{args.port}"
    origin = (args.origin or api).rstrip("/")
    url = urlsplit(origin)
    if origin != api and (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.path
        or url.query
        or url.fragment
        or not AUTH_ENABLED
    ):
        parser.error(
            "Remote origin requires HTTPS, API authentication and a bare origin"
        )
    if (
        not 0 < args.port < 65536
        or not 0 < args.web_port < 65536
        or args.port == args.web_port
    ):
        parser.error("Choose distinct valid ports")
    path = Path(os.getenv("HFORGE_PORTAL_KEY_FILE", DATA_DIR / "console.key"))
    Console(origin, api, args.web_port, load_key(path)).install(
        app, ROOT / "frontend/dist"
    )
    print(f"HeteroForge {origin}/   Console key file {path}", flush=True)
    uvicorn.run(
        app, host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False
    )


if __name__ == "__main__":
    main()
