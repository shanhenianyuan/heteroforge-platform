"""Read only a dedicated inference replica's completed PyTorch Chrome traces."""

import gzip, json, os, hmac, argparse
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from app.services.serving_monitor import trace_summary, dump


def latest(folder, engine, model):
    path = max(
        (
            p
            for p in folder.glob("*.json*")
            if not p.is_symlink() and p.is_file() and p.suffix in (".json", ".gz")
        ),
        key=lambda p: p.stat().st_mtime,
    )
    stamp = path.stat().st_mtime
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        data = f.read(64 * 1024**2 + 1)
    if len(data) > 64 * 1024**2 or stamp != path.stat().st_mtime:
        raise ValueError("invalid export")
    return dump(
        dict(
            engine=engine,
            model=model,
            captured=stamp,
            **trace_summary(json.loads(data)),
        )
    ).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("folder", "engine", "model"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--port", type=int, default=9098)
    args = parser.parse_args()
    token = os.environ["HFORGE_TRACE_TOKEN"]
    if not token:
        raise ValueError("token required")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/trace" or not hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + token
            ):
                return self.send_error(403)
            try:
                body = latest(Path(args.folder), args.engine, args.model)
            except Exception:
                return self.send_error(503)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
