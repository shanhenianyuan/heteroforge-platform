"""PTY smoke test for the first-party HeteroForge terminal client."""
from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import pty
except ImportError:  # pragma: no cover - Windows uses the non-PTY contract tests.
    pty = None

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "cli" / "hforge" / "tui.mjs"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        return

    def _send(self, payload):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/api/health/ready":
            return self._send({"status": "ready"})
        if self.path == "/api/agent/sessions":
            return self._send([])
        if self.path == "/api/agent/runs/23":
            return self._send({
                "id": 23,
                "status": "completed",
                "trace_events": [{"id": 1, "name": "model_response_persisted", "status": "completed"}],
                "assistant_message": {"role": "assistant", "content": "HETEROFORGE_SHELL_E2E_OK"},
            })
        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/agent/sessions":
            if body.get("title") != "HeteroForge Terminal Session":
                return self.send_error(400)
            return self._send({"id": 11, "project_id": body.get("project_id"), "title": body["title"]})
        if self.path == "/api/agent/sessions/11/turn":
            if body.get("message") != "你好":
                return self.send_error(400)
            return self._send({"run_id": 23, "session_id": 11, "status": "queued"})
        self.send_error(404)


@unittest.skipIf(os.name == "nt" or pty is None, "PTY interaction smoke test is POSIX-only")
class NativeShellPtyTests(unittest.TestCase):
    def test_native_shell_connects_sends_turn_renders_result_and_hides_runtime_brand(self):
        node = shutil.which("node")
        self.assertTrue(node, "Node.js is required for the Native Shell PTY test")
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        master, slave = pty.openpty()
        env = os.environ.copy()
        env["HFORGE_TOKEN"] = "test-only-secret"
        env["NO_COLOR"] = "1"
        process = None
        output = bytearray()
        try:
            process = subprocess.Popen(
                [node, str(SCRIPT), "--url", f"http://127.0.0.1:{server.server_port}"],
                stdin=slave, stdout=slave, stderr=slave, close_fds=True, env=env,
            )
            os.close(slave)
            slave = -1
            time.sleep(0.15)
            os.write(master, "你好\r".encode("utf-8"))
            deadline = time.monotonic() + 8
            sent_exit = False
            while time.monotonic() < deadline:
                ready, _, _ = select.select([master], [], [], 0.2)
                if ready:
                    try:
                        chunk = os.read(master, 8192)
                    except OSError:
                        break
                    if not chunk:
                        break
                    output.extend(chunk)
                    if b"HETEROFORGE_SHELL_E2E_OK" in output and not sent_exit:
                        os.write(master, b"/exit\r")
                        sent_exit = True
                    if process.poll() is not None:
                        break
            self.assertTrue(sent_exit, output.decode("utf-8", "replace"))
            self.assertEqual(0, process.wait(timeout=5), output.decode("utf-8", "replace"))
            rendered = output.decode("utf-8", "replace")
            self.assertIn("HETEROFORGE", rendered)
            self.assertIn("CONNECTED", rendered)
            self.assertIn("model_response_persisted", rendered)
            self.assertIn("HETEROFORGE_SHELL_E2E_OK", rendered)
            self.assertNotIn("DeepSeek", rendered)
            self.assertNotIn("DSH", rendered)
            self.assertNotIn("深度求索", rendered)
        finally:
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            if slave >= 0:
                os.close(slave)
            os.close(master)
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
