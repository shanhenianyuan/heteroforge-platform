"""Single-operator portal. The child owns the Web runtime and its launch secret."""

import asyncio
import contextlib
import hmac
import logging
import os
from pathlib import Path
import secrets
import shutil
import signal
import time
from urllib.parse import urlsplit, parse_qs

import aiohttp
from fastapi import Request, WebSocket, WebSocketDisconnect
from fastapi.responses import (
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
    FileResponse,
)
from fastapi.staticfiles import StaticFiles

log = logging.getLogger("uvicorn.error")
FRAME = {
    "X-Frame-Options": "SAMEORIGIN",
    "Content-Security-Policy": "frame-ancestors 'self'; object-src 'none'",
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
}
PASS = {
    "content-type",
    "accept",
    "accept-language",
    "range",
    "last-event-id",
    "if-range",
    "if-none-match",
    "if-modified-since",
}
OUTPUT = {
    "content-type",
    "content-range",
    "accept-ranges",
    "content-disposition",
    "etag",
    "last-modified",
    "content-encoding",
    "vary",
}


def load_key(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        if (
            path.is_symlink()
            or not path.is_file()
            or (
                os.name == "posix"
                and (path.stat().st_mode & 0o077 or path.stat().st_uid != os.getuid())
            )
        ):
            raise RuntimeError(
                "Use a private portal key file owned by the service account (0600)"
            )
    else:
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
    key = path.read_bytes().strip()
    if not 32 <= len(key) <= 256:
        raise RuntimeError("Portal key must be 32–256 bytes")
    return key


class Console:
    def __init__(self, origin, api, port, key):
        self.origin = origin.rstrip("/")
        self.api = api
        self.authority = urlsplit(origin).netloc
        self.upstream = f"http://127.0.0.1:{port}"
        self.port = port
        self.key = key
        self.phase = "starting"
        self.started = time.monotonic()
        self.cookie = ""
        self.generation = secrets.randbits(40)

    def allowed(self, request):
        headers = request.headers
        return (
            headers.get("host") == self.authority
            and headers.get("origin", self.origin) == self.origin
            and headers.get("sec-fetch-site", "none") in {"none", "same-origin"}
        )

    def authorized(self, request):
        raw = request.cookies.get("hf_console", "")
        expires, _, mac = raw.partition(".")
        return (
            expires.isascii()
            and expires.isdigit()
            and len(expires) <= 11
            and int(expires) > time.time()
            and hmac.compare_digest(self.sign(expires), raw.encode())
        )

    def sign(self, expires):
        digest = hmac.digest(
            self.key, (self.origin + "|" + expires).encode(), "sha256"
        ).hex()
        return (expires + "." + digest).encode()

    async def login(self, request: Request):
        if not self.allowed(request) or request.headers.get("origin") != self.origin:
            return JSONResponse({"error": "origin"}, 403)
        data = bytearray()
        async for part in request.stream():
            data.extend(part)
            if len(data) > 256:
                return JSONResponse({"error": "length"}, 413)
        if not hmac.compare_digest(self.key, data):
            await asyncio.sleep(0.5)
            return JSONResponse({"error": "key"}, 401)
        response = JSONResponse({"ok": True}, headers=FRAME)
        response.set_cookie(
            "hf_console",
            self.sign(str(int(time.time()) + 86400 * 7)).decode(),
            path="/dsh/",
            max_age=604800,
            secure=self.origin.startswith("https:"),
            httponly=True,
            samesite="strict",
        )
        return response

    async def status(self, request: Request):
        if not self.allowed(request):
            return JSONResponse({"phase": "origin"}, 403)
        ready = self.phase == "ready"
        return JSONResponse(
            {
                "phase": self.phase,
                "ready": ready,
                "authenticated": self.authorized(request),
                "elapsed": int(time.monotonic() - self.started),
                "generation": self.generation,
            },
            200 if ready else 503,
            headers=FRAME,
        )

    async def authenticate(self, token):
        headers = {"Host": self.authority, "Accept-Encoding": "identity"}
        async with self.http.get(
            self.upstream + "/",
            params={"token": token},
            headers=headers,
            allow_redirects=False,
            timeout=6,
        ) as res:
            if res.status != 303:
                raise RuntimeError("exchange")
            self.cookie = "; ".join(
                f"{n}={v.value}"
                for n, v in res.cookies.items()
                if n.startswith("dsh-auth-") and v.value
            )
        self.phase = "cookie"
        if not self.cookie:
            raise RuntimeError("cookie")
        self.phase = "index"
        await self.probe()

    async def probe(self):
        headers = {"Host": self.authority, "Accept-Encoding": "identity"}
        async with self.http.get(
            self.upstream + "/",
            headers={**headers, "Cookie": self.cookie},
            allow_redirects=False,
            timeout=8,
        ) as res:
            if (
                res.status != 200
                or res.content_type != "text/html"
                or b"<script" not in await res.read()
            ):
                raise RuntimeError("index")

    async def child(self):
        self.started = time.monotonic()
        self.phase = "api"
        for _ in range(45):
            try:
                async with self.http.get(
                    self.api + "/api/health/ready", timeout=2
                ) as res:
                    if res.status == 200:
                        break
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(1)
        else:
            return
        self.phase = "launcher"
        launcher = (
            os.getenv("HFORGE_CLI")
            or shutil.which("hforge")
            or str(Path.home() / ".local/bin/hforge")
        )
        env = {**os.environ, "HFORGE_MANAGED_WEB": "1", "PYTHONUNBUFFERED": "1"}
        process = await asyncio.create_subprocess_exec(
            launcher,
            "web",
            "--url",
            self.api,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-open",
            "--portal-url",
            self.origin,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=os.name == "posix",
            limit=1024 * 1024,
        )
        try:
            self.phase = "brand"
            while True:
                if self.phase != "ready" and time.monotonic() - self.started > 300:
                    raise TimeoutError()
                wait = (
                    None
                    if self.phase == "ready"
                    else max(0.1, 300 - (time.monotonic() - self.started))
                )
                if self.phase == "ready":
                    if time.monotonic() >= next_probe:
                        await self.probe()
                        next_probe = time.monotonic() + 30
                    try:
                        line = await asyncio.wait_for(
                            process.stdout.readline(),
                            max(0.1, next_probe - time.monotonic()),
                        )
                    except TimeoutError:
                        continue
                else:
                    line = await asyncio.wait_for(process.stdout.readline(), wait)
                if not line:
                    break
                text = line.decode(errors="replace").strip()
                if "heteroforge-model-factory-mcp (" in text and (
                    "Error" in text or "failed" in text
                ):
                    self.phase = "mcp"
                    raise RuntimeError("activation")
                if self.phase == "ready":
                    continue
                if text in {"hf:profile", "hf:runtime"}:
                    self.phase = text[3:]
                prefix = "dsh web: " + self.origin + "/dsh/?"
                if text.startswith(prefix):
                    self.phase = "exchange"
                    token = parse_qs(urlsplit(text[9:]).query)["token"][0]
                    await self.authenticate(token)
                    next_probe = time.monotonic() + 30
                    self.generation += 1
                    self.phase = "ready"
                    log.info("Agent console ready at %s/dsh/", self.origin)
        finally:
            self.cookie = ""
            if self.phase == "ready":
                self.phase = "disconnected"
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                try:
                    await asyncio.wait_for(process.communicate(), 6)
                except TimeoutError:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                    await process.wait()

    async def supervise(self):
        delay = 2
        while True:
            try:
                await self.child()
            except Exception as exc:
                log.error("Console failed in %s (%s)", self.phase, type(exc).__name__)
            if self.phase == "disconnected":
                delay = 2
            self.phase = "failed_" + self.phase
            await asyncio.sleep(delay)
            delay = min(30, delay * 2)

    def headers(self, request):
        return {
            **{k: v for k, v in request.headers.items() if k.lower() in PASS},
            "Host": self.authority,
            "Origin": self.origin,
            "Cookie": self.cookie,
            "Accept-Encoding": "identity",
        }

    def target(self, request):
        raw = request.scope["raw_path"].decode("ascii")
        return (
            self.upstream
            + "/"
            + raw[len("/dsh/") :]
            + ("?" + request.url.query if request.url.query else "")
        )

    async def proxy(self, request: Request):
        if not self.allowed(request) or "token" in request.query_params:
            return JSONResponse({"error": "origin"}, 403)
        if not self.authorized(request) or self.phase != "ready":
            if request.url.path == "/dsh/":
                return RedirectResponse("/?hforge_view=agent_console", 303)
            return JSONResponse(
                {"error": "unavailable"}, 401 if not self.authorized(request) else 503
            )
        try:
            response = await self.http.request(
                request.method,
                self.target(request),
                headers=self.headers(request),
                data=request.stream()
                if request.method not in {"HEAD", "GET"}
                else None,
                allow_redirects=False,
            )
        except (aiohttp.ClientError, TimeoutError):
            return JSONResponse({"error": "upstream"}, 502)
        headers = {
            **FRAME,
            **{k: v for k, v in response.headers.items() if k.lower() in OUTPUT},
        }
        if "Location" in response.headers:
            location = response.headers["Location"]
            if location.startswith("/") and not location.startswith("//"):
                headers["Location"] = "/dsh" + location

        async def chunks():
            try:
                async for chunk in response.content.iter_any():
                    yield chunk
            finally:
                response.close()

        return StreamingResponse(chunks(), response.status, headers=headers)

    async def socket(self, ws: WebSocket):
        if (
            not self.allowed(ws)
            or ws.headers.get("origin") != self.origin
            or not self.authorized(ws)
            or self.phase != "ready"
        ):
            return await ws.close(1008)
        try:
            async with self.http.ws_connect(
                self.target(ws),
                headers=self.headers(ws),
                protocols=ws.scope["subprotocols"],
                max_msg_size=32 * 1024 * 1024,
            ) as remote:
                await ws.accept(subprotocol=remote.protocol)

                async def upload():
                    while True:
                        item = await ws.receive()
                        if item["type"] == "websocket.disconnect":
                            return
                        if item.get("text") is not None:
                            await remote.send_str(item["text"])
                        else:
                            await remote.send_bytes(item["bytes"])

                async def download():
                    async for item in remote:
                        if item.type == aiohttp.WSMsgType.TEXT:
                            await ws.send_text(item.data)
                        elif item.type == aiohttp.WSMsgType.BINARY:
                            await ws.send_bytes(item.data)

                tasks = [asyncio.create_task(f()) for f in (upload, download)]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        except (aiohttp.ClientError, WebSocketDisconnect, TimeoutError):
            pass
        finally:
            with contextlib.suppress(RuntimeError, WebSocketDisconnect):
                await ws.close(1012)

    def install(self, app, dist):
        previous = app.router.lifespan_context

        @contextlib.asynccontextmanager
        async def lifespan(application):
            async with (
                previous(application),
                aiohttp.ClientSession(
                    cookie_jar=aiohttp.DummyCookieJar(),
                    auto_decompress=False,
                    timeout=aiohttp.ClientTimeout(
                        total=None, connect=8, sock_read=3600
                    ),
                ) as self.http,
            ):
                task = asyncio.create_task(self.supervise())
                try:
                    yield
                finally:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

        app.router.lifespan_context = lifespan
        app.add_api_route("/dsh/_ready", self.status, include_in_schema=False)
        app.add_api_route(
            "/dsh/_login", self.login, methods=["POST"], include_in_schema=False
        )
        app.add_api_route(
            "/dsh/{path:path}",
            self.proxy,
            methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            include_in_schema=False,
        )
        app.add_api_websocket_route("/dsh/{path:path}", self.socket)
        app.mount("/assets", StaticFiles(directory=dist / "assets"))

        @app.get("/dsh", include_in_schema=False)
        def direct():
            return RedirectResponse("/dsh/")

        @app.get("/", include_in_schema=False)
        def index(request: Request):
            if request.headers.get("host") != self.authority:
                return RedirectResponse(self.origin + "/", 307)
            return FileResponse(dist / "index.html")
