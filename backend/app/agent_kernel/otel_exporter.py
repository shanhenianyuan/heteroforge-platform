from __future__ import annotations
from ..release import RELEASE_VERSION
import atexit
import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

log = logging.getLogger("heteroforge.otel")
_EXPORT_QUEUE: queue.Queue = queue.Queue(maxsize=2048)
_EXPORT_LOCK = threading.Lock()
_EXPORT_WORKER_STARTED = False


def _unix_nanos(value: datetime | None) -> str:
    if value is None:
        value = datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return str(int(value.timestamp() * 1_000_000_000))


def _otel_value(value):
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int) and not isinstance(value, bool):
        return {"intValue": value}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)[:4000]}


def _send(item: tuple[str, dict, dict]) -> bool:
    """Best-effort bounded retry; telemetry never blocks the agent execution thread."""
    endpoint, headers, body = item
    payload = json.dumps(body).encode()
    for attempt in range(3):
        request = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=2.0) as response:
                if 200 <= response.status < 300:
                    return True
                if response.status < 500:
                    log.warning("OTLP exporter rejected span (HTTP %s)", response.status)
                    return False
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                log.warning("OTLP exporter rejected span (HTTP %s)", exc.code)
                return False
            log.warning("OTLP exporter transient HTTP error: %s", exc.code)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            log.warning("OTLP export failed: %s", type(exc).__name__)
        if attempt < 2:
            time.sleep(0.1 * (2 ** attempt))
    return False


def _export_loop():
    while True:
        item = _EXPORT_QUEUE.get()
        try:
            if item is None:
                return
            _send(item)
        except Exception:
            log.exception("Unexpected OTLP exporter error")
        finally:
            _EXPORT_QUEUE.task_done()


def _ensure_worker():
    global _EXPORT_WORKER_STARTED
    with _EXPORT_LOCK:
        if _EXPORT_WORKER_STARTED:
            return
        worker = threading.Thread(target=_export_loop, name="heteroforge-otel-export", daemon=True)
        worker.start()
        _EXPORT_WORKER_STARTED = True


def export_span(row) -> bool:
    """Queue an OTLP/HTTP JSON span without blocking the Agent execution path.

    Export is disabled unless an endpoint is explicitly configured. A bounded queue
    prevents telemetry backpressure from consuming unbounded memory; overflow drops
    telemetry, never the Agent's actual work or persisted local trace.
    """
    endpoint = (os.getenv("HETEROFORGE_OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or "").strip()
    if not endpoint:
        return False
    endpoint = endpoint.rstrip("/")
    if not endpoint.endswith("/v1/traces"):
        endpoint += "/v1/traces"
    try:
        attrs = json.loads(row.attributes_json or "{}")
    except Exception:
        attrs = {}

    if row.kind == "model":
        operation = "chat" if not row.name.startswith("specialist.") else "invoke_agent"
        span_kind = 3  # CLIENT
    elif row.kind == "tool":
        operation = "execute_tool"
        span_kind = 1  # INTERNAL
    else:
        operation = "invoke_agent" if row.kind == "agent" else "internal"
        span_kind = 1

    attributes = [
        {"key": "gen_ai.operation.name", "value": {"stringValue": operation}},
        {"key": "heteroforge.span.kind", "value": {"stringValue": row.kind}},
        {"key": "heteroforge.span.status", "value": {"stringValue": row.status}},
        {"key": "heteroforge.session_id", "value": {"intValue": int(row.session_id)}},
        {"key": "gen_ai.thread.run.id", "value": {"stringValue": str(row.run_id)}},
    ]
    if row.kind == "tool":
        attributes.append({"key": "gen_ai.tool.name", "value": {"stringValue": row.name.removeprefix("tool.")}})
    if row.kind == "model":
        attributes.append({"key": "gen_ai.request.model", "value": _otel_value(attrs.get("model", "unknown"))})
    for key, value in attrs.items():
        attributes.append({"key": str(key)[:120], "value": _otel_value(value)})

    span = {
        "traceId": row.trace_id,
        "spanId": row.span_id,
        "name": row.name,
        "kind": span_kind,
        "startTimeUnixNano": _unix_nanos(row.started_at),
        "endTimeUnixNano": _unix_nanos(row.ended_at),
        "attributes": attributes,
        "status": {"code": 2 if row.status in {"error", "failed"} else 1},
    }
    if row.parent_span_id:
        span["parentSpanId"] = row.parent_span_id
    body = {"resourceSpans": [{
        "resource": {"attributes": [
            {"key": "service.name", "value": {"stringValue": os.getenv("HETEROFORGE_OTEL_SERVICE_NAME", "heteroforge-agent")}},
            {"key": "service.version", "value": {"stringValue": os.getenv("HETEROFORGE_SERVICE_VERSION", RELEASE_VERSION)}},
        ]},
        "scopeSpans": [{"scope": {"name": "heteroforge.agent_kernel", "version": os.getenv("HETEROFORGE_SERVICE_VERSION", RELEASE_VERSION)}, "spans": [span]}],
    }]}
    headers = {"Content-Type": "application/json"}
    raw_headers = os.getenv("HETEROFORGE_OTEL_EXPORTER_OTLP_HEADERS", "")
    for item in raw_headers.split(","):
        if "=" in item:
            key, value = item.split("=", 1)
            headers[key.strip()] = value.strip()
    _ensure_worker()
    try:
        _EXPORT_QUEUE.put_nowait((endpoint, headers, body))
        return True
    except queue.Full:
        log.warning("OTLP exporter queue full; dropping span %s (local trace retained)", row.span_id)
        return False


def flush_exports(timeout_seconds: float = 1.5) -> bool:
    """Best-effort bounded flush for tests and controlled shutdown."""
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    while time.monotonic() < deadline:
        if _EXPORT_QUEUE.unfinished_tasks == 0:
            return True
        time.sleep(0.01)
    return _EXPORT_QUEUE.unfinished_tasks == 0


atexit.register(flush_exports)
