"""Bounded, nonblocking service instrumentation. Does not retain prompts or outputs."""

import logging
import queue
import threading
import time
from uuid import uuid4
from ..services.workload import Identity, ingest, prune


class Collector:
    def __init__(self, factory, identity, capacity=16384):
        if type(capacity) != int or not 1 <= capacity <= 100000:
            raise ValueError("invalid capacity")
        self.identity = Identity.model_validate(identity).model_dump()
        self.factory = factory
        self.queue = queue.Queue(capacity)
        self.lock = threading.Lock()
        self.dropped = self.saved = self.failed = 0
        self.done = threading.Event()
        self.worker = threading.Thread(target=self._loop, daemon=True, name="hf-workload")
        self.worker.start()

    def emit(self, event):
        with self.lock:
            if not self.done.is_set():
                try:
                    self.queue.put_nowait(
                        (
                            int(time.time()),
                            {k: list(v) if isinstance(v, list) else v for k, v in event.items()},
                        )
                    )
                    return True
                except queue.Full:
                    pass
            self.dropped += 1
            return False

    def _loop(self):
        cleanup = 0
        while not self.done.is_set() or not self.queue.empty():
            try:
                t, event = self.queue.get(timeout=0.25)
            except queue.Empty:
                continue
            deadline = time.monotonic() + 0.85
            while not self.done.is_set() and self.queue.qsize() < 2047 and time.monotonic() < deadline:
                self.done.wait(0.02)
            groups = {t: [event]}
            for _ in range(2047):
                try:
                    t, event = self.queue.get_nowait()
                except queue.Empty:
                    break
                groups.setdefault(t, []).append(event)
            pending = list(groups.items())
            while pending:
                stamp, events = pending.pop()
                packet = dict(identity=self.identity, observed=stamp, packet=uuid4().hex, events=events)
                for attempt in range(3):
                    try:
                        with self.factory() as db:
                            ingest(db, packet)
                            sweep = time.monotonic() >= cleanup
                            if sweep:
                                prune(db)
                            db.commit()
                            if sweep:
                                cleanup = time.monotonic() + 60
                        self.saved += len(events)
                        break
                    except Exception as exc:
                        if attempt < 2 and not isinstance(exc, ValueError):
                            time.sleep(0.1 * (attempt + 1))
                            continue
                        if (
                            isinstance(exc, ValueError)
                            and str(exc) == "split high-cardinality packet"
                            and len(events) > 1
                        ):
                            half = len(events) // 2
                            pending.extend([(stamp, events[half:]), (stamp, events[:half])])
                            break
                        self.failed += len(events)
                        logging.error(
                            "workload batch rejected (%s), count=%d", type(exc).__name__, len(events)
                        )
                        break

    def close(self):
        with self.lock:
            self.done.set()
        self.worker.join(30)
        if self.worker.is_alive():
            raise TimeoutError("collector flush timed out")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ProfiledHandle:
    """Wrap a dedicated token-stream handle. One yield must correspond to one token."""

    def __init__(self, handle, collector):
        if handle.model_hash != collector.identity["model_hash"]:
            raise ValueError("model mismatch")
        self.handle = handle
        self.collector = collector

    def __getattr__(self, name):
        return getattr(self.handle, name)

    async def stream(self, *args, **kwargs):
        start = time.monotonic_ns()
        count = 0
        async for token in self.handle.stream(*args, **kwargs):
            last = time.monotonic_ns()
            if not count:
                first = last
            count += 1
            yield token
        if count:
            self.collector.emit(
                dict(
                    kind="request",
                    ttft_ms=(first - start) / 1e6,
                    e2e_ms=(last - start) / 1e6,
                    tpot_ms=(last - first) / 1e6 / (count - 1) if count > 1 else None,
                )
            )
