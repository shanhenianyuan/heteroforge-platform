"""Trusted resident verifier. The public API has no lease, evidence or device write endpoint."""

import json
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock, Timer

from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm.exc import StaleDataError

from .agent_kernel import resource_hub as hub
from .models import ExperimentDevice
from .services import algorithm_atoms as atoms
from .services import engine_synthesis as runtime
from .services.dual_engine import measure_trial
from .services.execution_atoms import digest, dump
from .services.hardware_contract import discover
from .services.runtime_trace import describe


@dataclass(frozen=True)
class Binding:
    run_id: int
    model: str
    hardware_id: int
    requests: list
    engine: str
    version: str
    # Construct a lab only after device acquisition. Caller is local trusted deployment code.
    open_lab: Callable[[], object]
    close_lab: Callable[[object], None]
    approved: frozenset[str]
    capability_hash: str | None = None


def transaction(sessions, fn):
    for i in range(6):
        try:
            with sessions.begin() as db:
                return fn(db)
        except (StaleDataError, IntegrityError, OperationalError):
            if i == 5:
                raise
            time.sleep(0.01 * (2**i))


def check_binding(db, pid, b, spec, choice, cards):
    t = hub.target(spec, choice)
    r = choice["recipe"]
    if (t["model"], t["hardware_id"], t["engine"], t["version"], t["trace"]) != (
        b.model,
        b.hardware_id,
        b.engine,
        b.version,
        digest(describe(b.requests)),
    ):
        raise ValueError("model, workload or device binding changed")
    if digest(choice) not in b.approved:
        raise ValueError("unreviewed trial")
    space = spec["runtime_space"]
    runtime.verify_profile(db, runtime.materialize(space, r))
    _, hw = atoms._scope(db, pid, b.hardware_id)
    if digest(runtime.inventory(hw, spec["unit"]).get(b.engine)) != t["inventory"]:
        raise ValueError("engine inventory changed")
    if cards:
        cap = discover(hw)
        if (
            not cap
            or digest(cap.model_dump()) != b.capability_hash
            or b.capability_hash != space["hardware_filter"]["capability_hash"]
        ):
            raise ValueError("hardware contract drift")
        if t["backend"] == "cpu" or cards != r["tp"] * r["pp"] * r["dp"]:
            raise ValueError("wrong device gang")
    elif t["engine"] != "cpu-linear":
        raise ValueError("CPU lab required")
    return digest(t)


def rank(x, now, warm, prior):
    # Aging is unbounded. Affinity can break a close contest but cannot permanently starve cold work.
    return (
        x["priority"] + prior * 30 + (25 if warm else 0) + (now - x["queued"]) / 10000
    )


class Verifier:
    def __init__(self, sessions, pid, hid, devices, bindings):
        self.sessions = sessions
        self.pid = pid
        self.hid = hid
        self.devices = sorted(devices)
        if (
            not devices
            or len(devices) > 256
            or len(set(devices)) != len(devices)
            or not all(re.fullmatch(r"(cpu|gpu):[\w.:-]{1,119}", d) for d in devices)
        ):
            raise ValueError("need distinct canonical physical ids")
        self.cards = sum(d.startswith("gpu:") for d in devices)
        if (self.cards and self.cards != len(devices)) or (
            not self.cards and len(devices) != 1
        ):
            raise ValueError("mixed device group")
        self.bindings = {b.run_id: b for b in bindings}
        if not self.bindings or len(self.bindings) != len(bindings):
            raise ValueError("distinct bindings required")
        self.owner = secrets.token_hex(24)
        self.lab = None
        self.loaded = None
        self.binding = None
        self.lock = Lock()

    def claim(self, db):
        now = hub.clock()
        row, j = hub.read(db, self.pid, self.hid)
        if not row.active_project:
            return
        hub.reap(db, row, j, now)
        if not any(
            x["state"] == "queued" and x["run_id"] in self.bindings
            for x in j["jobs"].values()
        ):
            hub.save(db, row, j)
            return
        devices = []
        for name in self.devices:
            d = db.get(ExperimentDevice, name)
            if d:
                st = json.loads(d.state)
                if d.owner != self.owner or st["status"] != "idle":
                    hub.save(db, row, j)
                    return
            else:
                d = ExperimentDevice(
                    device=name,
                    hub_id=row.id,
                    owner=self.owner,
                    state=dump({"status": "idle", "warm": None}),
                )
            devices.append(d)
        left = hub.remaining(j, now)
        limits = j["limits"]
        duration = min(limits["trial_seconds"] * 1000, left["wall_ms"])
        hold = self.cards * duration
        if (
            duration <= 0
            or hold > left["gpu_ms"]
            or left["tokens"] < 0
            or sum(x["state"] == "running" for x in j["jobs"].values())
            >= limits["parallel_verifiers"]
        ):
            hub.save(db, row, j)
            return
        ranked = []
        for ticket, x in j["jobs"].items():
            b = self.bindings.get(x["run_id"])
            if x["state"] != "queued" or not b or x["option"] not in b.approved:
                continue
            t = x["target"]
            if t["engine"] != b.engine or t["hardware_id"] != b.hardware_id:
                continue
            warm = self.loaded == (b.run_id, digest(t))
            ranked.append(
                (-rank(x, now, warm, j["weights"][str(b.run_id)]), x["queued"], ticket)
            )
        for _, _, ticket in sorted(ranked):
            x = j["jobs"][ticket]
            b = self.bindings[x["run_id"]]
            spec = hub.plan(db, self.pid, b.run_id)
            if digest(spec) != j["snapshots"][x["parent"]]["plan"]:
                raise ValueError("plan drift")
            choice = dict(hub.options(spec))[x["option"]]
            if x.get("assembly_lock"):
                from .services.engine_packages import candidate

                if candidate(spec, choice)["lock"] != x["assembly_lock"]:
                    raise ValueError("assembly drift")
            r = choice["recipe"]
            if self.cards and self.cards != r["tp"] * r["pp"] * r["dp"]:
                continue
            key = check_binding(db, self.pid, b, spec, choice, self.cards)
            lease = secrets.token_hex(24)
            warm = self.loaded == (b.run_id, key)
            x.update(
                state="running",
                lease=lease,
                device=self.devices[0],
                devices=self.devices,
                cards=self.cards,
                hold=hold,
                start=now,
                expires=now + duration,
                warm=warm,
            )
            for d in devices:
                db.add(d)
                d.state = dump(
                    {
                        "status": "busy",
                        "lease": lease,
                        "ticket": ticket,
                        "expires": x["expires"],
                        "warm": warm,
                    }
                )
            hub.save(db, row, j)
            return (
                ticket,
                lease,
                b.run_id,
                key,
                choice,
                dict(spec["runtime_space"], assembly_lock=x.get("assembly_lock")),
                now + duration,
            )
        hub.save(db, row, j)

    def finish(self, db, task, report, error=None, signal=None, phase="trial"):
        ticket, lease, rid, key, _choice, _space, _deadline = task
        row, j = hub.read(db, self.pid, self.hid)
        x = j["jobs"][ticket]
        now = hub.clock()
        if x["state"] != "running" or lease != x["lease"]:
            raise ValueError("stale worker receipt")
        if (not error or signal) and now < x["expires"]:
            try:
                spec = hub.plan(db, self.pid, rid)
                if (
                    digest(spec) != j["snapshots"][x["parent"]]["plan"]
                    or check_binding(
                        db, self.pid, self.bindings[rid], spec, _choice, self.cards
                    )
                    != key
                ):
                    raise ValueError("target drift")
            except ValueError:
                error = "BindingDrift"
                signal = None
        bad = error or now >= x["expires"]
        stale = x["parent"] != j["heads"][str(rid)]
        status = (
            "failed"
            if error
            else "timeout"
            if bad
            else "stale"
            if stale
            else "verified"
            if report["eligible"]
            else "rejected"
        )
        if error:
            x["error"] = error
        if not bad:
            x.update(report=report, ratio=report.get("ratio"), evidence=digest(report))
        if not stale and now < x["expires"] and (not error or signal):
            from .services.failure_atoms import lab_result

            lab_result(
                db,
                self.pid,
                self.hid,
                ticket,
                spec,
                _choice,
                report,
                signal,
                phase,
                x["warm"],
            )
        hub.settle(j, x, now, status)
        for name in self.devices:
            d = db.get(ExperimentDevice, name)
            if d.owner != self.owner or json.loads(d.state).get("lease") != lease:
                raise ValueError("device fenced")
            d.state = dump(
                {
                    "status": "quarantined" if bad else "idle",
                    "warm": None if bad else key,
                    "last_run": rid,
                }
            )
        hub.save(db, row, j)
        return status

    def unload(self):
        if self.lab is not None:
            self.binding.close_lab(self.lab)
            self.lab = None
            self.loaded = None

    def step(self):
        with self.lock:
            task = transaction(self.sessions, self.claim)
            if not task:
                return None
            ticket, _lease, rid, key, choice, space, deadline = task

            def timeout():
                def fence(db):
                    row, j = hub.read(db, self.pid, self.hid)
                    if j["jobs"][ticket]["state"] == "running":
                        hub.reap(db, row, j, hub.clock())
                        hub.save(db, row, j)

                transaction(self.sessions, fence)

            watcher = Timer(max(0, (deadline - hub.clock()) / 1000), timeout)
            watcher.daemon = True
            watcher.start()
            phase = "binding"
            try:
                if hub.clock() >= deadline:
                    raise TimeoutError("expired before launch")
                b = self.bindings[rid]
                if self.loaded != (rid, key):
                    self.unload()
                    self.binding = b
                    phase = "load"
                    self.lab = b.open_lab()
                    phase = "binding"
                    self.loaded = (rid, key)
                if self.cards:
                    from .adapters.live_experiment import RSInferLab

                    if (
                        not isinstance(self.lab, RSInferLab)
                        or "contract" not in self.lab.baseline
                    ):
                        raise ValueError("RSInfer baseline contract required")
                    entry = self.lab.approved[digest(choice)]
                    if (
                        space.get("assembly_lock")
                        and entry.get("assembly_lock") != space["assembly_lock"]
                    ):
                        raise ValueError("unapproved device assembly")
                    self.lab.preflight(entry)
                    if (
                        not self.lab.strict
                        or self.lab.experiment.model_hash != b.model
                        or describe(self.lab.requests) != space["trace"]
                        or self.lab.approved[digest(choice)]["world_size"] != self.cards
                    ):
                        raise ValueError("missing strict RSInfer binding")
                cfg = {
                    "trace": space["trace"],
                    "slo": space["slo"],
                    "repetitions": max(5, space["repetitions"]),
                }
                if hub.clock() >= deadline:
                    raise TimeoutError("expired during load")
                phase = "baseline"
                initial = [self.lab.run(None)]
                phase = "trial"
                report = measure_trial(self.lab, choice, cfg, initial, "request_p95_ms")
                if space.get("assembly_lock"):
                    report["assembly_lock"] = space["assembly_lock"]
                    if not self.cards:
                        from .services.engine_core import verify

                        manifest = report["change"]["assembly"]
                        verify(manifest)
                        params = {u["name"]: u["parameters"] for u in manifest["units"]}
                        if (
                            params["dispatch"]["recipe"] != digest(choice["recipe"])
                            or params["kernel"]["source_hash"]
                            != report["change"]["kernel"]
                        ):
                            raise ValueError("runtime assembly mismatch")
                if len(dump(report)) > 65536:
                    raise ValueError("oversize receipt")
            except Exception as exc:
                kind = type(exc).__name__
                from .services.failure_atoms import classify

                signal = classify(exc, phase) if phase in ("load", "trial") else None
                transaction(
                    self.sessions,
                    lambda db: self.finish(db, task, None, kind, signal, phase),
                )
                raise
            finally:
                watcher.cancel()
            return transaction(self.sessions, lambda db: self.finish(db, task, report))

    def close(self):
        with self.lock:
            self.unload()

            def release(db):
                for name in self.devices:
                    d = db.get(ExperimentDevice, name)
                    if (
                        d
                        and d.owner == self.owner
                        and json.loads(d.state)["status"] == "idle"
                    ):
                        db.delete(d)

            transaction(self.sessions, release)

    def serve(self, stop, idle_seconds=60):
        last = time.monotonic()
        try:
            while not stop.is_set():
                state = self.step()
                if state in {"timeout", "failed"}:
                    raise RuntimeError(
                        "device quarantined; reconcile locally before restart"
                    )
                if state:
                    last = time.monotonic()
                else:
                    with self.sessions() as db:
                        row, j = hub.read(db, self.pid, self.hid)
                        if not row.active_project or hub.clock() >= j["deadline"]:
                            break
                    if self.loaded and time.monotonic() - last >= idle_seconds:
                        self.close()
                    stop.wait(1)
        finally:
            self.close()


def reconcile(db, devices, expected):
    """Local administrator only, AFTER terminating old ranks and resetting their contexts."""
    for name in sorted(devices):
        d = db.get(ExperimentDevice, name)
        if (
            not d
            or d.revision != expected[name]
            or json.loads(d.state)["status"] == "busy"
        ):
            raise ValueError("running or changed device")
        db.delete(d)


def main():
    import argparse
    import importlib
    import signal
    import threading

    from .db import SessionLocal
    from .db_migrations import assert_current

    parser = argparse.ArgumentParser(description="Resident RSI experiment worker")
    parser.add_argument(
        "--provider",
        required=True,
        help="Trusted installed Python module:factory, local only",
    )
    parser.add_argument("--project", type=int, required=True)
    parser.add_argument("--hub", type=int, required=True)
    args = parser.parse_args()
    module, name = args.provider.split(":")
    assert_current()
    devices, bindings = getattr(importlib.import_module(module), name)(
        args.project, args.hub
    )
    worker = Verifier(SessionLocal, args.project, args.hub, devices, bindings)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    worker.serve(stop)


if __name__ == "__main__":
    main()
