"""Privileged Worker entrypoints. Deployment configuration and adapters are never accepted from the API."""

import uuid
import threading
from ..services.runtime_contract import State, check_votes, plan
import fcntl
import os
import subprocess
import time
from contextlib import closing, contextmanager
from pathlib import Path

from ..services import dual_engine as dual
from ..services.execution_atoms import digest
from ..services.runtime_trace import describe, summarize
from .plugin_overlay import plugin_session, tree_hash
from .runtime_engines import bind_runtime, stream_replay


class RSInferLab:
    """Dedicated experimental daemon and separate, unchanged experimental control replica."""

    def __init__(self, cli, run_dir, baseline, approved, control, experiment, requests):
        self.session = uuid.uuid4().hex
        self.epoch = 0
        self.owner = None
        self.cli = Path(cli).resolve(strict=True)
        self.root = Path(run_dir).resolve(strict=True)
        self.baseline = baseline
        self.approved = approved
        self.control = control
        self.experiment = experiment
        self.requests = requests
        self.current = None
        if control.instance_id == experiment.instance_id or control.model_hash != experiment.model_hash:
            raise ValueError("need distinct control and lab replicas on the same checkpoint")

    def command(self, *args):
        p = subprocess.run(
            [str(self.cli), "control", *args],
            cwd=self.root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
            check=True,
        )
        return p.returncode

    def prepare(self, entry):
        path = Path(entry["source"]).resolve(strict=True)
        if tree_hash(path) != entry["tree"]:
            raise ValueError("unreviewed workspace")
        self.command("check", "--source", str(path))
        self.command("apply", "--source", str(path), "--dry-run")
        return path

    def preflight(self, entry):
        a = self.baseline
        if entry["world_size"] != a["world_size"]:
            raise ValueError("rank count changed")
        self.strict = bool(
            a["world_size"] != 1
            or "contract" in a
            or "contract" in entry
            or any(
                v not in (None, "cpu")
                for v in (getattr(self.experiment, "vendor", None), a.get("vendor"), entry.get("vendor"))
            )
        )
        if not self.strict:
            return
        old, new = [State.model_validate(x.get("contract")) for x in (a, entry)]
        for x, state in ((a, old), (entry, new)):
            if (
                state.world != x["world_size"]
                or state.weights != self.experiment.model_hash
                or bool(x.get("capture")) != (state.graph != "off")
                or state.vendor != getattr(self.experiment, "vendor", None)
            ):
                raise ValueError("driver and manifest disagree")
        if plan(old, new)["mode"] == "rebuild":
            raise ValueError("new worker group required")
        if not callable(getattr(self.experiment, "barrier", None)) or not callable(
            getattr(self.experiment, "replay_fenced", None)
        ):
            raise ValueError("fenced driver required")
        self.audit = []

    def fence(self, phase, entry):
        state = State.model_validate(entry["contract"])
        ticket = dict(
            session=self.session,
            epoch=self.epoch,
            phase=phase,
            revision=entry["tree"],
            namespace=uuid.uuid4().hex,
        )
        rows = self.experiment.barrier(**ticket, contract=state.model_dump(), timeout_s=60)
        proof = check_votes(state, rows, **ticket, bindings=self.baseline["bindings"])
        self.audit.append(dict(**ticket, proof=proof))
        return dict(ticket=ticket, votes=rows, proof=proof)

    def switch(self, path, entry, previous):
        if tree_hash(path) != entry["tree"]:
            raise ValueError("workspace drift")
        self.experiment.drain()
        if self.strict:
            self.epoch += 1
            self.experiment.reset_requests()
            self.verify(previous)
            self.fence("prepare", previous)
        self.command("apply", "--source", str(path), "--intent", "HeteroForge isolated trial")
        self.experiment.reset_requests()
        self.verify(entry)
        if self.strict:
            self.fence("committed", entry)

    def verify(self, entry):
        observed = self.experiment.observe()
        if not observed.get("ranks") or observed["inflight"] != 0:
            raise ValueError("incomplete drain")
        if (
            len(observed["ranks"]) != entry["world_size"]
            or entry["world_size"] != self.baseline["world_size"]
        ):
            raise ValueError("incomplete rank agreement")
        if {r["rank"] for r in observed["ranks"]} != set(range(entry["world_size"])):
            raise ValueError("rank set changed")
        for r in observed["ranks"]:
            if (
                r["revision"] != entry["tree"]
                or r["state_id"] != self.baseline["states"][str(r["rank"])]
                or r["graph_revision"] not in (None, entry["tree"])
            ):
                raise ValueError("stale graph, code or resident state")
            if entry.get("capture") and r["graph_revision"] is None:
                raise ValueError("missing graph")

    @contextmanager
    def trial(self, choice):
        key = digest(choice)
        entry = self.approved[key]
        marker = self.root / "hf-quarantine"
        with (self.root / "hf-trial.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if marker.exists():
                raise RuntimeError("lab quarantined; reconcile before reuse")
            self.preflight(entry)
            self.verify(self.baseline)
            rollback = self.prepare(self.baseline)
            path = self.prepare(entry)
            with marker.open("x") as f:
                f.write(key)
                f.flush()
                os.fsync(f.fileno())
            record = {}
            self.uncertain = self.strict
            try:
                start = time.monotonic()
                self.switch(path, entry, self.baseline)
                self.uncertain = False
                self.current = key
                self.owner = threading.get_ident()
                record = {"source": entry["tree"], "apply_ms": 1000 * (time.monotonic() - start)}
                if self.strict:
                    record.update(fences=self.audit, world=entry["world_size"], epoch=self.epoch)
                yield record
                if self.uncertain:
                    raise RuntimeError("lab quarantined")
            except subprocess.TimeoutExpired:
                self.uncertain = True
                raise
            finally:
                self.current = self.owner = None
                if not self.uncertain:
                    self.switch(rollback, self.baseline, entry)
                    marker.unlink()
                    record["restored"] = True

    def run(self, choice):
        if choice is None:
            self.control.reset_requests()
            return self.control.replay(self.requests)
        if self.owner != threading.get_ident() or digest(choice) != self.current or self.uncertain:
            raise ValueError("revision mismatch or fenced")
        entry = self.approved[self.current]
        self.uncertain = self.strict
        driver = self.experiment
        driver.reset_requests()
        if self.strict:
            self.verify(entry)
            ticket = self.fence("ready", entry)
            events = list(driver.replay_fenced(self.requests, ticket))
            driver.drain()
            driver.reset_requests()
            self.fence("clean", entry)
        else:
            events = driver.replay(self.requests)
        self.verify(entry)
        self.uncertain = False
        return events


def campaign(db, spec, lab, signal, rounds=6, *, workload_stream=None):
    """Entrypoint from the Worker after a production trigger, before cold approval."""
    from ..services import algorithm_evolution as ae

    if not signal["trigger"]:
        return {"action": "observe"}
    if isinstance(lab, RSInferLab) and "contract" not in lab.baseline:
        raise ValueError("automated campaigns require a typed baseline")
    space = ae.plan(db, spec)["runtime_space"]
    if (
        describe(lab.requests) != space["trace"]
        or lab.experiment.model_hash != spec["artifacts"]["model_artifact_hash"]
    ):
        raise ValueError("model or workload mismatch")
    if signal["model"] != lab.experiment.model_name:
        raise ValueError("wrong metric series")
    options = [{"recipe": r, "tile": None} for r in space["choices"] if r["engine"] == signal["engine"]]
    options = [x for x in options if digest(x) in lab.approved]
    if len(options) < 2:
        raise ValueError("need two reviewed portable variants")
    if workload_stream is not None:
        from ..services.workload import attach

        signal = attach(db, spec, signal, workload_stream, {x["recipe"]["version"] for x in options})
    report = dual.sweep(lab, lab.requests, space["slo"], options, signal, rounds)
    if not report["best"]:
        return {"action": "no_gain", "lab": report}
    result = ae.create(db, dual.freeze(db, spec, report))
    return {"action": "await_cold_worker", "lab": report, "run": result}


def release(db, pid, key):
    """A release descriptor is valid only while the same TEC fence remains active."""
    import json

    from ..models import AlgorithmEvolutionRun, AlgorithmKnowledge
    from ..services.algorithm_atoms import verify_contract
    from ..services.algorithm_evolution import verify_lineage
    from ..services.evolution_governance import active, knowledge

    data = knowledge(db, pid, key, refresh=True)
    trusted = active(db, pid, key)
    c = trusted["implementation"]
    verify_contract(db, c)
    verify_lineage(db, c)
    cfg = c["evolution"]["runtime"]
    effects = [x["manifest"]["effect"] for x in cfg.get("plugins", [])]
    scheduler = next((e for e in effects if e.get("experiment_hash") and e.get("recipe_hash")), None)
    if scheduler is None:
        raise ValueError("missing pinned experiment")
    record = db.get(AlgorithmKnowledge, key)
    plan = json.loads(db.get(AlgorithmEvolutionRun, record.run_id).plan_json)
    report = plan.get("lab_report")
    if not report or digest(report) != scheduler["experiment_hash"]:
        raise ValueError("missing experiment record")
    trial = next((r for r in report["trials"] if r["id"] == report["best"] and r["eligible"]), None)
    if (
        not trial
        or digest(trial["choice"]) != trial["id"]
        or digest(trial["choice"]["recipe"]) != scheduler["recipe_hash"]
    ):
        raise ValueError("release differs from selected trial")
    metrics = data["measurement"]
    return {
        "key": key,
        "fence": trusted["fence"],
        "contract": c,
        "binary": metrics["binary_hash"],
        "experiment": scheduler["experiment_hash"],
        "asset": trusted["asset"],
    }


@contextmanager
def production_replica(db, pid, key, adapter, local_model):
    """Build a separate candidate replica, never mutate or close the production baseline."""
    rel = release(db, pid, key)
    c = rel["contract"]
    if adapter.model_hash != c["workload"]["model_artifact_hash"]:
        raise ValueError("model drift")
    with plugin_session(c, adapter) as session, closing(bind_runtime(c, local_model, session)) as handle:
        if handle.binary_hash != rel["binary"]:
            raise ValueError("cold binary changed")
        yield rel, handle


async def shadow(rel, control, handle, requests):
    """Open-loop paired traffic on dedicated replicas. Never reset a live service."""
    if control is handle or control.runtime_hash != rel["contract"]["workload"]["engine_config_hash"]:
        raise ValueError("wrong control")
    cfg = rel["contract"]["evolution"]["runtime"]
    trace = describe(requests)
    if trace == cfg["trace"] or len(requests) < 8:
        raise ValueError("independent holdout required")
    if handle.runtime_hash != digest(cfg) or handle.binary_hash != rel["binary"]:
        raise ValueError("unbound replica")
    raw = {"baseline": [], "candidate": []}
    for i in range(5):
        for side in list(raw) if i % 2 else list(raw)[::-1]:
            obj = control if side == "baseline" else handle
            raw[side].append(await stream_replay(obj, requests, 120))
            if obj is handle and (obj.executed_hash != rel["binary"] or obj.kernel_calls <= 0):
                raise ValueError("candidate bypass")
    metrics = summarize(raw, {"trace": trace, "slo": cfg["slo"], "repetitions": 5})
    return evaluate_shadow(rel, metrics, digest(raw))


def evaluate_shadow(rel, metrics, proof):
    a, b = metrics["baseline"], metrics["candidate"]
    ok = (
        b["slo_hit_rate"] >= a["slo_hit_rate"]
        and b["request_p95_ms"] <= a["request_p95_ms"] * 1.03
        and b["requests_per_second"] >= a["requests_per_second"]
    )
    for entry in rel["contract"]["evolution"]["runtime"]["plugins"]:
        gate = entry["manifest"]["baseline"]
        k = gate["metric"]
        if min(a[k], b[k]) <= 0 or (a[k] / b[k] if k.endswith("_ms") else b[k] / a[k]) < gate["min_speedup"]:
            ok = False
    return {"passed": ok, "metrics": metrics, "proof": proof, "key": rel["key"], "fence": rel["fence"]}


class Canary:
    """Worker-local fail-closed selection. Reconciliation never authorizes rollout by itself."""

    def __init__(self, rel, control, candidate, check, clock=time.monotonic):
        self.rel = rel
        self.control = control
        self.candidate = candidate
        self.check = check
        self.clock = clock
        self.share = 0
        self.until = 0
        self.seen = set()

    def observe(self, evidence, permit):
        self.share = 0
        if evidence["proof"] in self.seen:
            return False
        self.seen.add(evidence["proof"])
        if (
            not evidence["passed"]
            or evidence["key"] != self.rel["key"]
            or evidence["fence"] != self.rel["fence"]
            or not self.check()
            or not permit(self.rel, evidence)
        ):
            return False
        self.until = self.clock() + 60
        self.share = 5
        return True

    def select(self, request_id):
        if self.share:
            try:
                if self.clock() >= self.until or not self.check():
                    self.share = 0
            except Exception:  # noqa: BLE001 - any authority outage must disable canary routing
                self.share = 0
        if self.share and int(digest([self.rel["key"], request_id])[:8], 16) % 100 < self.share:
            return self.candidate
        return self.control


def watch(
    session_factory,
    spec,
    lab,
    engine,
    scrape,
    *,
    interval_s=60,
    consecutive=2,
    windows=5,
    metrics=None,
    labels=None,
    sleep=time.sleep,
    workload_stream=None,
):
    """Bounded loop. Operator supplies a pinned scraper for a single production instance."""
    if not 1 <= consecutive <= windows <= 60 or not 1 <= interval_s <= 3600:
        raise ValueError("invalid sampling bounds")
    last = scrape()
    strikes = []
    for _ in range(windows):
        sleep(interval_s)
        current = scrape()
        signal = dual.probe(
            engine,
            lab.experiment.model_name,
            last,
            current,
            spec["runtime"]["slo"],
            interval_s,
            metrics=metrics,
            labels=labels,
        )
        last = current
        if strikes and strikes[-1]["metric"] != signal["metric"]:
            strikes.clear()
        if not signal["trigger"]:
            strikes.clear()
            continue
        strikes.append(signal)
        if len(strikes) >= consecutive:
            with session_factory() as db:
                kwargs = {} if workload_stream is None else {"workload_stream": workload_stream}
                outcome = campaign(
                    db, spec, lab, {**signal, "windows": [s["window"] for s in strikes]}, **kwargs
                )
                db.commit()
                return outcome
    return {"action": "observe", "signal": signal}


def scrape_local(port):
    """Worker loopback only, no redirects or proxy environment."""
    from http.client import HTTPConnection

    if type(port) != int or not 1 <= port <= 65535:
        raise ValueError("invalid port")
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as client:
        client.request("GET", "/metrics")
        response = client.getresponse()
        if response.status != 200:
            raise ValueError("metrics unavailable")
        raw = response.read(4194305)
        if len(raw) > 4194304:
            raise ValueError("metrics exceed 4 MiB")
        return raw.decode()


async def supervised_window(
    session_factory, pid, key, adapter, local_model, shadow_control, requests, gateway, permit, seconds=30
):
    """One bounded, explicitly permitted canary. No resets on either live replica.

    gateway.route is an async context manager. It must atomically detach the selector
    and drain all in-flight canary requests on every exit, including cancellation.
    """
    import asyncio

    from ..services.evolution_governance import active

    if type(seconds) != int or not 1 <= seconds <= 55:
        raise ValueError("invalid canary period")
    if (
        gateway.baseline is shadow_control
        or gateway.baseline.model_hash != adapter.model_hash
        or shadow_control.model_hash != adapter.model_hash
    ):
        raise ValueError("distinct, model-matched control replicas required")
    if len({r["tenant"] for r in requests}) > 1 and not adapter.tenant_cache_isolation:
        raise ValueError("tenant isolation required")
    with session_factory() as db, production_replica(db, pid, key, adapter, local_model) as (rel, candidate):
        if (
            gateway.baseline.runtime_hash != rel["contract"]["workload"]["engine_config_hash"]
            or gateway.baseline is candidate
        ):
            raise ValueError("production baseline changed")
        db.close()

        def current():
            with session_factory() as fresh:
                return active(fresh, pid, key)["fence"] == rel["fence"]

        route = Canary(rel, gateway.baseline, candidate, current)
        ticket = await shadow(rel, shadow_control, candidate, requests)
        if not route.observe(ticket, permit):
            return {"action": "hold", "shadow": ticket}
        try:
            async with gateway.route(route.select):
                async with asyncio.timeout(seconds + 2):
                    outcome = await gateway.measure(seconds)
                # Live non-paired traffic can veto a release, never prove correctness.
                a, b = outcome["baseline"], outcome["candidate"]
                accepted = (
                    current()
                    and route.share > 0
                    and route.clock() < route.until
                    and all(
                        type(x["completed"]) is int
                        and x["completed"] >= 32
                        and x["failed"] == 0
                        and 0 < x["request_p95_ms"] < 3600000
                        and 0 <= x["slo_hit_rate"] <= 1
                        for x in (a, b)
                    )
                    and b["request_p95_ms"] <= 1.03 * a["request_p95_ms"]
                    and b["slo_hit_rate"] >= a["slo_hit_rate"]
                )
                route.share = 0
        finally:
            route.share = 0
        return {
            "action": "review" if accepted else "rollback",
            "shadow": ticket,
            "observed": outcome,
            "full_rollout_authorized": False,
        }
