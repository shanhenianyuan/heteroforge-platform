"""Bounded project campaigns. Mutations commit via ORM compare-and-swap, never across a lab call."""

import json
import secrets
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models import AlgorithmEvolutionRun, ExperimentDevice, ExperimentHub
from ..services.execution_atoms import digest, dump, positive_id
from . import optimization_budget as goba

Tag = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,100}$")]
Pending = {"thinking", "queued", "running"}
LIMIT = 256


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Limits(Strict):
    runs: list[Annotated[int, Field(gt=0, lt=2**31)]] = Field(
        min_length=1, max_length=24
    )
    tokens: int = Field(ge=0, le=10**10)
    gpu_ms: int = Field(ge=0, le=10**12)
    wall_seconds: int = Field(ge=1, le=2592000)
    parallel_agents: int = Field(ge=1, le=64)
    parallel_verifiers: int = Field(ge=1, le=32)
    trial_seconds: int = Field(ge=1, le=3600)
    budget_id: int | None = Field(default=None, gt=0)


class Agent(Strict):
    name: Tag
    request: Tag
    run_id: int = Field(gt=0)
    reserve_tokens: int = Field(ge=0, le=10**7)
    priority: int = Field(default=50, ge=0, le=100)


class Proposal(Strict):
    ticket: Tag
    option: Tag
    tokens: int = Field(ge=0, le=10**7)


def clock():
    return time.time_ns() // 1_000_000


def plan(db, pid, rid):
    run = db.get(AlgorithmEvolutionRun, rid)
    if not run or run.project_id != pid:
        raise ValueError("unknown project run")
    spec = json.loads(run.plan_json)
    if (
        digest(spec) != run.identity
        or not spec.get("runtime_space")
        or spec["runtime_space"].get("plugins")
    ):
        raise ValueError("requires an intact runtime plan without pinned plugins")
    return spec


def options(spec):
    for recipe in spec["runtime_space"]["choices"]:
        for tile in [16, 32, 64, 128] if recipe["engine"] == "cpu-linear" else [None]:
            choice = {"recipe": recipe, "tile": tile}
            yield digest(choice), choice


def target(spec, choice):
    r = choice["recipe"]
    return {
        "model": spec["search"]["workload"]["model_artifact_hash"],
        "hardware_id": spec["search"]["hardware_id"],
        "engine": r["engine"],
        "version": r["version"],
        "inventory": r["inventory_hash"],
        "trace": digest(spec["runtime_space"]["trace"]),
        "backend": r["backend"],
    }


def active(db, pid):
    return db.query(ExperimentHub).filter_by(active_project=pid).one_or_none()


def summary(db, pid):
    row = active(db, pid)
    if not row:
        return None
    j = json.loads(row.journal)
    return {
        "hub_id": row.id,
        "revision": row.revision,
        "deadline": j["deadline"],
        "remaining": remaining(j, clock()),
        "states": dict(Counter(x["state"] for x in j["jobs"].values())),
        "heads": j["heads"],
        "production_authorized": False,
    }


def remaining(j, now):
    return {
        "tokens": j["limits"]["tokens"]
        - j["tokens"]
        - sum(x["reserved"] for x in j["jobs"].values() if x["state"] == "thinking"),
        "gpu_ms": j["limits"]["gpu_ms"]
        - j["gpu_ms"]
        - sum(x["hold"] for x in j["jobs"].values() if x["state"] == "running"),
        "wall_ms": max(0, j["deadline"] - now),
    }


def create(db, pid, limits, now):
    if active(db, pid):
        raise ValueError("close active campaign first")
    if len(set(limits.runs)) != len(limits.runs):
        raise ValueError("duplicate run")
    priors = {}
    if limits.budget_id:
        _, cfg = goba.load(db, pid, limits.budget_id)
        for x in cfg["opportunities"]:
            priors[x["run_id"]] = (
                x["critical_share"]
                * (1 - 1 / x["local_speedup"])
                * x["confidence"]
                * x["traffic_weight"]
                / x["cost"]
            )
        if set(limits.runs) - priors.keys():
            raise ValueError("outside optimization portfolio")
    heads = {}
    snapshots = {}
    weights = {}
    for rid in limits.runs:
        spec = plan(db, pid, rid)
        root = {
            "plan": digest(spec),
            "run_id": rid,
            "parent": None,
            "option": None,
            "ratio": 1.0,
            "at": now,
        }
        key = digest(root)
        snapshots[key] = root
        heads[str(rid)] = key
        weights[str(rid)] = priors.get(rid, 0) / max(
            max(priors.values(), default=0), 1e-12
        )
    j = {
        "limits": limits.model_dump(),
        "deadline": now + 1000 * limits.wall_seconds,
        "started": now,
        "tokens": 0,
        "gpu_ms": 0,
        "cpu_ms": 0,
        "heads": heads,
        "snapshots": snapshots,
        "weights": weights,
        "jobs": {},
        "events": [],
    }
    row = ExperimentHub(project_id=pid, active_project=pid, journal=dump(j))
    db.add(row)
    db.flush()
    return row


def read(db, pid, hid):
    row = db.get(ExperimentHub, positive_id(hid, "hub_id"))
    if not row or row.project_id != pid:
        raise ValueError("unknown campaign")
    return row, json.loads(row.journal)


def save(db, row, j):
    row.journal = dump(j)
    db.flush()


def settle(j, x, now, status):
    elapsed = max(0, now - x["start"])
    if x["cards"]:
        j["gpu_ms"] += elapsed * x["cards"]
    else:
        j["cpu_ms"] += elapsed
    x.update(state=status, elapsed_ms=elapsed, finished=now)


def reap(db, row, j, now):
    for x in j["jobs"].values():
        if x["state"] not in Pending or x["expires"] > now:
            continue
        if x["state"] == "thinking":
            j["tokens"] += x["reserved"]
            x.update(tokens=x["reserved"], state="expired")
        elif x["state"] == "running":
            for device in x["devices"]:
                d = db.get(ExperimentDevice, x["device"])
                st = json.loads(d.state)
                if st.get("lease") != x["lease"]:
                    raise ValueError("lease drift")
                st.update(status="quarantined", warm=None)
                d.state = dump(st)
            settle(j, x, now, "timeout")
        else:
            x["state"] = "expired"


def reserve(j, a, now):
    key = str(a.run_id)
    if key not in j["heads"]:
        raise ValueError("run not enrolled")
    for ticket, x in j["jobs"].items():
        if x["request"] == a.request:
            if x["input"] != digest(a.model_dump()):
                raise ValueError("idempotency conflict")
            return ticket
    pending = [x for x in j["jobs"].values() if x["state"] == "thinking"]
    if len(pending) >= j["limits"]["parallel_agents"] or any(
        x["agent"] == a.name for x in pending
    ):
        raise ValueError("exploration slots busy")
    if (
        len(j["jobs"]) >= LIMIT
        or now >= j["deadline"]
        or a.reserve_tokens > remaining(j, now)["tokens"]
    ):
        raise ValueError("campaign capacity exhausted")
    ticket = secrets.token_hex(16)
    j["jobs"][ticket] = {
        "input": digest(a.model_dump()),
        "agent": a.name,
        "request": a.request,
        "run_id": a.run_id,
        "parent": j["heads"][key],
        "state": "thinking",
        "priority": a.priority,
        "created": now,
        "reserved": a.reserve_tokens,
        "expires": min(now + 300000, j["deadline"]),
    }
    return ticket


def submit(db, row, j, p, now):
    x = j["jobs"][p.ticket]
    if x.get("submission") == digest(p.model_dump()):
        return
    if x["state"] != "thinking" or now >= x["expires"]:
        raise ValueError("invalid ticket")
    spec = plan(db, row.project_id, x["run_id"])
    choice = dict(options(spec))[p.option]
    if digest(spec) != j["snapshots"][x["parent"]]["plan"]:
        raise ValueError("plan changed")
    j["tokens"] += p.tokens
    x.update(
        submission=digest(p.model_dump()),
        tokens=p.tokens,
        option=p.option,
        target=target(spec, choice),
        queued=now,
        expires=j["deadline"],
    )
    if p.tokens > x["reserved"]:
        x["state"] = "over_budget"
    elif x["parent"] != j["heads"][str(x["run_id"])]:
        x["state"] = "stale"
    elif any(
        y is not x
        and y["parent"] == x["parent"]
        and y.get("option") == p.option
        and y["state"]
        not in {"failed", "cancelled", "expired", "timeout", "over_budget", "duplicate"}
        for y in j["jobs"].values()
    ):
        x["state"] = "duplicate"
    else:
        x["state"] = "queued"


def choose(strategy, choices):
    def utility(pair):
        key, c = pair
        r = c["recipe"]
        if strategy == "latency":
            score = -r["batch"]
        elif strategy == "throughput":
            score = r["batch"]
        elif strategy == "cache":
            score = int("prefix" in r["components"]) * 1000 + r["chunk"]
        else:
            score = int("priority" in r["components"]) * 1000 - r["chunk"]
        return (-score, key)

    return sorted(choices, key=utility)


class Explore(Strict):
    request: Tag
    run_id: int = Field(gt=0)
    strategies: list[Literal["latency", "throughput", "cache", "priority"]] = Field(
        min_length=1, max_length=4
    )


def explore(db, row, j, args, now):
    if len(set(args.strategies)) != len(args.strategies):
        raise ValueError("duplicate agent")
    tickets = [
        reserve(
            j,
            Agent(
                name=k,
                request=digest([args.request, k]),
                run_id=args.run_id,
                reserve_tokens=0,
            ),
            now,
        )
        for k in args.strategies
    ]
    choices = dict(options(plan(db, row.project_id, args.run_id)))
    taken = {
        x.get("option")
        for x in j["jobs"].values()
        if x["run_id"] == args.run_id
        and x["state"] not in {"failed", "timeout", "cancelled", "over_budget"}
    }
    with ThreadPoolExecutor(max_workers=len(tickets)) as pool:
        for t, rank in zip(
            tickets,
            pool.map(lambda name: choose(name, choices.items()), args.strategies),
        ):
            if j["jobs"][t]["state"] != "thinking":
                continue
            opt = next((k for k, c in rank if k not in taken), None)
            if not opt:
                j["jobs"][t]["state"] = "exhausted"
                continue
            taken.add(opt)
            submit(db, row, j, Proposal(ticket=t, option=opt, tokens=0), now)
    return tickets


def advance(j, ticket, now):
    x = j["jobs"][ticket]
    rid = str(x["run_id"])
    if (
        remaining(j, now)["gpu_ms"] < 0
        or remaining(j, now)["tokens"] < 0
        or x["state"] != "verified"
        or x["parent"] != j["heads"][rid]
        or now >= j["deadline"]
    ):
        raise ValueError("unverified, expired or stale candidate")
    parent = j["snapshots"][x["parent"]]
    if x["ratio"] >= parent["ratio"]:
        raise ValueError("no gain over incumbent")
    snapshot = {
        "run_id": x["run_id"],
        "parent": x["parent"],
        "plan": parent["plan"],
        "option": x["option"],
        "ticket": ticket,
        "evidence": digest(x["report"]),
        "at": now,
        "ratio": x["ratio"],
    }
    head = digest(snapshot)
    j["snapshots"][head] = snapshot
    j["heads"][rid] = head
    x["state"] = "selected"
    for y in j["jobs"].values():
        if y["parent"] == x["parent"] and y["state"] in {"queued", "verified"}:
            y["state"] = "stale"
    return head


def rollback(j, head, now):
    old = j["snapshots"][head]
    rid = str(old["run_id"])
    if head != j["heads"][rid] or not old["parent"] or len(j["snapshots"]) >= 600:
        raise ValueError("invalid rollback")
    restored = {**j["snapshots"][old["parent"]], "restored_from": head, "at": now}
    key = digest(restored)
    j["snapshots"][key] = restored
    j["heads"][rid] = key
    for x in j["jobs"].values():
        if x["parent"] == head and x["state"] in {"verified", "queued"}:
            x["state"] = "stale"
    return key


def view(db, row, j, now):
    devices = []
    for d in db.query(ExperimentDevice).filter_by(hub_id=row.id):
        st = json.loads(d.state)
        devices.append(
            dict(
                device=d.device,
                revision=d.revision,
                **{k: v for k, v in st.items() if k != "lease"},
            )
        )
    return dict(
        hub_id=row.id,
        revision=row.revision,
        active=bool(row.active_project),
        remaining=remaining(j, now),
        devices=devices,
        **{k: v for k, v in j.items() if k != "jobs"},
        jobs={
            k: {
                a: b
                for a, b in v.items()
                if a not in {"lease", "report", "input", "submission"}
            }
            for k, v in j["jobs"].items()
        },
        production_authorized=False,
        requires_cold_validation=True,
    )


def action(db, pid, args, read_only=False):
    op = args["action"][4:]
    now = clock()
    if op == "list":
        rows = (
            db.query(ExperimentHub)
            .filter_by(project_id=pid)
            .order_by(ExperimentHub.id.desc())
            .limit(30)
        )
        return [{"hub_id": r.id, "active": bool(r.active_project)} for r in rows]
    if op in {"synthesis", "build"}:
        from ..services.engine_packages import shortlist

        rid = positive_id(args["run_id"], "run_id")
        if op == "synthesis":
            return shortlist(db, pid, rid, args.get("limit", 4))
    if op == "options":
        spec = plan(db, pid, positive_id(args["run_id"], "run_id"))
        return dict(options(spec))
    if read_only and op not in {"status", "report"}:
        raise ValueError("operator required")
    if op == "create":
        row = create(db, pid, Limits.model_validate(args["limits"]), now)
        return view(db, row, json.loads(row.journal), now)
    row, j = read(db, pid, args["hub_id"])
    if op == "status":
        return view(db, row, j, now)
    if op == "report":
        return j["jobs"][args["ticket"]]["report"]
    if not row.active_project:
        raise ValueError("campaign closed")
    reap(db, row, j, now)
    result = None
    if op == "reserve":
        result = reserve(j, Agent.model_validate(args["agent"]), now)
    elif op == "submit":
        submit(db, row, j, Proposal.model_validate(args["proposal"]), now)
    elif op == "build":
        preview = shortlist(db, pid, rid, args.get("limit", 4))
        if args["plan"] != preview["plan"]:
            raise ValueError("assembly preview changed")
        result = []
        for i, item in enumerate(preview["choices"]):
            agent = Agent(
                name="engine-builder",
                request=digest([args["request"], i]),
                run_id=rid,
                reserve_tokens=0,
                priority=80 - i,
            )
            ticket = reserve(j, agent, now)
            submit(
                db,
                row,
                j,
                Proposal(ticket=ticket, option=item["option"], tokens=0),
                now,
            )
            j["jobs"][ticket]["assembly_lock"] = item["assembly"]["lock"]
            result.append(ticket)
    elif op == "explore":
        result = explore(db, row, j, Explore.model_validate(args["exploration"]), now)
    elif op == "select":
        result = advance(j, args["ticket"], now)
    elif op == "rollback":
        result = rollback(j, args["head"], now)
    elif op == "cold":
        from ..services import algorithm_evolution as ae
        from ..services import dual_engine

        head = args["head"]
        snap = j["snapshots"][head]
        if head != j["heads"][str(snap["run_id"])] or not snap.get("ticket"):
            raise ValueError("current measured head required")
        body = args["spec"]
        if body["project_id"] != pid or digest(ae.plan(db, body)) != snap["plan"]:
            raise ValueError("cold plan drift")
        trial = j["jobs"][snap["ticket"]]["report"]
        if (
            digest(trial) != snap["evidence"]
            or trial["id"] != snap["option"]
            or not trial["eligible"]
        ):
            raise ValueError("evidence mismatch")
        space = plan(db, pid, snap["run_id"])["runtime_space"]
        report = {
            "trace_hash": digest(space["trace"]),
            "slo": space["slo"],
            "baseline": trial["metrics"]["baseline"],
            "signal": {"metric": "e2e_ms"},
            "trials": [trial],
            "best": trial["id"],
            "requires_cold_validation": True,
            "production_authorized": False,
        }
        if head not in j.setdefault("cold", {}):
            cold = ae.create(db, dual_engine.freeze(db, body, report))
            j["cold"][head] = cold["run_id"]
        result = j["cold"][head]
    elif op == "cancel":
        x = j["jobs"][args["ticket"]]
        if x["state"] != "queued":
            raise ValueError("only queued trials can be cancelled")
        x["state"] = "cancelled"
    elif op == "close":
        if any(x["state"] in Pending for x in j["jobs"].values()):
            raise ValueError("pending work")
        row.active_project = None
    elif op != "reap":
        raise ValueError("unsupported hub action")
    if op in {"select", "rollback", "cold", "close"} and not (
        op == "cold"
        and any(e["action"] == "cold" and e["result"] == result for e in j["events"])
    ):
        j["events"].append({"action": op, "at": now, "result": result})
    save(db, row, j)
    return dict(**view(db, row, j, now), result=result)


class AgentExplorationPool:
    """Super Orchestrator bridge for local or remote agent clients.

    Callbacks receive only a candidate catalogue and budget. No lease or lab
    handle crosses this boundary. Token counts must come from provider usage.
    """

    def __init__(self, sessions, project_id, hub_id):
        self.sessions = sessions
        self.pid = project_id
        self.hid = hub_id

    def run(self, agents):
        from ..resource_worker import transaction

        jobs = [(Agent.model_validate(config), client) for config, client in agents]
        if not 1 <= len(jobs) <= 64 or len({a.request for a, _ in jobs}) != len(jobs):
            raise ValueError("distinct agent request IDs required")

        def admit(db):
            row, j = read(db, self.pid, self.hid)
            now = clock()
            if not row.active_project:
                raise ValueError("closed campaign")
            reap(db, row, j, now)
            contexts = []
            for a, _ in jobs:
                n = len(j["jobs"])
                ticket = reserve(j, a, now)
                if len(j["jobs"]) == n:
                    raise ValueError("request already admitted; inspect hub_status")
                item = j["jobs"][ticket]
                snap = j["snapshots"][item["parent"]]
                contexts.append(
                    {
                        "ticket": ticket,
                        "run_id": a.run_id,
                        "head": item["parent"],
                        "snapshot": snap.copy(),
                        "options": dict(options(plan(db, self.pid, a.run_id))),
                        "token_limit": a.reserve_tokens,
                        "deadline_ms": item["expires"],
                    }
                )
            save(db, row, j)
            return contexts

        contexts = transaction(self.sessions, admit)

        def invoke(pair):
            context, (_, client) = pair
            ticket = context["ticket"]
            try:
                # Calls are never retried by the database transaction retry loop.
                proposal = Proposal(ticket=ticket, **client(context))

                def accept(db):
                    row, j = read(db, self.pid, self.hid)
                    if not row.active_project:
                        raise ValueError("closed campaign")
                    submit(db, row, j, proposal, clock())
                    save(db, row, j)
                    return j["jobs"][ticket]["state"]

                status = transaction(self.sessions, accept)
            except Exception as exc:  # noqa: BLE001 - isolate external agent failures
                kind = type(exc).__name__

                def fail(db):
                    row, j = read(db, self.pid, self.hid)
                    x = j["jobs"][ticket]
                    if x["state"] == "thinking":
                        j["tokens"] += x["reserved"]
                        x.update(state="failed", tokens=x["reserved"], error=kind)
                        save(db, row, j)
                    return x["state"]

                status = transaction(self.sessions, fail)
            return ticket, status

        with ThreadPoolExecutor(
            max_workers=len(jobs), thread_name_prefix="rsi-explorer"
        ) as pool:
            return dict(pool.map(invoke, zip(contexts, jobs)))
