"""Project-scoped global allocator. Only measured end-to-end evidence updates the prior."""

import json
from collections import defaultdict
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field
from ..models import OptimizationBudget as Budget, BudgetMember
from ..services import algorithm_evolution as evolution
from ..services.execution_atoms import digest, dump, positive_id

VERSION = "goba/1"
Tag = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[\w./+-]+$")]
Fraction = Annotated[float, Field(gt=0, le=1)]
Credits = Annotated[int, Field(ge=1, le=20000)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Opportunity(Strict):
    run_id: int = Field(gt=0, lt=2**31)
    kind: Literal[
        "kernel", "memory", "scheduler", "communication", "algorithm", "graph", "engine", "hardware"
    ]
    group: Tag
    critical_share: Fraction
    local_speedup: float = Field(gt=1, le=1000)
    confidence: Fraction
    traffic_weight: Fraction = 1.0
    cost: Credits


class Config(Strict):
    name: Tag
    credits: Credits
    opportunities: list[Opportunity] = Field(min_length=1, max_length=24)
    min_gain: float = Field(default=0, ge=0, le=1)
    patience: int = Field(default=2, ge=1, le=16)


def optimize(options, limit):
    """Multiple-choice knapsack over next full rounds. Integer nanounits for stable comparisons."""
    groups = defaultdict(list)
    for item in sorted(options, key=lambda x: x["run_id"]):
        if not item.get("reason"):
            groups[item["group"]].append(item)
    frontier = {0: (0, ())}
    for group in sorted(groups):
        new = dict(frontier)
        for item in groups[group]:
            value = round(1e9 * item["utility"])
            if value <= 0:
                continue
            for spent, (score, ids) in frontier.items():
                cost = spent + item["reserve"]
                if cost > limit:
                    continue
                candidate = (score + value, ids + (item["run_id"],))
                if (
                    cost not in new
                    or candidate[0] > new[cost][0]
                    or (candidate[0] == new[cost][0] and candidate[1] < new[cost][1])
                ):
                    new[cost] = candidate
        best = -1
        frontier = {}
        for spent in sorted(new):
            if new[spent][0] > best:
                best = new[spent][0]
                frontier[spent] = new[spent]
    cost = max(frontier)
    score, ids = frontier[cost]
    return dict(selected=list(ids), credits=cost, weighted_score=score / 1e9)


def catalogue(db, pid):
    return [
        dict(
            budget_id=b.id,
            identity=b.identity,
            name=json.loads(b.config_json)["name"],
            revision=b.revision,
            remaining=json.loads(b.config_json)["credits"]
            - sum(x["charged"] for x in json.loads(b.ledger_json)),
        )
        for b in db.query(Budget).filter_by(project_id=pid).order_by(Budget.id.desc()).limit(50)
    ]


def bind(db, pid, body):
    cfg = Config.model_validate(body).model_dump()
    mapping = {}
    groups = {}
    for item in cfg["opportunities"]:
        rid = item["run_id"]
        if rid in mapping:
            raise ValueError("duplicate run")
        row = evolution._run(db, pid, rid)
        spec = json.loads(row.plan_json)
        if "runtime_space" not in spec:
            raise ValueError("requires end-to-end runtime replay")
        space = spec["runtime_space"]
        signature = digest(
            [
                spec["hardware"],
                spec["search"]["workload"]["model_artifact_hash"],
                spec["search"]["workload"]["dataset_hash"],
                spec["search"]["workload"]["engine_config_hash"],
                space["trace"],
                space["slo"],
                item["traffic_weight"],
            ]
        )
        if groups.setdefault(item["group"], signature) != signature:
            raise ValueError("incomparable alternatives")
        item["identity"] = row.identity
        mapping[rid] = row
    cfg["opportunities"].sort(key=lambda x: x["run_id"])
    return {**cfg, "project_id": pid, "schema": VERSION}, mapping


def load(db, pid, bid):
    b = db.get(Budget, positive_id(bid, "budget_id"))
    if not b or b.project_id != pid:
        raise ValueError("unknown budget")
    cfg = json.loads(b.config_json)
    if cfg["project_id"] != pid or cfg["schema"] != VERSION or digest(cfg) != b.identity:
        raise ValueError("budget drift")
    return b, cfg


def benefit(point):
    b, c = point["baseline"], point["candidate"]
    if any(
        c[k] < b[k] for k in ("goodput_rps", "output_quality_score", "requests_per_second", "slo_hit_rate")
    ):
        return 0.0
    return max(0.0, 1 - c["request_p95_ms"] / b["request_p95_ms"])


def evaluate(db, cfg, b=None):
    ledger = json.loads(b.ledger_json) if b else []
    pid = cfg["project_id"]
    history = defaultdict(list)
    for entry in ledger:
        history[entry["run_id"]].append(entry)
    remaining = cfg["credits"]
    options = []
    incumbent = defaultdict(float)
    pending = []
    for item in cfg["opportunities"]:
        rid = item["run_id"]
        row = evolution._run(db, pid, rid)
        membership = db.get(BudgetMember, rid)
        if row.identity != item["identity"] or (membership.budget_id if membership else None) != (
            b.id if b else None
        ):
            raise ValueError("run already managed or binding changed")
        plan = json.loads(row.plan_json)
        rounds = json.loads(row.rounds_json)
        if len(rounds) != len(history[rid]):
            raise ValueError("unaccounted round or pre-existing trial")
        for i, (batch, entry) in enumerate(zip(rounds, history[rid])):
            if (
                entry["round"] != i
                or digest(batch) != entry["digest"]
                or entry["charged"] != item["cost"] * len(batch)
            ):
                raise ValueError("round accounting mismatch")
            remaining -= entry["charged"]
        state = evolution.inspect_run(db, pid, rid)
        pending.extend(
            dict(run_id=rid, campaign_id=t["campaign_id"], status=t["status"])
            for t in state["trials"]
            if t["status"] not in {"measured", "failed", "blocked", "cancelled"}
        )
        gains = {p["candidate_id"]: benefit(p) for p in state["measurements"]}
        terminal = {
            t["candidate_id"] for t in state["trials"] if t["status"] in ("failed", "blocked", "cancelled")
        }
        best = stale = 0
        for batch in rounds:
            top = max((gains.get(x["candidate_id"], 0) for x in batch), default=0)
            if all(x["candidate_id"] in gains or x["candidate_id"] in terminal for x in batch):
                stale = 0 if top > best + 1e-6 else stale + 1
            best = max(best, top)
        incumbent[item["group"]] = max(incumbent[item["group"]], best)
        reserve = item["cost"] * plan["round_size"]
        reason = None
        if state["waiting"]:
            reason = "waiting"
        elif any(t["status"] in ("blocked", "cancelled") for t in state["trials"]):
            reason = "blocked"
        elif len(rounds) >= plan["max_rounds"]:
            reason = "round_limit"
        elif stale >= cfg["patience"]:
            reason = "no_progress"
        options.append(
            dict(
                **item,
                round=len(rounds),
                reserve=reserve,
                best=best,
                stale=stale,
                verified=len(gains),
                evidence=[p["evidence"] for p in state["measurements"]],
                reason=reason,
            )
        )
    if remaining < 0 or set(history) - {o["run_id"] for o in options}:
        raise ValueError("invalid ledger")
    for x in options:
        prior = x["critical_share"] * (1 - 1 / x["local_speedup"])
        gap = max(0, prior - incumbent[x["group"]])
        gain = gap * x["confidence"] / (1 + x["round"]) / (2 ** x["stale"])
        x.update(
            ceiling=prior,
            incumbent=incumbent[x["group"]],
            expected_gain=gain,
            utility=gain * x["traffic_weight"],
        )
        if not x["reason"]:
            if x["reserve"] > remaining:
                x["reason"] = "insufficient_credits"
            elif gain <= cfg["min_gain"]:
                x["reason"] = "below_threshold"
    wave = optimize([] if pending else options, remaining)
    return dict(
        budget_id=b.id if b else None,
        name=cfg["name"],
        identity=digest(cfg),
        revision=b.revision if b else 0,
        credits=cfg["credits"],
        remaining=remaining,
        ledger=ledger,
        options=options,
        wave=wave,
        pending=pending,
        status="waiting" if pending else "ready" if wave["selected"] else "stopped",
        production_authorized=False,
    )


def action(db, pid, args, read_only=False):
    op = args["action"]
    if op == "budget_list":
        return catalogue(db, pid)
    if op == "budget_status":
        b, cfg = load(db, pid, args["budget_id"])
        return evaluate(db, cfg, b)
    if op == "budget_preview":
        cfg, _ = bind(db, pid, args["config"])
        return evaluate(db, cfg)
    if read_only:
        raise ValueError("operator required")
    if op == "budget_create":
        cfg, mapping = bind(db, pid, args["config"])
        key = digest(cfg)
        if args.get("identity") != key:
            raise ValueError("preview changed; review again")
        old = db.query(Budget).filter_by(identity=key).first()
        if old:
            return evaluate(db, cfg, old)
        evaluate(db, cfg)
        b = Budget(project_id=pid, identity=key, config_json=dump(cfg))
        db.add(b)
        db.flush()
        for row in mapping.values():
            row.revision += 1  # fence a concurrent unmanaged advance
            db.add(BudgetMember(run_id=row.id, budget_id=b.id))
        db.flush()
        return evaluate(db, cfg, b)
    if op != "budget_allocate":
        raise ValueError("unknown budget action")
    b, cfg = load(db, pid, args["budget_id"])
    revision = positive_id(args["revision"], "revision")
    if b.identity != args["identity"] or revision != b.revision:
        raise ValueError("stale budget approval")
    view = evaluate(db, cfg, b)
    if view["status"] != "ready":
        return view
    entries = view["ledger"]
    # Acquire the versioned write before invoking generation. A failed wave rolls back in full.
    b.revision += 1
    db.flush()
    for item in view["options"]:
        if item["run_id"] not in view["wave"]["selected"]:
            continue
        rid = item["run_id"]
        batch = evolution._advance(db, pid, rid, item["round"])
        entries.append(
            dict(
                run_id=rid,
                round=item["round"],
                wave=revision,
                digest=digest(batch),
                campaign_ids=[t["campaign_id"] for t in batch],
                charged=len(batch) * item["cost"],
                expected_gain=item["expected_gain"],
                incumbent=item["incumbent"],
                basis=digest(view["options"]),
            )
        )
    b.ledger_json = dump(entries)
    db.flush()
    return evaluate(db, cfg, b)
