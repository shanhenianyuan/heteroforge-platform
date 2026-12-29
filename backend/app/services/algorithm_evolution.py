"""Project-scoped, restartable graph-to-implementation experiments."""

import json
import math
from pathlib import Path

from ..agent_kernel import implementation as agent
from ..models import (
    AlgorithmEvolutionRun as Run,
    AlgorithmKnowledge as Knowledge,
    ModelFactoryOptimizationJob as Campaign,
    AlgorithmCandidate,
    HardwareExecutionJob as Job,
)
from . import inference_plugins as plugins
from . import algorithm_atoms as aa
from .execution_atoms import digest, dump, positive_id
from .semantic_graph import extract
from . import engine_synthesis as runtime

VERSION = "heteroforge.evolution/v1"
AXES = ("latency_ratio", "inverse_throughput_ratio", "accuracy_loss", "mean_kl")
BASELINE = dict(zip(AXES, (1.0, 1.0, 0.0, 0.0)))


def _run(db, pid, rid):
    row = db.get(Run, positive_id(rid, "run_id"))
    if not row or row.project_id != positive_id(pid, "project_id"):
        raise ValueError("run outside project")
    if digest(json.loads(row.plan_json)) != row.identity:
        raise ValueError("plan changed")
    return row


def plan(db, body):
    aa._obj(
        body,
        (
            "project_id",
            "hardware_id",
            "graph_document",
            "unit_id",
            "artifacts",
            "numeric_mode",
            "quality_policy",
        ),
        (
            "generator",
            "seed",
            "round_size",
            "max_rounds",
            "experiment",
            "trusted_seed",
            "runtime",
            "transfer_seed",
            "plugins",
            "lab_report",
        ),
        "experiment",
    )
    graph = body["graph_document"]
    units = extract(graph)["units"]
    if body["unit_id"] == "auto":
        if len(units) != 1:
            raise ValueError("auto requires exactly one matched unit; select an explicit unit_id")
        unit = units[0]
    else:
        unit = next((u for u in units if u["unit_id"] == body["unit_id"]), None)
    if not unit:
        raise ValueError("no eligible subgraph with this identity")
    pid = body["project_id"]
    hid = body["hardware_id"]
    _, hw = aa._scope(db, pid, hid)
    artifacts = aa._obj(body["artifacts"], (*aa.HASH_FIELDS, "artifact_refs"), name="artifacts")
    if graph.get("model_artifact_hash") != artifacts["model_artifact_hash"]:
        raise ValueError("graph and model artifact mismatch")
    work = aa._workload({**artifacts, **unit["workload"]})
    mode = body.get("generator", "native")
    supported = agent.domains(hw, work, mode)
    policy = aa._policy(body["quality_policy"], "approximate_allowed")
    numeric = body["numeric_mode"]
    search = dict(
        project_id=pid,
        hardware_id=hid,
        model_atom=unit["model_atom"],
        workload=work,
        numeric_mode=numeric,
        quality_policy=policy
        if numeric == "approximate_allowed"
        else {k: v for k, v in policy.items() if k != "model"},
        supported=supported,
        seed=aa._int(body.get("seed", 0), 0, 2**63 - 32, "seed"),
        limit=128,
    )
    experiment = body.get("experiment", "default")
    if not isinstance(experiment, str) or not 1 <= len(experiment) <= 80:
        raise ValueError("invalid experiment name")
    stack = plugins.resolve(db, pid, body["plugins"]) if "plugins" in body else []
    settings = body.get("runtime")
    if stack:
        if not isinstance(settings, dict):
            raise ValueError("plugins require runtime synthesis")
        settings = plugins.constrain(stack, hw, unit, work, search, settings)
    result = aa.search(db, search)
    if not result["candidate_count"]:
        raise ValueError("no feasible implementation under current policy")
    space = (
        runtime.synthesize(db, hw, unit, graph, settings, numeric, batch_limit=plugins.batch_limit(stack))
        if "runtime" in body
        else None
    )
    if stack:
        plugins.bind(space, stack)
        pinned = plugins.pinned_kernel(db, pid, unit, space)
        if pinned:
            space["choices"] = [r for r in space["choices"] if plugins.matches_engine(r, pinned)]
            result["candidates"] = [
                r for r in result["candidates"] if plugins.matches_kernel(r["contract"], pinned)
            ]
            if not space["choices"] or not result["candidates"]:
                raise ValueError("approved kernel incompatible with this search")
    if "lab_report" in body:
        report = body["lab_report"]
        if (
            not isinstance(report, dict)
            or len(dump(report).encode()) > 512 * 1024
            or not any(x["manifest"]["effect"].get("experiment_hash") == digest(report) for x in stack)
            or report.get("trace_hash") != digest(space["trace"])
        ):
            raise ValueError("unbound lab history")
    transfer = body.get("transfer_seed")
    if transfer is not None:
        if not space or body.get("trusted_seed") is not None:
            raise ValueError("transfer requires runtime and a single seed")
        if transfer == "auto":
            transfer = nearest_active(db, pid, unit, space, result, hw)
        else:
            transfer_hint(db, pid, transfer, unit)
    trusted_seed = body.get("trusted_seed")
    if trusted_seed is not None:
        from .evolution_governance import active

        seed = active(db, pid, aa._hash(trusted_seed, "trusted_seed"))["implementation"]
        if (
            (bool(space) != ("runtime" in seed["evolution"]))
            or (
                space
                and not any(
                    runtime.materialize(space, r) == seed["evolution"]["runtime"] for r in space["choices"]
                )
            )
            or seed["hardware"] != result["hardware_inventory"]
            or seed["workload"] != work
            or seed["evolution"]["unit"] != unit
            or seed["algorithm"] not in search["supported"]
        ):
            raise ValueError("knowledge not applicable to this unit and hardware")
    return dict(
        **({"runtime_space": space, "transfer_seed": transfer} if space else {}),
        **({"lab_report": body["lab_report"]} if "lab_report" in body else {}),
        schema=VERSION,
        trusted_seed=trusted_seed,
        unit=unit,
        hardware=result["hardware_inventory"],
        experiment=experiment,
        search=search,
        generator=mode,
        generator_revision=agent.VERSION,
        model_policy=policy["model"],
        round_size=aa._int(body.get("round_size", 4), 1, 12, "round size"),
        max_rounds=aa._int(body.get("max_rounds", 3), 1, 16, "max rounds"),
        algorithm_versions={k: aa._catalog()[k]["definition_digest"] for k in search["supported"]},
        decisions=result["rejected"],
        feasible=result["eligible_cartesian_counts"],
    )


def nearest_active(db, pid, unit, space, result, hw):
    """Choose only active knowledge whose algorithm survived this fresh search."""
    from .runtime_trace import workload
    from .evolution_governance import active
    from os import getenv

    if not getenv("HETEROFORGE_TEC_READONLY_DB"):
        return None
    rows = (
        db.query(Knowledge.digest)
        .join(Run, Run.id == Knowledge.run_id)
        .filter(Run.project_id == pid)
        .order_by(Knowledge.created_at.desc(), Knowledge.digest)
        .limit(64)
    )
    options = {c["contract"]["algorithm"] for c in result["candidates"]}
    engines = {r["engine"] for r in space["choices"]}
    eligible = []
    for (key,) in rows:
        try:
            seed = active(db, pid, key)["implementation"]
        except ValueError:
            continue
        old = seed["evolution"].get("runtime")
        if (
            not old
            or seed["algorithm"] not in options
            or seed["workload"]["semantic_family"] != unit["workload"]["semantic_family"]
        ):
            continue
        a = workload(old["trace"])
        b = space["workload"]
        score = (
            seed["hardware"]["vendor"] != hw.vendor,
            old["engine"] not in engines,
            seed["workload"]["dtype"] != unit["workload"]["dtype"],
            sum(
                abs(a[k] - b[k]) / max(1, a[k], b[k])
                for k in ("count", "span_ms", "max_context", "prefix_repeats", "output_tokens")
            ),
        )
        eligible.append((score, key))
    return min(eligible)[1] if eligible else None


def verify_lineage(db, contract, *, dispatch=False):
    """Recheck controller state before dispatch, execution and signature, preserving history."""
    ev = contract.get("evolution", {})
    if ev and (dispatch or "hardware_execution" in ev):
        from .hardware_contract import discover

        _, hw = aa._scope(db, contract["project_id"], contract["hardware"]["id"])
        cap = discover(hw)
        if cap is None or ev.get("hardware_execution", {}).get("capability_hash") != digest(cap.model_dump()):
            raise ValueError("device contract missing or changed; probe and replan")
        if cap.backend == "cpu":
            from .hardware_contract import cpu_request, validate_lowering

            validate_lowering(cap, contract, cpu_request(contract))
    if "runtime" not in ev:
        return
    row = _run(db, contract["project_id"], ev["run_id"])
    if row.identity != ev["plan"]:
        raise ValueError("runtime plan identity changed")
    plan = json.loads(row.plan_json)
    space = plan["runtime_space"]
    if "plugins" in space:
        stack = space["plugins"]
        _, hw = aa._scope(db, contract["project_id"], contract["hardware"]["id"])
        cfg = ev["runtime"]
        current = runtime.inventory(hw, ev["unit"]).get(cfg["engine"])
        if digest(current) != cfg["inventory_hash"]:
            raise ValueError("engine or hook inventory changed")
        if plugins.resolve(db, contract["project_id"], [x["digest"] for x in stack]) != stack:
            raise ValueError("plugin resolution changed")
        pinned = plugins.pinned_kernel(db, contract["project_id"], ev["unit"], space)
        if pinned and (
            not plugins.matches_kernel(contract, pinned)
            or not plugins.matches_engine(cfg, pinned)
            or ev["implementation"] != pinned["evolution"]["implementation"]
        ):
            raise ValueError("approved kernel binding changed")
    if not any(runtime.materialize(space, c) == ev["runtime"] for c in space["choices"]):
        raise ValueError("runtime outside approved plan")
    key = plan.get("transfer_seed") or plan.get("trusted_seed")
    if key:
        from .evolution_governance import active

        active(db, row.project_id, key)


def transfer_hint(db, pid, key, unit):
    from .evolution_governance import active

    seed = active(db, pid, aa._hash(key, "transfer_seed"))["implementation"]
    if (
        "runtime" not in seed["evolution"]
        or seed["workload"]["semantic_family"] != unit["workload"]["semantic_family"]
    ):
        raise ValueError("incompatible runtime experience")
    # Transfer preferences only. No binary, scores, privileges or device identity.
    return dict(
        algorithm=seed["algorithm"],
        algorithm_config=seed["algorithm_config"],
        execution_config=seed["execution_config"],
        runtime=seed["evolution"]["runtime"],
        candidate_digest=digest(seed),
        values={},
    )


def create(db, body):
    spec = plan(db, body)
    pid = body["project_id"]
    identity = digest(spec)
    row = db.query(Run).filter_by(project_id=pid, identity=identity).first()
    if not row:
        row = Run(project_id=pid, identity=identity, plan_json=dump(spec))
        db.add(row)
        db.flush()
    return {
        "run_id": row.id,
        "identity": row.identity,
        "plan": spec,
        "rounds": json.loads(row.rounds_json),
    }


def verify_measurement(contract, result, verified, report):
    ev = contract["evolution"]
    from .hardware_contract import verify_receipt

    verify_receipt(contract, result)
    impl = ev["implementation"]
    if (
        agent.sha(impl["source"].encode()) != impl["source_hash"]
        or impl["source_hash"] not in verified
        or result.get("compiled_source_hash") != impl["source_hash"]
        or result.get("executed_artifact_hash") != report["candidate_binary_hash"]
        or result.get("observed_unit_id") != ev["unit"]["unit_id"]
        or result.get("observed_graph_hash") != ev["unit"]["graph_hash"]
    ):
        raise ValueError("unbound graph, source or executed binary")
    timing = aa._hash(result.get("timing_hash"), "timing_hash")
    independent = [
        timing,
        impl["source_hash"],
        report["candidate_binary_hash"],
        result["algorithm_report_hash"],
        report["model"]["raw_hash"],
        report["operator"]["raw_hash"],
        report["system"]["raw_hash"],
        contract["workload"]["engine_config_hash"],
        contract["workload"]["operator_manifest_hash"],
    ]
    if "runtime" in ev:
        cfg = digest(ev["runtime"])
        if result.get("observed_runtime_hash") != cfg:
            raise ValueError("runtime not bound")
        independent.append(cfg)
        if "plugins" in ev["runtime"]:
            plugins.validate(contract, result, report, verified)
            independent.append(digest(result["plugin_receipt"]))
    if len(set(independent)) != len(independent) or not set(independent) <= verified:
        raise ValueError("independent implementation artifacts required")
    aa._int(result.get("repetitions"), 5, 100000, "repetitions")
    for side in ("baseline", "candidate"):
        x = result[side + "_metrics"]
        for k in ("request_p95_ms", "requests_per_second"):
            aa._number(x[k], 1e-12, 1e15, k)
        if x["output_quality_score"] != report["model"][side + "_accuracy"]:
            raise ValueError("model quality and measured accuracy disagree")


def timing_metrics(times):
    import numpy as np

    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or not 5 <= len(t) <= 100000 or not np.isfinite(t).all() or t.min() <= 0:
        raise ValueError("invalid paired timings")
    return {"request_p95_ms": float(np.percentile(t, 95)), "requests_per_second": float(1000 / t.mean())}


def check_timings(result, root, runtime_config=None):
    entry = next(x for x in result["verified_artifacts"] if x["sha256"] == result["timing_hash"])
    root = Path(root).resolve()
    path = (root / entry["path"]).resolve()
    if root not in path.parents or path.stat().st_size > 8 * 1024**2:
        raise ValueError("invalid timing file")
    raw = path.read_bytes()
    if agent.sha(raw) != entry["sha256"]:
        raise ValueError("timing file changed")
    times = json.loads(raw)
    if runtime_config is not None:
        from .runtime_trace import verify

        return verify(times, runtime_config, result)
    for side in ("baseline", "candidate"):
        samples = times[side + "_ms"]
        if len(samples) != result["repetitions"] or any(type(x) not in (int, float) for x in samples):
            raise ValueError("timing count mismatch")
        for k, v in timing_metrics(samples).items():
            if not math.isclose(result[side + "_metrics"][k], v, rel_tol=1e-8):
                raise ValueError("raw timing differs from summary")


def dominates(left, right):
    return all(left[k] <= right[k] for k in AXES) and any(left[k] < right[k] for k in AXES)


def pareto(points):
    # Hold each point to its paired baseline. Compare eligible candidates on
    # absolute times and throughput, so a noisy baseline cannot improve rank.
    def beats_baseline(p):
        if "runtime" not in p:
            return p["values"] != BASELINE and not dominates(BASELINE, p["values"])
        b, c = p["baseline"], p["candidate"]
        return any(c[k] < b[k] for k in ("request_p95_ms", "ttft_p95_ms", "tpot_p95_ms")) or any(
            c[k] > b[k] for k in ("goodput_rps", "requests_per_second", "output_quality_score")
        )

    eligible = [p for p in points if beats_baseline(p)]

    def objectives(p):
        c = p["candidate"]
        return (
            c["request_p95_ms"],
            -c["requests_per_second"],
            -c["output_quality_score"],
            p["values"]["mean_kl"],
            *((c["ttft_p95_ms"], c["tpot_p95_ms"], -c["goodput_rps"]) if "runtime" in p else ()),
        )

    scores = [objectives(p) for p in eligible]
    return [
        p
        for p, v in zip(eligible, scores)
        if not any(q != v and all(a <= b for a, b in zip(q, v)) for q in scores)
    ]


def _point(db, row, item, index):
    record = db.get(AlgorithmCandidate, item["candidate_id"])
    if not record or record.digest != item["digest"] or record.campaign_id != item["campaign_id"]:
        raise ValueError("candidate record drift")
    contract = json.loads(record.contract_json)
    ev = contract["evolution"]
    base = {k: v for k, v in contract.items() if k != "evolution"}
    base["objective"] = "latency"
    key = digest([digest(base), digest(ev["runtime"])]) if "runtime" in ev else digest(base)
    if key != item["base"] or ev["implementation"]["source_hash"] != item["source_hash"]:
        raise ValueError("invalid implementation binding")
    if ev["plan"] != row.identity or ev["round"] != index or ev["run_id"] != row.id:
        raise ValueError("cross-run candidate")
    audit = aa.audit(db, row.project_id, record.id)
    if "signed_job_id" not in audit:
        return None, audit["hardware_job_status"] or audit["campaign_status"]
    job = db.get(Job, audit["signed_job_id"])
    r = json.loads(job.result_json)
    m = r["algorithm_validation_report"]["model"]
    b, c = r["baseline_metrics"], r["candidate_metrics"]
    axes = dict(
        latency_ratio=c["request_p95_ms"] / b["request_p95_ms"],
        inverse_throughput_ratio=b["requests_per_second"] / c["requests_per_second"],
        accuracy_loss=m["baseline_accuracy"] - m["candidate_accuracy"],
        mean_kl=m["mean_kl"],
    )
    return dict(
        **({"runtime": ev["runtime"], "timing_hash": r["timing_hash"]} if "runtime" in ev else {}),
        candidate_id=record.id,
        candidate_digest=record.digest,
        job_id=job.id,
        algorithm=contract["algorithm"],
        algorithm_config=contract["algorithm_config"],
        execution_config=contract["execution_config"],
        values=axes,
        baseline=b,
        candidate=c,
        quality=m,
        evidence=r["worker_attestation"]["evidence_sha256"],
        fingerprint=r["hardware_fingerprint"],
        report_hash=r["algorithm_report_hash"],
        binary_hash=r["executed_artifact_hash"],
        source_hash=r["compiled_source_hash"],
    ), "measured"


def inspect_run(db, pid, rid):
    row = _run(db, pid, rid)
    rounds = json.loads(row.rounds_json)
    plan = json.loads(row.plan_json)
    states = []
    receipts = []
    points = []
    scopes = set()
    for idx, batch in enumerate(rounds):
        for item in batch:
            point, status = _point(db, row, item, idx)
            reason = None
            if status in {"failed", "blocked", "cancelled"}:
                campaign = db.get(Campaign, item["campaign_id"])
                job = db.get(Job, campaign.hardware_job_id) if campaign.hardware_job_id else None
                reason = job.error[-300:] if job and job.error else status
            states.append({**item, "round": idx, "status": status, "reason": reason})
            if point:
                scopes.add(
                    digest(
                        [
                            point["fingerprint"],
                            point["quality"]["baseline_accuracy"],
                            point["quality"]["baseline_ppl"],
                            point["quality"]["samples"],
                        ]
                    )
                )
                points.append(point)
                proof = json.loads(db.get(Job, point["job_id"]).result_json).get("execution_receipt")
                if proof:
                    receipts.append(dict(id=point["candidate_id"], proof=proof))
    if len(scopes) > 1:
        raise ValueError("incomparable fingerprints, sample counts or baseline quality")
    waiting = any(x["status"] not in ("failed", "cancelled", "blocked", "measured") for x in states)
    return dict(
        **({"lab_report": plan["lab_report"]} if "lab_report" in plan else {}),
        **({"runtime_space": plan["runtime_space"]} if "runtime_space" in plan else {}),
        run_id=rid,
        identity=row.identity,
        project_id=pid,
        rounds=len(rounds),
        max_rounds=plan["max_rounds"],
        waiting=waiting,
        trials=states,
        measurements=points,
        execution_receipts=receipts,
        frontier=pareto(points),
        axes_minimized=("request_p95_ms", "negative_requests_per_second", "negative_accuracy", "mean_kl")
        + (("ttft_p95_ms", "tpot_p95_ms", "negative_goodput_rps") if "runtime_space" in plan else ()),
        baseline=BASELINE,
        production_authorized=False,
    )


def _distance(c, parent):
    if c["algorithm"] != parent["algorithm"]:
        return 100
    return sum(
        v != parent[part].get(k)
        for part in ["algorithm_config", "execution_config"]
        for k, v in c[part].items()
    )


def advance(db, pid, rid, expected_round):
    from ..models import BudgetMember

    row = _run(db, pid, rid)
    if db.get(BudgetMember, row.id) and expected_round >= len(json.loads(row.rounds_json)):
        raise ValueError("managed run requires global budget allocation")
    return _advance(db, pid, rid, expected_round)


def _advance(db, pid, rid, expected_round):
    row = _run(db, pid, rid)
    plan_spec = json.loads(row.plan_json)
    rounds = json.loads(row.rounds_json)
    idx = len(rounds)
    aa._int(expected_round, 0, 16, "expected_round")
    if expected_round < idx:
        return rounds[expected_round]
    if expected_round != idx or idx >= plan_spec["max_rounds"]:
        raise ValueError("round unavailable")
    state = inspect_run(db, pid, rid)
    if state["waiting"]:
        raise ValueError("current round still pending approval or evidence")
    search = plan_spec["search"]
    if plan_spec["generator_revision"] != agent.VERSION or any(
        aa._catalog()[k]["definition_digest"] != v for k, v in plan_spec["algorithm_versions"].items()
    ):
        raise ValueError("algorithm catalog or generator changed; replan")
    options = aa.search(db, {**search, "seed": search["seed"] + idx})
    if options["hardware_inventory"] != plan_spec["hardware"]:
        raise ValueError("device changed; replan")
    seen = {x["base"] for x in state["trials"]}
    pool = [x for x in options["candidates"] if x["candidate_digest"] not in seen]
    space = plan_spec.get("runtime_space")
    pinned = plugins.pinned_kernel(db, pid, plan_spec["unit"], space)
    if pinned:
        options["candidates"] = [
            r for r in options["candidates"] if plugins.matches_kernel(r["contract"], pinned)
        ]
    if space:
        recipes = [runtime.materialize(space, r) for r in space["choices"]]
        keys = [digest(r) for r in recipes]
        pool = []
        for i, x in enumerate(options["candidates"]):
            for j in range(len(recipes)):
                ix = (i + j + idx) % len(recipes)
                key = digest([x["candidate_digest"], keys[ix]])
                if key not in seen:
                    pool.append({**x, "runtime": recipes[ix], "candidate_digest": key})
    parents = state["frontier"]
    if plan_spec.get("transfer_seed"):
        hint = transfer_hint(db, pid, plan_spec["transfer_seed"], plan_spec["unit"])
        if not idx:
            parents = [hint]
    if plan_spec.get("trusted_seed"):
        from .evolution_governance import active

        seed = active(db, pid, plan_spec["trusted_seed"])["implementation"]
        if not idx:
            parents = [dict(seed, candidate_digest=digest(seed), values={})]
    selected = []
    batch = []
    # Alternate exploitation near observed nondominated parents and exploration.
    while pool and len(selected) < plan_spec["round_size"]:
        parent = parents[(len(selected) // 2) % len(parents)] if parents and len(selected) % 2 == 0 else None

        def distance(x):
            score = _distance(x["contract"], parent) if parent else 0
            if space:
                cfg = x["runtime"]
                if parent:
                    old = parent.get("runtime") or parent["evolution"]["runtime"]
                    score += len(set(cfg["components"]) ^ set(old["components"])) + sum(
                        cfg[k] != old[k] for k in ("engine", "batch", "tp", "pp", "dp", "chunk")
                    )
                else:
                    score += sum(y["runtime"] == cfg for y, _ in selected) * 10
                    score += sum(
                        y["contract"]["algorithm"] == x["contract"]["algorithm"] for y, _ in selected
                    )
            return score

        choice = min(pool, key=distance) if parent or space else pool[0]
        pool.remove(choice)
        selected.append((choice, parent))
    if not selected:
        raise ValueError("sample pool exhausted")
    for choice, parent in selected:
        c = choice["contract"]
        impl = (
            pinned["evolution"]["implementation"]
            if pinned
            else agent.generate(
                db,
                c,
                plan_spec["unit"],
                plan_spec["generator"],
                [p["values"] for p in parents[:4]],
                **({"runtime": choice["runtime"]} if space else {}),
            )
        )
        ev = dict(
            **({"runtime": choice["runtime"]} if space else {}),
            plan=row.identity,
            unit=plan_spec["unit"],
            run_id=rid,
            round=idx,
            implementation=impl,
            model_policy=plan_spec["model_policy"],
            parent=parent["candidate_digest"] if parent else None,
        )
        from .hardware_contract import discover

        _, hw = aa._scope(db, pid, c["hardware"]["id"])
        device = discover(hw)
        if device:
            ev["hardware_execution"] = dict(
                capability_hash=digest(device.model_dump()),
                fingerprint=device.fingerprint,
                graph="capture"
                if "graph_capture" in ev.get("runtime", {}).get("components", [])
                else "eager",
            )
        candidate = aa.persist_choice(db, {**c, "evolution": ev, "objective": "quality"})
        batch.append(
            dict(
                candidate_id=candidate["id"],
                campaign_id=candidate["campaign_id"],
                digest=candidate["candidate_digest"],
                **(
                    {"runtime_hash": digest(choice["runtime"]), "engine": choice["runtime"]["engine"]}
                    if space
                    else {}
                ),
                base=choice["candidate_digest"],
                algorithm=c["algorithm"],
                source_hash=impl["source_hash"],
                parent=ev["parent"],
            )
        )
    row.rounds_json = dump([*rounds, batch])
    db.flush()
    return batch


def manifest(db, pid, rid, cid):
    row = _run(db, pid, rid)
    state = inspect_run(db, pid, rid)
    if state["waiting"]:
        raise ValueError("cannot freeze an unfinished round")
    p = next((p for p in state["frontier"] if p["candidate_id"] == positive_id(cid, "candidate_id")), None)
    if p is None:
        raise ValueError("only audited Pareto candidates are eligible")
    contract = json.loads(db.get(AlgorithmCandidate, cid).contract_json)
    asset = (
        "algorithm/"
        + str(pid)
        + "/"
        + digest([contract["workload"], contract["hardware"], contract["evolution"]["unit"]])
    )
    return {
        "schema": VERSION,
        "asset": asset,
        "plan": row.identity,
        "implementation": contract,
        "algorithm_definition": aa._catalog()[contract["algorithm"]],
        "measurement": p,
        **(
            {
                "runtime_search": {
                    "trials": [{k: v for k, v in t.items() if k != "reason"} for t in state["trials"]],
                    "space": state["runtime_space"],
                }
            }
            if "runtime_space" in state
            else {}
        ),
        "comparison": digest(state["measurements"]),
        "frontier": [x["candidate_digest"] for x in state["frontier"]],
    }


def archive(db, pid, rid, cid):
    data = manifest(db, pid, rid, cid)
    key = digest(data)
    if not db.get(Knowledge, key):
        db.add(Knowledge(run_id=rid, candidate_id=cid, digest=key, manifest_json=dump(data)))
        db.flush()
    return {
        "asset": data["asset"],
        "candidate": key,
        "status": "awaiting_independent_TEC",
        "deployment_authorized": False,
    }


def action(db, args, scope=None, read_only=False):
    op = args["action"]
    if op == "runtime_catalog":
        return runtime.catalogue(args.get("engine"))
    if op == "extract":
        return extract(args["graph_document"])
    if read_only and scope is None:
        raise ValueError("project scope required")
    pid = positive_id(args.get("project_id", scope), "project_id")
    if scope is not None and scope != pid:
        raise ValueError("project scope mismatch")
    if isinstance(op,str) and op.startswith("monitor_"):
        from .serving_monitor import action as monitor_action
        return monitor_action(db,pid,args,read_only)
    if isinstance(op, str) and op.startswith("hub_"):
        from ..agent_kernel.super_agent import resource_action
        return resource_action(db,pid,args,read_only)
    if isinstance(op, str) and op.startswith("budget_"):
        from ..agent_kernel.super_agent import optimization_action

        return optimization_action(db, pid, args, read_only)
    if op in ("hardware_capabilities", "hardware_contract"):
        from .hardware_contract import action as hardware_action

        return hardware_action(db, pid, args)
    if op in ("workload_streams", "workload_profile"):
        from .workload import streams, profile

        if op == "workload_streams":
            return streams(db, pid)
        return profile(db, pid, args["stream"], args.get("seconds", 300))
    if op=="failure_atoms":
        from .failure_atoms import library
        return library(db,pid)
    if op=="state_compare":
        from .state_ir import compare
        return compare(args["before"],args["after"],args["mode"])
    if op=="state_transition":
        from .state_ir import transition
        return transition(**args["step"])
    if op == "runtime_contract":
        from .runtime_contract import preview

        return preview(args["before"], args["after"])
    if op == "dual_probe":
        from .dual_engine import probe

        return probe(**args["window"])
    if isinstance(op, str) and op.startswith("plugin_"):
        return plugins.action(db, pid, args, read_only)
    if op == "inspect":
        return inspect_run(db, pid, args["run_id"])
    if op == "list":
        from ..models import BudgetMember

        managed = {
            row[0]
            for row in db.query(BudgetMember.run_id)
            .join(Run, Run.id == BudgetMember.run_id)
            .filter(Run.project_id == pid)
        }
        return [
            {
                "run_id": r.id,
                "identity": r.identity,
                "rounds": len(json.loads(r.rounds_json)),
                "unit": json.loads(r.plan_json)["unit"]["nodes"],
                "experiment": json.loads(r.plan_json)["experiment"],
                "round_size": json.loads(r.plan_json)["round_size"],
                "hub_eligible": "runtime_space" in json.loads(r.plan_json) and not json.loads(r.plan_json)["runtime_space"].get("plugins"),
                "budget_eligible": r.id not in managed
                and not json.loads(r.rounds_json)
                and "runtime_space" in json.loads(r.plan_json),
            }
            for r in db.query(Run).filter_by(project_id=pid).order_by(Run.id.desc()).limit(100)
        ]
    if op == "synthesize":
        if "runtime" not in args["spec"]:
            raise ValueError("runtime.trace and runtime.slo required")
        return plan(db, {**args["spec"], "project_id": pid})["runtime_space"]
    if op == "plan":
        return plan(db, {**args["spec"], "project_id": pid})
    if op == "knowledge":
        from .evolution_governance import active

        return active(db, pid, aa._hash(args["digest"], "digest"))
    if op == "archives":
        run = _run(db, pid, args["run_id"])
        return [
            {
                "digest": x.digest,
                "candidate_id": x.candidate_id,
                "asset": json.loads(x.manifest_json)["asset"],
            }
            for x in db.query(Knowledge).filter_by(run_id=run.id).all()
        ]
    if read_only:
        raise ValueError("operator endpoint required")
    if op == "proposal":
        from .evolution_governance import proposal

        return proposal(db, pid, args["digest"], args["parent"], args["genesis"], args["policy"], args["ttl"])
    if op == "create":
        return create(db, {**args["spec"], "project_id": pid})
    if op == "advance":
        return advance(db, pid, args["run_id"], args["expected_round"])
    if op == "archive":
        return archive(db, pid, args["run_id"], args["candidate_id"])
    raise ValueError("unknown evolution action")
