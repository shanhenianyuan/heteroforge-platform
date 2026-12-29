"""Compile a verified runtime recipe into a dependency-locked inference assembly."""

from .engine_core import Unit, link
from .engine_synthesis import ALL, REQUIRES, CPU
from .execution_atoms import digest
from ..agent_kernel.implementation import VERSION, cpu_source, sha


def source(shape, tile):
    if type(tile) != int or tile not in (16, 32, 64, 128):
        raise ValueError("unsupported tile")
    return cpu_source(
        dict(
            workload=dict(zip(("m", "k", "n"), shape, strict=True)),
            algorithm_config={},
            execution_config={"tile": tile},
        )
    ).encode()


def assemble(choice, *, model, shape, device, trace, implementation=None, plugins=()):
    r = choice["recipe"]
    parts = set(r["components"])
    cpu = r["engine"] == "cpu-linear"
    if len(parts) != len(r["components"]) or parts - (CPU | {"cpu"} if cpu else ALL):
        raise ValueError("unknown or duplicate component")
    for group in (
        {"eager", "graph_capture"},
        {"priority", "fcfs"},
        {"full", "chunked"},
        {"dynamic_batch", "single"},
    ):
        if len(group & parts) > 1:
            raise ValueError("mutually exclusive package")
    if any(set(REQUIRES.get(x, ())) - parts for x in parts):
        raise ValueError("incomplete package dependencies")
    if (
        type(r["batch"]) != int
        or type(r["chunk"]) != int
        or r["batch"] < 1
        or r["chunk"] < 0
    ):
        raise ValueError("invalid runtime dimensions")
    if cpu and (
        r.get("backend", "cpu") != "cpu"
        or r.get("version", "1") != "1"
        or r["batch"] > shape[0]
    ):
        raise ValueError("CPU binding mismatch")
    backend = r.get("backend", "cpu")
    version = r.get("version", "1")
    kernel = implementation or {}
    if cpu and not kernel:
        kernel = dict(
            source_hash=sha(source(shape, choice["tile"])),
            language="c11",
            generator=VERSION,
        )

    def unit(name, pkg, needs=(), state=False, v="1", **params):
        return Unit(
            name, pkg, str(v), "state" if state else "logic", tuple(needs), params
        )

    units = [
        unit(
            "device",
            "device." + backend,
            state=True,
            v=version,
            fingerprint=device,
            inventory=r.get("inventory_hash"),
            parallel=[r.get(k, 1) for k in ("tp", "pp", "dp")],
        ),
        unit(
            "weights", "model.weights", ["device"], True, model=model, shape=list(shape)
        ),
        unit(
            "pool",
            "memory.rolling" if cpu else "memory.paged",
            ["weights"],
            True,
            layout=sorted(parts & {"kv_fp8", "tiered", "paged", "rolling_state"}),
        ),
        unit(
            "scheduler",
            "schedule.priority" if "priority" in parts else "schedule.fcfs",
            batch=r["batch"],
            continuous="continuous" in parts,
        ),
        unit(
            "prefill",
            "prefill.chunk" if r["chunk"] else "prefill.full",
            chunk=r["chunk"],
        ),
        unit("cache", "kv.prefix" if "prefix" in parts else "kv.disabled", ["pool"]),
        unit(
            "kernel",
            "kernel." + backend,
            ["device"],
            v=kernel.get("generator", VERSION),
            source_hash=kernel.get("source_hash"),
            tile=choice.get("tile"),
            language=kernel.get("language"),
        ),
        unit(
            "graph",
            "execution.capture" if "graph_capture" in parts else "execution.eager",
            ["kernel", "pool"],
            batch=r["batch"],
            chunk=r["chunk"],
        ),
        unit(
            "decode",
            "decode.speculative" if "speculative" in parts else "decode.greedy",
            ["graph"],
            draft=r.get("draft_hash"),
        ),
        unit(
            "dispatch",
            "engine." + r["engine"],
            ["scheduler", "prefill", "cache", "decode"],
            v=version,
            recipe=digest(r),
            trace=trace,
            plugins=digest(plugins),
            retry="retry" in parts,
        ),
    ]
    return link(units)


def candidate(spec, choice):
    w = spec["search"]["workload"]
    space = spec["runtime_space"]
    r = choice["recipe"]
    if r not in space["choices"]:
        raise ValueError("recipe outside engine plan")
    shape = (
        (w["m"], w["k"], w["n"])
        if r["engine"] == "cpu-linear"
        else (digest(spec["unit"]),)
    )
    return assemble(
        choice,
        model=w["model_artifact_hash"],
        shape=shape,
        device=digest([spec["hardware"], space.get("hardware_filter")]),
        trace=digest(space["trace"]),
        plugins=space.get("plugins", []),
    )


def shortlist(db, pid, rid, limit):
    """Rank feasibility-checked packages. Scores are priors, never performance evidence."""
    from ..agent_kernel import resource_hub as hub
    from . import engine_synthesis as engines, algorithm_atoms
    from .hardware_contract import discover
    from .runtime_trace import workload

    if type(limit) != int or not 1 <= limit <= 8:
        raise ValueError("shortlist size 1..8")
    spec = hub.plan(db, pid, rid)
    space = spec["runtime_space"]
    stats = workload(space["trace"])
    _, hw = algorithm_atoms._scope(db, pid, spec["search"]["hardware_id"])
    inventory = engines.inventory(hw, spec["unit"])
    cap = discover(hw)
    if (digest(cap.model_dump()) if cap else None) != space["hardware_filter"][
        "capability_hash"
    ]:
        raise ValueError("hardware contract changed; replan")
    sparse = stats["span_ms"] >= max(1, stats["count"] - 1) * space["slo"]["ttft_ms"]
    ranked = []
    for key, choice in hub.options(spec):
        r = choice["recipe"]
        parts = set(r["components"])
        if digest(inventory.get(r["engine"])) != r["inventory_hash"]:
            raise ValueError("engine inventory drift")
        engines.verify_profile(db, engines.materialize(space, r))
        reasons = dict(
            batch=(1 / r["batch"] if sparse else r["batch"] / max(1, stats["count"])),
            prefix=float(("prefix" in parts) == bool(stats["prefix_repeats"])),
            priority=float(("priority" in parts) == (stats["priorities"] > 1)),
            prefill=float(bool(r["chunk"]) == (stats["max_prompt"] >= 128)),
            device=1 / (r["tp"] * r["pp"] * r["dp"]),
        )
        ranked.append(
            dict(
                option=key, choice=choice, prior=sum(reasons.values()), factors=reasons
            )
        )
    from .failure_atoms import lab_context, scope_for, library

    ctx = lab_context(spec, hw)
    scopes = {r["option"]: digest(scope_for(ctx, r["choice"])) for r in ranked}
    atoms = library(db, pid, list(scopes.values()), limit=2000)
    by_scope = {}
    for atom in atoms:
        by_scope.setdefault(atom["scope"], []).append(
            {k: atom[k] for k in ("atom", "kind", "status", "advice")}
        )
    for row in ranked:
        row["failure_history"] = by_scope.get(scopes[row["option"]], [])
        row["risk"] = max(
            (
                {"repeated": 2, "observed": 1, "counterexample": 0}[x["status"]]
                for x in row["failure_history"]
            ),
            default=0,
        )
    ranked.sort(
        key=lambda x: (
            x["risk"] == 2,
            -x["prior"],
            x["risk"],
            abs((x["choice"]["tile"] or 0) - spec["search"]["workload"].get("n", 0)),
            x["option"],
        )
    )
    selected = []
    seen = set()
    for row in ranked:
        recipe = digest(row["choice"]["recipe"])
        if recipe not in seen:
            selected.append(row)
            seen.add(recipe)
    result = sorted(
        selected + [x for x in ranked if x not in selected],
        key=lambda x: x["risk"] == 2,
    )[:limit]
    for row in result:
        row["assembly"] = candidate(spec, row["choice"])
        row["needs"] = (
            "compile_or_reuse"
            if row["choice"]["recipe"]["engine"] == "cpu-linear"
            else "approved_device_package"
        )
    return dict(
        plan=digest([digest(spec), [r["assembly"]["lock"] for r in result]]),
        workload=stats,
        avoided=[
            dict(option=r["option"], reasons=r["failure_history"])
            for r in ranked
            if r["risk"] == 2
        ][:8],
        deprioritized=sum(r["risk"] == 2 for r in ranked),
        unit=spec["unit"]["unit_id"],
        choices=result,
        production_authorized=False,
    )
