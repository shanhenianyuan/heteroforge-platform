"""Logical state ownership. Device handles and graph executables never enter the API."""

from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .execution_atoms import digest

Tag = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.:/+-]+$")]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Collective(Frozen):
    group: Tag
    op: Literal["all_reduce", "all_gather", "reduce_scatter", "all_to_all", "broadcast", "barrier"]
    dtype: Tag
    count: int = Field(ge=0, le=2**48)
    reduction: Literal["sum", "max", "min", "none"] = "none"
    root: int | None = Field(default=None, ge=0)
    stream: Tag

    @model_validator(mode="after")
    def valid(self):
        if (self.op == "broadcast") != (self.root is not None) or (
            self.op in ("all_reduce", "reduce_scatter")
        ) != (self.reduction != "none"):
            raise ValueError("collective signature mismatch")
        return self


class State(Frozen):
    vendor: Literal["cpu", "ascend", "muxi"]
    sdk: Tag
    driver: Tag
    architecture: Tag
    world: int = Field(ge=1, le=4096)
    topology: Hash
    weights: Hash
    layout: Hash
    abi: Hash
    kernel: Hash
    scheduler: Hash
    shape: Hash
    graph: Literal["off", "cpu_plan", "cann_ri", "maca_graph"]
    collectives: list[Collective] = Field(max_length=512)

    @model_validator(mode="after")
    def valid(self):
        if self.graph not in (
            "off",
            {"cpu": "cpu_plan", "ascend": "cann_ri", "muxi": "maca_graph"}[self.vendor],
        ):
            raise ValueError("graph does not belong to runtime")
        if any(c.root is not None and c.root >= self.world for c in self.collectives):
            raise ValueError("invalid broadcast root")
        return self


# A scheduler policy outside the captured region need not invalidate the compute graph.
OWNERS = {
    "context": ("worker", ["vendor", "sdk", "driver", "architecture"]),
    "model": ("worker", ["weights", "context", "topology", "world"]),
    "pool": ("worker", ["layout", "context", "model"]),
    "communicator": ("rank_group", ["context", "world", "topology", "collectives"]),
    "module": ("loader", ["abi", "kernel", "context"]),
    "compute_graph": ("executor", ["module", "pool", "model", "communicator", "shape", "graph"]),
    "dispatch": ("epoch", ["compute_graph", "scheduler"]),
    "kv": ("replay", ["pool", "dispatch"]),
}


def closure(fields):
    affected = set(fields)
    for key, (_, deps) in OWNERS.items():
        if affected.intersection(deps):
            affected.add(key)
    return [key for key in OWNERS if key in affected]


def plan(old, new):
    a, b = old.model_dump(), new.model_dump()
    changed = sorted(k for k in a if a[k] != b[k])
    affected = closure(changed)
    cold = sorted(
        set(changed)
        & {
            "vendor",
            "sdk",
            "driver",
            "architecture",
            "weights",
            "world",
            "topology",
            "layout",
            "abi",
            "collectives",
            "graph",
        }
    )
    if new.graph == "cann_ri" and "compute_graph" in affected:
        cold.append("unapproved_cann_capture")
    return dict(
        mode="rebuild" if cold else "switch" if changed else "reuse",
        changed=changed,
        rebuild_reasons=cold,
        invalidated=affected,
        reset_every_replay=["requests", "kv", "scratch"],
        recapture="compute_graph" in affected and new.graph != "off",
        collective_digest=digest(b["collectives"]),
        target=digest(b),
        execution_authorized=False,
    )


def preview(before, after):
    return {**plan(State.model_validate(before), State.model_validate(after)), "owners": OWNERS}


def graph_key(state, bindings):
    # Local addresses/handle generations must be checked on their own rank, never compared between devices.
    return digest([{k: v for k, v in state.model_dump().items() if k != "scheduler"}, bindings])


def check_votes(state, rows, *, session, epoch, phase, revision, namespace, bindings):
    if len(rows) != state.world or len(bindings) != state.world:
        raise ValueError("missing rank")
    seen = set()
    for row in rows:
        rank = row["rank"]
        if type(rank) != int or not 0 <= rank < state.world or rank in seen:
            raise ValueError("bad rank")
        seen.add(rank)
        local = bindings[str(rank)]
        if set(local) != {"context", "weights", "pool", "comm", "incarnation"} or not all(
            isinstance(s, str) and s for s in local.values()
        ):
            raise ValueError("missing state identity")
        required = dict(
            session=session,
            epoch=epoch,
            phase=phase,
            revision=revision,
            namespace=namespace,
            contract=digest(state.model_dump()),
            bindings=local,
            graph_key=graph_key(state, local) if state.graph != "off" else None,
            collective_digest=digest(state.model_dump()["collectives"]),
            inflight=0,
            kv_entries=0,
            streams_idle=True,
        )
        if any(k not in row or digest(row[k]) != digest(v) for k, v in required.items()):
            raise ValueError("rank state or fence mismatch")
    return digest(sorted(rows, key=lambda r: r["rank"]))
