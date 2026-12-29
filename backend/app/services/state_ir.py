"""Typed state manifests. No device pointers, snapshot payloads or execution grants."""

from graphlib import TopologicalSorter, CycleError
from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .execution_atoms import digest

Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_./:+-]{1,128}$")]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Dim = Annotated[int, Field(ge=1, le=2**40)]
Pos = Annotated[int, Field(ge=0, le=2**52)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Storage(Strict):
    dtype: Literal[
        "fp16",
        "bf16",
        "fp32",
        "fp64",
        "int8",
        "int32",
        "int64",
        "fp8_e4m3",
        "fp8_e5m2",
        "uint8",
        "int4",
    ]
    layout: Name
    strides: list[Dim] = Field(min_length=1, max_length=12)
    alignment: Dim
    block: Dim = 1
    sharding: Name
    encoding: Name
    abi: Name


class Slot(Strict):
    name: Name
    kind: Literal["kv", "recurrent_matrix", "conv_window", "lookup"]
    semantic: Name
    shape: list[Dim] = Field(min_length=1, max_length=12)
    growth: Literal["fixed", "growing", "window"]
    token_axis: int | None = None
    update: Literal["append", "overwrite", "recurrence"]
    layers: list[Pos] = Field(min_length=1, max_length=4096)
    nodes: list[Name] = Field(default_factory=list, max_length=128)
    depends: list[Name] = Field(default_factory=list, max_length=128)
    token_scope: Literal["prefix", "window", "position", "request"]
    rollback: Literal["truncate", "snapshot", "recompute"]
    pd: Literal["copy", "convert", "recompute", "deny"]
    migration: Literal["copy", "convert", "recompute", "deny"]
    algorithm: Name
    kernel: Hash
    storage: Storage

    @model_validator(mode="after")
    def valid(self):
        for items in (self.layers, self.nodes, self.depends):
            if len(items) != len(set(items)):
                raise ValueError("duplicate dependency")
        if self.growth == "fixed":
            if self.token_axis is not None:
                raise ValueError("fixed shape has no changing axis")
        elif self.token_axis is None or not 0 <= self.token_axis < len(self.shape):
            raise ValueError("invalid token axis")
        if self.growth == "window" and self.token_scope != "window":
            raise ValueError("window scope required")
        if self.kind == "conv_window" and self.growth != "window":
            raise ValueError("bounded convolution required")
        if self.kind == "recurrent_matrix" and (
            self.update != "recurrence" or self.growth != "fixed" or len(self.shape) < 2
        ):
            raise ValueError("invalid recurrent state")
        if self.rollback == "truncate" and (
            self.update != "append"
            or self.growth != "growing"
            or self.token_scope != "prefix"
        ):
            raise ValueError("only growing append-only prefixes can truncate")
        a = self.storage.alignment
        if a & (a - 1) or len(self.storage.strides) != len(self.shape):
            raise ValueError("invalid alignment or stride rank")
        span = 1
        for stride, size in sorted(zip(self.storage.strides, self.shape)):
            if size > 1 and stride < span:
                raise ValueError("overlapping state layout")
            span += stride * (size - 1)
        if span > 2**60:
            raise ValueError("layout too large")
        return self


class Manifest(Strict):
    weights: Hash
    device: Name
    slots: list[Slot] = Field(min_length=1, max_length=1024)

    def ordered(self):
        table = {s.name: s for s in self.slots}
        if len(table) != len(self.slots) or any(
            d not in table for s in self.slots for d in s.depends
        ):
            raise ValueError("missing or duplicate state")
        try:
            order = TopologicalSorter(
                {k: sorted(table[k].depends) for k in sorted(table)}
            ).static_order()
            return [table[k] for k in order]
        except CycleError as exc:
            raise ValueError("state dependency cycle") from exc

    @model_validator(mode="after")
    def valid(self):
        self.ordered()
        return self


def identities(s):
    logical = s.model_dump(
        exclude={"storage", "algorithm", "kernel", "rollback", "pd", "migration"}
    )
    return dict(
        semantic_hash=digest(logical),
        layout_hash=digest([s.shape, s.storage.model_dump()]),
        implementation_hash=digest([s.algorithm, s.kernel]),
    )


def describe(raw, nodes=None, layers=None):
    if raw is None:
        return dict(version="state/1", status="unknown", execution_authorized=False)
    m = Manifest.model_validate(raw)
    for s in m.slots:
        if s.nodes and (nodes is None or not set(s.nodes) <= nodes):
            raise ValueError("state node not present in graph")
        if layers is not None and (type(layers) != int or max(s.layers) >= layers):
            raise ValueError("state layer out of range")
    slots = m.ordered()
    return dict(
        version="state/1",
        status="declared",
        manifest=m.model_dump(),
        contract_hash=digest(m.model_dump()),
        lifecycle=["initialize", "update", "freeze", "release"],
        order=[s.name for s in slots],
        identities={s.name: identities(s) for s in slots},
        execution_authorized=False,
    )


def compare(before, after, mode):
    if mode not in ("hot", "pd", "migration"):
        raise ValueError("unknown transfer mode")
    a, b = Manifest.model_validate(before), Manifest.model_validate(after)
    src = {s.name: s for s in a.slots}
    rows = {}
    for y in b.ordered():
        x = src.pop(y.name, None)
        reasons = []
        rules = (
            [] if mode == "hot" else [getattr(s, mode) for s in (x, y) if s is not None]
        )
        if a.weights != b.weights:
            reasons.append("weights")
        if x is None:
            reasons.append("missing")
        else:
            old, new = identities(x), identities(y)
            reasons.extend(k for k in old if old[k] != new[k])
        if any(
            rows[n]["action"] not in ("retain", "copy_after_check") for n in y.depends
        ):
            reasons.append("upstream")
        if mode == "hot" and a.device != b.device:
            reasons.append("device")
        if (
            "deny" in rules
            or (mode == "hot" and a.device != b.device)
            or any(rows[n]["action"] == "blocked" for n in y.depends)
        ):
            action = "blocked"
        elif "recompute" in rules or set(reasons) - {"layout_hash"}:
            action = "recompute"
        elif reasons or "convert" in rules:
            action = (
                "requires_verified_converter"
                if rules == ["convert", "convert"]
                else "recompute"
            )
        elif mode == "hot":
            action = "retain"
        else:
            action = "copy_after_check"
        rows[y.name] = dict(action=action, reasons=reasons, policies=rules)
    return dict(
        mode=mode,
        states=rows,
        retire=[s.name for s in reversed(a.ordered()) if s.name in src],
        execution_authorized=False,
        layout_reusable=mode == "hot"
        and not src
        and all(v["action"] == "retain" for v in rows.values()),
        source=digest(a.model_dump()),
        target=digest(b.model_dump()),
    )


class Cursor(Strict):
    contract: Hash
    request: Name
    phase: Literal["active", "frozen", "released"]
    tokens: Pos
    epoch: Pos


def transition(manifest, event, request, cursor=None, tokens=None, snapshot=None):
    m = Manifest.model_validate(manifest)
    key = digest(m.model_dump())
    if event == "initialize":
        if cursor is not None:
            raise ValueError("already initialized")
        c = Cursor(contract=key, request=request, phase="active", tokens=0, epoch=0)
    else:
        c = Cursor.model_validate(cursor)
        if c.contract != key or c.request != request or c.phase == "released":
            raise ValueError("stale or released state")
        if event not in (
            ("freeze", "update")
            if c.phase == "active"
            else ("resume", "release", "rollback")
        ):
            raise ValueError("invalid lifecycle transition")
        c = Cursor(
            **{
                **c.model_dump(),
                "epoch": c.epoch + 1,
                "phase": {
                    "freeze": "frozen",
                    "resume": "active",
                    "release": "released",
                }.get(event, c.phase),
            }
        )
    steps = []
    if event in ("update", "rollback"):
        if (
            type(tokens) != int
            or tokens < 0
            or not (tokens > c.tokens if event == "update" else tokens < c.tokens)
        ):
            raise ValueError("invalid token position")
        if event == "rollback" and any(s.rollback == "snapshot" for s in m.slots):
            saved = Cursor.model_validate(snapshot)
            if (saved.contract, saved.request, saved.phase, saved.tokens) != (
                key,
                request,
                "frozen",
                tokens,
            ) or saved.epoch >= c.epoch - 1:
                raise ValueError("snapshot does not match request, epoch or boundary")
        c = Cursor(**{**c.model_dump(), "tokens": tokens})
    elif tokens is not None:
        raise ValueError("unexpected position")
    for s in reversed(m.ordered()) if event == "release" else m.ordered():
        shape = s.shape.copy()
        if s.token_axis is not None:
            limit = shape[s.token_axis]
            if s.growth == "growing" and c.tokens > limit:
                raise ValueError("state capacity exceeded")
            shape[s.token_axis] = min(limit, c.tokens)
        steps.append(
            dict(
                name=s.name,
                shape=None if event == "release" else shape,
                operation=s.rollback
                if event == "rollback"
                else s.update
                if event == "update"
                else event,
            )
        )
    return dict(cursor=c.model_dump(), steps=steps, execution_authorized=False)
