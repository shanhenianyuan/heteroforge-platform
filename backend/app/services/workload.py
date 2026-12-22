"""Event-time workload telemetry. Only the local worker may append observations."""

import math
import json
import time
from collections import Counter, defaultdict
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select, delete, func
from sqlalchemy.exc import IntegrityError
from ..models import WorkloadSlice as Slice
from .algorithm_atoms import _scope
from .execution_atoms import digest
from .runtime_trace import check_slo

Tag = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_./:+-]+$")]
Hash = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
N = Annotated[int, Field(ge=1, le=2**31 - 1)]
Duration = Annotated[float, Field(ge=0, le=3.6e9, allow_inf_nan=False)]
METRICS = (
    "shape",
    "phase_tokens",
    "batch",
    "kv",
    "experts",
    "kernel",
    "dependency",
    "wait_us",
    "slo",
    "memory_bytes",
)
TTL = 86400


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Identity(Strict):
    project_id: N
    hardware_id: N
    model: Tag
    model_hash: Hash
    engine: Literal["vllm", "sglang", "cpu-linear", "rsinfer"]
    version: Tag
    service: Tag
    replica: Tag
    origin: Literal["production", "lab", "shadow"]
    slo: dict[str, float]

    @model_validator(mode="after")
    def validate_slo(self):
        check_slo(self.slo)
        return self


class Step(Strict):
    kind: Literal["step"]
    batch: N
    prefill: int = Field(ge=0, le=2**31 - 1)
    decode: int = Field(ge=0, le=2**31 - 1)
    kv: list[Annotated[int, Field(ge=0, le=2**31 - 1)]] | None = Field(default=None, max_length=8192)


class Kernel(Strict):
    kind: Literal["kernel"]
    name: Tag
    shape: list[N] = Field(min_length=1, max_length=12)
    dtype: Tag
    us: Duration | None = None
    parents: list[Tag] | None = Field(default=None, max_length=32)
    read_bytes: int | None = Field(default=None, ge=0, le=2**52)
    write_bytes: int | None = Field(default=None, ge=0, le=2**52)


class Route(Strict):
    kind: Literal["expert"]
    layer: Tag
    expert: int = Field(ge=0, le=65535)
    tokens: N


class Wait(Strict):
    kind: Literal["wait"]
    op: Tag
    us: Duration


class Request(Strict):
    kind: Literal["request"]
    ttft_ms: Duration
    tpot_ms: Duration | None = None
    e2e_ms: Duration
    tier: Tag = "default"


class Packet(Strict):
    identity: Identity
    packet: Tag
    observed: N
    events: list[Annotated[Step | Kernel | Route | Wait | Request, Field(discriminator="kind")]] = Field(
        min_length=1, max_length=2048
    )


def bucket(n):
    return str(0 if n == 0 else 2 ** (max(1, math.ceil(n)) - 1).bit_length())


def summarize(packet):
    c = defaultdict(Counter)
    for e in packet.events:
        if isinstance(e, Step):
            if not e.prefill + e.decode or (e.kv is not None and len(e.kv) != e.batch):
                raise ValueError("invalid step or KV count")
            c["phase_tokens"].update(prefill=e.prefill, decode=e.decode)
            c["batch"][str(e.batch)] += 1
            if e.kv is not None:
                c["kv_steps"]["measured"] += 1
            if e.kv is not None:
                c["kv"].update(map(bucket, e.kv))
        elif isinstance(e, Kernel):
            key = e.name + " " + e.dtype + " [" + ",".join(map(str, e.shape)) + "]"
            c["shape"][key] += 1
            c["kernel"][e.name] += 1
            if e.us is not None:
                c["kernel_us"][e.name] += e.us
                c["shape_us"][key] += e.us
                c["timed"][e.name] += 1
            if e.parents is not None:
                c["edge_coverage"]["observed"] += 1
                for parent in set(e.parents):
                    c["dependency"][parent + " → " + e.name] += 1
            for field in ("read_bytes", "write_bytes"):
                n = getattr(e, field)
                if n is not None:
                    c["memory_bytes"][field] += n
                    c["memory_by_kernel"][e.name + " " + field] += n
                    c["memory_samples"][field] += 1
        elif isinstance(e, Route):
            c["experts"][f"{e.layer} / {e.expert}"] += e.tokens
        elif isinstance(e, Wait):
            c["wait_us"][e.op + " ≤" + bucket(e.us)] += 1
            c["wait_total_us"][e.op] += e.us
        elif isinstance(e, Request):
            if e.e2e_ms < e.ttft_ms:
                raise ValueError("TTFT exceeds total latency")
            for metric, target in packet.identity.slo.items():
                value = getattr(e, metric)
                if value is None:
                    continue
                k = e.tier + " / " + metric
                c["slo"][k] += 1
                if value > target:
                    c["violations"][k] += 1
                    c["overrun_ms"][k + " ≤" + bucket(value - target)] += 1
    data = json.dumps(c, ensure_ascii=False, separators=(",", ":"))
    if len(data.encode()) > 131072:
        raise ValueError("split high-cardinality packet")
    return data


def prune(db, now=None):
    now = int(time.time()) if now is None else now
    return db.execute(delete(Slice).where(Slice.observed <= now - TTL)).rowcount


def ingest(db, body, *, now=None):
    now = int(time.time()) if now is None else now
    p = Packet.model_validate(body)
    if not now - TTL < p.observed <= now:
        raise ValueError("expired or future packet")
    ident = p.identity.model_dump()
    pid = p.identity.project_id
    _scope(db, pid, p.identity.hardware_id)
    stream = digest(ident)
    token = digest(p.packet)
    fp = digest(p.model_dump())
    row = Slice(
        project_id=pid,
        stream=stream,
        packet=token,
        fingerprint=fp,
        observed=p.observed,
        identity=json.dumps(ident, sort_keys=True),
        counters=summarize(p),
    )
    conn = db.connection()
    if conn.dialect.name == "sqlite" and not conn.connection.driver_connection.in_transaction:
        conn.exec_driver_sql("BEGIN")
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError:
        prior = db.scalar(
            select(Slice.fingerprint).where(
                Slice.project_id == pid, Slice.stream == stream, Slice.packet == token
            )
        )
        if prior != fp:
            raise ValueError("packet identity conflict")
        return dict(stream=stream, accepted=False)
    return dict(stream=stream, accepted=True)


def streams(db, pid, now=None):
    now = int(time.time()) if now is None else now
    latest = func.max(Slice.observed)
    rows = db.execute(
        select(Slice.stream, Slice.identity, latest)
        .where(Slice.project_id == pid, Slice.observed > now - TTL, Slice.observed <= now)
        .group_by(Slice.stream, Slice.identity)
        .order_by(latest.desc(), Slice.stream)
        .limit(100)
    )
    return [dict(stream=k, identity=json.loads(i), last=t) for k, i, t in rows]


def distance(a, b):
    x, y = sum(a.values()), sum(b.values())
    if not x or not y:
        return None
    return round(sum(abs(a[k] / x - b[k] / y) for k in a.keys() | b.keys()) / 2, 5)


def profile(db, pid, stream, seconds=300, *, now=None):
    if type(seconds) != int or not 10 <= seconds <= 3600 or not isinstance(stream, str) or len(stream) != 64:
        raise ValueError("invalid workload window or stream")
    now = int(time.time()) if now is None else now
    last = db.scalar(
        select(Slice)
        .where(
            Slice.project_id == pid, Slice.stream == stream, Slice.observed > now - TTL, Slice.observed <= now
        )
        .order_by(Slice.observed.desc())
        .limit(1)
    )
    if not last:
        raise ValueError("workload stream unavailable")
    current, previous = defaultdict(Counter), defaultdict(Counter)
    timeline = defaultdict(Counter)
    refs = []
    latest = {}
    size = 0
    rows = db.execute(
        select(Slice.observed, Slice.counters, Slice.fingerprint)
        .where(
            Slice.project_id == pid,
            Slice.stream == stream,
            Slice.observed > now - 2 * seconds,
            Slice.observed <= now,
        )
        .order_by(Slice.observed, Slice.id)
        .limit(20001)
        .execution_options(yield_per=128)
    )
    for count, (t, data, fp) in enumerate(rows, 1):
        size += len(data)
        if count > 20000 or size > 32 * 1024 * 1024:
            raise ValueError("window over budget, shorten interval")
        target = current if t > now - seconds else previous
        counters = json.loads(data)
        for name, counts in counters.items():
            target[name].update(counts)
        if target is current:
            refs.append(fp)
            for k in counters:
                latest[k] = t
            b = timeline[(t - (now - seconds + 1)) * 10 // seconds]
            for name in ("kernel", "batch", "slo", "violations"):
                b[name] += sum(counters.get(name, {}).values())
    c = current
    for k in METRICS:
        c.setdefault(k, Counter())
    coverage = {k: bool(c[k]) for k in METRICS}
    coverage["dependency"] = bool(c["edge_coverage"])
    drift = {
        k: distance(c[k], previous[k])
        for k in ("shape", "phase_tokens", "batch", "kv", "experts", "kernel", "wait_us")
    }
    dist = {k: dict(v.most_common(20)) for k, v in c.items()}
    rates = {
        k: dict(samples=n, misses=c["violations"][k], rate=c["violations"][k] / n)
        for k, n in c["slo"].most_common(20)
    }
    mode = int(c["batch"].most_common(1)[0][0]) if c["batch"] else None
    timed = sum(c["timed"].values())
    basis = "kernel_us" if timed and timed == sum(c["kernel"].values()) else "kernel"
    return dict(
        stream=stream,
        identity=json.loads(last.identity),
        as_of=now,
        seconds=seconds,
        last=last.observed,
        latest=latest,
        packets=len(refs),
        snapshot=digest([stream, now, seconds, refs]),
        coverage=coverage,
        distributions=dist,
        totals={k: sum(v.values()) for k, v in c.items()},
        cardinality={k: len(v) for k, v in c.items()},
        drift=drift,
        slo=rates,
        timeline=[dict(timeline[i]) for i in range(10)],
        focus=dict(batch=mode, basis=basis, kernels=[k for k, v in c[basis].most_common(5)]),
        production_authorized=False,
    )


def attach(db, spec, signal, stream, versions):
    """The stream is selected by the operator, never by similarity across services."""
    p = profile(db, spec["project_id"], stream)
    i = p["identity"]
    if (
        i["origin"] != "production"
        or i["model_hash"] != spec["artifacts"]["model_artifact_hash"]
        or i["model"] != signal["model"]
        or i["hardware_id"] != spec["hardware_id"]
        or i["engine"] != signal["engine"]
        or i["version"] not in versions
        or i["slo"] != spec["runtime"]["slo"]
    ):
        raise ValueError("workload does not match campaign")
    if p["as_of"] - p["latest"].get("batch", 0) > 60 or p["totals"]["batch"] < 32:
        return signal
    return {
        **signal,
        "workload": dict(
            stream=stream,
            snapshot=p["snapshot"],
            seconds=p["seconds"],
            as_of=p["as_of"],
            samples=p["totals"]["batch"],
            **p["focus"],
        ),
    }
