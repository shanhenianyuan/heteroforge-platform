"""Unified hardware execution contract. Missing capability evidence is never a positive answer."""

import json
from math import prod
from typing import Annotated, Literal
from pydantic import Field, model_validator
from .runtime_contract import Frozen, Tag, Hash, Collective
from .execution_atoms import digest
from ..adapters.contracts import validate_fingerprint

VERSION = "hf.hardware/1"
Size = Annotated[int, Field(ge=1, le=2**31 - 1)]
Bytes = Annotated[int, Field(ge=0, le=2**60)]
Axes = Annotated[list[Size], Field(min_length=1, max_length=12)]
Tags = Annotated[list[Tag], Field(max_length=128)]
Dtype = Literal["fp64", "fp32", "fp16", "bf16", "fp8", "int8", "int32", "int64"]
WIDTH = dict(fp64=8, fp32=4, fp16=2, bf16=2, fp8=1, int8=1, int32=4, int64=8)


def contiguous(shape):
    return [prod(shape[i + 1 :]) for i in range(len(shape))]


class Tensor(Frozen):
    name: Tag
    dtype: Dtype
    shape: Axes
    stride: Axes
    layout: Literal["contiguous", "strided"]
    offset_bytes: Bytes = 0
    allocation: Bytes
    access: Literal["read", "write", "read_write"]

    @model_validator(mode="after")
    def validate_view(self):
        if len(self.stride) != len(self.shape):
            raise ValueError("stride rank mismatch")
        if self.layout == "contiguous" and self.stride != contiguous(self.shape):
            raise ValueError("layout mismatch")
        extent = 1
        for st, n in sorted(zip(self.stride, self.shape)):
            if n > 1 and st < extent:
                raise ValueError("overlapping or unproven tensor layout")
            extent += (n - 1) * st
        if (
            self.offset_bytes % WIDTH[self.dtype]
            or self.offset_bytes + extent * WIDTH[self.dtype] > self.allocation
        ):
            raise ValueError("tensor view exceeds allocation or is misaligned")
        return self


class Memory(Frozen):
    space: Literal["host", "device", "unified", "pinned"]
    allocator: Tag
    alignment: Size
    lifetime: Literal["launch", "replay", "session"]
    scratch_bytes: Bytes = 0


class Launch(Frozen):
    kernel: Tag
    queue: Tag
    grid: Axes
    block: Axes
    shared_bytes: Bytes = 0
    asynchronous: bool = False

    @model_validator(mode="after")
    def dimensions(self):
        if max(len(self.grid), len(self.block)) > 3:
            raise ValueError("invalid launch rank")
        return self


class Event(Frozen):
    name: Tag
    record: Tag
    wait: Tag


class Sync(Frozen):
    queues: Annotated[list[Tag], Field(min_length=1, max_length=64)]
    events: list[Event] = Field(default_factory=list, max_length=256)
    barriers: Tags = Field(default_factory=list)
    completion: Literal["blocking", "event", "stream_sync", "device_sync"] = "blocking"


class Graph(Frozen):
    mode: Literal["off", "prefer", "require"] = "off"
    dynamic: bool = False
    update: Literal["none", "in_place", "allow_recapture"] = "none"
    replays: Size = 1


class Transfer(Frozen):
    src: Annotated[int, Field(ge=0)]
    dst: Annotated[int, Field(ge=0)]
    bytes: Size
    queue: Tag


class Communication(Frozen):
    ranks: int = Field(ge=1, le=4096)
    collectives: list[Collective] = Field(default_factory=list, max_length=256)
    transfers: list[Transfer] = Field(default_factory=list, max_length=256)


class Numerical(Frozen):
    accumulator: Dtype
    rounding: Tag
    mode: Literal["bitwise", "numerical_equivalent", "approximate_allowed"]
    max_abs: float = Field(ge=0, allow_inf_nan=False)
    max_relative_l2: float = Field(ge=0, allow_inf_nan=False)


class Profiling(Frozen):
    metrics: Tags
    trace: bool
    events: Tags = Field(default_factory=list)


class Request(Frozen):
    tensors: list[Tensor] = Field(min_length=1, max_length=64)
    memory: Memory
    execution: Launch
    synchronization: Sync
    graph: Graph
    communication: Communication
    numerical: Numerical
    profiling: Profiling

    @model_validator(mode="after")
    def coherent(self):
        s = self.synchronization
        queues = set(s.queues)
        if len(queues) != len(s.queues) or self.execution.queue not in queues:
            raise ValueError("invalid queue")
        if len({t.name for t in self.tensors}) != len(self.tensors):
            raise ValueError("duplicate tensor")
        align = self.memory.alignment
        if align & (align - 1) or any(t.offset_bytes % align or align < WIDTH[t.dtype] for t in self.tensors):
            raise ValueError("invalid tensor alignment")
        if self.execution.asynchronous and s.completion == "blocking":
            raise ValueError("async launch needs explicit completion")
        if self.numerical.mode == "bitwise" and (self.numerical.max_abs or self.numerical.max_relative_l2):
            raise ValueError("bitwise mode requires zero error")
        if self.graph.mode == "off" and (self.graph.update != "none" or self.graph.replays != 1):
            raise ValueError("graph options without graph")
        deps = {q: set() for q in queues}
        names = set()
        for e in s.events:
            if e.name in names or {e.record, e.wait} - queues:
                raise ValueError("invalid event")
            names.add(e.name)
            deps[e.wait].add(e.record)
        while deps:
            ready = {k for k, v in deps.items() if not v}
            if not ready:
                raise ValueError("cyclic queue dependency")
            deps = {k: v - ready for k, v in deps.items() if k not in ready}
        c = self.communication
        for op in c.collectives:
            if (
                op.stream not in queues
                or op.dtype not in WIDTH
                or (op.root is not None and op.root >= c.ranks)
                or (op.op != "barrier" and not op.count)
            ):
                raise ValueError("invalid collective")
        for link in c.transfers:
            if link.queue not in queues or link.src == link.dst or max(link.src, link.dst) >= c.ranks:
                raise ValueError("invalid transfer")
        return self


class Capabilities(Frozen):
    revision: Literal["hf.hardware/1"]
    fingerprint: Hash
    backend: Tag
    dtypes: Tags
    layouts: Tags
    max_rank: Size
    spaces: Tags
    allocators: Tags
    lifetimes: Tags
    max_bytes: Bytes
    alignment: Size
    queues: Size
    grid: Axes
    block: Axes
    threads: Size
    shared_bytes: Bytes
    completion: Tags
    barriers: Tags
    ranks: Size
    collectives: Tags
    accumulators: Tags
    rounding: Tags
    metrics: Tags
    events: Tags
    features: dict[Tag, bool] = Field(max_length=128)
    capture_combinations: list[Tags] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def validate_limits(self):
        if self.alignment & (self.alignment - 1) or len(self.grid) > 3 or len(self.block) > 3:
            raise ValueError("invalid device limits")
        return self


def cpu(fp):
    return Capabilities(
        revision=VERSION,
        fingerprint=digest(validate_fingerprint(fp)),
        backend="cpu",
        dtypes=["fp32"],
        layouts=["contiguous"],
        max_rank=2,
        spaces=["host"],
        allocators=["numpy"],
        lifetimes=["launch"],
        max_bytes=512 * 1024**2,
        alignment=4,
        queues=1,
        grid=[1],
        block=[1],
        threads=1,
        shared_bytes=0,
        completion=["blocking"],
        barriers=[],
        ranks=1,
        collectives=[],
        accumulators=["fp32"],
        rounding=["nearest_even"],
        metrics=["latency_ms"],
        events=[],
        features=dict(eager=True, capture=False, replay=False, async_launch=False, trace=True, bitwise=False),
    ).model_dump()


def discover(hw):
    raw = json.loads(getattr(hw, "capabilities_json", "{}") or "{}").get("execution_capabilities")
    return Capabilities.model_validate(raw) if raw is not None else None


def missing(cap, feature):
    if cap is not None and feature in cap.features:
        return None if cap.features[feature] else feature + ":unsupported"
    return feature + ":unknown"


def graph_choice(cap, g, *, multi=False, communication=False, stable=True):
    features = ["capture", "replay"]
    if g.dynamic:
        features.append("dynamic_shape")
    if multi:
        features.append("multi_queue_capture")
    if communication:
        features.append("collective_capture")
    why = []
    if g.mode != "off":
        why = [r for f in features if (r := missing(cap, f))]
        if not stable:
            why.append("unstable_allocation")
        method = "none"
        if g.update != "none":
            if not missing(cap, "graph_update"):
                method = "in_place"
            elif g.update == "allow_recapture" and not missing(cap, "recapture"):
                method = "recapture"
            else:
                why.append(missing(cap, "graph_update"))
        special = set(features[2:])
        if method != "none":
            special.add("graph_update" if method == "in_place" else "recapture")
        if len(special) > 1 and not any(
            special == set(combo) for combo in (cap.capture_combinations if cap else [])
        ):
            why.append("combined_capture:unknown")
        if not why:
            return dict(mode="capture", update=method, reasons=[])
        if g.mode == "require":
            return dict(mode="blocked", reasons=why)
    if issue := missing(cap, "eager"):
        return dict(mode="blocked", reasons=why + [issue])
    return dict(mode="eager", update="none", reasons=why)


def negotiate(cap, r):
    if cap is None:
        return dict(status="blocked", issues=["capability:unknown"], execution_authorized=False)
    m, x, s, g, c, n, p = (
        r.memory,
        r.execution,
        r.synchronization,
        r.graph,
        r.communication,
        r.numerical,
        r.profiling,
    )
    errors = []

    def check(ok, reason):
        if not ok:
            errors.append(reason)

    def need(name):
        if issue := missing(cap, name):
            errors.append(issue)

    for t in r.tensors:
        check(
            t.dtype in cap.dtypes and t.layout in cap.layouts and len(t.shape) <= cap.max_rank,
            "tensor:" + t.name,
        )
    total = sum(t.allocation for t in r.tensors) + m.scratch_bytes
    check(total <= cap.max_bytes, "memory:capacity")
    check(m.alignment <= cap.alignment, "memory:alignment")
    check(
        m.allocator in cap.allocators and m.space in cap.spaces and m.lifetime in cap.lifetimes,
        "memory:allocation",
    )
    for name, actual, limit in [("grid", x.grid, cap.grid), ("block", x.block, cap.block)]:
        check(len(actual) <= len(limit) and all(a <= b for a, b in zip(actual, limit)), "launch:" + name)
    check(prod(x.block) <= cap.threads and x.shared_bytes <= cap.shared_bytes, "launch:resources")
    check(len(s.queues) <= cap.queues and s.completion in cap.completion, "sync:queues")
    if x.asynchronous:
        need("async_launch")
    if s.events or s.completion == "event":
        need("event")
    check(set(s.barriers) <= set(cap.barriers), "sync:barrier")
    check(c.ranks <= cap.ranks, "communication:ranks")
    for op in c.collectives:
        check(op.op in cap.collectives and op.dtype in cap.dtypes, "communication:" + op.op)
        if op.reduction != "none":
            need("reduce_" + op.reduction)
    if c.transfers:
        need("p2p")
    check(n.accumulator in cap.accumulators and n.rounding in cap.rounding, "numeric:precision")
    if n.mode == "bitwise":
        need("bitwise")
    if p.trace:
        need("trace")
    check(set(p.metrics) <= set(cap.metrics) and set(p.events) <= set(cap.events), "profiling:coverage")
    decision = graph_choice(
        cap,
        g,
        multi=len(s.queues) > 1,
        communication=bool(c.collectives or c.transfers),
        stable=m.lifetime != "launch",
    )
    if decision["mode"] == "blocked":
        errors += decision["reasons"]
    return dict(
        status="blocked" if errors else "compatible",
        issues=errors,
        graph=decision,
        bytes=total,
        request_hash=digest(r.model_dump()),
        capability_hash=digest(cap.model_dump()),
        execution_authorized=False,
        model_quality_required=n.mode == "approximate_allowed",
    )


def action(db, pid, args):
    from .algorithm_atoms import _scope

    _, hw = _scope(db, pid, args["hardware_id"])
    cap = discover(hw)
    if args["action"] == "hardware_capabilities":
        return dict(
            capability=cap.model_dump() if cap else None,
            request_schema=Request.model_json_schema(),
            execution_authorized=False,
        )
    return negotiate(cap, Request.model_validate(args["request"]))


def probe_result(result):
    if result.get("available") is not True or result.get("is_demo") is True:
        raise ValueError("device unavailable")
    raw = result.get("execution_capabilities")
    if raw is None:
        return None
    cap = Capabilities.model_validate(raw)
    if cap.fingerprint != digest(validate_fingerprint(result["hardware_fingerprint"])):
        raise ValueError("capabilities belong to a different device or driver")
    return cap


def register(hw, result):
    cap = probe_result(result)
    data = json.loads(hw.capabilities_json or "{}")
    if cap:
        data["execution_capabilities"] = cap.model_dump()
    else:
        data.pop("execution_capabilities", None)
    hw.capabilities_json = json.dumps(data, sort_keys=True, ensure_ascii=False)


def runtime_check(cap, parts, world, dtype):
    """Reject impossible recipes before lowering. A component list alone never enables capture."""
    capture = "graph_capture" in parts
    comm = parts & {"all_reduce", "all_to_all", "p2p"}
    if cap is None:
        return ["capture:unknown"] if capture else []
    issues = []
    if dtype not in cap.dtypes:
        issues.append("tensor:dtype")
    if world > cap.ranks:
        issues.append("communication:ranks")
    if "kv_fp8" in parts and missing(cap, "kv_fp8"):
        issues.append("memory:kv_fp8")
    for op in sorted(comm):
        if (op == "p2p" and missing(cap, "p2p")) or (op != "p2p" and op not in cap.collectives):
            issues.append("communication:" + op)
    if "trace" in parts and missing(cap, "trace"):
        issues.append("profiling:trace")
    choice = graph_choice(
        cap,
        Graph(mode="require" if capture else "off", dynamic="dynamic_batch" in parts),
        communication=bool(comm),
    )
    if choice["mode"] == "blocked":
        issues.extend(choice["reasons"])
    return issues


def shapes(c):
    w = c["workload"]
    if w["semantic_family"] == "matmul":
        m, k, n = w["m"], w["k"], w["n"]
        rank = c["algorithm_config"].get("rank")
        return {"x": [m, k], "left": [k, rank or n], **({"right": [rank, n]} if rank else {}), "out": [m, n]}
    q = [w["query_heads"], w["head_dim"]]
    kv = [w["context_tokens"], w["head_dim"]]
    return dict(q=q, k=kv, v=kv, out=q)


def cpu_request(c):
    t = [
        Tensor(
            name=k,
            shape=v,
            stride=contiguous(v),
            dtype="fp32",
            layout="contiguous",
            allocation=prod(v) * 4,
            access="write" if k == "out" else "read",
        )
        for k, v in shapes(c).items()
    ]
    policy = c["quality_policy"]["operator"]
    scratch = (
        c["workload"]["m"] * c["algorithm_config"].get("rank", 0) * 4 + c["execution_config"]["tile"] * 4
    )
    return Request(
        tensors=t,
        memory=Memory(space="host", allocator="numpy", alignment=4, lifetime="launch", scratch_bytes=scratch),
        execution=Launch(kernel="hf_kernel", queue="host", grid=[1], block=[1]),
        synchronization=Sync(queues=["host"]),
        graph=Graph(),
        communication=Communication(ranks=1),
        numerical=Numerical(
            accumulator="fp32",
            rounding="nearest_even",
            mode=c["numeric_mode"],
            max_abs=policy["max_abs"],
            max_relative_l2=policy["max_relative_l2"],
        ),
        profiling=Profiling(metrics=["latency_ms"], trace=True),
    )


def validate_lowering(cap, c, request):
    cfg = c["evolution"].get("runtime", {})
    parts = set(cfg.get("components", ["eager"]))
    world = prod(cfg.get(k, 1) for k in ("tp", "pp", "dp"))
    if "graph_capture" in parts and request.graph.mode != "require":
        raise ValueError("approved graph cannot silently fall back")
    if cfg.get("backend", cap.backend) != cap.backend or request.communication.ranks != world:
        raise ValueError("backend or rank mismatch")
    if runtime_check(cap, parts, world, c["workload"]["dtype"]):
        raise ValueError("incompatible engine configuration")
    expected = shapes(c)
    if {t.name: t.shape for t in request.tensors} != expected or any(
        t.dtype != c["workload"]["dtype"] or t.access != ("write" if t.name == "out" else "read")
        for t in request.tensors
    ):
        raise ValueError("hardware tensors differ from algorithm ABI")
    policy = c["quality_policy"]["operator"]
    n = request.numerical
    if (
        n.mode != c["numeric_mode"]
        or n.max_abs != policy["max_abs"]
        or n.max_relative_l2 != policy["max_relative_l2"]
    ):
        raise ValueError("numerical policy changed")
    if "trace" in parts and not request.profiling.trace:
        raise ValueError("trace required")
    if "graph_capture" in parts and "dynamic_batch" in parts and not request.graph.dynamic:
        raise ValueError("dynamic capture required")
    required = parts & {"all_reduce", "all_to_all", "p2p"}
    actual = {op.op for op in request.communication.collectives}
    if request.communication.transfers:
        actual.add("p2p")
    if not required <= actual:
        raise ValueError("missing communication plan")
    decision = negotiate(cap, request)
    if decision["issues"] or (decision["graph"]["mode"] == "capture") != ("graph_capture" in parts):
        raise ValueError(
            "execution contract rejected: " + ",".join(decision["issues"] or ["graph mode drift"])
        )
    return decision


def admission(adapter, c):
    ev = c["evolution"]
    bound = ev.get("hardware_execution")
    if not bound:
        raise ValueError("missing execution binding; probe and replan")
    cap = probe_result(adapter.probe())
    if (
        cap is None
        or cap.fingerprint != bound["fingerprint"]
        or digest(cap.model_dump()) != bound["capability_hash"]
    ):
        raise ValueError("live device capabilities drifted")
    if cap.backend == "cpu":
        request = cpu_request(c)
    else:
        lower = getattr(adapter, "lower_hardware_contract", None)
        if not callable(lower):
            raise ValueError("adapter cannot lower execution contract")
        request = Request.model_validate(lower(c))
    decision = validate_lowering(cap, c, request)
    if bound["graph"] != decision["graph"]["mode"]:
        raise ValueError("planned graph mode drift")
    return dict(
        request=request.model_dump(),
        decision=decision,
        fingerprint=cap.fingerprint,
        binding=digest([digest(c), decision, cap.fingerprint]),
    )


def verify_receipt(c, result):
    bound = c["evolution"].get("hardware_execution")
    if not bound:
        return
    proof = result.get("execution_receipt", {})
    if (
        proof.get("capability_hash") != bound["capability_hash"]
        or digest(validate_fingerprint(result["hardware_fingerprint"])) != bound["fingerprint"]
        or proof.get("fingerprint") != bound["fingerprint"]
        or proof.get("graph") != bound["graph"]
        or proof.get("binding") != digest([digest(c), proof.get("decision"), bound["fingerprint"]])
    ):
        raise ValueError("execution receipt mismatch")
    decision = proof.get("decision", {})
    request = Request.model_validate(proof.get("request"))
    if (
        digest(request.model_dump()) != decision.get("request_hash")
        or type(proof.get("checked_launches")) != int
        or proof["checked_launches"] <= 0
    ):
        raise ValueError("no checked kernel launches or changed request")
    if (
        decision.get("status") != "compatible"
        or decision.get("capability_hash") != bound["capability_hash"]
        or decision.get("graph", {}).get("mode") != bound["graph"]
    ):
        raise ValueError("unverified execution decision")
