"""Depth recurrence contracts and bounded CPU reference cells."""

import json
from threading import BoundedSemaphore
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .treecode_attention import ReferenceBusy as Busy

KEY = "recurrent_depth_block"
ATOM = {
    "key": KEY,
    "name": "Recurrent Depth Block",
    "category": "depth_recurrence",
    "aliases": ["递归深度计算块", "RecurrentDepthBlock", "recursive_depth_block"],
    "summary": "在同一序列位置沿计算深度迭代隐状态，允许共享变换与按位置退出。",
    "mechanism": "H[d+1] = F(X, H[d], θ[group(d)])。X 可在每步重新注入，终止后冻结对应位置。跨层状态与跨 token 的时间状态分离。",
    "inputs": ["X · 固定输入", "H₀ · 初始隐状态", "θ · 参数组与深度映射"],
    "outputs": ["H · 最终状态", "depth · 各位置步数", "halt · 退出原因"],
    "state_contract": {
        "axis": "depth",
        "lifetime": "request × position × depth",
        "layout": "[positions, hidden]",
        "update": "read previous state before publishing next state",
        "cache": "per-depth KV by default for attention; sharing needs semantic evidence",
    },
    "sharing": ["共享同一参数组", "按深度周期复用", "逐层独立权重对照"],
    "termination": ["固定深度", "外部路由预算", "连续残差达标", "累计停机概率与剩余质量"],
    "constraints": [
        "深度间存在数据依赖，不能直接并行展开",
        "跨卡退出须达成一致，避免集合通信失配",
        "共享权重不代表跨深度 KV 相同",
        "提前退出必须重新评测模型质量",
    ],
    "tuning_knobs": ["max_depth", "groups", "policy", "layout", "kv_policy"],
    "sources": [
        "https://arxiv.org/abs/1807.03819",
        "https://arxiv.org/abs/2502.05171",
        "https://arxiv.org/abs/2507.10524",
    ],
    "model_lineage": [],
    "verification": "research_reference",
}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Policy(Strict):
    kind: Literal["fixed", "routed", "residual", "act"]
    minimum: int = Field(default=1, ge=1, le=128)
    tolerance: float | None = Field(default=None, gt=0, le=1)
    patience: int = Field(default=1, ge=1, le=128)
    budgets: list[Annotated[int, Field(ge=1, le=128)]] | None = Field(default=None, max_length=65536)
    epsilon: float = Field(default=0.01, gt=0, lt=1)


class Block(Strict):
    positions: int = Field(ge=1, le=65536)
    hidden: int = Field(ge=1, le=131072)
    max_depth: int = Field(ge=1, le=128)
    groups: list[Annotated[int, Field(ge=0, le=127)]] = Field(min_length=1, max_length=128)
    policy: Policy
    layout: Literal["masked", "compact"] = "masked"
    dtype: Literal["fp32", "fp16", "bf16"] = "fp32"
    kv_policy: Literal["none", "per_depth", "shared"] = "none"
    kv_bytes_per_depth: int = Field(default=0, ge=0, le=2**50)
    parameters_per_group: int | None = Field(default=None, ge=1, le=2**44)

    @model_validator(mode="after")
    def check(self):
        p = self.policy
        if len(self.groups) != self.max_depth or set(self.groups) != set(range(max(self.groups) + 1)):
            raise ValueError("one zero-based contiguous parameter group id per step required")
        if p.minimum > self.max_depth or p.patience > self.max_depth:
            raise ValueError("invalid stopping bounds")
        if p.kind == "routed":
            if (
                not p.budgets
                or len(p.budgets) != self.positions
                or not all(p.minimum <= x <= self.max_depth for x in p.budgets)
            ):
                raise ValueError("one bounded depth budget per position required")
        elif p.budgets is not None:
            raise ValueError("budgets require routed mode")
        if (p.kind == "residual") != (p.tolerance is not None) or (
            p.kind != "residual" and p.patience != 1
        ):
            raise ValueError("residual stopping needs a tolerance; patience is residual-only")
        if p.kind != "act" and p.epsilon != 0.01:
            raise ValueError("epsilon is ACT-only")
        if (self.kv_policy == "none") != (self.kv_bytes_per_depth == 0):
            raise ValueError("KV policy and capacity disagree")
        return self


class Target(Strict):
    free_bytes: int = Field(gt=0, le=2**60)
    workspace_bytes: int = Field(ge=0, le=2**60)
    dtypes: list[Literal["fp32", "fp16", "bf16"]] = Field(min_length=1, max_length=3)
    ranks: int = Field(default=1, ge=1, le=65536)
    synchronized_exit: bool = False
    supports_compaction: bool = False
    capture: Literal["off", "static", "conditional"] = "off"
    supports_conditional: bool = False


Number = Annotated[float, Field(ge=-1e6, le=1e6)]
Matrix = list[list[Number]]


class Data(Strict):
    initial: Matrix
    anchor: Matrix
    weights: list[Matrix]
    halt_probabilities: Matrix | None = None


class Request(Strict):
    block: Block
    target: Target | None = None
    inputs: Data | None = None


def plan(b, t):
    n, h, d = b.positions, b.hidden, b.max_depth
    unique = len(set(b.groups))
    width = 4 if b.dtype == "fp32" else 2
    params = b.parameters_per_group or h * h
    active = b.policy.kind != "fixed"
    # Logical per-rank tensors for the declared local shard, excluding allocator and engine overhead.
    memory = {
        "weights": params * unique * width,
        "anchor_and_two_states": 3 * n * h * width,
        "control": n * (16 if active else 0),
        "act_accumulator": n * h * 4 if b.policy.kind == "act" else 0,
        "compact_buffers": 2 * n * h * width + 8 * n if b.layout == "compact" else 0,
        "kv": b.kv_bytes_per_depth * (d if b.kv_policy == "per_depth" else 1),
        "workspace": t.workspace_bytes if t else 0,
    }
    reasons = []
    if b.kv_policy == "shared":
        reasons.append("cross_depth_kv_requires_model_validation")
    if t:
        if b.dtype not in t.dtypes:
            reasons.append("unsupported_dtype")
        if sum(memory.values()) > t.free_bytes:
            reasons.append("insufficient_memory")
        if active and t.ranks > 1 and not t.synchronized_exit:
            reasons.append("rank_exit_consensus_required")
        if b.layout == "compact" and not t.supports_compaction:
            reasons.append("compaction_unavailable")
        if t.capture == "static" and (active or b.layout == "compact"):
            reasons.append("static_capture_requires_fixed_shapes_and_depth")
        if t.capture == "conditional" and not t.supports_conditional:
            reasons.append("conditional_capture_unavailable")
    return {
        "unique_groups": unique,
        "logical_parameters": params * unique,
        "unshared_parameters": params * d,
        "weight_bytes_saved": (d - unique) * params * width,
        "parameter_basis": "declared" if b.parameters_per_group else "square_reference",
        "memory_bytes": memory,
        "estimated_bytes": sum(memory.values()),
        "max_serial_steps": d,
        "maximum_position_updates": d * n,
        "blockers": reasons,
        "status": "blocked" if reasons else "needs_device_probe" if t else "unprofiled",
        "model_quality_required": True,
        "changed_from_full_depth": active or b.kv_policy == "shared",
        "deployment_authorized": False,
        "hardware_verified": False,
    }


def reference(b, data):
    n, h, d = b.positions, b.hidden, b.max_depth
    if (
        n > 256
        or h > 128
        or n * h * h * d > 2**24
        or b.dtype != "fp32"
        or (b.kv_policy != "none" and (b.kv_bytes_per_depth != 8 * n * h or n * n * h * d > 2**24))
        or b.parameters_per_group not in (None, h * h)
    ):
        raise ValueError(
            "bounded fp32 square cell required; causal KV needs 8×positions×hidden bytes per depth"
        )

    def tensor(values, shape):
        x = np.asarray(values, dtype=np.float32)
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError(f"expected finite tensor {shape}")
        return x

    x = tensor(data.anchor, (n, h))
    state = tensor(data.initial, (n, h)).copy()
    full = state.copy()
    weights = tensor(data.weights, (len(set(b.groups)), h, h))
    p = b.policy
    if (p.kind == "act") != (data.halt_probabilities is not None):
        raise ValueError("ACT requires per-step probabilities only in ACT mode")
    if p.kind == "act":
        probs = tensor(data.halt_probabilities, (d, n))
        if probs.min() < 0 or probs.max() > 1:
            raise ValueError("probability outside [0,1]")
    budgets = np.asarray(p.budgets or [d] * n)
    mass = np.zeros(n, dtype=np.float64)
    accumulated = np.zeros_like(state)
    streak = np.zeros(n, dtype=int)
    depths = np.zeros(n, dtype=int)
    reasons = np.full(n, "limit", dtype="<U12")
    trace = []
    positions = np.arange(n)
    first = state.copy()

    def cell(old, rows, w, kv):
        q = old[rows] @ w
        if b.kv_policy != "none":
            # Single causal sequence. Compact queries retain absolute positions.
            # Identity K and V projections keep this differential probe self-contained.
            logits = q @ kv.T / np.float32(h**0.5)
            logits[positions[None, :] > rows[:, None]] = -np.inf
            scores = np.exp(logits - logits.max(axis=1, keepdims=True))
            q = (scores / scores.sum(axis=1, keepdims=True)) @ kv
        return np.tanh(q + x[rows])

    for step, g in enumerate(b.groups, 1):
        w = weights[g]
        full = cell(full, positions, w, full)
        ids = np.flatnonzero(depths == 0)
        if not ids.size:
            continue
        prev = state[ids]
        compact = b.layout == "compact"
        candidate = cell(
            state, ids if compact else positions, w, first if b.kv_policy == "shared" else state
        )
        new = candidate if compact else candidate[ids]
        delta = np.linalg.norm(new.astype(float) - prev, axis=1) / np.maximum(
            np.linalg.norm(prev.astype(float), axis=1), 1e-12
        )
        state[ids] = new
        if p.kind == "residual":
            streak[ids] = np.where(delta <= p.tolerance, streak[ids] + 1, 0)
            stop = (step >= p.minimum) & (streak[ids] >= p.patience)
        elif p.kind == "act":
            proposed = probs[step - 1, ids].astype(float) if step >= p.minimum else np.zeros(len(ids))
            stop = mass[ids] + proposed >= 1 - p.epsilon
            share = np.where(stop | (step == d), 1 - mass[ids], proposed)
            accumulated[ids] += new * share[:, None]
            mass[ids] += share
        else:
            stop = step >= budgets[ids]
        reasons[ids[stop]] = p.kind
        done = ids[stop | (step == d)]
        depths[done] = step
        trace.append(
            {
                "step": step,
                "group": g,
                "active": len(ids),
                "exited": len(done),
                "evaluated": len(ids) if compact else n,
                "max_relative_change": float(delta.max()),
            }
        )
    out = accumulated if p.kind == "act" else state
    diff = out.astype(float) - full
    return {
        "cell": "causal_identity_kv" if b.kv_policy != "none" else "affine_tanh",
        "baseline_kv": "per_depth" if b.kv_policy != "none" else "none",
        "output": out.tolist(),
        "full_output": full.tolist(),
        "trace": trace,
        "depths": depths.tolist(),
        "exit_reasons": reasons.tolist(),
        "act_mass": mass.tolist() if p.kind == "act" else None,
        "active_updates": int(depths.sum()),
        "evaluated_updates": sum(r["evaluated"] for r in trace),
        "max_abs": float(np.abs(diff).max()),
        "relative_l2": float(np.linalg.norm(diff) / max(1e-12, np.linalg.norm(full.astype(float)))),
        "model_quality_validated": False,
    }


SLOTS = BoundedSemaphore(2)


def evaluate(payload):
    if len(json.dumps(payload, allow_nan=False).encode()) > 2**21:
        raise ValueError("request exceeds 2 MiB")
    req = Request.model_validate(payload)
    result = {"atom": KEY, "plan": plan(req.block, req.target), "deployment_authorized": False}
    if req.inputs is not None:
        if not SLOTS.acquire(blocking=False):
            raise Busy("depth reference busy")
        try:
            result["reference"] = reference(req.block, req.inputs)
        finally:
            SLOTS.release()
    return result


def recognize(nodes, ts, live, consumers, outputs, inputs, constants, valid, interior):
    """Only identify a closed, unrolled, same-anchor affine-tanh chain. Never rewrite it."""
    steps = {}
    for mm in nodes:
        if mm["id"] not in live or not valid(mm, "MatMul", 2) or mm.get("attributes") or not interior(mm):
            continue
        state, w = mm["inputs"]
        if w not in constants or w in inputs:
            continue
        tmp = mm["outputs"][0]
        add = consumers[tmp][0]
        if not valid(add, "Add", 2) or add.get("attributes") or not interior(add):
            continue
        anchor = add["inputs"][int(add["inputs"][0] == tmp)]
        if anchor not in inputs or anchor == state:
            continue
        mid = add["outputs"][0]
        act = consumers[mid][0]
        if not valid(act, "Tanh", 1) or act.get("attributes"):
            continue
        out = act["outputs"][0]
        shape = ts.get(state, {}).get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or any(type(i) != int or i <= 0 for i in shape):
            continue
        if ts[w].get("shape") != [shape[1]] * 2:
            continue
        dtype = ts[state].get("dtype")
        if dtype not in ("fp32", "fp16", "bf16") or ts[w].get("dtype") != dtype:
            continue
        if any(
            ts.get(t, {}).get("shape") != shape or ts[t].get("dtype") != dtype
            for t in (tmp, mid, anchor, out)
        ):
            continue
        if state in steps:  # fanout is not a single state transition
            steps[state] = None
        else:
            steps[state] = (w, anchor, out, [mm["id"], add["id"], act["id"]])
    found = []
    for start in sorted(inputs):
        state = start
        groups = {}
        schedule = []
        ids = []
        anchor = None
        while steps.get(state):
            w, x, out, ops = steps[state]
            if anchor is not None and anchor != x:
                break
            anchor = x
            schedule.append(groups.setdefault(w, len(groups)))
            ids.extend(ops)
            state = out
            if state in outputs or len(consumers[state]) != 1:
                break
        if state not in outputs or len(groups) >= len(schedule) or len(schedule) > 128:
            continue
        found.append(
            {
                "model_atom": KEY,
                "nodes": ids,
                "initial": start,
                "anchor": anchor,
                "output": state,
                "weights": list(groups),
                "groups": schedule,
                "depth": len(schedule),
                "evidence": "shared_initializer_and_state_chain",
                "policy": "fixed_unroll_observed",
                "rewrite_authorized": False,
            }
        )
    return found
