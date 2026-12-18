"""Independent bounded CPU reference for Treecode Attention (arXiv:2612.18616v1).

The reference compares every candidate against full attention on the supplied
causal prefix. It is not a GPU kernel, a persistent KV manager or a deployment
gate. All data are supplied by the caller; no model code or weights are loaded.
"""
from __future__ import annotations

import math
from threading import BoundedSemaphore
from typing import Any

import numpy as np

PAPER = "https://arxiv.org/html/2612.18616v1"
REFERENCE_VERSION = "heteroforge.treecode-reference/v1"
MAX_TOKENS, MAX_DIM, MAX_HEADS = 1024, 128, 32
_MAX_ABS = 1e6
_SLOT = BoundedSemaphore(1)


class ReferenceBusy(RuntimeError):
    """Only one bounded reference evaluation per worker process."""


def _object(value, allowed, name):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"invalid {name} fields")
    return value


def _int(value, lo, hi, name):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def _number(value, lo, hi, name):
    if type(value) not in (float, int) or not lo <= value <= hi:
        raise ValueError(f"{name} must be a finite number in [{lo}, {hi}]")
    return float(value)


def _matrix(value, name, max_rows, dim=None):
    if not isinstance(value, list) or not 1 <= len(value) <= max_rows:
        raise ValueError(f"{name}: invalid row count (max {max_rows})")
    if dim is None:
        if not isinstance(value[0], list):
            raise ValueError(f"{name}: expected matrix")
        dim = _int(len(value[0]), 1, MAX_DIM, "head_dim")
    for row in value:
        if not isinstance(row, list) or len(row) != dim:
            raise ValueError(f"{name}: inconsistent matrix shape")
        for item in row:
            _number(item, -_MAX_ABS, _MAX_ABS, name)
    return np.asarray(value, dtype=np.float64)


def _parameters(body):
    p = _object(body.get("parameters", {}), (
        "rank", "leaf_capacity", "sink_tokens", "recent_tokens", "tau0", "beta",
        "gamma", "variance_cap", "ucb_cap", "microleaf_sweep_fraction",
        "cluster_radius"), "parameters")
    return {
        "rank": _int(p.get("rank", 4), 1, 8, "rank"),
        "leaf_capacity": _int(p.get("leaf_capacity", 64), 1, 64, "leaf_capacity"),
        "sink_tokens": _int(p.get("sink_tokens", 64), 0, MAX_TOKENS, "sink_tokens"),
        "recent_tokens": _int(p.get("recent_tokens", 1024), 1, MAX_TOKENS, "recent_tokens"),
        # tau0 is an explicit reference default, not a measured optimal threshold.
        "tau0": _number(p.get("tau0", .02), 1e-8, 1, "tau0"),
        "beta": _number(p.get("beta", 2.2), 0, 10, "beta"),
        "gamma": _number(p.get("gamma", .25), 1e-6, 1, "gamma"),
        "variance_cap": _number(p.get("variance_cap", 1.5), 0, 20, "variance_cap"),
        "ucb_cap": _number(p.get("ucb_cap", 9.), 0, 30, "ucb_cap"),
        "microleaf_sweep_fraction": _number(p.get("microleaf_sweep_fraction", .04), 0, .1, "microleaf_sweep_fraction"),
        "cluster_radius": None if "cluster_radius" not in p else _number(p["cluster_radius"], 1e-12, 1e12, "cluster_radius"),
    }


def _quality(body):
    if "quality_budget" not in body:
        return None
    budget = _object(body["quality_budget"], ("max_abs", "max_relative_l2"), "quality_budget")
    if set(budget) != {"max_abs", "max_relative_l2"}:
        raise ValueError("quality_budget requires max_abs and max_relative_l2")
    return {k: _number(v, 0, 1e6, k) for k, v in budget.items()}


def _partitions(body, k, middle, p, g):
    capacity, radius = p["leaf_capacity"], p["cluster_radius"]
    if "leaves" in body:
        if radius is not None or "prefill_queries" in body:
            raise ValueError("choose either explicit leaves or metric clustering")
        leaves = body["leaves"]
        if not isinstance(leaves, list) or len(leaves) > len(middle):
            raise ValueError("invalid leaf list")
        remaining = set(middle)
        result = []
        for leaf in leaves:
            if not isinstance(leaf, list) or not 1 <= len(leaf) <= capacity:
                raise ValueError("invalid leaf capacity")
            for idx in leaf:
                if type(idx) is not int or idx not in remaining:
                    raise ValueError("leaves must partition middle tokens exactly once")
                remaining.remove(idx)
            result.append(sorted(leaf))
        if remaining:
            raise ValueError("missing middle tokens")
        return sorted(result, key=lambda x: x[0]), "caller_partition"
    if radius is None:
        if "prefill_queries" in body:
            raise ValueError("prefill_queries require cluster_radius")
        return [middle[i:i+capacity] for i in range(0, len(middle), capacity)], "chronological_blocks"
    raw = body.get("prefill_queries")
    if not isinstance(raw, list) or len(raw) != g:
        raise ValueError("metric clustering needs prefill_queries[G][T][d]")
    queries = [_matrix(x, "prefill_queries", 16, k.shape[1]) for x in raw]
    if len({x.shape[0] for x in queries}) != 1:
        raise ValueError("prefill calibration length must match across heads")
    weights = np.max(np.mean(np.abs(np.stack(queries)), axis=1), axis=0) / math.sqrt(k.shape[1])
    # Independent deterministic greedy reference, not the paper's GPU BIRCH builder.
    weighted = k * weights
    leaves, centers = [], []
    for idx in middle:
        if leaves:
            eligible = [j for j, leaf in enumerate(leaves) if len(leaf) < capacity]
            if eligible:
                distances = np.linalg.norm(np.asarray([centers[j] for j in eligible]) - weighted[idx], axis=1)
                pos = int(np.argmin(distances))
                j = eligible[pos]
                if distances[pos] <= radius:
                    # Check the radius of the entire prospective leaf, not just
                    # distance to its previous centroid.
                    center = (centers[j] * len(leaves[j]) + weighted[idx]) / (len(leaves[j]) + 1)
                    if np.max(np.linalg.norm(weighted[leaves[j] + [idx]] - center, axis=1)) <= radius:
                        leaves[j].append(idx)
                        centers[j] = center
                        continue
        leaves.append([idx])
        centers.append(weighted[idx].copy())
    return leaves, "query_weighted_greedy_reference"


def _moments(k, v, rank):
    mu, vbar = k.mean(axis=0), v.mean(axis=0)
    kc, vc = k - mu, v - vbar
    r = min(rank, max(0, len(k)-1), k.shape[1])
    if not r:
        return mu, vbar, np.zeros((k.shape[1], 0)), np.zeros(0), np.zeros((v.shape[1], 0))
    _, singular, vh = np.linalg.svd(kc, full_matrices=False)
    u = vh[:r].T
    lam = singular[:r]**2 / len(k)
    w = vc.T @ (kc @ u) / len(k)
    return mu, vbar, u, lam, w


def _merge(logits, values):
    # logits [G,T], values [G,T,d] or [T,d].
    weights = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    if values.ndim == 2:
        return (weights @ values) / weights.sum(axis=1, keepdims=True)
    return np.einsum("gt,gtd->gd", weights, values) / weights.sum(axis=1, keepdims=True)


def _reference(body):
    body = _object(body, ("q", "k", "v", "parameters", "leaves", "prefill_queries", "quality_budget"), "request")
    q = _matrix(body.get("q"), "q", MAX_HEADS)
    k = _matrix(body.get("k"), "k", MAX_TOKENS, q.shape[1])
    v = _matrix(body.get("v"), "v", MAX_TOKENS, q.shape[1])
    if k.shape != v.shape:
        raise ValueError("K and V must have the same shape")
    p, budget = _parameters(body), _quality(body)
    scaled = q / math.sqrt(q.shape[1])
    n, d = k.shape
    sink = min(n, p["sink_tokens"])
    recent = max(sink, n - p["recent_tokens"])
    tier0 = list(range(sink)) + list(range(recent, n))
    middle = list(range(sink, recent))
    leaves, partition = _partitions(body, k, middle, p, len(q))
    swept, kept = 0, []
    sweep_cap = math.floor(len(middle) * p["microleaf_sweep_fraction"])
    for leaf in sorted(leaves, key=lambda x: (len(x), x[0])):
        if len(leaf) < 4 and swept + len(leaf) <= sweep_cap:
            tier0.extend(leaf)
            swept += len(leaf)
        else:
            kept.append(leaf)
    leaves = sorted(kept, key=lambda x: x[0])
    tier0.sort()
    moments = [_moments(k[leaf], v[leaf], p["rank"]) for leaf in leaves]
    m = len(leaves)
    threshold = p["tau0"] * min(1., (680 / m)**.75) if m else None
    routing, components = [], []
    logits, values = [], []
    if tier0:
        logits.append(scaled @ k[tier0].T)
        values.append(np.broadcast_to(v[tier0], (len(q), len(tier0), d)))
    if m:
        for leaf, (mu, vbar, u, lam, w) in zip(leaves, moments):
            c = scaled @ u
            variance = np.sum(c*c*lam, axis=1)
            base = math.log(len(leaf)) + scaled @ mu
            ucb = base + np.minimum(p["beta"]*np.sqrt(variance), p["ucb_cap"])
            components.append((c, variance, base, ucb, vbar, w))
        upper = np.stack([x[3] for x in components], axis=1)
        maximum = upper.max(axis=1, keepdims=True)
        # Shift before comparison to preserve precision when logits are large.
        shifted = upper - maximum
        log_fraction = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        for j, (leaf, (c, var, base, _, vbar, w)) in enumerate(zip(leaves, components)):
            log_mass = log_fraction[:, j]
            if np.any(log_mass > math.log(threshold)):
                tier = "p2p"
                logits.append(scaled @ k[leaf].T)
                values.append(np.broadcast_to(v[leaf], (len(q), len(leaf), d)))
            elif np.any(log_mass > math.log(threshold*p["gamma"])):
                tier = "p2"
                logits.append((base + np.minimum(.5*var, p["variance_cap"]))[:, None])
                values.append((vbar + c @ w.T)[:, None, :])
            else:
                tier = "p0"
                logits.append(base[:, None])
                values.append(np.broadcast_to(vbar, (len(q), 1, d)))
            routing.append({"indices": leaf, "tier": tier, "rank": c.shape[1],
                            "max_head_log_mass_fraction": float(np.max(log_mass))})
    candidate = _merge(np.concatenate(logits, axis=1), np.concatenate(values, axis=1))
    exact = _merge(scaled @ k.T, v)
    # Compare every head independently, including near-zero reference outputs.
    delta = candidate - exact
    errors = [
        {"head": g, "max_abs": float(np.max(np.abs(delta[g]))),
         "relative_l2": float(np.linalg.norm(delta[g]) / max(np.linalg.norm(exact[g]), 1e-12))}
        for g in range(len(q))]
    if not np.all(np.isfinite(candidate)) or not all(math.isfinite(x["relative_l2"]) for x in errors):
        raise ValueError("non-finite reference evaluation")
    passed = budget is not None and all(e["max_abs"] <= budget["max_abs"] and
                                        e["relative_l2"] <= budget["max_relative_l2"] for e in errors)
    all_exact = all(r["tier"] == "p2p" for r in routing)
    chosen = candidate if passed and not all_exact else exact
    tier_tokens = {"tier0": len(tier0), **{t: sum(len(r["indices"]) for r in routing if r["tier"] == t) for t in ("p2p","p2","p0")}}
    # Count idealized equal-width d-vectors, once per shared KV head. No
    # claim about hardware memory traffic: ignore metadata, alignment, caches,
    # and exact comparison work (always performed by this reference).
    vectors = sum(1+r["rank"] for r in routing) + 2*(tier_tokens["tier0"]+tier_tokens["p2p"])
    vectors += sum(1+r["rank"] if r["tier"]=="p2" else 1 if r["tier"]=="p0" else 0 for r in routing)
    return {
        "reference_version": REFERENCE_VERSION, "source": PAPER,
        "status": "cpu_reference_only", "partition_method": partition,
        "shape": {"tokens": n, "head_dim": d, "query_heads": len(q), "kv_heads": 1},
        "parameters": p, "effective_p2p_threshold": threshold,
        "effective_p2_threshold": threshold*p["gamma"] if m else None,
        "tier0_indices": tier0, "microleaf_swept_tokens": swept, "leaves": routing,
        "tier_tokens": tier_tokens, "errors": errors, "quality_budget": budget,
        "quality_status": "not_requested" if budget is None else "passed" if passed else "failed",
        "output_kind": "approximate_reference" if passed and not all_exact else "exact_reference",
        "output": chosen.tolist(), "candidate_output": candidate.tolist(), "exact_output": exact.tolist(),
        "read_vector_estimate": {"candidate_vectors": vectors, "dense_vectors": 2*n,
                                 "ratio": vectors/(2*n), "status": "analytical_not_measured",
                                 "excludes_reference_exact_work": True, "raw_kv_retained": True},
        "execution_authorized": False, "deployment_authorized": False, "gpu_verified": False,
    }


def evaluate(body: dict[str, Any]) -> dict[str, Any]:
    if not _SLOT.acquire(blocking=False):
        raise ReferenceBusy("Treecode reference worker busy; retry later")
    try:
        try:
            return _reference(body)
        except np.linalg.LinAlgError as exc:
            raise ValueError("numerically invalid moment decomposition") from exc
    finally:
        _SLOT.release()
