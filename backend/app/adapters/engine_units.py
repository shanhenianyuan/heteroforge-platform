"""Trusted local CPU bindings. Manifests carry no import paths or executable text."""

from dataclasses import dataclass
from typing import Callable
from ..services.engine_packages import VERSION, source, sha


@dataclass(frozen=True)
class Program:
    code: bytes
    order: Callable
    batch: int
    chunk: int
    prefix: Callable
    decode: Callable
    retry: bool


def factories(host):
    def kernel(p, deps):
        code = source(host.shape, p["tile"])
        if sha(code) != p["source_hash"] or p["language"] != "c11":
            raise ValueError("untrusted kernel")
        return code

    def dispatch(p, d):
        code, decode = d["decode"]
        order, batch = d["scheduler"]
        return Program(code, order, batch, d["prefill"], d["cache"], decode, p["retry"])

    def priority(queue):
        queue.sort(key=lambda a: a["r"]["priority"])

    local = {
        "device.cpu": lambda p, d: host.compiler,
        "model.weights": lambda p, d: (host.weights, host.bias),
        "memory.rolling": lambda p, d: host.pool,
        "schedule.fcfs": lambda p, d: ((lambda queue: None), p["batch"]),
        "schedule.priority": lambda p, d: (priority, p["batch"]),
        "prefill.chunk": lambda p, d: p["chunk"],
        "prefill.full": lambda p, d: 0,
        "kv.prefix": lambda p, d: lambda prompt: min(len(prompt) - 1, 16),
        "kv.disabled": lambda p, d: lambda prompt: 0,
        "execution.eager": lambda p, d: d["kernel"],
        "decode.greedy": lambda p, d: (d["graph"], lambda logits: int(logits.argmax())),
        "engine.cpu-linear": dispatch,
    }
    return {
        **{(k, "1"): v for k, v in local.items()},
        ("kernel.cpu", str(VERSION)): kernel,
    }
