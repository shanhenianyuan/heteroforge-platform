"""Worker-only hot trials. No network-supplied source, path or process arguments."""

import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..agent_kernel.implementation import cpu_source, sha
from ..services.execution_atoms import digest
from ..services.runtime_trace import describe
from .cpu_measure import REFERENCE, compile_c
from .runtime_replay import replay


class ResidentCPU:
    """Own immutable weights and stable input/output allocations for the entire experiment."""

    def __init__(self, root, requests, w, bias, m):
        self.root = Path(root)
        self.root.mkdir(exist_ok=False)
        trace = describe(requests)
        self.requests = requests
        self.weights = np.array(w, dtype=np.float32, order="C", copy=True)
        self.bias = np.array(bias, dtype=np.float32, copy=True)
        k, n = self.weights.shape
        if (
            self.bias.shape != (n,)
            or type(m) != int
            or not 1 <= m <= 4096
            or not 1 <= n <= 4096
            or not 1 <= k <= 4096
            or m * k * n > 2**24
        ):
            raise ValueError("unsupported resident shapes")
        if (
            sum(r["prompt_tokens"] + r["output_tokens"] for r in trace["rows"]) > 8192
            or trace["rows"][-1]["arrival_ms"] > 2000
        ):
            raise ValueError("resident replay budget exceeded")
        self.shape = m, k, n
        self.weights.flags.writeable = self.bias.flags.writeable = False
        self.pool = np.empty((m, k), np.float32)
        self.out = np.empty((m, n), np.float32)
        self.ref = compile_c(self.root, "reference", REFERENCE)
        self.kernels = {}
        self.epoch = 0
        self.active = None
        self.lock = threading.RLock()
        self.identity = self.fingerprint()

    def fingerprint(self):
        return digest([sha(self.weights.tobytes()), sha(self.bias.tobytes()), self.shape])

    @contextmanager
    def trial(self, choice):
        with self.lock:
            if self.active is not None:
                raise RuntimeError("busy")
            start = time.perf_counter_ns()
            tile = choice["tile"]
            if (
                type(tile) != int
                or tile not in (16, 32, 64, 128)
                or choice["recipe"]["engine"] != "cpu-linear"
            ):
                raise ValueError("unsupported logic")
            m, k, n = self.shape
            code = cpu_source(
                {
                    "workload": {"m": m, "k": k, "n": n},
                    "algorithm_config": {},
                    "execution_config": {"tile": tile},
                }
            ).encode()
            key = sha(code)
            cached = key in self.kernels
            if not cached:
                path = self.root / key
                path.mkdir(exist_ok=True)
                self.kernels[key] = compile_c(path, "candidate", code)
            self.epoch += 1
            self.active = (digest(choice), self.kernels[key])
            try:
                yield {
                    "binary": sha((self.root / key / "candidate.so").read_bytes()),
                    "epoch": self.epoch,
                    "state": self.identity,
                    "kernel": key,
                    "compile_cache_hit": cached,
                    "apply_ms": (time.perf_counter_ns() - start) / 1e6,
                    "invalidated": ["request_state", "prefix_entries"],
                }
            finally:
                self.active = None
                self.out.fill(0)
                self.pool.fill(0)
                if self.fingerprint() != self.identity:
                    raise RuntimeError("resident state drift")

    def run(self, choice):
        with self.lock:
            if choice is not None and (not self.active or self.active[0] != digest(choice)):
                raise ValueError("stale or inactive revision")

            def forward(z, replace):
                args = (z.ctypes.data, self.weights.ctypes.data, None, self.out.ctypes.data)
                if replace:
                    self.active[1](*args)
                else:
                    self.ref(*args, *self.shape)
                np.add(self.out, self.bias, out=self.out)
                return self.out

            return replay(
                self.requests,
                choice["recipe"] if choice else {},
                forward,
                self.shape,
                choice is not None,
                workspace=self.pool,
            )[0]
