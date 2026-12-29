"""Worker-only hot trials. No network-supplied source, path or process arguments."""

import platform
import json
from ..services.engine_core import Microkernel
from ..services.engine_packages import assemble
from .engine_units import factories
import uuid
import subprocess
import threading
from ..services.runtime_contract import State, graph_key, plan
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

    def __init__(self, root, requests, w, bias, m, *, world=1, rank=0):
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
        self.incarnation = uuid.uuid4().hex
        self.world = world
        self.rank = rank
        self.request_hash = digest(requests)
        self.bindings = self._bindings()
        self.compiled = {}
        self.poisoned = False
        self.graph = None
        self.core = Microkernel()
        self.program = None
        self.replays = 0
        self.compiler = digest(
            subprocess.check_output(["gcc", "--version"], timeout=5).decode()
        )
        self.base_binary = sha((self.root / "reference.so").read_bytes())

    def _bindings(self):
        def token(a):
            return (a.ctypes.data, a.shape, str(a.dtype), a.strides)

        return dict(
            context=self.incarnation,
            weights=digest([token(self.weights), token(self.bias)]),
            pool=digest([token(self.pool), token(self.out)]),
            comm=f"replica-{self.rank}",
            incarnation=self.incarnation,
        )

    def validate(self):
        if (
            self.poisoned
            or self._bindings() != self.bindings
            or self.identity != self.fingerprint()
            or self.weights.flags.writeable
            or self.bias.flags.writeable
            or digest(self.requests) != self.request_hash
        ):
            self.poisoned = True
            raise RuntimeError("resident state drift")

    def reset(self):
        self.pool.fill(0)
        self.out.fill(0)
        self.validate()

    def contract(self, choice, key):
        recipe = choice["recipe"]
        return State(
            vendor="cpu",
            sdk="numpy-" + np.__version__,
            driver=self.compiler,
            architecture=platform.machine(),
            world=self.world,
            topology=digest(["replicas", self.world]),
            weights=self.identity,
            layout=digest([self.shape, "fp32"]),
            abi=digest("hf_kernel/float32/v1"),
            kernel=key,
            scheduler=digest(recipe),
            shape=digest([self.shape, recipe["batch"], recipe["chunk"]]),
            graph="cpu_plan",
            collectives=[],
        )

    def guard(self):
        self.validate()
        if (
            self.active is None
            or self.graph is None
            or self.graph[0] != graph_key(self.active[2], self.bindings)
            or self.active[1] is not self.graph[1]
        ):
            self.poisoned = True
            raise RuntimeError("stale compute plan")
        return self.graph[0]

    def fingerprint(self):
        return digest(
            [sha(self.weights.tobytes()), sha(self.bias.tobytes()), self.shape]
        )

    @contextmanager
    def trial(self, choice):
        with self.lock:
            self.validate()
            assembly = assemble(
                choice,
                model=self.identity,
                shape=self.shape,
                device=digest(
                    [self.compiler, platform.machine(), self.world, self.rank]
                ),
                trace=self.request_hash,
            )
            path = self.root / (assembly["lock"] + ".json")
            data = json.dumps(assembly, sort_keys=True).encode()
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError("assembly cache drift")
            else:
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
            previous = self.graph
            with self.core.activate(assembly, factories(self)) as (program, change):
                self.program = program
                try:
                    with self._trial(choice) as receipt:
                        receipt.update(assembly=assembly, packages=change)
                        yield receipt
                except BaseException:
                    self.graph = previous
                    raise
                finally:
                    self.program = None

    @contextmanager
    def _trial(self, choice):
        with self.lock:
            if self.active is not None:
                raise RuntimeError("busy")
            self.reset()
            start = time.perf_counter_ns()
            tile = choice["tile"]
            if (
                type(tile) != int
                or tile not in (16, 32, 64, 128)
                or choice["recipe"]["engine"] != "cpu-linear"
            ):
                raise ValueError("unsupported logic")
            code = self.program.code
            key = sha(code)
            state = self.contract(choice, key)
            delta = plan(self.graph[2], state) if self.graph else None
            if delta and delta["mode"] == "rebuild":
                raise ValueError("full rebuild required")
            cached = key in self.kernels
            if not cached:
                path = self.root / key
                path.mkdir(exist_ok=True)
                self.kernels[key] = compile_c(path, "candidate", code)
                self.compiled[key] = sha((path / "candidate.so").read_bytes())
            binary = sha((self.root / key / "candidate.so").read_bytes())
            if self.compiled[key] != binary:
                self.poisoned = True
                raise RuntimeError("compiled artifact drift")
            gkey = graph_key(state, self.bindings)
            rebuilt = self.graph is None or self.graph[0] != gkey
            self.graph = (gkey, self.kernels[key], state)
            self.epoch += 1
            self.active = (digest(choice), self.graph[1], state)
            try:
                yield {
                    "binary": sha((self.root / key / "candidate.so").read_bytes()),
                    "epoch": self.epoch,
                    "state": self.identity,
                    "kernel": key,
                    "compile_cache_hit": cached,
                    "apply_ms": (time.perf_counter_ns() - start) / 1e6,
                    "graph_key": gkey,
                    "graph_rebuilt": rebuilt,
                    "contract": state.model_dump(),
                    "invalidated": ["request_state", "prefix_entries"]
                    + (delta["invalidated"] if delta else ["compute_graph"]),
                }
            finally:
                self.active = None
                self.reset()

    def dense_probe(self):
        from ..services.dense_feedback import local
        try:
            return local(self)
        finally:
            self.reset()

    def run(self, choice, *, collector=None, stats=None):
        with self.lock:
            if choice is not None and (
                not self.active or self.active[0] != digest(choice)
            ):
                raise ValueError("stale or inactive revision")

            self.reset()
            if collector and (
                collector.identity["origin"] != "lab"
                or collector.identity["engine"] != "cpu-linear"
                or collector.identity["model_hash"] != self.identity
            ):
                raise ValueError("wrong lab telemetry binding")
            self.replays += 1
            if choice is not None:
                self.guard()

            def forward(z, replace):
                args = (
                    z.ctypes.data,
                    self.weights.ctypes.data,
                    None,
                    self.out.ctypes.data,
                )
                if replace:
                    self.graph[1](*args)
                else:
                    self.ref(*args, *self.shape)
                np.add(self.out, self.bias, out=self.out)
                return self.out

            try:
                return replay(
                    self.requests,
                    choice["recipe"] if choice else {},
                    forward,
                    self.shape,
                    choice is not None,
                    workspace=self.pool,
                    program=self.program if choice else None,
                    collector=collector,stats=stats,
                )[0]
            finally:
                self.reset()
