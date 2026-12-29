"""Rank-local module and graph ownership for checked vendor SDK bindings.

The injected bridge returns handles (not status codes), raises on every SDK
error, and owns no background launch threads. All calls run on one owner thread.
"""

from ..services.runtime_contract import check_votes
import hashlib
import os
import threading
from contextlib import contextmanager
from ..services.runtime_contract import graph_key, plan, digest


class DeviceSlot:
    def __init__(self, sdk, state, bindings, device, context, streams):
        if (
            state.vendor not in ("ascend", "muxi")
            or state.graph == "cann_ri"
            or not streams
        ):
            raise ValueError("unsupported runtime or incomplete stream inventory")
        self.sdk = sdk
        self.state = state
        self.bindings = dict(bindings)
        self.device = device
        self.context = context
        self.streams = tuple(streams)
        self.thread = threading.current_thread()
        self.modules = {}
        self.graph = None
        self.active = None
        self.failed = False
        self.busy = False
        self.pending = None
        self.used = set()
        self.manifest_hash = digest(state.model_dump().get("state_manifest"))
        if state.state_manifest and not callable(
            getattr(sdk, "reset_state_slots", None)
        ):
            raise ValueError("mixed state reset unavailable")
        self.capability = self.require_capability(state)
        self.sync()

    def require_capability(self, state):
        from ..services.hardware_contract import probe_result, graph_choice, Graph

        result = self.sdk.probe_execution()
        cap = probe_result(result)
        if (
            not cap
            or cap.backend != state.vendor
            or cap.ranks < state.world
            or cap.queues < len(self.streams)
            or result["hardware_fingerprint"]["driver_version"] != state.driver
            or result["hardware_fingerprint"]["sdk_version"] != state.sdk
            or "stream_sync" not in cap.completion
            or not cap.features.get("module_load")
        ):
            raise ValueError("runtime device capabilities incompatible")
        for op in state.collectives:
            if (
                op.op not in cap.collectives
                or op.dtype not in cap.dtypes
                or (
                    op.reduction != "none"
                    and not cap.features.get("reduce_" + op.reduction)
                )
            ):
                raise ValueError("collective not supported on device")
        decision = graph_choice(
            cap,
            Graph(mode="off" if state.graph == "off" else "require"),
            multi=len(self.streams) > 1,
            communication=bool(state.collectives),
        )
        if decision["mode"] == "blocked":
            raise ValueError("device graph policy rejected")
        return digest(cap.model_dump())

    def sync(self):
        if self.failed or self.busy or threading.current_thread() != self.thread:
            raise RuntimeError("unavailable rank")
        s = self.sdk
        if self.state.vendor == "ascend":
            s.aclrtSetCurrentContext(self.context)
            if s.aclrtGetCurrentContext() != self.context:
                raise RuntimeError("CANN context drift")
            for stream in self.streams:
                s.aclrtSynchronizeStream(stream)
        else:
            s.mcSetDevice(self.device)
            if s.mcGetDevice() != self.device:
                raise RuntimeError("MACA device drift")
            for stream in self.streams:
                s.mcStreamSynchronize(stream)
        if s.observe_bindings() != self.bindings:
            raise RuntimeError("allocation or communicator changed")

    def discard(self):
        if self.graph is not None:
            _, executable, source = self.graph
            self.sdk.mcGraphExecDestroy(executable)
            self.sdk.mcGraphDestroy(source)
            self.graph = None

    @contextmanager
    def operation(self):
        try:
            if (
                digest(self.state.model_dump().get("state_manifest"))
                != self.manifest_hash
            ):
                raise RuntimeError("state manifest drift")
            self.sync()
            yield
            self.sync()
        except BaseException:
            self.failed = True
            raise

    def reset_slots(self):
        self.sdk.reset_requests_and_kv()
        m = self.state.state_manifest
        if m:
            order = [s.name for s in reversed(m.ordered())]
            if (
                self.sdk.reset_state_slots(order, self.manifest_hash)
                != self.manifest_hash
            ):
                raise RuntimeError("mixed state reset not acknowledged")

    def stage(self, target, path):
        """Worker-local approved binary. No launches until the group's ready vote."""
        if plan(self.state, target)["mode"] == "rebuild":
            raise ValueError("drain and rebuild group")
        self.pending = None
        with self.operation():
            if self.require_capability(target) != self.capability:
                raise RuntimeError("device capability drift")
            key = graph_key(target, self.bindings)
            if self.graph and self.graph[0] != key:
                self.discard()
            if target.kernel not in self.modules:
                if len(self.modules) >= 16:
                    raise RuntimeError("rotate worker at module limit")
                # Sealed Linux memfd keeps the exact bytes checked alive through SDK loading.
                import fcntl

                fd = os.memfd_create("hf-module", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
                with os.fdopen(fd, "wb") as out, open(path, "rb") as src:
                    h = hashlib.sha256()
                    while data := src.read(1048576):
                        if out.tell() + len(data) > 512 * 1024**2:
                            raise ValueError("oversized module")
                        out.write(data)
                        h.update(data)
                    if not out.tell() or h.hexdigest() != target.kernel:
                        raise ValueError("artifact drift")
                    out.flush()
                    fcntl.fcntl(
                        fd,
                        getattr(
                            fcntl, "F_ADD_SEALS", 1033
                        ),  # Linux UAPI, some CPython builds omit the names
                        0x0F,  # WRITE | SHRINK | GROW | SEAL
                    )
                    loader = (
                        self.sdk.aclrtBinaryLoadFromFile
                        if target.vendor == "ascend"
                        else self.sdk.mcModuleLoad
                    )
                    module = loader(f"/proc/self/fd/{fd}")
                    if module is None:
                        raise RuntimeError("empty module")
                    self.modules[target.kernel] = module
            self.active = self.modules[target.kernel]
            self.state = target
            if target.graph == "maca_graph" and self.graph is None:
                executable, source = self.sdk.capture_maca(
                    self.active, target.model_dump()
                )
                if executable is None or source is None:
                    raise RuntimeError("failed capture")
                self.graph = (key, executable, source)
            self.reset_slots()
            return key if self.graph else None

    def observe(self, ticket, rank):
        with self.operation():
            observed = self.sdk.observe_execution()
            if (
                self.active is None
                or observed["module"] != self.active
                or observed["graph"] != (self.graph[1] if self.graph else None)
            ):
                raise RuntimeError("wrong execution target")
            if self.graph and self.graph[0] != graph_key(self.state, self.bindings):
                raise RuntimeError("stale graph")
            self.pending = None
            if ticket["phase"] == "ready":
                if ticket["namespace"] in self.used:
                    raise RuntimeError("replayed namespace")
                self.pending = (digest(ticket), rank)
            extra = {}
            if self.state.state_manifest:
                entries = observed.get("state_entries")
                expected = {s.name: 0 for s in self.state.state_manifest.slots}
                if observed.get("state_manifest_hash") != self.manifest_hash or digest(
                    entries
                ) != digest(expected):
                    raise RuntimeError("unverified or dirty state slots")
                extra = dict(
                    state_entries=dict(entries), state_manifest_hash=self.manifest_hash
                )
            return dict(
                **extra,
                rank=rank,
                session=ticket["session"],
                epoch=ticket["epoch"],
                phase=ticket["phase"],
                namespace=observed["namespace"],
                revision=observed["revision"],
                contract=digest(self.state.model_dump()),
                bindings=dict(self.bindings),
                graph_key=self.graph[0] if self.graph else None,
                collective_digest=digest(observed["collectives"]),
                kv_entries=observed["kv_entries"],
                inflight=observed["inflight"],
                streams_idle=True,
            )

    def execute(self, permit, requests):
        """Consume a single all-rank permit on the owner thread."""
        ticket = permit["ticket"]
        if self.pending is None or self.pending[0] != digest(ticket):
            raise RuntimeError("no matching ready vote")
        rank = self.pending[1]
        row = self.observe(ticket, rank)
        self.pending = None
        self.used.add(ticket["namespace"])
        with self.operation():
            if self.require_capability(self.state) != self.capability:
                raise RuntimeError("device capability drift")
            rows = permit["votes"]
            bindings = {str(r["rank"]): r["bindings"] for r in rows}
            if (
                check_votes(self.state, rows, bindings=bindings, **ticket)
                != permit["proof"]
                or row not in rows
            ):
                raise RuntimeError("invalid group permit")
            self.busy = True
            try:
                return list(
                    self.sdk.replay(
                        requests, self.active, self.graph[1] if self.graph else None
                    )
                )
            finally:
                self.busy = False

    def retire(self):
        """Only the group owner may destroy communicators after all ranks retire."""
        with self.operation():
            self.discard()
            for handle in self.modules.values():
                if self.state.vendor == "ascend":
                    self.sdk.aclrtBinaryUnLoad(handle)
                else:
                    self.sdk.mcModuleUnload(handle)
            self.modules.clear()
            self.active = None
        self.failed = True


class DeviceGroup:
    """Exclusive RSInfer experiment driver. RPCs must enforce their own deadlines.

    Each endpoint dispatches on its DeviceSlot's owner thread. The supervisor
    must revoke the whole group out of band, without an in-band collective.
    """

    def __init__(self, control, endpoints, revoke, timeout_s=60):
        if not endpoints or not 0 < timeout_s <= 300:
            raise ValueError("invalid group")
        self.endpoints = tuple(endpoints)
        self.revoke = revoke
        self.timeout_s = timeout_s
        self.control = control
        self.vendor = control.vendor
        self.instance_id = control.instance_id
        self.model_hash = control.model_hash
        self.model_name = control.model_name
        self.fenced = False
        self.pending = None
        self.lock = threading.RLock()

    def fanout(self, method, payload):
        from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION

        if self.fenced:
            raise RuntimeError("retired group")
        pool = ThreadPoolExecutor(max_workers=len(self.endpoints))
        try:
            jobs = [
                pool.submit(endpoint, method, payload, self.timeout_s)
                for endpoint in self.endpoints
            ]
            done, waiting = wait(
                jobs, timeout=self.timeout_s, return_when=FIRST_EXCEPTION
            )
            for job in done:
                job.result()
            if waiting:
                raise TimeoutError("device rank deadline")
            return [job.result() for job in jobs]
        except BaseException:
            self.fenced = True
            self.revoke()
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def drain(self):
        with self.lock:
            self.pending = None
            self.fanout("drain", {})

    def reset_requests(self):
        with self.lock:
            self.pending = None
            self.fanout("reset", {})

    def observe(self):
        return self.control.observe()

    def barrier(self, *, contract, timeout_s, **ticket):
        from ..services.runtime_contract import State

        with self.lock:
            self.pending = None
            state = State.model_validate(contract)
            if (
                self.timeout_s > timeout_s
                or state.world != len(self.endpoints)
                or state.vendor != self.vendor
            ):
                raise ValueError("rank configuration mismatch")
            rows = self.fanout("vote", dict(ticket=ticket, contract=contract))
            if ticket["phase"] == "ready":
                bindings = {str(x["rank"]): x["bindings"] for x in rows}
                proof = check_votes(state, rows, bindings=bindings, **ticket)
                self.pending = digest(dict(ticket=ticket, votes=rows, proof=proof))
            return rows

    def replay_fenced(self, requests, permit):
        with self.lock:
            pending, self.pending = self.pending, None
            if pending != digest(permit):
                raise RuntimeError("missing or expired group permit")
            # Tensor-parallel output is returned only by the designated reporting rank.
            return self.fanout("run", dict(permit=permit, requests=requests))[0]

    def retire(self):
        with self.lock:
            self.drain()
            self.fanout("retire", {})
            self.fanout("destroy_comm", {})
            self.fenced = True


class DeviceEndpoint:
    """Installed inside a rank. Registry keys are local approved revisions."""

    def __init__(self, rank, slot, registry):
        self.rank = rank
        self.slot = slot
        self.registry = registry
        self.retired = False
        self.destroyed = False

    def dispatch(self, method, payload):
        d = self.slot
        if method == "destroy_comm" and self.retired and not self.destroyed:
            if threading.current_thread() != d.thread:
                raise RuntimeError("wrong owner")
            self.destroyed = True
            if d.state.vendor == "ascend":
                d.sdk.HcclCommDestroy()
            else:
                d.sdk.mcclCommDestroy()
            return
        if self.retired:
            raise RuntimeError("retired rank")
        if method == "retire":
            d.retire()
            self.retired = True
        elif method == "vote":
            t = payload["ticket"]
            state, path = self.registry[t["revision"]]
            if (
                state.model_dump() != payload["contract"]
                or d.sdk.current_revision() != t["revision"]
            ):
                raise ValueError("unapproved revision")
            if t["phase"] == "committed":
                d.stage(state, path)
            if state != d.state:
                raise ValueError("unstaged target")
            with d.operation():
                d.sdk.bind_namespace(t["namespace"])
            return d.observe(t, self.rank)
        elif method == "run":
            return d.execute(**payload)
        elif method in ("reset", "drain"):
            d.pending = None
            with d.operation():
                if method == "reset":
                    d.reset_slots()
        else:
            raise ValueError("unknown operation")
