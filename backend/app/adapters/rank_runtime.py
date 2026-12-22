"""Isolated CPU replica group. The parent is the only admission path.
No cross-rank tensor parallelism is claimed; all ranks compute the same test requests.
"""

import multiprocessing as mp
import os
import time
import uuid
from contextlib import contextmanager
from threading import RLock
from .resident_lab import ResidentCPU, cpu_source, sha
from pathlib import Path
from ..services.runtime_contract import State, check_votes, digest


def _worker(pipe, session, rank, world, args):
    for name in list(os.environ):
        if "ATTESTATION" in name or name.endswith("_TOKEN"):
            os.environ.pop(name)
    ctx = None
    try:
        lab = ResidentCPU(*args, world=world, rank=rank)
        pipe.send(dict(rank=rank, bindings=lab.bindings, identity=lab.identity))
        epoch = seq = 0
        phase = "idle"
        while True:
            command, n, e, data = pipe.recv()
            if n != seq + 1:
                raise ValueError("replayed command")
            seq = n
            if command == "prepare" and phase == "idle" and e == epoch + 1:
                epoch = e
                choice = data
                ctx = lab.trial(choice)
                receipt = ctx.__enter__()
                phase = "prepared"
            elif command == "commit" and phase == "prepared" and e == epoch and data == digest(choice):
                phase = "committed"
            elif command == "reset" and phase == "committed" and e == epoch:
                lab.reset()
                phase = "ready"
            elif command == "execute" and phase == "ready" and e == epoch and data == namespace:
                events = lab.run(choice)
                phase = "committed"
                pipe.send(dict(rank=rank, seq=seq, events=events))
                continue
            elif command == "baseline" and phase in ("idle", "committed") and e == epoch:
                pipe.send(dict(rank=rank, seq=seq, events=lab.run(None)))
                continue
            elif command == "restore" and phase == "committed" and e == epoch:
                ctx.__exit__(None, None, None)
                ctx = None
                lab.reset()
                phase = "idle"
                pipe.send(
                    dict(
                        rank=rank, seq=seq, clean=not lab.active and not lab.pool.any() and not lab.out.any()
                    )
                )
                continue
            else:
                raise ValueError("out of sequence")
            namespace = digest([session, epoch, seq])
            key = lab.guard()
            contract = receipt["contract"]
            if lab.pool.any() or lab.out.any():
                raise RuntimeError("dirty workspace")
            vote = dict(
                rank=rank,
                phase=phase,
                session=session,
                epoch=epoch,
                namespace=namespace,
                revision=digest(choice),
                contract=digest(contract),
                bindings=lab.bindings,
                graph_key=key,
                collective_digest=digest(contract["collectives"]),
                kv_entries=0,
                inflight=0,
                streams_idle=True,
            )
            pipe.send(dict(rank=rank, seq=seq, vote=vote, receipt=receipt))
    except EOFError:
        pass
    except Exception as exc:
        pipe.send({"error": str(exc)[:256]})
    finally:
        pipe.close()


class ReplicaLab:
    def __init__(self, root, requests, w, bias, m, world=2, timeout=45):
        if type(world) != int or not 1 <= world <= 8 or not 0 < timeout <= 300:
            raise ValueError("invalid group budget")
        self.timeout = timeout
        self.lock = RLock()
        self.session = uuid.uuid4().hex
        self.seq = self.epoch = 0
        self.current = None
        self.closed = False
        self.peers = []
        self.world = world
        self.shape = m, *w.shape
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        factory = mp.get_context("spawn")
        try:
            for i in range(world):
                parent, child = factory.Pipe()
                p = factory.Process(
                    target=_worker,
                    args=(child, self.session, i, world, (root / str(i), requests, w, bias, m)),
                    daemon=True,
                )
                p.start()
                child.close()
                self.peers.append((p, parent))
            rows = self._receive()
            self.bindings = {str(x["rank"]): x["bindings"] for x in rows}
            if len({x["identity"] for x in rows}) != 1:
                raise RuntimeError("weight mismatch")
            self.identity = rows[0]["identity"]
        except BaseException:
            self.close()
            raise

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            for proc, pipe in self.peers:
                pipe.close()
                if proc.is_alive():
                    proc.terminate()
            for proc, _ in self.peers:
                proc.join(1)
                if proc.is_alive():
                    proc.kill()
                    proc.join(2)

    def _receive(self):
        rows = []
        deadline = time.monotonic() + self.timeout
        for i, (p, pipe) in enumerate(self.peers):
            if not pipe.poll(max(0, deadline - time.monotonic())):
                raise TimeoutError("rank timeout")
            row = pipe.recv()
            if row.get("rank") != i or row.get("seq", 0) != self.seq or not p.is_alive():
                raise RuntimeError(row.get("error", "rank failure"))
            rows.append(row)
        return rows

    def _send(self, cmd, data=None):
        if self.closed:
            raise RuntimeError("group fenced")
        self.seq += 1
        for proc, pipe in self.peers:
            if not proc.is_alive():
                raise RuntimeError("rank lost")
            pipe.send((cmd, self.seq, self.epoch, data))
        return self._receive()

    def _agree(self, rows, phase):
        if any(x["receipt"]["binary"] != rows[0]["receipt"]["binary"] for x in rows):
            raise ValueError("binary disagreement")
        return check_votes(
            self.state,
            [x["vote"] for x in rows],
            session=self.session,
            epoch=self.epoch,
            phase=phase,
            revision=self.current,
            namespace=digest([self.session, self.epoch, self.seq]),
            bindings=self.bindings,
        )

    @contextmanager
    def trial(self, choice):
        with self.lock:
            if self.current is not None:
                raise RuntimeError("busy")
            try:
                self.epoch += 1
                self.current = digest(choice)
                start = time.monotonic()
                rows = self._send("prepare", choice)
                first = rows[0]["receipt"]
                self.state = State.model_validate(first["contract"])
                if (
                    self.state.world != self.world
                    or self.state.weights != self.identity
                    or self.state.scheduler != digest(choice["recipe"])
                ):
                    raise ValueError("unexpected contract")
                source = cpu_source(
                    dict(
                        workload=dict(zip(("m", "k", "n"), self.shape)),
                        algorithm_config={},
                        execution_config={"tile": choice["tile"]},
                    )
                )
                if (
                    self.state.kernel != sha(source.encode())
                    or self.state.vendor != "cpu"
                    or self.state.collectives
                    or first["epoch"] != self.epoch
                ):
                    raise ValueError("unapproved kernel or group")
                prepared = self._agree(rows, "prepared")
                committed = self._agree(self._send("commit", self.current), "committed")
                change = {
                    **first,
                    "session": self.session,
                    "world": self.world,
                    "prepared": prepared,
                    "committed": committed,
                    "replay_barriers": [],
                }
                change["apply_ms"] = (time.monotonic() - start) * 1000
                self.audit = change
                yield change
                if not all(r["clean"] for r in self._send("restore")):
                    raise ValueError("restore failed")
                change["restored"] = True
                self.current = None
            except BaseException:
                self.close()
                raise

    def run(self, choice):
        with self.lock:
            try:
                if choice is None:
                    rows = self._send("baseline")
                else:
                    if self.current != digest(choice):
                        raise ValueError("uncommitted revision")
                    proof = self._agree(self._send("reset"), "ready")
                    self.audit["replay_barriers"].append(proof)
                    rows = self._send("execute", digest([self.session, self.epoch, self.seq]))
                if len({digest([e["output_hash"] for e in x["events"]]) for x in rows}) != 1:
                    raise RuntimeError("rank output mismatch")
                # Use the slower replica's whole trace, never combine timestamps from multiple clocks.
                return max(rows, key=lambda x: max(e["tokens_ms"][-1] for e in x["events"]))["events"]
            except BaseException:
                self.close()
                raise
