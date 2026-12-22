import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from app.adapters.resident_lab import ResidentCPU
from app.adapters.rank_runtime import ReplicaLab
from app.adapters.device_lifecycle import DeviceSlot
from app.adapters.live_experiment import RSInferLab, tree_hash
from app.services.runtime_contract import State, check_votes, plan, graph_key, digest
from app.services.algorithm_evolution import action
from scripts.verify_evolution_evidence import verify


def state(**kw):
    fields = {k: digest(k) for k in ("topology", "weights", "layout", "abi", "kernel", "scheduler", "shape")}
    return State(
        **{
            **fields,
            "vendor": "muxi",
            "sdk": "maca",
            "driver": "pinned",
            "architecture": "c500",
            "world": 2,
            "graph": "maca_graph",
            "collectives": [],
            **kw,
        }
    )


def local(i):
    return {k: f"{k}-{i}" for k in ("context", "incarnation", "weights", "pool", "comm")}


def test_dependency():
    a = state()
    b = state(scheduler=digest(1))
    preview = action(
        None,
        dict(action="runtime_contract", before=a.model_dump(), after=b.model_dump()),
        scope=1,
        read_only=True,
    )
    assert preview["invalidated"] == ["dispatch", "kv"] and not preview["execution_authorized"]
    assert plan(a, state(kernel=digest(2)))["recapture"]
    assert plan(a, state(layout=digest(2)))["mode"] == "rebuild"
    assert graph_key(a, local(1)) != graph_key(a, local(0))
    with pytest.raises(ValueError):
        state(vendor="ascend")
    c = state(vendor="ascend", graph="cann_ri")
    assert plan(c, c.model_copy(update={"shape": digest(3)}))["mode"] == "rebuild"
    ops = [
        dict(group="tp", op=op, dtype="bf16", count=128, stream="main") for op in ["all_gather", "all_to_all"]
    ]
    assert plan(state(collectives=ops), state(collectives=ops[::-1]))["mode"] == "rebuild"


req = [{"tenant": "lab", "arrival_ms": 0, "priority": 1, "prompt": [0, 1], "max_new_tokens": 2}]
choice = {"tile": 16, "recipe": {"engine": "cpu-linear", "batch": 2, "chunk": 0, "components": ["prefix"]}}


def test_failure_fences_peers(tmp_path):
    lab = ReplicaLab(tmp_path / "r", req, np.eye(2), np.zeros(2), 2)
    try:
        with lab.trial(choice) as r:
            assert lab.run(choice)[0]["output_hash"] == lab.run(None)[0]["output_hash"]
        assert r["restored"]
        with pytest.raises(RuntimeError):
            with lab.trial(choice):
                lab.peers[1][0].terminate()
                lab.peers[1][0].join()
                lab.run(choice)
        assert lab.closed and not any(p.is_alive() for p, _ in lab.peers)
    finally:
        lab.close()


def test_stale_plan(tmp_path):
    lab = ResidentCPU(tmp_path / "cpu", req, np.eye(2), np.zeros(2), 2)
    with pytest.raises(RuntimeError):
        with lab.trial(choice):
            lab.pool.fill(123)
            lab.graph = ("old", *lab.graph[1:])
            lab.run(choice)
    assert lab.poisoned and not lab.pool.any()


@pytest.mark.parametrize("vendor", ["ascend", "muxi"])
def test_device_slot(tmp_path, vendor):
    sdk = Mock()
    sdk.aclrtGetCurrentContext.return_value = "ctx"
    sdk.mcGetDevice.return_value = 0
    sdk.observe_bindings.return_value = local(0)
    sdk.capture_maca.return_value = ("exec", "graph")
    path = tmp_path / "module"
    path.write_bytes(b"approved")
    a = state(
        vendor=vendor,
        graph="off" if vendor == "ascend" else "maca_graph",
        world=1,
        kernel=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    from app.services.hardware_contract import cpu
    from app.adapters.contracts import FINGERPRINT_FIELDS

    fp = {k: "test" for k in FINGERPRINT_FIELDS}
    fp.update(driver_version=a.driver, sdk_version=a.sdk, vendor=vendor)
    cap = dict(
        cpu(fp),
        backend=vendor,
        queues=2,
        completion=["stream_sync"],
        features=dict(module_load=True, eager=True, capture=True, replay=True, multi_queue_capture=True),
    )
    sdk.probe_execution.return_value = dict(
        available=True, hardware_fingerprint=fp, execution_capabilities=cap
    )
    d = DeviceSlot(sdk, a, local(0), 0, "ctx", [1, 2])
    d.stage(a, path)
    d.stage(a, path)
    t = dict(session="s", epoch=1, namespace="ns", revision="rev", phase="ready")
    sdk.observe_execution.return_value = dict(
        namespace="ns",
        revision="rev",
        graph="exec" if vendor == "muxi" else None,
        module=d.active,
        kv_entries=0,
        inflight=0,
        collectives=[],
    )
    rows = [d.observe(t, 0)]
    permit = dict(ticket=t, votes=rows, proof=check_votes(a, rows, bindings={"0": local(0)}, **t))
    sdk.replay.return_value = ["ok"]
    assert d.execute(permit, req) == ["ok"]
    with pytest.raises(RuntimeError):
        d.execute(permit, req)
    d.stage(a.model_copy(update={"shape": digest("other")}), path)
    d.retire()
    if vendor == "ascend":
        sdk.aclrtBinaryLoadFromFile.assert_called_once()
        sdk.aclrtBinaryUnLoad.assert_called_once()
        sdk.mcSetDevice.assert_not_called()
    else:
        sdk.mcModuleLoad.assert_called_once()
        assert sdk.capture_maca.call_count == 2
        calls = [x[0] for x in sdk.method_calls]
        assert (
            calls.index("mcGraphExecDestroy") < calls.index("mcGraphDestroy") < calls.index("mcModuleUnload")
        )


@pytest.mark.parametrize(
    "fault",
    [
        {},
        {"kv_entries": 1},
        {"rank": 0},
        {"epoch": 0},
        {"streams_idle": False},
        {"graph_key": "stale"},
        {"collective_digest": "wrong"},
        {"namespace": "previous"},
        {"bindings": local(0)},
    ],
)
def test_live_gate(tmp_path, fault):
    def entry(n):
        src = tmp_path / n
        src.mkdir()
        (src / "a.py").write_text("#" + n)
        return dict(
            tree=tree_hash(src),
            source=src,
            world_size=2,
            states={"0": "a", "1": "b"},
            capture=True,
            contract=state(kernel=digest(n)).model_dump(),
            bindings={str(i): local(i) for i in range(2)},
        )

    a, b = entry("base"), entry("opt")
    d = SimpleNamespace(
        instance_id="lab",
        vendor="muxi",
        model_hash=state().weights,
        rev=a["tree"],
        drain=lambda: None,
        reset_requests=lambda: None,
    )
    d.observe = lambda: dict(
        inflight=0,
        ranks=[dict(rank=i, state_id="ab"[i], revision=d.rev, graph_revision=d.rev) for i in range(2)],
    )

    def barrier(contract, timeout_s, **ticket):
        rows = [
            dict(
                rank=i,
                bindings=local(i),
                contract=digest(contract),
                graph_key=graph_key(State(**contract), local(i)),
                collective_digest=digest([]),
                kv_entries=0,
                inflight=0,
                streams_idle=True,
                **ticket,
            )
            for i in range(2)
        ]
        if ticket["phase"] == "ready":
            rows[1].update(fault)
        return rows

    d.barrier = barrier
    d.replay_fenced = Mock(return_value=[1])
    lab = RSInferLab(
        __file__,
        tmp_path,
        a,
        {digest(choice): b},
        SimpleNamespace(instance_id="ctl", model_hash=d.model_hash),
        d,
        req,
    )

    def command(*args):
        if "--intent" in args:
            d.rev = tree_hash(Path(args[2]))

    lab.command = command
    if fault:
        with pytest.raises(ValueError), lab.trial(choice):
            lab.run(choice)
        d.replay_fenced.assert_not_called()
        assert (tmp_path / "hf-quarantine").exists()
    else:
        with lab.trial(choice) as r:
            assert lab.run(choice) == [1]
        assert d.rev == a["tree"] and r["restored"] and len(r["fences"]) == 6


def test_bundle():
    assert verify(Path(__file__).resolve().parents[1] / "reports/runtime-v123")["signed_measurements"] == 1


def test_group_retire_and_revoke():
    from app.adapters.device_lifecycle import DeviceGroup

    ctl = SimpleNamespace(instance_id="lab", vendor="ascend", model_name="M", model_hash="x")
    log = []

    def rpc(method, payload, timeout):
        log.append(method)

    revoke = Mock()
    group = DeviceGroup(ctl, [rpc, rpc], revoke)
    group.retire()
    assert log == ["drain"] * 2 + ["retire"] * 2 + ["destroy_comm"] * 2
    with pytest.raises(RuntimeError):
        group.drain()
    fail = Mock(side_effect=TimeoutError())
    group = DeviceGroup(ctl, [rpc, fail], revoke)
    with pytest.raises(TimeoutError):
        group.drain()
    revoke.assert_called_once()
    assert group.fenced
