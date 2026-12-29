from pathlib import Path
import json, copy
import pytest
from app.services.state_ir import compare, transition, describe
from app.services.model_hardware_profiles import build_unified_model_ir
from app.services.runtime_contract import State, plan, graph_key, digest, check_votes
from test_runtime_v123 import state, local
from app.adapters.device_lifecycle import DeviceSlot
from unittest.mock import Mock


@pytest.fixture
def m():
    return json.loads(
        (Path(__file__).parents[1] / "frontend/src/state-example.json").read_text()
    )


def test_ir(m):
    assert build_unified_model_ir({})["state_ir"]["status"] == "unknown"
    result = build_unified_model_ir(dict(state_manifest=m, num_hidden_layers=4))[
        "state_ir"
    ]
    assert len(result["identities"]) == 4
    m["slots"][0]["nodes"] = ["attention"]
    with pytest.raises(ValueError):
        build_unified_model_ir(dict(state_manifest=m))
    assert (
        build_unified_model_ir(
            {},
            dict(nodes=[dict(id="attention", op_type="Attention")], state_manifest=m),
        )["state_ir"]["status"]
        == "declared"
    )


def test_layout(m):
    b = copy.deepcopy(m)
    b["slots"][1]["storage"].update(layout="col", strides=[1, 4])
    a, z = [describe(i)["identities"]["conv"] for i in (m, b)]
    assert (
        a["semantic_hash"] == z["semantic_hash"]
        and a["layout_hash"] != z["layout_hash"]
    )
    r = compare(m, b, "hot")
    assert not r["layout_reusable"] and r["states"]["memory"]["reasons"] == ["upstream"]
    b["device"] = "muxi/0"
    assert (
        compare(m, b, "migration")["states"]["conv"]["action"]
        == "requires_verified_converter"
    )
    assert compare(m, b, "pd")["states"]["conv"]["action"] == "recompute"
    assert compare(m, b, "hot")["states"]["conv"]["action"] == "blocked"
    b["slots"][1]["pd"] = "deny"
    assert compare(m, b, "pd")["states"]["conv"]["action"] == "blocked"


@pytest.mark.parametrize(
    "field,value",
    [
        ("token_axis", 3),
        ("depends", ["missing"]),
        ("depends", ["attention"]),
        ("rollback", "bad"),
        ("layers", [1, 1]),
    ],
)
def test_bad(m, field, value):
    m["slots"][0][field] = value
    with pytest.raises(ValueError):
        describe(m)


def test_rollback(m):
    def step(event, c=None, **kw):
        return transition(m, event, "req", c, **kw)

    c = step("initialize")["cursor"]
    snap = step("freeze", step("update", c, tokens=3)["cursor"])["cursor"]
    change = step("update", step("resume", snap)["cursor"], tokens=17)
    assert next(x for x in change["steps"] if x["name"] == "conv")["shape"][0] == 4
    frozen = step("freeze", change["cursor"])["cursor"]
    with pytest.raises(ValueError):
        step("rollback", frozen, tokens=3)
    with pytest.raises(ValueError):
        step("rollback", frozen, tokens=3, snapshot=dict(snap, request="other"))
    rolled = step("rollback", frozen, tokens=3, snapshot=snap)
    assert {s["operation"] for s in rolled["steps"]} == {
        "truncate",
        "snapshot",
        "recompute",
    }
    released = step("release", rolled["cursor"])
    with pytest.raises(ValueError):
        step("resume", released["cursor"])
    with pytest.raises(ValueError):
        step("update", c, tokens=8193)


def test_switch(m):
    a = state(weights=m["weights"], state_manifest=m)
    assert plan(a, a)["mode"] == "reuse"
    assert plan(a, a.model_copy(update=dict(kernel=digest("new"))))["mode"] == "rebuild"
    m["slots"][0]["storage"]["block"] = 32
    b = state(weights=m["weights"], state_manifest=m)
    assert plan(a, b)["mode"] == "rebuild" and graph_key(a, local(0)) != graph_key(
        b, local(0)
    )
    assert "state_manifest" not in state().model_dump()
    assert plan(state(weights=m["weights"]), b)["mode"] == "rebuild"


def test_fence(m):
    s = state(weights=m["weights"], state_manifest=m, world=1)
    binding = dict(local(0), state_allocations="allocation-set-1")
    args = dict(session="s", epoch=1, phase="ready", revision="r", namespace="n")
    row = dict(
        **args,
        rank=0,
        bindings=binding,
        contract=digest(s.model_dump()),
        graph_key=graph_key(s, binding),
        collective_digest=digest([]),
        inflight=0,
        kv_entries=0,
        streams_idle=True,
    )

    def vote():
        return check_votes(s, [row], bindings={"0": binding}, **args)

    with pytest.raises(ValueError):
        vote()
    row.update(
        state_manifest_hash=digest(s.state_manifest.model_dump()),
        state_entries={x.name: 0 for x in s.state_manifest.slots},
    )
    assert vote()
    row["state_entries"]["memory"] = 1
    with pytest.raises(ValueError):
        vote()
    obj = Mock(state=s, manifest_hash=row["state_manifest_hash"])
    obj.sdk.reset_state_slots.return_value = obj.manifest_hash
    DeviceSlot.reset_slots(obj)
    order = obj.sdk.reset_state_slots.call_args.args[0]
    assert order.index("memory") < order.index("conv")


def test_two_ranks(m):
    s = state(weights=m["weights"], state_manifest=m, world=2)
    ticket = dict(session="s", epoch=2, phase="ready", revision="r", namespace="test")
    bindings = {
        str(i): dict(local(i), state_allocations=f"memory-{i}") for i in range(2)
    }
    votes = [
        dict(
            **ticket,
            rank=i,
            bindings=b,
            contract=digest(s.model_dump()),
            graph_key=graph_key(s, b),
            collective_digest=digest([]),
            inflight=0,
            kv_entries=0,
            streams_idle=True,
            state_manifest_hash=digest(s.state_manifest.model_dump()),
            state_entries={x.name: 0 for x in s.state_manifest.slots},
        )
        for i, b in enumerate(bindings.values())
    ]
    assert check_votes(s, votes, bindings=bindings, **ticket)
    votes[1]["state_entries"]["conv"] = 4
    with pytest.raises(ValueError):
        check_votes(s, votes, bindings=bindings, **ticket)


def test_no_in_place_algorithm_or_kernel_swap(m):
    for key, value in (("algorithm", "other"), ("kernel", "9" * 64)):
        target = copy.deepcopy(m)
        target["slots"][1][key] = value
        report = compare(m, target, "hot")
        assert not report["layout_reusable"]
        assert report["states"]["conv"]["reasons"] == ["implementation_hash"]
        assert report["states"]["memory"]["action"] == "recompute"
