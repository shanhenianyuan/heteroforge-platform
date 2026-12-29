import json
import pytest
import numpy as np
from app.services.engine_core import link, Unit, Microkernel, verify, delta
from app.adapters.resident_lab import ResidentCPU
from test_runtime_v123 import req, choice
from test_resource_hub_v128 import start, call
from test_algorithm_evolution_v117 import session as session


def unit(name, needs=(), kind="logic", version="1"):
    return Unit(name, name, version, kind, needs, {})


def test_link():
    for units in (
        [unit("dispatch", ("dispatch",))],
        [unit("dispatch", ("x",))],
        [unit("dispatch"), unit("dispatch")],
        [unit("dispatch", ("x",), "state"), unit("x")],
    ):
        with pytest.raises(ValueError):
            link(units)
    a = link([unit("dispatch", ("z", "a")), unit("z"), unit("a")])
    verify(json.loads(json.dumps(a, sort_keys=True)))
    a["units"][0]["version"] = "2"
    with pytest.raises(ValueError):
        verify(a)


def test_state():
    a, b = [
        link([unit("dispatch", ("w",)), unit("w", (), "state", v)]) for v in ("1", "2")
    ]
    assert delta(a, b)["mode"] == "rebuild"
    m = Microkernel()
    with m.activate(a, {(k, "1"): lambda p, d: object() for k in ("w", "dispatch")}):
        pass
    with pytest.raises(ValueError, match="resident"), m.activate(b, {}):
        pass


def test_rollback(tmp_path):
    lab = ResidentCPU(tmp_path / "lab", req, np.eye(2), np.zeros(2), 2)
    with lab.trial(choice):
        lab.run(choice)
    old = lab.graph
    with pytest.raises(RuntimeError, match="abort"), lab.trial(dict(choice, tile=32)):
        raise RuntimeError("abort")
    assert lab.graph is old
    with lab.trial(choice) as x:
        assert x["packages"]["mode"] == "reuse" and x["compile_cache_hit"]
    (lab.root / (x["assembly"]["lock"] + ".json")).write_text("{}")
    with pytest.raises(ValueError, match="drift"), lab.trial(choice):
        pass


def test_build(session):
    start(session)
    p = call(session, "synthesis", run_id=1)
    assert len(p["choices"]) == 4
    with pytest.raises(ValueError, match="preview"):
        call(session, "build", run_id=1, request="one", plan="bad")

    def build():
        return call(session, "build", run_id=1, request="one", plan=p["plan"])

    assert build()["result"] == build()["result"]
    assert len(build()["jobs"]) == 4
