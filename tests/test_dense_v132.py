import pytest
import numpy as np
from app.adapters.resident_lab import ResidentCPU
from app.services.dense_feedback import device_pairs
from app.services.dual_engine import measure_trial, decide
from app.services.runtime_trace import describe
from test_runtime_v123 import req, choice


def exercise(lab):
    initial = [lab.run(None)]
    return measure_trial(
        lab,
        choice,
        dict(
            trace=describe(req),
            repetitions=5,
            slo=dict(ttft_ms=100, tpot_ms=100, e2e_ms=200),
        ),
        initial,
        "request_p95_ms",
    )


def test_real(tmp_path):
    lab = ResidentCPU(tmp_path / "lab", req, np.eye(2), np.zeros(2), 2)
    row = exercise(lab)
    d = row["dense_feedback"]
    k = d["layers"]
    assert k["kernel"]["passed"] and k["kernel"]["abba"]["blocks"] == 5
    assert k["operators"]["intermediate_read_bytes"] == 16
    assert k["model"]["resident_tensor_bytes"] == 56
    assert k["engine"]["prefix_lookups"] == 1
    assert (
        k["service"]["goodput_rps"]["candidate"]
        == row["metrics"]["candidate"]["goodput_rps"]
    )
    assert not d["promotion_authorized"]


def test_early(tmp_path):
    lab = ResidentCPU(tmp_path / "lab", req, np.eye(2), np.zeros(2), 2)
    with lab.trial(choice) as receipt:
        pass
    lab.kernels[receipt["kernel"]] = lambda *args: lab.out.fill(np.nan)
    row = exercise(lab)
    assert not row["eligible"] and row["rejection"] == "kernel_numerics"
    assert lab.replays == 2 and not lab.active and not lab.pool.any()
    assert row["dense_feedback"]["skipped_repetitions"] == 5
    other = dict(choice, tile=32)
    assert (
        decide(
            [row],
            [choice, other],
            dict(trigger=True, hypothesis="prefill"),
            describe(req),
        )
        == other
    )


def test_pairs():
    data = dict(
        candidate_hash="a" * 64,
        baseline_hash="b" * 64,
        workload_hash="c" * 64,
        fusion=True,
        operators=dict(chain_us=[20, 10]),
        kernel=dict(useful_bytes=[4, 4], transferred_bytes=[8, 5]),
        model=dict(communication_wait_us=[3, 1]),
        engine=dict(cache_hits=[0, 4], cache_lookups=[5, 5]),
    )
    p = dict(
        profile_summary=dict(dense_v1=data),
        executed_artifact_hash="a" * 64,
        workload_hash="c" * 64,
    )
    x, _ = device_pairs(p)
    assert (
        x["operators"]["fusion_speedup"] == 2
        and x["kernel"]["memory_efficiency"]["candidate"] == 0.8
    )
    assert x["engine"]["cache_hit_rate"]["baseline"] == 0
    data["engine"]["cache_hits"] = [10, 10]
    with pytest.raises(ValueError):
        device_pairs(p)
    data["candidate_hash"] = "d" * 64
    with pytest.raises(ValueError):
        device_pairs(p)

from test_kernel_rsi_v110 import store as store
from app.services.kernel_rsi import execute_action

def test_feedback_scope(store):
    db,p,h=store
    eid=execute_action(db,dict(action='create',project_id=p,hardware_id=h,kernel_key='add',reference_hash='a'*64,test_manifest_hash='b'*64,workload_hash='c'*64))['episode_id']
    args=dict(project_id=p,episode_id=eid)
    tid=execute_action(db,dict(**args,action="propose",source_hash="d"*64,level="L1",direction="tile",hypothesis="reuse"))["trial_id"]
    execute_action(db,dict(**args,action="evaluate",trial_id=tid))
    db.flush()
    data=execute_action(db,dict(**args,action="feedback"))
    assert data[0]["feedback"]["next_action"]=="collect_compile_kernel"
    assert not execute_action(db,dict(project_id=p+1,action="feedback"))
    with pytest.raises(ValueError):execute_action(db,dict(**args,action="feedback"),project_scope=p+1)
