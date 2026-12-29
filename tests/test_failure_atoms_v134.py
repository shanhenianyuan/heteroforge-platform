import pytest
from test_algorithm_evolution_v117 import session as session
from test_resource_hub_v128 import start, verifier, call, jobs
from app.services.failure_atoms import (
    classify,
    ExperimentFailure,
    record,
    library,
    scope_for,
    lab_context,
    lab_result,
    hardware_result,
)
from app.models import Hardware, FailureObservation, HardwareExecutionJob
from app.agent_kernel import resource_hub as hub
from app.services.execution_atoms import digest


@pytest.mark.parametrize(
    "phase,msg,kind",
    [
        ("load", "CUDA out of memory", "oom"),
        ("compile_kernel", "unsupported instruction", "compile"),
        ("trial", "invalid decode logits", "numerical"),
        ("trial", "stale graph", "graph"),
        ("trial", "HCCL collective deadlock", "deadlock"),
        ("load", "cannot initialize", "cold_start"),
    ],
)
def test_signatures(phase, msg, kind):
    assert classify(RuntimeError(msg), phase)[0] == kind
    assert classify(TimeoutError("timeout"), "trial") is None


def test_real_worker_path(session):
    s = session
    start(s)
    jobs(s)

    def fail():
        raise ExperimentFailure(
            "oom", requested_bytes=1024, free_bytes=400, secret="sk-secret"
        )

    w = verifier(s, loader=fail)
    with pytest.raises(ExperimentFailure):
        w.step()
    s.expire_all()
    item = call_library(s)[0]
    assert item["kind"] == "oom" and item["facts"] == dict(
        requested_bytes=1024, free_bytes=400
    )
    assert item["phase"] == "load" and "sk-secret" not in str(item)
    assert not library(s, 2)


def call_library(s):
    from app.services.algorithm_evolution import action

    return action(s, dict(action="failure_atoms"), scope=1, read_only=True)


def test_retest(session):
    s = session
    start(s)
    spec = hub.plan(s, 1, 1)
    preview = lambda: call(s, "synthesis", run_id=1)
    first = preview()["choices"][0]
    choice = first["choice"]

    def observe(hid, report):
        lab_result(s, 1, hid, "a", spec, choice, report, None, "trial", False)

    bad = dict(
        eligible=False,
        metrics=dict(
            baseline=dict(request_p95_ms=10, requests_per_second=100, slo_hit_rate=1),
            candidate=dict(request_p95_ms=14, requests_per_second=80, slo_hit_rate=1),
        ),
    )
    observe(1, bad)
    observe(1, bad)
    assert library(s, 1)[0]["occurrences"] == 1
    observe(2, bad)
    assert (
        preview()["deprioritized"] == 1
        and preview()["choices"][0]["option"] != first["option"]
    )
    hw = s.get(Hardware, 1)
    hw.driver_version = "new"
    assert preview()["deprioritized"] == 0
    hw.driver_version = "Unknown"
    observe(
        3,
        dict(
            eligible=True,
            metrics=dict(
                baseline=bad["metrics"]["baseline"],
                candidate=bad["metrics"]["baseline"],
            ),
        ),
    )
    assert library(s, 1)[0]["status"] == "counterexample"
    assert preview()["choices"][0]["option"] == first["option"]


def test_cold(session):
    for i, signal in enumerate(
        [
            ("cold_start", {}, "phase"),
            ("pass", {}, "warm_pass"),
            ("pass", {}, "cold_pass"),
        ]
    ):
        record(session, 1, f"hub:{i}:t", {}, signal, digest(i), "load")
        assert library(session, 1)[0]["status"] == (
            "observed" if i < 2 else "counterexample"
        )
    row = session.query(FailureObservation).first()
    row.payload = "{}"
    session.flush()
    assert not library(session, 1)


def test_job_attempts(session):
    job = HardwareExecutionJob(
        project_id=1,
        hardware_id=1,
        operation="compile_kernel",
        request_json="{}",
        request_sha256=digest({}),
        attempts=1,
    )
    session.add(job)
    session.flush()
    for n in (1, 2):
        job.attempts = n
        hardware_result(
            session,
            job,
            error=ExperimentFailure(
                "compile", api="mma", dtype="bf16", instruction="mma.sync"
            ),
        )
    item = library(session, 1)[0]
    assert item["independent"] == 1 and item["occurrences"] == 2
    assert item["facts"]["dtype"] == "bf16"
