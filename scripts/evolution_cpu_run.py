"""Independent, ephemeral end-to-end CPU validation. No configured service DB or keys used."""

import base64
import os
from pathlib import Path
import tempfile
import json


def check_governance(db, root, pid, spec, archived):
    """Exercise independent protocol roles using ephemeral test identities."""
    from app.trusted_evolution.controller import Controller, canonical, digest
    from app.services.evolution_governance import REQUIRED, bridge, active, proposal
    from app.services import algorithm_evolution as ae
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import uuid, time

    asset = archived["asset"]
    key = archived["candidate"]
    actors = {
        role: Ed25519PrivateKey.generate()
        for role in ["administrator", "observer", "actuator", "proposer", *REQUIRED]
    }
    policy = {"required": REQUIRED, "max_ttl": 600, "bind_artifacts": True}
    trust = {
        a: dict(
            role="verifier" if a in REQUIRED else a,
            assets=[asset],
            key=k.public_key().public_bytes_raw().hex(),
            policy=policy,
            kinds=[a],
        )
        for a, k in actors.items()
    }

    def signed(actor, action, **kw):
        payload = dict(
            actor=actor,
            action=action,
            role=trust[actor]["role"],
            asset=asset,
            issued_at=time.time(),
            nonce=uuid.uuid4().hex,
            **kw,
        )
        return dict(payload=payload, signature=actors[actor].sign(canonical(payload)).hex())

    os.environ["HETEROFORGE_TEC_READONLY_DB"] = str(root / "tec.db")
    tec = Controller(root / "tec.db", trust)
    genesis = digest({"initial": "unoptimized"})
    tec.register(signed("administrator", "register", genesis=genesis))
    tec.observe(signed("observer", "observe", actual=genesis, fence=0))
    contract = proposal(db, pid, key, genesis, genesis, policy, 300)["contract"]
    eid = bridge(db, tec, pid, key, signed("proposer", "propose", contract=contract))

    def unavailable():
        try:
            active(db, pid, key)
        except ValueError:
            return True
        raise RuntimeError("premature knowledge release")

    unavailable()
    for kind in REQUIRED:
        proof = dict(evolution=eid, candidate=key, contract=digest(contract), kind=kind, result="pass")
        try:
            bridge(db, tec, pid, key, signed(kind, "evidence", artifact="0" * 64, **proof))
        except ValueError:
            pass
        else:
            raise RuntimeError("bad evidence accepted")
        bridge(db, tec, pid, key, signed(kind, "evidence", artifact=contract["artifacts"][kind], **proof))
    tec.reconcile()

    def confirm():
        (cmd,) = tec.snapshot()["commands"]
        unavailable()
        slot = root / "active-version"
        slot.write_text(cmd["target"])
        tec.observe(signed("observer", "observe", actual=slot.read_text(), fence=cmd["fence"]))
        tec.receipt(
            signed("actuator", "receipt", actual=cmd["target"], fence=cmd["fence"], command=cmd["id"])
        )

    confirm()
    trusted = active(db, pid, key)
    run = ae.create(db, {**spec, "trusted_seed": key, "experiment": "reuse"})
    parent = ae.advance(db, pid, run["run_id"], 0)[0]["parent"]
    if parent != digest(trusted["implementation"]):
        raise RuntimeError("trusted seed not used")
    transfer = None
    if "runtime" in spec:
        new = {
            **spec,
            "transfer_seed": "auto",
            "experiment": "transfer",
            "runtime": {**spec["runtime"], "slo": {**spec["runtime"]["slo"], "ttft_ms": 90}},
        }
        new_run = ae.create(db, new)
        if new_run["plan"]["transfer_seed"] != key:
            raise RuntimeError("active seed selection failed")
        trial = ae.advance(db, pid, new_run["run_id"], 0)[0]
        if trial["parent"] != parent or trial["runtime_hash"] == digest(
            trusted["implementation"]["evolution"]["runtime"]
        ):
            raise RuntimeError("invalid transfer lineage")
        transfer = dict(new_plan=new_run["identity"], inherited_parent=parent, pending_revalidation=True)
    tec.rollback(signed("administrator", "rollback", evolution=eid))
    confirm()
    unavailable()
    if transfer and ae.plan(db, new)["transfer_seed"] is not None:
        raise RuntimeError("rolled back transfer selected")
    return dict(
        actors="ephemeral protocol test identities",
        state=tec.snapshot()["evolutions"][0]["state"],
        verified_parent=parent,
        transfer=transfer,
        rollback_invalidated=True,
        ledger=tec.audit(),
    )


def character_data(request_path):
    """Linear causal next-symbol model. Disjoint corpus files, fixed vocab and context."""
    import numpy as np

    root = Path(__file__).resolve().parents[1]
    alphabet = " abcdefghijklmnopqrstuvwxyz.,-_/"

    def encode(path):
        text = (root / path).read_text().lower()
        return [alphabet.index(c) for c in text if c in alphabet]

    def samples(tokens, count):
        if len(tokens) < count + 4:
            raise ValueError("corpus too short")
        x = np.zeros((count, 128), dtype=np.float32)
        for i in range(count):
            for j, t in enumerate(tokens[i : i + 4]):
                x[i, 32 * j + t] = 1.0
        return x, np.asarray(tokens[4 : 4 + count])

    train, labels = samples(encode("backend/app/services/algorithm_atoms.py"), 6000)
    data = encode("backend/app/services/semantic_graph.py")
    test, truth = samples(data, 320)
    requests = (
        json.loads(request_path.read_bytes())
        if request_path
        else [
            dict(
                tenant="test-a" if i % 3 else "test-b",
                arrival_ms=(i // 8) * 0.5,
                priority=i % 3,
                prompt=data[400 + 20 * (i % 2) : 416 + 20 * (i % 2)] + data[600 + i : 605 + i],
                max_new_tokens=5 + i % 4,
            )
            for i in range(24)
        ]
    )
    return train, test, labels, truth, requests


def experiment(root, export=None, runtime=False, request_path=None):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import numpy as np
    from onnx import helper as oh, numpy_helper, TensorProto as T
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from app import db, models, db_migrations
    from app.services import hardware_jobs as jobs, algorithm_evolution as ae
    from app.services.model_intelligence import seed_model_intelligence_catalog
    from app.services.semantic_graph import onnx_document, extract
    from app.agent_kernel.implementation import CPU_VENDOR, sha
    from app.adapters.cpu_measure import ENGINE, PROBES, REFERENCE
    from app.services.execution_atoms import digest, dump

    key = Ed25519PrivateKey.generate()
    for role, raw in [
        ("PRIVATE", key.private_bytes_raw()),
        ("PUBLIC", key.public_key().public_bytes_raw()),
    ]:
        os.environ["HETEROFORGE_WORKER_ATTESTATION_" + role + "_KEY_B64"] = base64.b64encode(raw).decode()
    db_migrations.upgrade()

    def execute(jid):
        if jobs.claim_next_hardware_job() != jid:
            raise RuntimeError("unexpected queue order")
        jobs.process_hardware_job(jid)
        with db.SessionLocal() as check:
            job = check.get(models.HardwareExecutionJob, jid)
            return {"job": jid, "status": job.status, "error": job.error}

    with db.SessionLocal() as s:
        seed_model_intelligence_catalog(s)
        hw = models.Hardware(
            name="CPU", vendor=CPU_VENDOR, device_type="CPU", status="registered", is_demo=False
        )
        s.add(hw)
        s.flush()
        p = models.Project(
            name="Autoregressive replay" if runtime else "Digits classification", target_hardware_id=hw.id
        )
        s.add(p)
        s.flush()
        pid, hid = p.id, hw.id
        j = jobs.enqueue_hardware_job(
            s, project_id=pid, hardware_id=hid, operation="probe_device", request={}
        )
        jid = j.id
        s.commit()
    probe = execute(jid)
    if probe["status"] != "completed":
        raise RuntimeError(probe)
    if runtime:
        train, test, labels, truth, requests = character_data(request_path)
    else:
        x, y = load_digits(return_X_y=True)
        train, test, labels, truth = train_test_split(x / 16.0, y, test_size=320, random_state=17, stratify=y)
    model = LogisticRegression(max_iter=500).fit(train, labels)
    x0 = oh.make_tensor_value_info("pixels", T.FLOAT, [16, train.shape[1]])
    y0 = oh.make_tensor_value_info("logits", T.FLOAT, [16, len(model.classes_)])
    weights = [
        numpy_helper.from_array(np.ascontiguousarray(t, dtype=np.float32), name)
        for name, t in (("weight", model.coef_.T), ("bias", model.intercept_))
    ]
    graph = oh.make_graph(
        [
            oh.make_node("MatMul", ["pixels", "weight"], ["scores"]),
            oh.make_node("Add", ["scores", "bias"], ["logits"]),
        ],
        "next_symbol" if runtime else "digits",
        [x0],
        [y0],
        weights,
    )
    raw = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)]).SerializeToString()
    doc = onnx_document(raw)
    unit = extract(doc)["units"][0]

    def artifact(data):
        path = root / "inputs" / str(pid) / sha(data)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return sha(data)

    if runtime:
        from app.adapters.cpu_measure import REPLAY_ENGINE, REPLAY_PROBES

        ENGINE, PROBES = REPLAY_ENGINE, REPLAY_PROBES
    ref = artifact(REFERENCE)
    src = artifact(raw)
    payload = {"x": test.tolist(), "y": truth.tolist()}
    if runtime:
        payload["requests"] = requests
    dataset = artifact(dump(payload).encode())
    artifacts = dict(
        model_artifact_hash=src,
        dataset_hash=dataset,
        baseline_implementation_hash=ref,
        engine_config_hash=digest(ENGINE),
        operator_manifest_hash=digest(PROBES),
        artifact_refs=dict(
            source_model_artifact_id=src,
            evaluation_dataset_artifact_id=dataset,
            reference_artifact_id=ref,
        ),
    )
    policy = dict(
        operator=dict(max_abs=20.0, max_relative_l2=1.0, min_cases=320),
        system=dict(min_cases=40, max_failure_rate=0.0, min_slo_hit_rate=0.99),
        model=dict(
            min_samples=320,
            max_accuracy_drop=0.05,
            max_mean_kl=0.25,
            max_relative_ppl_increase=0.25,
            min_top1_agreement=0.90,
        ),
    )
    spec = dict(
        project_id=pid,
        hardware_id=hid,
        graph_document=doc,
        unit_id=unit["unit_id"],
        artifacts=artifacts,
        numeric_mode="approximate_allowed",
        quality_policy=policy,
        seed=17,
        round_size=4,
        max_rounds=2,
    )
    if runtime:
        from app.services.runtime_trace import describe

        spec["runtime"] = dict(trace=describe(requests), slo=dict(ttft_ms=120, tpot_ms=40, e2e_ms=250))
        policy["system"]["min_cases"] = min(40, len(requests) * 5)
    with db.SessionLocal() as s:
        rid = ae.create(s, spec)["run_id"]
        s.commit()
    results = []
    from app.evolution_worker import step

    with db.SessionLocal() as s:
        identity = s.get(models.AlgorithmEvolutionRun, rid).identity
    for i in range(30):
        update = step(pid, rid, identity)
        if update["action"] == "queued":
            results.append(execute(update["job"]))
        if update["action"] == "complete":
            break
    else:
        raise RuntimeError("did not finish")
    with db.SessionLocal() as s:
        state = ae.inspect_run(s, pid, rid)
        if not state["measurements"]:
            raise RuntimeError(results)
        archived = [ae.archive(s, pid, rid, p["candidate_id"]) for p in state["frontier"]]
        s.commit()
        governance = check_governance(s, root, pid, spec, archived[0]) if archived else None
        if export:
            import shutil

            export.mkdir(parents=True, exist_ok=False)
            (export / "worker.pub").write_text(os.environ["HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64"])
            for point in state["measurements"]:
                job = s.get(models.HardwareExecutionJob, point["job_id"])
                path = export / str(job.id)
                path.mkdir()
                (path / "request.json").write_text(job.request_json)
                (path / "result.json").write_text(job.result_json)
                for name in (
                    *(["runtime.json"] if runtime else []),
                    "candidate.c",
                    "timing.json",
                    "report.json",
                    "operator.json",
                    "quality.json",
                    "system.json",
                    "engine.json",
                    "probes.json",
                ):
                    shutil.copyfile(root / "artifacts" / "hardware" / str(job.id) / name, path / name)
        return dict(
            governance=governance,
            dataset=(
                "local token replay" if request_path else "controlled trace from held-out repository source"
            )
            if runtime
            else "sklearn load_digits",
            train=len(train),
            held_out=len(test),
            model="ONNX 4-symbol context / 32-symbol causal logistic model"
            if runtime
            else "ONNX LogisticRegression MatMul+Add",
            policy=policy,
            run=state,
            hardware_jobs=results,
            archives=archived,
            limitations="Ephemeral Worker keys. CPU fixed batch 16 vs naive C. No GPU or production activation.",
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        os.environ.update(
            HETEROFORGE_DATABASE_URL="sqlite:///" + str(root / "test.db"),
            HETEROFORGE_DATA_DIR=tmp,
            HETEROFORGE_CPU_INPUTS=str(root / "inputs"),
            HETEROFORGE_ENABLE_VENDOR_EXECUTION="true",
            HETEROFORGE_HARDWARE_WORKER_ENABLED="true",
            HETEROFORGE_TRUSTED_ADAPTERS="HeteroForge CPU",
            HETEROFORGE_ENV="test",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("export", type=Path, nargs="?")
        parser.add_argument("--runtime", action="store_true")
        parser.add_argument("--requests", type=Path)
        args = parser.parse_args()
        if args.requests and not args.runtime:
            parser.error("--requests requires --runtime")
        export = args.export
        report = json.dumps(
            experiment(root, export, args.runtime, args.requests), ensure_ascii=False, indent=2
        )
        if export:
            (export / "experiment.json").write_text(report)
        print(report)
