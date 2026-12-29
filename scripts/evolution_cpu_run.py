"""Independent, ephemeral end-to-end CPU validation. No configured service DB or keys used."""

import base64
import os
from pathlib import Path
import tempfile
import json


def check_governance(db, root, pid, spec, archived, replay=None):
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
    if spec.get("plugins"):
        exported = ae.action(db, dict(action="plugin_derive", digest=key), scope=pid, read_only=True)
        if exported["assets"] != trusted["implementation"]["evolution"]["runtime"]["plugins"]:
            raise RuntimeError("plugin export changed")
        from app.services.inference_plugins import register

        deps = []
        for entry in exported["assets"]:
            m = entry["manifest"]
            effect = m["effect"]
            if effect["kind"] == "kernel":
                effect = {**effect, "knowledge": key}
            item = register(db, pid, {**m, "version": "1.0.1", "effect": effect, "depends": deps})
            deps = [item["digest"]]
        locked = {**spec, "plugins": deps, "experiment": "reuse-approved-implementation", "max_rounds": 1}
        pinned_run = ae.create(db, locked)
        selected = ae.advance(db, pid, pinned_run["run_id"], 0)
        if (
            len(selected) != 1
            or selected[0]["source_hash"]
            != trusted["implementation"]["evolution"]["implementation"]["source_hash"]
        ):
            raise RuntimeError("approved kernel reuse failed")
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
    if replay:
        from app.adapters.live_experiment import release, Canary, evaluate_shadow
        from app.services.runtime_trace import summarize, describe
        from app.adapters.resident_lab import ResidentCPU

        rel = release(db, pid, key)
        c = rel["contract"]
        cfg = c["evolution"]["runtime"]
        model, requests = replay
        holdout = [{**r, "prompt": r["prompt"] + [(i + 7) % 32]} for i, r in enumerate(requests)]
        replica = ResidentCPU(root / "replica", holdout, model.coef_.T, model.intercept_, 16)
        choice = dict(recipe=cfg, tile=c["execution_config"]["tile"])
        with replica.trial(choice) as change:
            if (
                change["binary"] != rel["binary"]
                or change["kernel"] != c["evolution"]["implementation"]["source_hash"]
            ):
                raise ValueError("replica build differs")
            raw = {"baseline": [], "candidate": []}
            for i in range(5):
                for side in list(raw)[:: 1 if i % 2 else -1]:
                    raw[side].append(replica.run(None if side == "baseline" else choice))
            stats = summarize(raw, dict(trace=describe(holdout), slo=cfg["slo"], repetitions=5))
            ticket = evaluate_shadow(rel, stats, digest(raw))

            def check():
                return active(db, pid, key)["fence"] == rel["fence"]

            canary = Canary(rel, None, choice, check)
            if not canary.observe(ticket, lambda *_: True):
                raise ValueError("failed holdout")
            bucket = next(i for i in range(1024) if canary.select(i) is choice)
            if replica.run(canary.select(bucket))[0]["output_hash"] != raw["baseline"][0][0]["output_hash"]:
                raise ValueError("canary drift")
    tec.rollback(signed("administrator", "rollback", evolution=eid))
    confirm()
    unavailable()
    if replay and canary.select(bucket) is not None:
        raise ValueError("revoked release served traffic")
    if spec.get("plugins"):
        try:
            ae.plan(db, locked)
        except ValueError as exc:
            if "TEC has not confirmed" not in str(exc):
                raise
        else:
            raise RuntimeError("revoked pinned kernel accepted")
    if transfer and ae.plan(db, new)["transfer_seed"] is not None:
        raise RuntimeError("rolled back transfer selected")
    return dict(
        actors="ephemeral protocol test identities",
        state=tec.snapshot()["evolutions"][0]["state"],
        verified_parent=parent,
        transfer=transfer,
        **(
            {"reused_kernel": selected[0]["source_hash"], "revoked_kernel_rejected": True}
            if spec.get("plugins")
            else {}
        ),
        **(
            {"shadow": ticket, "canary_rollback": True, "shadow_raw": raw, "shadow_trace": describe(holdout)}
            if replay
            else {}
        ),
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


def experiment(
    root, export=None, runtime=False, request_path=None, plugins=False, dual=False, ranks=1, budget=False, hub=False, synthesis=False
):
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
        if hub:
            from app.agent_kernel import resource_hub as rh
            from app.resource_worker import Binding, Verifier
            from app.adapters.resident_lab import ResidentCPU

            run = ae.create(s, spec)
            rid = run["run_id"]
            project = spec["project_id"]
            view = rh.action(
                s,
                project,
                dict(
                    action="hub_create",
                    limits=dict(
                        runs=[rid],
                        tokens=0,
                        gpu_ms=0,
                        wall_seconds=240,
                        parallel_agents=4,
                        parallel_verifiers=1,
                        trial_seconds=45,
                    ),
                ),
            )
            hid = view["hub_id"]
            if synthesis:
                preview=rh.action(s,project,dict(action="hub_synthesis",run_id=rid))
                rh.action(s,project,dict(action="hub_build",hub_id=hid,run_id=rid,plan=preview["plan"],request="build"))
            else:
                rh.action(
                    s,
                    project,
                    dict(
                        action="hub_explore",
                        hub_id=hid,
                        exploration=dict(
                            run_id=rid,
                            request="first",
                            strategies=["latency", "throughput", "cache", "priority"],
                        ),
                    ),
                )
            s.commit()
            binding = Binding(
                rid,
                artifacts["model_artifact_hash"],
                spec["hardware_id"],
                requests,
                "cpu-linear",
                "1",
                lambda: ResidentCPU(
                    root / "hub", requests, model.coef_.T, model.intercept_, 16
                ),
                lambda lab: lab.reset(),
                frozenset(k for k, _ in rh.options(run["plan"])),
            )
            worker = Verifier(
                db.SessionLocal, project, hid, ["cpu:reference"], [binding]
            )
            try:
                while worker.step():
                    pass
                s.expire_all()
                view = rh.action(s, project, dict(action="hub_status", hub_id=hid))
                if synthesis: view["assembly_plan"]=preview
                trials = list(view["jobs"].values())
                assert len(trials) == 4 and all(
                    x["state"] in {"verified", "rejected"} for x in trials
                )
                assert sum(x["warm"] for x in trials) == 3 and view["gpu_ms"] == 0
                view["measurements"] = {
                    k: rh.action(
                        s, project, dict(action="hub_report", hub_id=hid, ticket=k)
                    )
                    for k in view["jobs"]
                }
                eligible = [
                    (v["ratio"], k)
                    for k, v in view["jobs"].items()
                    if v["state"] == "verified"
                ]
                if eligible:
                    winner = min(eligible)[1]
                    confirmed = rh.action(
                        s, project, dict(action="hub_select", hub_id=hid, ticket=winner)
                    )
                    head = confirmed["result"]
                    frozen = rh.action(
                        s,
                        project,
                        dict(action="hub_cold", hub_id=hid, head=head, spec=spec),
                    )
                    restored = rh.action(
                        s, project, dict(action="hub_rollback", hub_id=hid, head=head)
                    )
                    s.commit()
                    view["audit"] = dict(
                        selected=head,
                        cold_run=frozen["result"],
                        rollback=restored["result"],
                    )
                return view
            finally:
                worker.close()
        hot = None
        if dual:
            from app.adapters.resident_lab import ResidentCPU
            from app.services.dual_engine import sweep, freeze

            from app.adapters.rank_runtime import ReplicaLab

            lab = ReplicaLab(root / "lab", requests, model.coef_.T, model.intercept_, 16, world=ranks)
            space = ae.plan(s, spec)["runtime_space"]
            options = [
                dict(recipe=r, tile=t) for t in [16, 32, 64] for r in space["choices"] if r["batch"] > 1
            ]
            try:
                hot = sweep(lab, requests, dict(ttft_ms=5, tpot_ms=40, e2e_ms=250), options)
            finally:
                lab.close()
            spec = freeze(s, spec, hot)
        elif plugins:
            from app.services.inference_plugins import register

            effects = [
                dict(kind="hardware", backend="cpu"),
                dict(kind="algorithm", algorithms=["matmul_direct_exact", "matmul_splitk_exact"]),
                dict(kind="kernel", backend="native", tiles=[16, 32, 64]),
                dict(kind="memory", components=["prefix"]),
                dict(
                    kind="scheduler", policy="fcfs", prefill="chunked", decode="dynamic_batch", max_batch=32
                ),
                dict(kind="graph", mode="eager"),
            ]
            deps = []
            for effect in effects:
                item = register(
                    s,
                    pid,
                    dict(
                        api="heteroforge.inference/v1",
                        name="replay." + effect["kind"],
                        version="1.0.0",
                        scope=dict(
                            atoms=[unit["model_atom"]],
                            dtypes=["fp32"],
                            vendors=[CPU_VENDOR],
                            engine="cpu-linear",
                            versions=">=1,<2",
                        ),
                        effect=effect,
                        depends=deps,
                        conflicts=[],
                        tests=dict(max_abs=0.001, max_kl=0.00001, max_accuracy_drop=0, min_samples=320),
                        baseline=dict(
                            reference=ref,
                            engine_config=digest(ENGINE),
                            metric="requests_per_second",
                            min_speedup=1,
                        ),
                        rollback="restore_baseline",
                    ),
                )
                deps = [item["digest"]]
            spec["plugins"] = deps
            spec["round_size"] = 3
        if budget:
            from app.budget_worker import step as allocate

            spec.update(round_size=1, max_rounds=2)
            cfg = dict(name="CPU-replay", credits=3, opportunities=[])
            for kind, component, share, speedup, cost in (
                ("scheduler", "dynamic_batch", 0.58, 1.8, 2),
                ("kernel", "single", 0.04, 5.0, 1),
                ("memory", "prefix", 0.35, 2.0, 1),
            ):
                opportunity = {
                    **spec,
                    "experiment": kind,
                    "runtime": {**spec["runtime"], "require": [component]},
                }
                rid = ae.create(s, opportunity)["run_id"]
                cfg["opportunities"].append(
                    dict(
                        run_id=rid,
                        kind=kind,
                        group="same-trace",
                        critical_share=share,
                        local_speedup=speedup,
                        confidence=0.8,
                        cost=cost,
                    )
                )
            preview = ae.action(s, dict(project_id=pid, action="budget_preview", config=cfg))
            state = ae.action(
                s, dict(project_id=pid, action="budget_create", identity=preview["identity"], config=cfg)
            )
            s.commit()
            updates = []
            for _ in range(20):
                u = allocate(pid, state["budget_id"], state["identity"])
                updates.append(u)
                if u["action"] == "queued":
                    updates.append(execute(u["job"]))
                if u["action"] == "stopped":
                    break
            else:
                raise RuntimeError("budget did not stop")
            s.expire_all()
            status = ae.action(s, dict(project_id=pid, action="budget_status", budget_id=state["budget_id"]))
            runs = [ae.inspect_run(s, pid, x["run_id"]) for x in status["options"]]
            if not any(x["measurements"] for x in runs):
                raise RuntimeError(str(updates))
            if export:
                export.mkdir(parents=True, exist_ok=False)
                (export / "worker.pub").write_text(
                    os.environ["HETEROFORGE_WORKER_ATTESTATION_PUBLIC_KEY_B64"]
                )
                for r in runs:
                    for point in r["measurements"]:
                        job = s.get(models.HardwareExecutionJob, point["job_id"])
                        (export / f"{job.id}.result.json").write_text(job.result_json)
                        (export / f"{job.id}.request.json").write_text(job.request_json)
            return dict(
                description="CPU replay; shares, confidence, speedups and costs are explicit planning hypotheses",
                preview=preview,
                updates=updates,
                status=status,
                measurements=[p for r in runs for p in r["measurements"]],
            )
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
        governance = (
            check_governance(s, root, pid, spec, archived[0], (model, requests) if dual else None)
            if archived
            else None
        )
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
                    *(["plugins.json"] if plugins else []),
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
            **({"lab": hot} if hot else {}),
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
        parser.add_argument("--ranks", type=int, choices=range(1, 9), default=1)
        parser.add_argument("--synthesis",action="store_true")
        parser.add_argument("--hub",action="store_true")
        parser.add_argument("--budget", action="store_true")
        parser.add_argument("--dual", action="store_true")
        parser.add_argument("--plugins", action="store_true")
        parser.add_argument("--runtime", action="store_true")
        parser.add_argument("--requests", type=Path)
        args = parser.parse_args()
        args.hub=args.hub or args.synthesis
        if args.hub and (args.plugins or args.dual or args.budget or args.ranks!=1):
            parser.error("hub replay requires its own single resident CPU engine")
        if args.budget and (args.plugins or args.dual):
            parser.error("budget is a separate experiment")
        args.runtime = args.runtime or args.budget or args.hub
        args.plugins = args.plugins or args.dual
        if args.requests and not (args.runtime or args.plugins):
            parser.error("--requests requires --runtime")
        export = args.export
        report = json.dumps(
            experiment(
                root,
                export,
                args.runtime or args.plugins,
                args.requests,
                args.plugins,
                args.dual,
                args.ranks,
                args.budget,
                args.hub,args.synthesis,
            ),
            ensure_ascii=False,
            indent=2,
        )
        if export:
            (export / "experiment.json").write_text(report)
        print(report)
