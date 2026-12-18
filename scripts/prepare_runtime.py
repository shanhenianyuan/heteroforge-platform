"""Prepare trace-bound, hash-addressed experiment files without launching a job."""

import argparse
import json
import os
from pathlib import Path
from app.agent_kernel.implementation import sha
from app.services.execution_atoms import dump, positive_id
from app.services.semantic_graph import onnx_document, extract
from app.services.runtime_trace import describe, check_slo
from app.services.algorithm_atoms import _policy


def prepare(args):
    pid = positive_id(args.project, "project_id")
    hid = positive_id(args.hardware, "hardware_id")
    model = args.model.read_bytes()
    graph = onnx_document(model)
    if getattr(args, "decode_contracts", None):
        contracts = json.loads(args.decode_contracts.read_bytes())
        if not isinstance(contracts, dict) or not set(contracts) <= {n["id"] for n in graph["nodes"]}:
            raise ValueError("unknown decode contract node")
        graph["decode_contracts"] = contracts
    units = extract(graph)["units"]
    if not units:
        raise ValueError("model has no supported static unit")
    if args.unit == "auto" and len(units) != 1:
        raise ValueError("select --unit from " + str([(u["unit_id"], u["nodes"]) for u in units]))
    chosen = units[0] if args.unit == "auto" else next((u for u in units if u["unit_id"] == args.unit), None)
    if not chosen:
        raise ValueError("unknown graph unit")
    policy = json.loads(args.policy.read_bytes())
    quality = _policy(policy["quality_policy"], "approximate_allowed")
    dataset = args.dataset.read_bytes()
    replay = describe(json.loads(dataset)["requests"])
    if args.cpu_inputs:
        if any([args.reference, args.engine_config, args.probes]) or args.generator != "native":
            raise ValueError("CPU inputs require built-in baseline and native generator")
        from app.adapters.cpu_measure import REFERENCE, REPLAY_ENGINE, REPLAY_PROBES

        reference, engine, probes = REFERENCE, dump(REPLAY_ENGINE).encode(), dump(REPLAY_PROBES).encode()
        folder = args.cpu_inputs / str(pid)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if folder.is_symlink():
            raise ValueError("invalid input directory")
        for data in (model, dataset, reference):
            if len(data) > 32 * 1024**2:
                raise ValueError("CPU input too large")
            dest = folder / sha(data)
            if dest.is_symlink():
                raise ValueError("invalid input file")
            try:
                with os.fdopen(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as f:
                    f.write(data)
            except FileExistsError:
                if dest.read_bytes() != data:
                    raise ValueError("existing input changed")
    else:
        if not all([args.reference, args.engine_config, args.probes]):
            raise ValueError("supply baseline, config and probes or --cpu-inputs")
        reference, engine, probes = [
            f.read_bytes() for f in (args.reference, args.engine_config, args.probes)
        ]
    artifacts = dict(
        model_artifact_hash=sha(model),
        dataset_hash=sha(dataset),
        baseline_implementation_hash=sha(reference),
        engine_config_hash=sha(engine),
        operator_manifest_hash=sha(probes),
        artifact_refs=dict(
            source_model_artifact_id=sha(model),
            evaluation_dataset_artifact_id=sha(dataset),
            reference_artifact_id=sha(reference),
        ),
    )
    options = dict(
        artifacts=artifacts,
        quality_policy=quality,
        numeric_mode=args.numeric_mode,
        generator=args.generator,
        runtime=dict(engine=args.engine, require=args.require, trace=replay, slo=check_slo(policy["slo"])),
        transfer_seed="auto",
        round_size=args.round_size,
        max_rounds=args.rounds,
    )
    spec = dict(options, hardware_id=hid, graph_document=graph, unit_id=chosen["unit_id"])
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in [
        ("graph", graph),
        ("options", options),
        ("plan", dict(action="plan", project_id=pid, spec=spec)),
        ("create", dict(action="create", project_id=pid, spec=spec)),
    ]:
        (args.out / (name + ".json")).write_text(dump(data), encoding="utf8")
    return args.out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("project", "hardware"):
        p.add_argument("--" + field, type=int, required=True)
    for field in ("model", "dataset", "policy", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    for field in ("cpu-inputs", "reference", "engine-config", "probes"):
        p.add_argument("--" + field, type=Path)
    p.add_argument("--generator", choices=["native", "model"], default="native")
    p.add_argument(
        "--numeric-mode",
        choices=["bitwise", "numerical_equivalent", "approximate_allowed"],
        default="numerical_equivalent",
    )
    p.add_argument("--engine", default="auto")
    p.add_argument("--decode-contracts", type=Path)
    p.add_argument("--unit", default="auto")
    p.add_argument("--require", action="append", default=[])
    p.add_argument("--rounds", type=int, choices=range(1, 17), default=2)
    p.add_argument("--round-size", type=int, choices=range(1, 13), default=4)
    print(prepare(p.parse_args()))
