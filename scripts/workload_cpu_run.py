"""Run a real instrumented lab replay in an isolated SQLite directory."""

import argparse
import os
import json
from pathlib import Path
from scripts.evolution_cpu_run import character_data


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    os.environ["HETEROFORGE_DATA_DIR"] = str(root)
    os.environ["HETEROFORGE_DATABASE_URL"] = "sqlite:///" + str(root / "heteroforge.db")
    from app import db, db_migrations, models
    from app.adapters.resident_lab import ResidentCPU
    from app.adapters.workload_collector import Collector
    from app.services.workload import streams, profile
    from sklearn.linear_model import LogisticRegression

    db_migrations.upgrade()
    with db.SessionLocal() as s:
        hw = models.Hardware(name="CPU", vendor="host", device_type="CPU", is_demo=False)
        s.add(hw)
        s.flush()
        project = models.Project(name="Workload CPU", target_hardware_id=hw.id)
        s.add(project)
        s.flush()
        pid, hid = project.id, hw.id
        s.commit()
    train, _, labels, _, requests = character_data(None)
    model = LogisticRegression(max_iter=500).fit(train, labels)
    lab = ResidentCPU(root / "lab", requests, model.coef_.T, model.intercept_, 16)
    identity = dict(
        project_id=pid,
        hardware_id=hid,
        model="char-linear",
        model_hash=lab.identity,
        engine="cpu-linear",
        version="1",
        service="character-replay",
        replica="rank0",
        origin="lab",
        slo=dict(ttft_ms=5, tpot_ms=40, e2e_ms=250),
    )
    baseline = lab.run(None)
    with Collector(db.SessionLocal, identity) as sink:
        for batch in (2, 4, 8, 16):
            candidate = dict(
                tile=16, recipe=dict(engine="cpu-linear", batch=batch, chunk=4, components=["prefix"])
            )
            with lab.trial(candidate):
                events = lab.run(candidate, collector=sink)
                if [e["output_hash"] for e in events] != [e["output_hash"] for e in baseline]:
                    raise RuntimeError("replay drift")
    if sink.dropped or sink.failed:
        raise RuntimeError("telemetry loss")
    with db.SessionLocal() as s:
        report = profile(s, pid, streams(s, pid)[0]["stream"])
    assert report["totals"]["slo"] == len(requests) * 4 * 3
    report["validation"] = dict(
        saved=sink.saved,
        requests=len(requests) * 4,
        output_matches=True,
        dropped=sink.dropped,
        failed=sink.failed,
    )
    (root / "workload.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(report["validation"], report["coverage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory.resolve())
