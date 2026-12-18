"""Run ONE operator-approved, bounded native episode. Safe to restart with same plan hash."""

import argparse
import time
import json
from .db import SessionLocal
from .services.algorithm_evolution import _run, advance, inspect_run, archive
from .schemas import ModelFactoryOptimizationDispatch
from .main import dispatch_model_factory_optimization_job


def step(pid, rid, approval):
    with SessionLocal() as db:
        row = _run(db, pid, rid)
        spec = json.loads(row.plan_json)
        if row.identity != approval or spec["generator"] != "native":
            raise ValueError(
                "exact native plan approval required; model-generated code needs separate review"
            )
        state = inspect_run(db, pid, rid)
        if any(t["status"] in ("blocked", "cancelled") for t in state["trials"]):
            raise ValueError("campaign blocked or cancelled")
        for trial in state["trials"]:
            if trial["status"] == "proposed":
                body = ModelFactoryOptimizationDispatch(
                    approved=True, approval_note="bounded native plan " + approval
                )
                result = dispatch_model_factory_optimization_job(trial["campaign_id"], body, db)
                return {"action": "queued", "job": result["hardware_job_id"]}
        if state["waiting"]:
            return {"action": "waiting"}
        if state["rounds"] < spec["max_rounds"]:
            try:
                batch = advance(db, pid, rid, state["rounds"])
            except ValueError as exc:
                if str(exc) != "sample pool exhausted":
                    raise
            else:
                db.commit()
                return {"action": "generated", "count": len(batch)}
        keys = [archive(db, pid, rid, p["candidate_id"]) for p in state["frontier"]]
        db.commit()
        return {"action": "complete", "eligible": keys, "measurements": len(state["measurements"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=int, required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--approve-native-plan", required=True)
    p.add_argument("--seconds", type=int, default=3600)
    args = p.parse_args()
    stop = time.monotonic() + args.seconds
    while time.monotonic() < stop:
        r = step(args.project, args.run, args.approve_native_plan)
        print(json.dumps(r), flush=True)
        if r["action"] == "complete":
            break
        if r["action"] == "waiting":
            time.sleep(3)
    else:
        raise SystemExit("deadline reached; already queued work remains under Worker control")
