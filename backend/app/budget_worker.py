"""One operator-approved native portfolio. Never approves generated external code."""

import argparse
import json
import time
from .db import SessionLocal
from .agent_kernel.optimization_budget import load, evaluate, action
from .services.algorithm_evolution import _run


def step(pid, bid, approval):
    from .main import dispatch_model_factory_optimization_job
    from .schemas import ModelFactoryOptimizationDispatch

    with SessionLocal() as db:
        b, cfg = load(db, pid, bid)
        if b.identity != approval:
            raise ValueError("approved portfolio digest required")
        for item in cfg["opportunities"]:
            plan = json.loads(_run(db, pid, item["run_id"]).plan_json)
            if plan["generator"] != "native":
                raise ValueError("external generation requires manual review")
        state = evaluate(db, cfg, b)
        for task in state["pending"]:
            if task["status"] == "proposed":
                body = ModelFactoryOptimizationDispatch(
                    approved=True, approval_note="approved native portfolio " + approval
                )
                result = dispatch_model_factory_optimization_job(task["campaign_id"], body, db)
                return dict(action="queued", job=result["hardware_job_id"], **task)
        if state["status"] == "ready":
            next_state = action(
                db, pid, dict(action="budget_allocate", budget_id=bid, revision=b.revision, identity=approval)
            )
            db.commit()
            return dict(action="generated", wave=state["wave"], remaining=next_state["remaining"])
        return dict(action=state["status"], remaining=state["remaining"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=int, required=True)
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--approve-native-portfolio", required=True)
    p.add_argument("--seconds", type=int, default=3600)
    args = p.parse_args()
    stop = time.monotonic() + args.seconds
    while time.monotonic() < stop:
        result = step(args.project, args.budget, args.approve_native_portfolio)
        print(json.dumps(result), flush=True)
        if result["action"] == "stopped":
            break
        if result["action"] == "waiting":
            time.sleep(3)
    else:
        raise SystemExit("deadline reached; admitted work remains under Worker control")
