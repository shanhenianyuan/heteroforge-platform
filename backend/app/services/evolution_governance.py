"""Business-side bridge. Only externally signed TEC actors may change trust."""

import json
import os
import sqlite3
from pathlib import Path
from ..models import AlgorithmKnowledge as Knowledge
from .execution_atoms import digest
from .algorithm_evolution import manifest, _run

REQUIRED = ["implementation", "model_quality", "pareto"]


def knowledge(db, pid, key, refresh=False):
    item = db.get(Knowledge, key)
    if not item:
        raise ValueError("unknown knowledge digest")
    run = _run(db, pid, item.run_id)
    data = json.loads(item.manifest_json)
    if digest(data) != key or data["plan"] != run.identity:
        raise ValueError("knowledge integrity failure")
    if refresh and digest(manifest(db, pid, item.run_id, item.candidate_id)) != key:
        raise ValueError("frontier has changed; rearchive")
    return data


def proposal(db, pid, key, parent, genesis, policy, ttl):
    from .algorithm_atoms import _hash, _int

    data = knowledge(db, pid, key, True)
    p = data["measurement"]
    if policy.get("required") != REQUIRED:
        raise ValueError("independent implementation, model and Pareto evidence required")
    return {
        "asset": data["asset"],
        "contract": {
            "genesis": _hash(genesis, "genesis"),
            "parent": _hash(parent, "parent"),
            "candidate": key,
            "policy": digest(policy),
            "required": REQUIRED,
            "ttl": _int(ttl, 1, policy["max_ttl"], "ttl"),
            "artifacts": {
                "implementation": p["evidence"],
                "model_quality": p["report_hash"],
                "pareto": data["comparison"],
            },
        },
    }


def active(db, pid, key):
    """Re-read protected control state for each reuse, never cache an approval."""
    data = knowledge(db, pid, key)
    path = os.environ.get("HETEROFORGE_TEC_READONLY_DB")
    if not path:
        raise ValueError("no protected TEC read-only store configured")
    try:
        conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=3)
        try:
            row = conn.execute(
                """SELECT a.active,a.observed,a.pending,e.contract,a.fence
              FROM assets a JOIN evolutions e ON a.id=e.asset
              WHERE a.id=? AND e.state='TRUSTED_ACTIVE' AND a.active=?""",
                (data["asset"], key),
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        raise ValueError("trusted controller unavailable") from exc
    for current, observed, pending, contract, fence in row:
        c = json.loads(contract)
        if (
            current == observed == key
            and not pending
            and c["candidate"] == key
            and c["required"] == REQUIRED
        ):
            p = data["measurement"]
            if c.get("artifacts") == {
                "implementation": p["evidence"],
                "model_quality": p["report_hash"],
                "pareto": data["comparison"],
            }:
                return {
                    "asset": data["asset"],
                    "digest": key,
                    "fence": fence,
                    "implementation": data["implementation"],
                    "status": "trusted_knowledge",
                    "deployment_authorized": False,
                }
    raise ValueError("TEC has not confirmed this version or rollback pending")


def bridge(db, controller, pid, key, event):
    """Validate business identity before forwarding the original signed envelope."""
    p = event["payload"]
    action = p["action"]
    data = knowledge(db, pid, key, action in {"propose", "evidence"})
    if p["asset"] != data["asset"]:
        raise ValueError("asset mismatch")
    if action == "propose":
        policy = controller.trust[p["actor"]]["policy"]
        c = p["contract"]
        expected = proposal(db, pid, key, c["parent"], c["genesis"], policy, c["ttl"])
        if c != expected["contract"]:
            raise ValueError("unbound proposal")
        return controller.propose(event)
    if action == "evidence":
        if p["candidate"] != key:
            raise ValueError("evidence version mismatch")
        return controller.submit(event)
    raise ValueError("use protected TEC service for administrator, observer and actuator actions")
