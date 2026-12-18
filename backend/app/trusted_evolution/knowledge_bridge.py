"""Run inside protected control network. Accept already signed events only."""

import sys, json, os
from ..db import SessionLocal
from ..services.evolution_governance import bridge
from .controller import Controller

if __name__ == "__main__":
    with open(os.environ["HETEROFORGE_TEC_TRUST_FILE"]) as f:
        controller = Controller(os.environ["HETEROFORGE_TEC_DB"], json.load(f))
    body = json.load(sys.stdin)
    with SessionLocal() as db:
        print(
            json.dumps(
                {"result": bridge(db, controller, body["project_id"], body["digest"], body["envelope"])}
            )
        )
