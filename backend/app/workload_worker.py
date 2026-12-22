"""Trusted local JSONL ingestion. One commit and acknowledgement per packet."""

import sys, json, time
from .db import SessionLocal
from .db_migrations import assert_current
from .services.workload import ingest, prune


def main():
    assert_current()
    cleanup = 0
    if sys.argv[1:] == ["--prune"]:
        with SessionLocal() as db:
            print(prune(db))
            db.commit()
        return
    while line := sys.stdin.buffer.readline(2097153):
        if len(line) > 2097152:
            raise ValueError("packet exceeds 2 MiB")
        try:
            data = json.loads(line)
            with SessionLocal() as db:
                result = ingest(db, data)
                if time.monotonic() >= cleanup:
                    prune(db)
                    cleanup = time.monotonic() + 60
                db.commit()
            print(json.dumps(result), flush=True)
        except Exception as exc:
            raise SystemExit("workload packet rejected: " + type(exc).__name__) from None


if __name__ == "__main__":
    main()
