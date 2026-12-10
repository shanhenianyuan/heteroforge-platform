from __future__ import annotations
import json
from .db_migrations import upgrade

if __name__ == "__main__":
    print(json.dumps(upgrade(), ensure_ascii=False))
