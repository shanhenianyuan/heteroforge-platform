from __future__ import annotations
import json
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(__file__).resolve().parent / "knowledge" / "vendor_catalog.json"
ALIASES = {
    "nvidia": {"nvidia", "英伟达", "cuda", "nvidia gpu"},
    "muxi": {"muxi", "metax", "沐曦", "曦云", "mxmaca", "mxc500", "mxc600"},
    "ascend": {"ascend", "huawei", "华为", "昇腾", "cann", "torch_npu"},
}


def load_catalog() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def normalize_vendor(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().lower()
    for vendor, aliases in ALIASES.items():
        if text in aliases or any(alias in text for alias in aliases):
            return vendor
    return None


def get_vendor_profile(vendor: str) -> dict[str, Any] | None:
    catalog = load_catalog()
    key = normalize_vendor(vendor)
    if not key:
        return None
    return {"vendor_id": key, **catalog["vendors"][key], "catalog_version": catalog["catalog_version"], "evidence_policy": catalog["evidence_policy"]}


def search_vendor_knowledge(vendor: str | None = None, query: str = "", limit: int = 12) -> dict[str, Any]:
    catalog = load_catalog()
    keys = [normalize_vendor(vendor)] if vendor else list(catalog["vendors"].keys())
    keys = [key for key in keys if key]
    terms = [t for t in query.lower().replace("/", " ").replace("-", " ").split() if len(t) > 1]
    matches = []
    for key in keys:
        profile = catalog["vendors"][key]
        for item in profile["software_stack"]:
            haystack = " ".join([item["id"], item["name"], item["layer"], item["maturity"], item["usage"]]).lower()
            score = sum(1 for term in terms if term in haystack)
            if not terms or score:
                matches.append({"vendor_id": key, "vendor": profile["display_name"], "score": score, **item})
    matches.sort(key=lambda x: (-x["score"], x["vendor_id"], x["layer"], x["name"]))
    return {
        "catalog_version": catalog["catalog_version"],
        "evidence_policy": catalog["evidence_policy"],
        "query": query,
        "matches": matches[:max(1, min(limit, 30))],
        "vendor_rules": {key: catalog["vendors"][key]["agent_rules"] for key in keys},
    }
