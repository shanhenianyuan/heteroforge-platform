"""Reproducible differential probes. Synthetic cells, no timing or model quality claims."""

import json
from pathlib import Path

import numpy as np
from app.services.recurrent_depth import evaluate

ROOT = Path(__file__).resolve().parents[1] / "examples/recurrent-depth"


def probe():
    results = {}
    for name in ("routed", "kv", "plan"):
        data = json.loads((ROOT / (name + ".json")).read_text())
        results[name] = evaluate(data)
    rng = np.random.default_rng(21)
    worst = 0.0
    count = 0
    for n in (1, 3, 9, 17):
        for h in (1, 4, 16):
            for kv in ("none", "per_depth", "shared"):
                for kind in ("fixed", "routed", "residual", "act"):
                    p = {"kind": kind}
                    values = {
                        "weights": (rng.standard_normal((2, h, h)) / h**0.5).tolist(),
                        "initial": rng.normal(0, 0.3, (n, h)).tolist(),
                        "anchor": rng.normal(0, 0.2, (n, h)).tolist(),
                    }
                    if kind == "act":
                        values["halt_probabilities"] = rng.random((6, n)).tolist()
                    if kind == "routed":
                        p["budgets"] = rng.integers(1, 7, n).tolist()
                    if kind == "residual":
                        p.update(tolerance=0.2, patience=2)
                    b = {
                        "positions": n,
                        "hidden": h,
                        "max_depth": 6,
                        "groups": [0, 1] * 3,
                        "policy": p,
                        "kv_policy": kv,
                        "kv_bytes_per_depth": 0 if kv == "none" else 8 * n * h,
                    }
                    a, c = [
                        evaluate({"block": {**b, "layout": layout}, "inputs": values})["reference"]
                        for layout in ("masked", "compact")
                    ]
                    err = float(np.max(np.abs(np.array(a["output"]) - np.array(c["output"]))))
                    if err > 2e-6 or a["depths"] != c["depths"] or a["exit_reasons"] != c["exit_reasons"]:
                        raise ValueError(f"layout discrepancy for {n}, {h}, {kv}, {kind}")
                    worst = max(worst, err)
                    count += 1
    return {
        "seed": 21,
        "numpy": np.__version__,
        "layout_pairs": count,
        "max_layout_abs": worst,
        "examples": results,
    }


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, allow_nan=False))
