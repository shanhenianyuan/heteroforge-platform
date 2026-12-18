"""Build a redacted Runtime input from a Worker-local JSON dataset."""

import argparse
import json
from pathlib import Path
from app.services.runtime_trace import describe


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--ttft-ms", type=float, required=True)
    p.add_argument("--tpot-ms", type=float, required=True)
    p.add_argument("--e2e-ms", type=float, required=True)
    a = p.parse_args()
    from app.services.runtime_trace import check_slo

    trace = describe(json.loads(a.dataset.read_bytes())["requests"])
    slo = check_slo(dict(ttft_ms=a.ttft_ms, tpot_ms=a.tpot_ms, e2e_ms=a.e2e_ms))
    print(json.dumps(dict(runtime=dict(trace=trace, slo=slo))))


if __name__ == "__main__":
    main()
