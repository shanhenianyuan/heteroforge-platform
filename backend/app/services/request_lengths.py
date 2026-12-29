"""Windowed marginal distributions of prompt and actual generated token counts."""

from collections import defaultdict
from math import isfinite, inf
from prometheus_client.parser import text_string_to_metric_families

NAMES = {
    "vllm": ("request_prompt_tokens", "request_generation_tokens"),
    "sglang": ("prompt_tokens_histogram", "generation_tokens_histogram"),
}


def snapshot(raw, prefix, model):
    values = defaultdict(dict)
    for family in text_string_to_metric_families(raw):
        for sample in family.samples:
            if sample.labels.get("model_name") != model:
                continue
            labels = dict(sample.labels)
            field = sample.name[len(prefix) :]
            if field == "_bucket":
                bound = float(labels.pop("le"))
                if bound != inf and (
                    not isfinite(bound)
                    or not bound.is_integer()
                    or not 0 <= bound <= 10**12
                ):
                    raise ValueError
                field = bound
            series = values[tuple(sorted(labels.items()))]
            n = sample.value
            if (
                field in series
                or not isfinite(n)
                or not 0 <= n <= 2**53
                or not n.is_integer()
            ):
                raise ValueError
            series[field] = int(n)
    return values


def distribution(a, b):
    if not a or not b:
        return {"status": "missing"}
    if a.keys() != b.keys():
        return {"status": "changed"}
    total = defaultdict(int)
    edges = None
    token_sum = 0
    complete = True
    for key, x in a.items():
        y = b[key]
        bounds = sorted(k for k in x if isinstance(k, float))
        if x.keys() != y.keys() or (edges is not None and bounds != edges):
            return {"status": "changed"}
        edges = bounds
        if len(edges) < 2 or edges[-1] != inf:
            raise ValueError
        if any(y[k] < v for k, v in x.items()):
            return {"status": "reset"}
        for frame in (x, y):
            if frame.get("_count", frame[inf]) != frame[inf] or any(
                frame[i] > frame[j] for i, j in zip(edges, edges[1:])
            ):
                raise ValueError
        prev = 0
        for k in edges:
            n = y[k] - x[k]
            if n < prev:
                raise ValueError
            total[k] += n - prev
            prev = n
        if "_sum" in x:
            token_sum += y["_sum"] - x["_sum"]
        else:
            complete = False
    count = sum(total.values())
    if not count:
        return {"status": "idle", "count": 0}
    bands = []
    quantiles = {}
    lower = seen = 0
    for k, n in sorted(total.items()):
        upper = None if k == inf else int(k)
        seen += n
        if n:
            bands.append([lower, upper, n])
            for q in (50, 95, 99):
                if seen * 100 >= count * q:
                    quantiles.setdefault(str(q), [lower, upper])
        if upper is not None:
            lower = upper + 1
    # Merge adjacent non-empty intervals for bounded history; quantiles retain original bounds.
    while len(bands) > 12:
        i = min(range(len(bands) - 1), key=lambda j: bands[j][2] + bands[j + 1][2])
        bands[i : i + 2] = [
            [bands[i][0], bands[i + 1][1], bands[i][2] + bands[i + 1][2]]
        ]
    return dict(
        status="ok",
        count=count,
        mean=round(token_sum / count, 1) if complete else None,
        bands=bands,
        quantiles=quantiles,
    )


def measure(c, previous, current, elapsed):
    result = {"seconds": round(elapsed, 1)}
    for side, name in zip(("input", "output"), NAMES[c.engine]):
        prefix = c.engine + ":" + name

        def read(raw):
            return snapshot(
                "".join(
                    line
                    for line in raw.splitlines(True)
                    if line.startswith(
                        tuple(prefix + s for s in ("_bucket{", "_sum{", "_count{"))
                    )
                ),
                prefix,
                c.model,
            )

        try:
            result[side] = distribution(read(previous), read(current))
        except (KeyError, ValueError, TypeError, OverflowError):
            result[side] = {"status": "invalid"}
    return result
