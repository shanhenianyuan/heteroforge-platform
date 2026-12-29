"""Run one trusted collector per database. No HTTP credentials in the control plane."""

import asyncio, json, os, time, math, logging
from urllib.parse import urlsplit
import aiohttp
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy.orm.exc import StaleDataError
from .db import SessionLocal
from .services.serving_monitor import Config, Monitor, advise, dump
from .services.request_lengths import measure
from .services.dual_engine import probe, DEFAULT_METRICS


def urls(c):
    u = urlsplit(c.api)
    base = (
        c.api.rstrip("/").removesuffix("/chat/completions").removesuffix("/completions")
    )
    return dict(
        api=base + ("/models" if base.endswith("/v1") else "/v1/models"),
        metrics=c.metrics or f"{u.scheme}://{u.netloc}/metrics",
        **({"trace": c.server.rstrip("/") + "/trace"} if c.server else {}),
    )


async def fetch(pid, url, policy):
    access = policy.get(str(pid), {})
    if url not in access:
        raise ValueError("目标未授权")
    token = access[url]
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = "Bearer " + os.environ[token]
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=6),
        auto_decompress=False,
        cookie_jar=aiohttp.DummyCookieJar(),
    ) as s:
        async with s.get(url, headers=headers, allow_redirects=False) as res:
            if res.status != 200:
                raise ValueError(f"HTTP {res.status}")
            data = bytearray()
            async for chunk in res.content.iter_chunked(65536):
                data.extend(chunk)
                if len(data) > 4194304:
                    raise ValueError("响应超过 4 MiB")
            return data.decode()


def rates(c, prev, current, elapsed):
    """Keep volume observable even when the latency sample size is too small."""
    names = {
        "e2e_request_latency_seconds_count": "rps",
        "prompt_tokens_total": "input_tps",
        "generation_tokens_total": "output_tps",
    }
    if c.engine == "sglang":
        names["completion_tokens_total"] = "output_tps"

    def counters(raw):
        values = {}
        for f in text_string_to_metric_families(raw):
            for s in f.samples:
                metric = s.name.removeprefix(c.engine + ":")
                if (
                    metric in names
                    and metric != s.name
                    and s.labels.get("model_name") == c.model
                    and math.isfinite(s.value)
                    and s.value >= 0
                ):
                    values.setdefault(metric, {})[tuple(sorted(s.labels.items()))] = (
                        s.value
                    )
        return values

    a, b = counters(prev), counters(current)
    result = {}
    for metric in a.keys() & b.keys():
        if a[metric].keys() == b[metric].keys() and all(
            v >= a[metric][k] for k, v in b[metric].items()
        ):
            result[names[metric]] = (
                sum(v - a[metric][k] for k, v in b[metric].items()) / elapsed
            )
    return result


def gauges(c, raw):
    names = (
        ("num_requests_waiting", "num_requests_running", "kv_cache_usage_perc")
        if c.engine == "vllm"
        else ("num_queue_reqs", "num_running_reqs", "token_usage")
    )
    keys = {c.engine + ":" + n: k for k, n in zip(("queue", "running", "kv"), names)}
    result = {}
    for family in text_string_to_metric_families(raw):
        for s in family.samples:
            if (
                s.name in keys
                and s.labels.get("model_name") == c.model
                and math.isfinite(s.value)
                and s.value >= 0
            ):
                k = keys[s.name]
                result[k] = max(result.get(k, 0), s.value)
    return result


async def sample(c, pid, policy, last):
    endpoints = urls(c)
    results = await asyncio.gather(
        *(fetch(pid, url, policy) for url in endpoints.values()), return_exceptions=True
    )
    now = time.time()
    row = {"at": now, "errors": {}}
    baseline = None
    for kind, data in zip(endpoints, results):
        try:
            if isinstance(data, Exception):
                raise data
            if kind == "api":
                row["model_visible"] = any(
                    x["id"] == c.model for x in json.loads(data)["data"]
                )
                if not row["model_visible"]:
                    row["errors"][kind] = "模型列表无匹配项"
            elif kind == "trace":
                t = json.loads(data)
                if (
                    t["model"] != c.model
                    or t["engine"] != c.engine
                    or not 0 <= now - t["captured"] <= 900
                    or not 0 < t["total_us"] < 1e18
                    or not 1 <= len(t["top"]) <= 5
                ):
                    raise ValueError("Trace 过期或服务不匹配")
                hot = [
                    dict(name=str(x["name"])[:160], duration_us=x["duration_us"])
                    for x in t["top"]
                    if 0 < x["duration_us"] <= t["total_us"] + 1e-5
                ]
                if not hot:
                    raise ValueError("无热点")
                row["trace"] = dict(
                    top=hot, captured=t["captured"], total_us=t["total_us"]
                )
            else:
                # Do not retain unrelated process metrics or other engines.
                data = "".join(line for line in data.splitlines(keepends=True)
                               if line.startswith(c.engine + ":"))
                if not data:
                    row["errors"][kind] = "未检测到所选引擎的指标"
                    continue
                row["gauges"] = gauges(c, data)
                baseline = (now, data)
                if (
                    not last
                    or now - last[0] < 1
                    or now - last[0] > min(3600, c.interval * 4)
                ):
                    row["errors"][kind] = "已采首帧，等待下一窗口"
                else:
                    row["lengths"] = measure(c, last[1], data, now - last[0])
                    row.update(rates(c, last[1], data, now - last[0]))
                    names = {
                        k: f"{c.engine}:{v}_bucket" for k, v in DEFAULT_METRICS.items()
                    }
                    if (
                        names["tpot_ms"] not in data
                        and c.engine + ":time_per_output_token_seconds_bucket" in data
                    ):
                        names["tpot_ms"] = (
                            c.engine + ":time_per_output_token_seconds_bucket"
                        )
                    p = probe(
                        c.engine,
                        c.model,
                        last[1],
                        data,
                        c.slo,
                        now - last[0],
                        metrics=names,
                    )
                    row["probe"] = p
                    row["rps"] = p["samples"]["e2e_ms"] / p["interval_s"]
        except Exception as e:
            if kind == "metrics" and str(e).startswith("insufficient samples") and last and now-last[0] < min(3600,c.interval*3):
                baseline = last
            row["errors"][kind] = (
                str(e)[:100]
                if type(e) == ValueError
                and str(e).startswith(
                    (
                        "HTTP ",
                        "目标未授权",
                        "Trace ",
                        "insufficient samples",
                        "counter reset",
                        "metrics series",
                        "unbounded",
                    )
                )
                else "采集或解析失败，请检查地址、权限和数据格式"
            )
    row["advice"] = advise(c, row)
    return row, baseline


async def run(policy, once=False):
    previous = {}
    while True:
        with SessionLocal() as db:
            jobs = [
                (r.id, r.project_id, r.revision, r.config)
                for r in db.query(Monitor)
                .filter(Monitor.due <= time.time())
                .order_by(Monitor.due)
                .limit(32)
            ]

        async def collect(job):
            key, pid, rev, config = job
            c = Config.model_validate_json(config)
            identity = (key, pid, config)
            old = previous.pop(identity, None)
            row, base = await sample(
                c, pid, policy, old[1] if old and old[0] == rev else None
            )
            with SessionLocal() as db:
                r = db.get(Monitor, key)
                if not r or r.revision != rev or r.config != config or r.project_id != pid:
                    return
                r.history = dump(([row] + json.loads(r.history))[:30])
                r.due = time.time() + c.interval
                db.flush()
                version = r.revision
                db.commit()
                if base:
                    previous[identity] = (version, base)

        for i in range(0, len(jobs), 4):
            for result in await asyncio.gather(
                *(collect(j) for j in jobs[i : i + 4]), return_exceptions=True
            ):
                if isinstance(result, Exception) and not isinstance(
                    result, StaleDataError
                ):
                    logging.error("monitor error %s", type(result).__name__)
        previous = {k: v for k, v in previous.items() if time.time() - v[1][0] < 3600}
        if once:
            return
        await asyncio.sleep(2)


if __name__ == "__main__":
    with open(os.environ["HFORGE_SERVING_POLICY"]) as f:
        asyncio.run(run(json.load(f)))
