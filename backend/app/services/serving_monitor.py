"""Project-owned observation settings. Network access belongs exclusively to a collector."""

import json, math, time
from urllib.parse import urlsplit
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ..models import ServingMonitor as Monitor, Project
from .execution_atoms import positive_id, dump, digest
from .runtime_trace import check_slo
from .profiler import normalize_profiler_payload, attribute_profile


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)
    engine: str = Field(pattern="^(vllm|sglang)$")
    model: str = Field(min_length=1, max_length=256)
    api: str
    metrics: str = ""
    server: str = ""
    interval: int = Field(ge=5, le=900, default=60)
    slo: dict
    enabled: bool = True

    @model_validator(mode="after")
    def validate_config(self):
        check_slo(self.slo)
        for url in [self.api] + [v for v in (self.metrics, self.server) if v]:
            u = urlsplit(url)
            if (
                len(url) > 512
                or u.scheme not in ("http", "https")
                or not u.hostname
                or u.username is not None
                or u.query
                or u.fragment
                or u.port == 0
                or "\\" in url
                or any(ord(c) <= 32 for c in url)
            ):
                raise ValueError("地址仅允许 HTTP(S)，不能包含凭据、查询或片段")
        return self


def action(db, pid, args, read_only):
    if not db.get(Project, pid):
        raise ValueError("unknown project")
    q = db.query(Monitor).filter_by(project_id=pid)
    op = args["action"]
    if op == "monitor_list":
        return [
            dict(
                id=r.id,
                revision=digest(r.config),
                config=json.loads(r.config),
                history=json.loads(r.history),
                now=time.time(),
            )
            for r in q.order_by(Monitor.id).limit(32)
        ]
    if read_only or op not in ("monitor_save", "monitor_delete"):
        raise ValueError("operator required")
    row = None
    if args.get("id") is not None:
        row = q.filter_by(id=positive_id(args["id"], "id")).one_or_none()
        if not row or args.get("revision") != digest(row.config):
            raise ValueError("配置已更新，请刷新")
    if op == "monitor_delete":
        if not row:
            raise ValueError("unknown service")
        db.delete(row)
        return {"deleted": True}
    c = Config.model_validate(args["config"])
    if not row:
        if q.count() >= 32:
            raise ValueError("project monitor limit")
        row = Monitor(project_id=pid)
        db.add(row)
    elif Config.model_validate_json(row.config).model_dump(
        exclude={"enabled"}
    ) != c.model_dump(exclude={"enabled"}):
        row.history = "[]"
    row.config = dump(c.model_dump())
    row.name = c.name
    row.due = 0 if c.enabled else 1e20
    db.flush()
    return {"id": row.id}


def trace_summary(doc):
    rows = []
    for e in doc["traceEvents"]:
        if e.get("ph") != "X" or str(e.get("cat", "")).lower() not in {
            "kernel",
            "gpu_kernel",
            "cuda_kernel",
            "npu_kernel",
            "gpu_memcpy",
            "gpu_memset",
        }:
            continue
        dur = e.get("dur")
        if (
            type(dur) not in (int, float)
            or not math.isfinite(dur)
            or not 0 < dur < 1e12
        ):
            continue
        rows.append(dict(kernel=str(e["name"])[:160], duration_us=dur))
    if not rows:
        raise ValueError("无可识别的设备事件")
    profile = normalize_profiler_payload("chrome", rows)
    top = profile["normalized"]["kernel_summary"][:5]
    return dict(
        events=len(rows),
        top=top,
        total_us=sum(r["duration_us"] for r in rows),
        attribution=attribute_profile(profile)["primary_bottleneck"],
    )


def advise(c, row):
    v = c.engine == "vllm"
    batch = "--max-num-seqs" if v else "--max-running-requests"
    chunk = "--max-num-batched-tokens" if v else "--chunked-prefill-size"
    mem = "--gpu-memory-utilization" if v else "--mem-fraction-static"
    out = []
    g = row.get("gauges", {})
    if g.get("queue", 0) > 0 and g.get("kv", 0) >= 0.9:
        out.append(
            f"排队伴随缓存高水位。先核对显存余量与抢占次数，评估增加副本或降低 {batch}，有安全余量时再试调 {mem}。"
        )
    p = row.get("probe")
    if p and p["trigger"]:
        out.append(
            dict(
                ttft_ms=f"首 Token 超标。检查排队和长提示占比，已有分块预填充时对照测试 {chunk} 当前值及上下相邻档。",
                tpot_ms=f"Token 间隔超标。试降 {batch} 一档，比较吞吐损失和尾延迟；检查长 Prefill 对 Decode 的干扰。",
                e2e_ms=f"端到端超标。按输出长度分组；若持续排队且显存充足，试增 {batch} 或扩副本。",
            )[p["metric"]]
        )
        for side, label, metrics, experiment in [
            (
                "input",
                "输入",
                ("ttft_ms", "e2e_ms"),
                f"分开回放长短提示，比较 {chunk} 不同档位的首 Token 延迟",
            ),
            (
                "output",
                "输出",
                ("tpot_ms", "e2e_ms"),
                "按实际生成长度分层，比较长输出并发下的 KV 占用和 Token 间隔",
            ),
        ]:
            d = row.get("lengths", {}).get(side, {})
            if d.get("status") != "ok" or d["count"] < 32 or p["metric"] not in metrics:
                continue
            median = d["quantiles"]["50"][1]
            tail = d["quantiles"]["95"][0]
            if median is not None and tail >= 4 * max(1, median):
                out.append(
                    f"{label}长度分化明显，P50 不超过 {median} Token，P95 至少 {tail} Token。建议{experiment}。需逐请求数据验证关联。"
                )
    elif p:
        out.append(
            "P95 区间跨越目标，需细化桶边界。"
            if any(p["p95_upper_ms"][k] > c.slo[k] for k in c.slo)
            else "本窗口未发现延迟超标，保留当前配置。"
        )
    t = row.get("trace")
    if t and t["top"]:
        k = t["top"][0]
        out.append(
            f"Trace 热点 {k['name']} 占设备事件累计时长 {k['duration_us'] / t['total_us']:.1%}。"
            + (
                "检查 TP 规模、跨卡拓扑与通信重叠。"
                if any(
                    a in k["name"].lower()
                    for a in ("allreduce", "nccl", "hccl", "alltoall")
                )
                else "按输入形状复测该算子，核对硬件计数器。"
            )
        )
    return out
