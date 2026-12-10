"""Conservative cross-vendor profiler normalization.

Only converts duration fields when units are explicit in the source field name or value.
Unknown vendor metrics are retained verbatim and are not guessed.
"""
from __future__ import annotations
import math
import re
from collections import defaultdict
from statistics import mean
from typing import Any

ROW_KEYS = ("rows", "data", "events", "traceEvents", "records", "items")
KERNEL_KEYS = ("kernel", "kernel_name", "name", "event_name", "event", "op_name", "operator")
DURATION_ALIASES = ("duration", "duration_ns", "duration_us", "duration_ms", "gpu_time", "gpu_time_ns", "gpu_time_us", "gpu_time_ms", "time", "time_ns", "time_us", "time_ms", "elapsed", "elapsed_us")
METRIC_ALIASES = {
    "compute_utilization_pct": ("compute_utilization", "sm_util", "sm__throughput.avg.pct_of_peak_sustained_elapsed", "aicore_utilization", "cube_utilization"),
    "memory_utilization_pct": ("memory_utilization", "dram_util", "memory_throughput_pct"),
    "memory_bandwidth_bytes_per_sec": ("memory_bandwidth_bytes_per_sec", "dram__bytes.sum.per_second", "hbm_bandwidth_bytes_per_sec"),
    "occupancy_pct": ("occupancy", "occupancy_pct", "achieved_occupancy"),
    "power_watt": ("power_w", "power_watt", "gpu_power_w"),
}


def _rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        for key in ROW_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
        # Some exports are a single event/metric object.
        if any(k in payload for k in KERNEL_KEYS + DURATION_ALIASES):
            return [payload]
    return []


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip().replace(",", "")
    match = re.fullmatch(r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*([a-zA-Zµμ]+)?", text)
    if not match:
        return None
    try:
        result = float(match.group(1))
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _duration_us(row: dict[str, Any]) -> tuple[float | None, str | None, str | None]:
    for key, value in row.items():
        key_l = str(key).strip().lower().replace(" ", "_")
        if not any(alias == key_l for alias in DURATION_ALIASES):
            continue
        number = _numeric(value)
        if number is None:
            continue
        if key_l.endswith("_ns"):
            return number / 1000.0, str(key), "ns"
        if key_l.endswith("_us") or key_l.endswith("_µs"):
            return number, str(key), "us"
        if key_l.endswith("_ms"):
            return number * 1000.0, str(key), "ms"
        value_text = str(value).lower()
        unit_match = re.search(r"(ns|us|µs|μs|ms)\s*$", value_text)
        if unit_match:
            unit = unit_match.group(1)
            factor = 0.001 if unit == "ns" else 1000.0 if unit == "ms" else 1.0
            return number * factor, str(key), unit
        return None, str(key), "unspecified"
    return None, None, None


def normalize_profiler_payload(vendor: str, payload: Any) -> dict[str, Any]:
    rows = _rows(payload)
    numeric_fields: dict[str, list[float]] = defaultdict(list)
    kernel_acc: dict[str, dict[str, float | int]] = defaultdict(lambda: {"duration_us": 0.0, "count": 0})
    normalized_rows = []
    unit_warnings = set()
    mapped_counts: dict[str, int] = defaultdict(int)

    for row in rows:
        for key, raw in row.items():
            n = _numeric(raw)
            if n is not None:
                numeric_fields[str(key)].append(n)
        duration_us, duration_key, unit = _duration_us(row)
        if duration_key and unit == "unspecified":
            unit_warnings.add(f"字段 {duration_key} 未声明时间单位，未转换为统一时延。")
        kernel_name = next((str(row[k]) for k in row if str(k).strip().lower() in KERNEL_KEYS), None)
        item = {"kernel_name": kernel_name, "duration_us": duration_us, "duration_source_field": duration_key, "duration_source_unit": unit}
        for canonical, aliases in METRIC_ALIASES.items():
            match_key = next((k for k in row if str(k).strip().lower() in aliases), None)
            if match_key is not None:
                val = _numeric(row[match_key])
                if val is not None:
                    item[canonical] = val
                    mapped_counts[canonical] += 1
        if duration_us is not None and kernel_name:
            kernel_acc[kernel_name]["duration_us"] += duration_us
            kernel_acc[kernel_name]["count"] += 1
        if len(normalized_rows) < 2000:
            normalized_rows.append(item)

    summaries = {
        key: {"count": len(values), "mean": round(mean(values), 6), "min": round(min(values), 6), "max": round(max(values), 6)}
        for key, values in numeric_fields.items() if values
    }
    kernel_summary = sorted(
        [{"name": name, "duration_us": round(float(values["duration_us"]), 6), "event_count": int(values["count"])} for name, values in kernel_acc.items()],
        key=lambda x: x["duration_us"], reverse=True
    )[:50]
    return {
        "schema_version": "1.0",
        "vendor": vendor,
        "source": "imported_vendor_export",
        "normalized": {
            "row_count": len(rows),
            "numeric_fields": summaries,
            "kernel_summary": kernel_summary,
            "mapped_metric_counts": dict(mapped_counts),
            "rows_preview": normalized_rows,
            "truncated_preview": len(rows) > len(normalized_rows),
        },
        "unit_warnings": sorted(unit_warnings),
        "raw": payload,
        "normalization_note": "只对字段名或值明确声明单位的时长进行转换；其他厂商原始字段保留，不推测指标单位与硬件语义。"
    }


def attribute_profile(profile_summary: dict[str, Any]) -> dict[str, Any]:
    """Conservatively attribute likely bottlenecks from normalized, unit-aware metrics.

    This is a prioritization heuristic, not a proof of causality. It reports missing
    signals and avoids asserting a bottleneck when evidence is insufficient.
    """
    summary = profile_summary if isinstance(profile_summary, dict) else {}
    normalized = summary.get("normalized", summary)
    if not isinstance(normalized, dict): normalized = {}
    metrics = {}
    numeric = normalized.get("numeric_fields") if isinstance(normalized.get("numeric_fields"), dict) else {}
    for key, value in numeric.items():
        if isinstance(value, dict) and isinstance(value.get("mean"), (int, float)):
            metrics[str(key).lower()] = float(value["mean"])
        elif isinstance(value, (int, float)):
            metrics[str(key).lower()] = float(value)
    for row in normalized.get("rows_preview", []) if isinstance(normalized.get("rows_preview"), list) else []:
        if not isinstance(row, dict): continue
        for key, value in row.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool): metrics[str(key).lower()] = float(value)
    aliases = {
        "compute": ("compute_utilization_pct", "compute_utilization", "sm_util", "aicore_utilization"),
        "memory": ("memory_utilization_pct", "memory_utilization", "dram_util", "memory_throughput_pct"),
        "occupancy": ("occupancy_pct", "occupancy", "achieved_occupancy"),
        "launch": ("launch_overhead_pct", "cpu_launch_overhead_pct"),
        "bandwidth": ("memory_bandwidth_bytes_per_sec", "dram__bytes.sum.per_second", "hbm_bandwidth_bytes_per_sec"),
    }
    found = {name: next((metrics[x] for x in keys if x in metrics), None) for name, keys in aliases.items()}
    reasons = []
    if found["compute"] is not None and found["memory"] is not None and found["compute"] >= 75 and found["memory"] < 55:
        primary = "compute_bound"; confidence = 0.72; reasons.append("计算利用率高而内存利用率相对较低")
    elif found["memory"] is not None and found["memory"] >= 75 and (found["compute"] is None or found["compute"] < 70):
        primary = "memory_bound"; confidence = 0.72; reasons.append("内存利用率高，优先检查访存效率与带宽瓶颈")
    elif found["occupancy"] is not None and found["occupancy"] < 35:
        primary = "occupancy_limited"; confidence = 0.68; reasons.append("占用率偏低，检查寄存器、共享内存和线程块配置")
    elif found["launch"] is not None and found["launch"] >= 30:
        primary = "launch_bound"; confidence = 0.7; reasons.append("Launch overhead 占比较高，检查 kernel 粒度与融合机会")
    else:
        primary = "insufficient_evidence"; confidence = 0.25; reasons.append("当前指标不足以可靠判断主要瓶颈")
    followups = {
        "compute_bound": ["检查指令吞吐、数据类型和算术强度", "尝试向量化、融合或更适合目标架构的指令路径"],
        "memory_bound": ["检查访存合并、重用率、cache 命中和数据布局", "评估 tile、预取和融合，避免无效带宽占用"],
        "occupancy_limited": ["采集寄存器/共享内存/active warps 证据", "在保持正确性的前提下调整 block 与 tile 配置"],
        "launch_bound": ["检查 CPU launch gaps 与 kernel 数量", "评估融合和批处理，但需验证寄存器压力"],
        "insufficient_evidence": ["补充同一 workload 的 kernel timeline 与硬件指标", "使用一致采集配置重跑 Profile，避免跨配置比较"],
    }
    return {"schema_version": "1.0", "primary_bottleneck": primary, "confidence": confidence,
            "observed_metrics": found, "reasons": reasons, "recommended_followups": followups[primary],
            "limitations": "启发式归因仅用于排序下一步实验；不能替代硬件 counter、源码分析和可重复 benchmark。"}
