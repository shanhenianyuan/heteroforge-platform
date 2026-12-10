from __future__ import annotations
import hashlib
import json
import re
from .memory import estimate_tokens

IMPORTANT = re.compile(
    r"(错误|失败|通过|未通过|待验证|已验证|必须|不能|不得|版本|版本号|硬件|CUDA|MXMACA|CANN|Profiler|Kernel|SLO|质量门禁|TODO|FIXME|error|failed|success|version|benchmark|latency|throughput|unsupported|exception)",
    re.I,
)
MARKER = "\n\n[压缩后的历史工作记忆"


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？.!?\n])\s*", text or "")
    return [x.strip() for x in parts if x.strip()]


def _unique_lines(text: str) -> list[str]:
    seen = set()
    output = []
    for line in (text or "").splitlines():
        cleaned = line.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            output.append(cleaned)
    return output


def summarize_history(history: list[dict], max_chars: int = 7200) -> str:
    """Extract task goals, decisions, evidence and failures without editing source history."""
    facts = []
    seen = set()
    for item in history:
        role = item.get("role", "unknown")
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        label = {"user": "用户目标", "assistant": "Agent 结论", "tool": "工具证据"}.get(role, role)
        sentences = _sentences(content)
        if role == "user":
            chosen = sentences[:5]
        elif role == "tool":
            chosen = [x for x in sentences if IMPORTANT.search(x)][:4]
            # JSON/tool outputs may be a single long line without prose punctuation.
            if not chosen:
                chosen = [content[:1200]]
        else:
            chosen = [x for x in sentences if IMPORTANT.search(x)][:4]
            if not chosen:
                chosen = sentences[-1:]
        line = f"[{label}] " + "；".join(chosen)
        line = line[:1500]
        if line not in seen:
            seen.add(line)
            facts.append(line)
    summary = "\n".join(facts)
    if len(summary) > max_chars:
        summary = summary[: max(0, max_chars - 80)] + "\n[其余历史事实保留在原始消息和运行工具证据中，按需检索]"
    return summary


def _token_count(history: list[dict]) -> int:
    return sum(estimate_tokens(str(x.get("content") or "")) for x in history)


def _compress_long_content(item: dict, limit_chars: int) -> dict:
    content = str(item.get("content") or "")
    if len(content) <= limit_chars:
        return dict(item)
    head = int(limit_chars * 0.72)
    tail = max(120, limit_chars - head)
    compact = content[:head] + f"\n[中间内容压缩；原始工具结果保留于 Run checkpoint / tool_events]\n" + content[-tail:]
    return {**item, "content": compact}


def compress_history(history: list[dict], max_tokens: int = 14000, recent_messages: int = 8) -> tuple[list[dict], dict | None]:
    """Budgeted, evidence-aware context compaction; input history is never mutated.

    Prior summaries are carried forward rather than overwritten. The newest user and
    assistant messages are retained preferentially; oversized tool payloads are
    represented by bounded head/tail excerpts while their durable tool-event evidence
    remains available in the run checkpoint.
    """
    original_tokens = _token_count(history)
    budget = max(64, int(max_tokens))
    if original_tokens <= budget or len(history) <= 2:
        return history, None

    system = dict(history[0]) if history else {"role": "system", "content": ""}
    system_content = str(system.get("content") or "")
    existing_summary = ""
    base_system = system_content
    if MARKER in system_content:
        base_system, existing_summary = system_content.split(MARKER, 1)
        # Carry prior compacted facts forward while stripping only the metadata header.
        if existing_summary.startswith("；") and "]\n" in existing_summary:
            _, _, existing_summary = existing_summary.partition("]\n")
        existing_summary = existing_summary.strip()

    recent_count = max(2, min(int(recent_messages), max(2, len(history) - 1)))
    recent = [dict(x) for x in history[-recent_count:]]
    older = [dict(x) for x in history[1:-recent_count]]

    def compose(older_messages: list[dict], recent_messages_list: list[dict], summary_limit: int) -> tuple[list[dict], str, str]:
        current_summary = summarize_history(older_messages, max_chars=summary_limit)
        combined = "\n".join(_unique_lines(existing_summary + "\n" + current_summary))
        source_digest = hashlib.sha256(
            (json.dumps(older_messages, ensure_ascii=False, sort_keys=True, default=str) + existing_summary).encode()
        ).hexdigest()
        if combined:
            marker = MARKER + f"；source_digest_chain={source_digest}]\n" + combined
            new_system = {**system, "content": base_system + marker}
        else:
            new_system = dict(system)
        return [new_system] + recent_messages_list, combined, source_digest

    compact, summary, source_digest = compose(older, recent, min(7200, max(800, budget * 2)))
    # If still over budget, progressively move older recent turns into the summary.
    while _token_count(compact) > budget and len(recent) > 2:
        older.append(recent.pop(0))
        compact, summary, source_digest = compose(older, recent, min(7200, max(800, budget * 2)))

    # Keep message protocol intact, but bound large recent payloads by role.
    if _token_count(compact) > budget:
        for idx in range(1, len(compact)):
            role = compact[idx].get("role")
            limit = 1600 if role == "tool" else (2400 if role == "assistant" else 3600)
            compact[idx] = _compress_long_content(compact[idx], limit)
        compact, summary, source_digest = compose(older, compact[1:], min(5200, max(500, budget)))

    # Last-resort budget enforcement retains the current objective and final response.
    while _token_count(compact) > budget and len(compact) > 2:
        moved = compact.pop(1)
        older.append(moved)
        compact, summary, source_digest = compose(older, compact[1:], min(4000, max(400, budget // 2)))
    if _token_count(compact) > budget and len(compact) > 1:
        compact[-1] = _compress_long_content(compact[-1], max(160, budget * 2))

    compressed_tokens = _token_count(compact)
    meta = {
        "strategy": "adaptive_evidence_preserving_compaction",
        "summary": summary,
        "original_tokens": original_tokens,
        "compressed_tokens": compressed_tokens,
        "source_count": len(older),
        "source_digest": source_digest,
        "budget_tokens": budget,
        "budget_satisfied": compressed_tokens <= budget,
    }
    return compact, meta


def build_memory_packet(memories: list[dict], max_chars: int = 5000) -> str:
    if not memories:
        return ""
    lines = ["[RECALLED LONG-TERM / WORKING MEMORY — historical evidence, verify against current project state]"]
    for memory in memories:
        lines.append(
            f"- ({memory['memory_type']}, confidence={memory['confidence']:.2f}, score={memory['score']:.2f}, id={memory['id']}) "
            f"{memory['key']}: {memory['content'][:1000]}"
        )
    result = "\n".join(lines)
    return result[:max_chars]
