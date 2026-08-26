"""Memory panel helpers. Intent router removed — OnlineLLM uses a single continuous path."""

from __future__ import annotations


def format_memory_panel(eng) -> str:
    """GDN2 + TTT plasticity + third-person session facts."""
    from online_pkg.model import _extract_structured_facts, _facts_as_lines

    mem = getattr(eng, "mem_states", {}) or {}
    mean = 0.0
    if mem:
        mean = sum(float(v.detach().float().norm()) for v in mem.values()) / len(mem)
    s_norm = float(eng.persistent_state.float().norm()) if eng.persistent_state is not None else 0.0
    n_hist = len(getattr(eng, "history", []) or [])
    n_trace = len(getattr(eng, "trace", []) or [])
    lines = _facts_as_lines(_extract_structured_facts(getattr(eng, "history", []) or []))
    fact_block = "\n".join(f"  • {x}" for x in lines) if lines else "  （暂无）"
    # last TTT event if any
    ttt_line = "  （本会话尚未触发）"
    for t in reversed(getattr(eng, "trace", []) or []):
        if t.get("event") == "ttt":
            ttt_line = f"  {t.get('content') or 'ttt'}"
            break
    return "\n".join(
        [
            "【类脑连续状态】",
            "Coconut idle 一直转 · GDN2 记 · TTT 改权重 · 可主动开口",
            "",
            "● 参数化记忆（GDN2 LiveMem）",
            f"  ||S||均值={mean:.3f}  ·  ||state||={s_norm:.3f}  ·  层数={len(getattr(eng, 'gdn_layer_ids', []))}",
            "",
            f"● 连续轨迹  points={n_trace}  ·  tick=#{getattr(eng, 'online_tick', 0)}",
            f"● 对话历史  messages={n_hist}  ·  kv_window={getattr(getattr(eng, 'cfg', None), 'kv_window', '?')}",
            "",
            "● 最近一次 In-Place TTT",
            ttt_line,
            "",
            "● 开口驱力（ICM+主动推理+Inner Thoughts）",
            (
                f"  score={getattr(eng, '_last_drive', {}).get('score', 0):.3f}  "
                f"thr={getattr(eng, '_last_drive', {}).get('threshold', 0):.3f}  "
                f"cur={getattr(eng, '_last_drive', {}).get('curiosity', 0):.3f}  "
                f"sur={getattr(eng, '_last_drive', {}).get('surprise', 0):.3f}  "
                f"xtal={getattr(eng, '_last_drive', {}).get('crystallize', 0):.3f}  "
                f"rel={getattr(eng, '_last_drive', {}).get('relevance', 0):.2f}  "
                f"urg={getattr(eng, '_last_drive', {}).get('urgency', 0):.2f}  "
                f"ref={int(getattr(eng, '_last_drive', {}).get('refractory', 0))}"
            ),
            "",
            "● 会话事实（第三人称，指用户）",
            fact_block,
        ]
    )
