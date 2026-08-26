#!/usr/bin/env python3.10
"""
Gradio Online LLM demo
  - 蓝紫主题 UI
  - 下半部分：HTML + Plotly 动态 3D/2D 轨迹，可点击节点看详情
  - 永久在线 Coconut idle + 硬重置隔离会话
"""

from __future__ import annotations

import html as html_lib
import json
import os
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import gradio as gr

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from online_pkg.model import OnlineConfig, OnlineLLM
from online_pkg.router import format_memory_panel

CKPT = os.path.join(ROOT, "checkpoints", "online", "online_final.pt")
MODEL = os.path.join(ROOT, "models", "MiniCPM5-1B")

_ENGINE: Optional[OnlineLLM] = None
_BUSY = False
_BUSY_LOCK = threading.Lock()
TRACE_KEEP = 20000  # 长程连续表征回放（硬重置清空）
IDLE_INTERVAL = 1.0
_VIZ_COUNTER = 0
_LAST_VIZ_FOCUS: Optional[int] = None
# 勾选状态用全局，避免 Timer 把 Checkbox 当 input 导致勾不上
_FOLLOW = False
_ALLOW_PROACTIVE = True
# 跟随刷新时：每 N 次 idle 才重建一次 HTML（避免 iframe 狂闪）
FOLLOW_EVERY_N = 5
# 滑条上限固定足够大，避免动态缩 max 与 timer 竞态；实际可拖范围由轨迹长度钳制
FOCUS_CAP = TRACE_KEEP - 1
# 空闲巩固节奏（秒）
TTT_REHEARSE_EVERY = 20


def set_follow_flag(v: bool):
    global _FOLLOW
    _FOLLOW = bool(v)


def set_proactive_flag(v: bool):
    global _ALLOW_PROACTIVE
    _ALLOW_PROACTIVE = bool(v)


def _follow_btn_update():
    on = bool(_FOLLOW)
    return gr.update(
        value=("跟随轨迹  ·  开" if on else "跟随轨迹  ·  关"),
        variant=("primary" if on else "secondary"),
    )


def _proactive_btn_update():
    on = bool(_ALLOW_PROACTIVE)
    return gr.update(
        value=("主动开口  ·  开" if on else "主动开口  ·  关"),
        variant=("primary" if on else "secondary"),
    )


def toggle_follow():
    """Button toggle — avoids Gradio Checkbox overlay bugs."""
    global _FOLLOW
    _FOLLOW = not _FOLLOW
    return _follow_btn_update()


def toggle_proactive():
    global _ALLOW_PROACTIVE
    _ALLOW_PROACTIVE = not _ALLOW_PROACTIVE
    return _proactive_btn_update()


def slider_value(value: int):
    """Only move the thumb; maximum stays at FOCUS_CAP."""
    v = max(0, min(int(value), FOCUS_CAP))
    return gr.update(value=v)

# trajectory node colors (subtle, not neon)
C_IDLE = "#7a8ca8"
C_COCONUT = "#5b7cfa"
C_INGEST = "#34c759"
C_GEN = "#0071e3"
C_BOOT = "#aeaeb2"
C_OTHER = "#8e8e93"

THEME_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Instrument+Serif:ital@0;1&display=swap');

html { color-scheme: light only !important; }

:root, .dark, body.dark, .gradio-container.dark {
  --bg: #f5f5f7;
  --surface: #ffffff;
  --ink: #1d1d1f;
  --muted: #6e6e73;
  --line: rgba(0,0,0,0.08);
  --accent: #0071e3;
  --shadow: 0 1px 2px rgba(0,0,0,0.04), 0 12px 32px rgba(0,0,0,0.06);

  --body-background-fill: var(--bg) !important;
  --body-text-color: var(--ink) !important;
  --body-text-color-subdued: var(--muted) !important;
  --background-fill-primary: var(--bg) !important;
  --background-fill-secondary: #eef0f3 !important;
  --block-background-fill: var(--surface) !important;
  --block-border-color: var(--line) !important;
  --block-label-background-fill: transparent !important;
  --block-label-text-color: var(--muted) !important;
  --block-title-background-fill: transparent !important;
  --block-title-text-color: var(--ink) !important;
  --block-info-text-color: var(--muted) !important;
  --panel-background-fill: var(--surface) !important;
  --input-background-fill: var(--surface) !important;
  --input-background-fill-hover: #fafafa !important;
  --input-background-fill-focus: #fff !important;
  --input-border-color: var(--line) !important;
  --input-placeholder-color: #8e8e93 !important;
  --button-primary-background-fill: var(--accent) !important;
  --button-primary-background-fill-hover: #0077ed !important;
  --button-primary-text-color: #fff !important;
  --button-secondary-background-fill: rgba(0,0,0,0.04) !important;
  --button-secondary-background-fill-hover: rgba(0,0,0,0.07) !important;
  --button-secondary-text-color: var(--ink) !important;
  --button-cancel-background-fill: rgba(0,0,0,0.04) !important;
  --button-cancel-background-fill-hover: rgba(0,0,0,0.08) !important;
  --button-cancel-text-color: var(--muted) !important;
  --border-color-primary: var(--line) !important;
  --neutral-50: #f8fafc !important;
  --neutral-100: #f1f5f9 !important;
  --neutral-200: #e2e8f0 !important;
  --neutral-300: #cbd5e1 !important;
  --neutral-400: #94a3b8 !important;
  --neutral-500: #64748b !important;
  --neutral-600: #475569 !important;
  --neutral-700: #334155 !important;
  --neutral-800: #1e293b !important;
  --neutral-900: #0f172a !important;
  --checkbox-background-color: #fff !important;
  --checkbox-label-background-fill: #f5f5f7 !important;
  --error-background-fill: #fff5f5 !important;
  --table-even-background-fill: #fff !important;
  --table-odd-background-fill: #fafafa !important;
}

html, body, body.dark {
  margin: 0 !important;
  padding: 0 !important;
  min-height: 100% !important;
  background:
    radial-gradient(1100px 520px at 50% -8%, rgba(0,113,227,0.10), transparent 55%),
    radial-gradient(800px 420px at 100% 0%, rgba(52,199,89,0.05), transparent 50%),
    var(--bg) !important;
  color: var(--ink) !important;
  font-family: "DM Sans", -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", sans-serif !important;
  -webkit-font-smoothing: antialiased;
}

.gradio-container, div.gradio-container, .gradio-container.dark {
  max-width: 720px !important;
  width: 100% !important;
  margin: 0 auto !important;
  padding: 36px 20px 56px !important;
  background: transparent !important;
  box-sizing: border-box !important;
}
.main, .app, .contain { max-width: 100% !important; padding: 0 !important; margin: 0 !important; background: transparent !important; }
.gradio-container > .main > .wrap { max-width: 100% !important; padding: 0 !important; margin: 0 !important; background: transparent !important; }
footer, .show-api, .settings, button.settings, .built-with { display: none !important; }

#brand { text-align: center; margin: 4px 0 18px 0 !important; }
#brand h1 {
  font-family: "Instrument Serif", Georgia, serif !important;
  font-size: clamp(2.4rem, 6vw, 3.2rem) !important;
  font-weight: 400 !important;
  letter-spacing: -0.03em;
  margin: 0 !important;
  color: var(--ink) !important;
  line-height: 1.05 !important;
}
#brand p {
  margin: 12px auto 0 !important;
  max-width: 28rem;
  color: var(--muted) !important;
  font-size: 0.98rem !important;
  font-weight: 450 !important;
  line-height: 1.45 !important;
}

#status_pill label, #status_pill .label-wrap { display: none !important; }
#status_pill, #status_pill .block { border: none !important; box-shadow: none !important; background: transparent !important; padding: 0 !important; margin: 0 0 14px !important; }
#status_pill textarea {
  text-align: center !important;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  color: var(--muted) !important;
  font-size: 0.78rem !important;
  min-height: 24px !important;
  max-height: 28px !important;
  padding: 0 !important;
  resize: none !important;
}

#chat_panel {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 28px !important;
  box-shadow: var(--shadow) !important;
  overflow: hidden !important;
  margin-bottom: 14px !important;
}
#chat_panel label, #chat_panel .label-wrap { display: none !important; }
#chat_panel .bubble-wrap, #chat_panel .message-wrap { padding: 12px 16px !important; }

#composer {
  margin: 0 0 14px 0 !important;
  overflow: visible !important;
  min-height: 72px !important;
  height: auto !important;
  max-height: none !important;
}
#composer label, #composer .label-wrap { display: none !important; }
#composer.block, #composer {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
}
#composer .form,
#composer label.container,
#composer .input-container {
  overflow: visible !important;
  height: auto !important;
  min-height: 56px !important;
  display: block !important;
}
#composer textarea {
  display: block !important;
  visibility: visible !important;
  opacity: 1 !important;
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 24px !important;
  box-shadow: var(--shadow) !important;
  min-height: 56px !important;
  height: 56px !important;
  max-height: 140px !important;
  padding: 16px 20px !important;
  font-size: 1.02rem !important;
  color: var(--ink) !important;
  resize: vertical !important;
  box-sizing: border-box !important;
  width: 100% !important;
}

#actions { gap: 10px !important; margin-bottom: 8px !important; }
#actions button, #toggles button, #meta_row button {
  border-radius: 980px !important;
  font-weight: 560 !important;
  letter-spacing: -0.01em !important;
  min-height: 42px !important;
  transition: transform .15s ease, background .15s ease, box-shadow .15s ease !important;
}
#actions button:hover, #toggles button:hover { transform: translateY(-1px); }
button.primary, .primary {
  background: var(--accent) !important;
  color: #fff !important;
  border: none !important;
  box-shadow: 0 8px 20px rgba(0,113,227,0.22) !important;
}
button.secondary, .secondary {
  background: rgba(0,0,0,0.04) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
  box-shadow: none !important;
}
button.stop, .stop {
  background: transparent !important;
  color: var(--muted) !important;
  border: 1px solid transparent !important;
  box-shadow: none !important;
}
#toggles button { font-size: 0.88rem !important; }
#meta_row button { font-size: 0.82rem !important; min-height: 34px !important; color: var(--muted) !important; }

#lab_box {
  margin-top: 22px !important;
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 22px !important;
  box-shadow: var(--shadow) !important;
  overflow: hidden;
}
#lab_box .label-wrap span { color: var(--muted) !important; font-size: 0.86rem !important; }
#viz_html {
  background: #fafafa !important;
  border: none !important;
  border-radius: 12px !important;
  min-height: 260px !important;
}
#node_detail textarea, #sticky_panel textarea, #status_box textarea {
  background: #fafafa !important;
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
  font-size: 0.78rem !important;
  line-height: 1.4 !important;
}
#node_detail textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important;
  min-height: 110px !important;
  max-height: 150px !important;
}
#sticky_panel textarea { min-height: 110px !important; max-height: 140px !important; }
#status_box textarea { min-height: 40px !important; max-height: 52px !important; }

label, .label-wrap span { color: var(--muted) !important; font-size: 0.78rem !important; }
#lab_box .block { padding: 0 !important; margin: 0 0 8px 0 !important; }
.row, .form { gap: 10px !important; }

.progress-text, .eta-bar, .meta-text-center, .wrap.svelte-1uj8rng, .progress-text.svelte-1uj8rng {
  opacity: 0 !important; pointer-events: none !important; height: 0 !important; overflow: hidden !important;
}
.generating, .pending { outline: none !important; }

* { scrollbar-width: thin; scrollbar-color: rgba(0,0,0,0.16) transparent; }
*::-webkit-scrollbar { width: 4px; height: 4px; }
*::-webkit-scrollbar-track { background: transparent; }
*::-webkit-scrollbar-thumb { background: rgba(0,0,0,0.14); border-radius: 99px; }
"""


def pca_nd(X: np.ndarray, n: int = 3) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    X = X - X.mean(axis=0, keepdims=True)
    if X.shape[0] < 2:
        return np.zeros((X.shape[0], n))
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    k = min(n, vt.shape[0], X.shape[0])
    out = X @ vt[:k].T
    if k < n:
        out = np.concatenate([out, np.zeros((out.shape[0], n - k))], axis=1)
    return out


def load_engine(device: str = "cuda:0") -> OnlineLLM:
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    cfg = OnlineConfig(
        model_path=MODEL,
        device=device,
        kv_window=4096,
        n_latent=2,
        n_mem_prefix=4,
        use_text_index=False,
    )
    eng = OnlineLLM(cfg)
    if os.path.exists(CKPT):
        blob = torch.load(CKPT, map_location=eng.device, weights_only=False)
        if blob.get("lora_enabled") or "lora" in blob:
            eng.enable_lora(r=8, alpha=16)
        eng.gdn.load_state_dict(blob["gdn"], strict=False)
        with torch.no_grad():
            eng.latent_thought.copy_(blob["latent_thought"].to(eng.device))
            if "gdn_scale" in blob:
                eng.gdn_scale.copy_(blob["gdn_scale"].to(eng.device))
        if "lora" in blob:
            eng.backbone.load_state_dict(blob["lora"], strict=False)
        print(f"loaded ckpt {CKPT}", flush=True)
    eng.eval()
    eng.capture_weight_snapshot()
    eng.hard_reset_session(seed=0)
    _ENGINE = eng
    return eng


def set_busy(flag: bool):
    global _BUSY
    with _BUSY_LOCK:
        _BUSY = flag


def is_busy() -> bool:
    with _BUSY_LOCK:
        return _BUSY


def prune_trace(eng: OnlineLLM):
    if len(eng.trace) > TRACE_KEEP:
        eng.trace = eng.trace[-TRACE_KEEP:]


def _event_color(e: str) -> str:
    if e.startswith("idle"):
        return C_IDLE
    if e.startswith("coconut"):
        return C_COCONUT
    if e.startswith("gen_") or e == "done":
        return C_GEN
    if e == "ingest":
        return C_INGEST
    if e == "boot":
        return C_BOOT
    return C_OTHER


def _node_payload(t: dict, idx: int, xyz: np.ndarray) -> Dict[str, Any]:
    return {
        "i": idx,
        "event": t.get("event", ""),
        "content": t.get("content") or "",
        "token": t.get("token") or "",
        "tokens_in": t.get("tokens_in") or "",
        "tokens_out": t.get("tokens_out") or "",
        "state_norm": float(t.get("state_norm", 0)),
        "mem_mean_norm": float(t.get("mem_mean_norm", 0)),
        "cache_len": int(t.get("cache_len", 0)),
        "tick": int(t.get("tick", 0)),
        "preview": [round(float(x), 4) for x in (t.get("state_preview") or list(t["state"][:16]))],
        "mem_top": sorted(
            ((k, round(float(v), 4)) for k, v in (t.get("mem_norms") or {}).items()),
            key=lambda kv: -kv[1],
        )[:6],
        "x": float(xyz[idx, 0]),
        "y": float(xyz[idx, 1]),
        "z": float(xyz[idx, 2]),
    }


def format_node_detail(node: Optional[Dict[str, Any]]) -> str:
    if not node:
        return "点击 3D/2D 轨迹上的节点，或用下方滑条选择时间步，查看该步内部表征详情。"
    mem_lines = "\n".join(f"  L{k}: {v}" for k, v in node.get("mem_top") or [])
    preview = ", ".join(f"{x:.3f}" for x in (node.get("preview") or [])[:12])
    return (
        f"节点 #{node['i']}\n"
        f"事件: {node.get('event')}\n"
        f"内容: {node.get('content') or '(无额外文本)'}\n"
        f"token: {node.get('token') or '-'}\n"
        f"tokens_in: {node.get('tokens_in') or '-'}\n"
        f"tokens_out: {(node.get('tokens_out') or '-')[:160]}\n"
        f"||state|| = {node.get('state_norm'):.4f}\n"
        f"GDN2 ||S|| mean = {node.get('mem_mean_norm'):.4f}\n"
        f"KV cache ≈ {node.get('cache_len')}\n"
        f"online tick = {node.get('tick')}\n"
        f"PCA3 = ({node.get('x'):.3f}, {node.get('y'):.3f}, {node.get('z'):.3f})\n"
        f"state[0:12] = [{preview}]\n"
        f"GDN layer norms (top):\n{mem_lines or '  (empty)'}"
    )


def build_viz_html(trace: List[dict], phase: str = "", focus_idx: int = -1) -> str:
    """Self-contained HTML in iframe (Plotly 3D + norm + heatmap, clickable nodes)."""
    inner = _build_viz_inner_html(trace, phase, focus_idx)
    # iframe isolates scripts from Gradio HTML sanitization
    b64 = __import__("base64").b64encode(inner.encode("utf-8")).decode("ascii")
    return (
        f'<iframe src="data:text/html;base64,{b64}" '
        f'style="width:100%;height:640px;border:0;border-radius:14px;'
        f'background:#100826;box-shadow:0 0 0 1px rgba(140,120,255,.28);" '
        f'title="online-representation-viz"></iframe>'
    )


def _build_viz_inner_html(trace: List[dict], phase: str = "", focus_idx: int = -1) -> str:
    """Self-contained HTML: Plotly 3D + norm + heatmap, clickable node details."""
    if not trace:
        return """<!DOCTYPE html><html><body style="margin:0;background:#120826;color:#c4b5fd;font-family:sans-serif;padding:28px;">
          永久在线启动中… 轨迹点将在此动态累积。
        </body></html>"""

    trace = trace[-TRACE_KEEP:]
    states = np.stack([t["state"] for t in trace], axis=0)
    xyz = pca_nd(states, 3)
    n = len(trace)
    if focus_idx < 0 or focus_idx >= n:
        focus_idx = n - 1

    nodes = [_node_payload(t, i, xyz) for i, t in enumerate(trace)]
    colors = [_event_color(t["event"]) for t in trace]
    sizes = [9] * n
    sizes[focus_idx] = 16
    norms = [float(t["state_norm"]) for t in trace]
    mems = [float(t.get("mem_mean_norm", 0)) for t in trace]
    heat_arr = states[-min(80, n) :, :32].T
    heat = heat_arr.tolist()
    T = int(heat_arr.shape[1])
    heat_x = list(range(n - T, n))

    payload = {
        "nodes": nodes,
        "colors": colors,
        "sizes": sizes,
        "norms": norms,
        "mems": mems,
        "heat": heat,
        "heat_x": heat_x,
        "focus": focus_idx,
        "phase": phase or nodes[focus_idx]["event"],
        "xs": xyz[:, 0].tolist(),
        "ys": xyz[:, 1].tolist(),
        "zs": xyz[:, 2].tolist(),
        "ts": list(range(n)),
    }
    data_json = json.dumps(payload, ensure_ascii=False)
    phase_esc = html_lib.escape(str(phase or nodes[focus_idx]["event"]))

    return f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8"/>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  html,body {{ margin:0; background:linear-gradient(160deg,#100826 0%,#152045 100%); color:#e9e4ff;
    font-family:'Segoe UI','PingFang SC',sans-serif; }}
</style>
</head><body>
<div id="bp-viz-root" style="padding:12px 12px 8px;">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap;">
    <div style="font-size:14px;font-weight:600;color:#c4b5fd;">
      内部连续表征 · <span style="color:#93c5fd;">{phase_esc}</span>
      <span style="color:#a89cc8;font-weight:400;font-size:12px;">（点击节点查看详情 · 拖拽旋转 3D）</span>
    </div>
    <div style="font-size:11px;color:#a89cc8;">
      <span style="color:{C_IDLE}">■</span> idle
      <span style="color:{C_COCONUT}">■</span> coconut
      <span style="color:{C_INGEST}">■</span> ingest
      <span style="color:{C_GEN}">■</span> gen
    </div>
  </div>
  <div style="display:grid;grid-template-columns:1.35fr 1fr;gap:10px;">
    <div id="bp-plot3d" style="height:360px;border:1px solid rgba(140,120,255,.28);border-radius:10px;"></div>
    <div style="display:flex;flex-direction:column;gap:10px;">
      <div id="bp-plot-norm" style="height:170px;border:1px solid rgba(140,120,255,.28);border-radius:10px;"></div>
      <div id="bp-plot-heat" style="height:170px;border:1px solid rgba(140,120,255,.28);border-radius:10px;"></div>
    </div>
  </div>
  <div id="bp-detail" style="
    margin-top:10px;padding:12px 14px;border-radius:10px;
    background:rgba(20,12,48,.85);border:1px solid rgba(140,120,255,.3);
    font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;line-height:1.5;
    white-space:pre-wrap;min-height:110px;color:#ddd6fe;"></div>
</div>
<script type="application/json" id="bp-viz-data">{data_json}</script>
<script>
(function() {{
  const raw = document.getElementById('bp-viz-data');
  if (!raw || typeof Plotly === 'undefined') {{
    document.getElementById('bp-detail').textContent = 'Plotly 加载失败（检查网络 CDN）';
    return;
  }}
  const D = JSON.parse(raw.textContent);
  const nodes = D.nodes;
  const layoutDark = {{
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: {{ color: '#c4b5fd', size: 11 }},
    margin: {{ l: 40, r: 16, t: 28, b: 36 }},
    uirevision: 'online-traj',
  }};

  function detailText(n) {{
    if (!n) return '点击节点查看详情';
    const mem = (n.mem_top || []).map(([k,v]) => '  L'+k+': '+v).join('\\n');
    return [
      '节点 #' + n.i,
      '事件: ' + n.event,
      '内容: ' + (n.content || '(无额外文本)'),
      'token: ' + (n.token || '-'),
      'tokens_in: ' + (n.tokens_in || '-'),
      'tokens_out: ' + ((n.tokens_out || '-').slice(0,160)),
      '||state|| = ' + n.state_norm.toFixed(4),
      'GDN2 ||S|| mean = ' + n.mem_mean_norm.toFixed(4),
      'KV ≈ ' + n.cache_len + ' | tick = ' + n.tick,
      'PCA3 = (' + n.x.toFixed(3) + ', ' + n.y.toFixed(3) + ', ' + n.z.toFixed(3) + ')',
      'state[0:12] = [' + (n.preview || []).slice(0,12).map(x => Number(x).toFixed(3)).join(', ') + ']',
      'GDN layer norms (top):',
      mem || '  (empty)'
    ].join('\\n');
  }}

  const detailEl = document.getElementById('bp-detail');
  detailEl.textContent = detailText(nodes[D.focus]);

  const line3d = {{
    type: 'scatter3d', mode: 'lines',
    x: D.xs, y: D.ys, z: D.zs,
    line: {{ color: 'rgba(167,139,250,0.45)', width: 3 }},
    hoverinfo: 'skip', name: 'path'
  }};
  const pts3d = {{
    type: 'scatter3d', mode: 'markers',
    x: D.xs, y: D.ys, z: D.zs,
    marker: {{ size: D.sizes, color: D.colors, line: {{ width: 0.5, color: '#1a1035' }} }},
    text: nodes.map(n => '#'+n.i+' '+n.event),
    customdata: nodes,
    hovertemplate: '%{{text}}<br>||s||=%{{customdata.state_norm:.3f}}<extra></extra>',
    name: 'nodes'
  }};
  Plotly.react('bp-plot3d', [line3d, pts3d], Object.assign({{}}, layoutDark, {{
    title: {{ text: '3D PCA trajectory', font: {{ size: 13, color: '#c4b5fd' }} }},
    scene: {{
      uirevision: 'online-traj',
      xaxis: {{ title: 'PC1', gridcolor: 'rgba(120,100,200,0.25)', backgroundcolor: 'rgba(0,0,0,0)' }},
      yaxis: {{ title: 'PC2', gridcolor: 'rgba(120,100,200,0.25)', backgroundcolor: 'rgba(0,0,0,0)' }},
      zaxis: {{ title: 'PC3', gridcolor: 'rgba(120,100,200,0.25)', backgroundcolor: 'rgba(0,0,0,0)' }},
      camera: {{ eye: {{ x: 1.5, y: 1.4, z: 1.2 }} }}
    }},
    showlegend: false,
    margin: {{ l: 0, r: 0, t: 36, b: 0 }},
  }}), {{responsive: true, displayModeBar: true, modeBarButtonsToRemove: ['toImage','sendDataToCloud']}});

  Plotly.react('bp-plot-norm', [
    {{ x: D.ts, y: D.norms, mode: 'lines', name: '||state||', line: {{ color: '#a78bfa', width: 2 }} }},
    {{ x: D.ts, y: D.mems, mode: 'lines', name: 'GDN ||S||', line: {{ color: '#60a5fa', width: 2 }} }},
    {{ x: [D.focus], y: [D.norms[D.focus]], mode: 'markers', marker: {{ size: 10, color: '#f0abfc' }}, showlegend: false,
       customdata: [nodes[D.focus]], hovertemplate: 'focus #%{{x}}<extra></extra>' }}
  ], Object.assign({{}}, layoutDark, {{
    title: {{ text: 'Norm dynamics', font: {{ size: 12, color: '#c4b5fd' }} }},
    legend: {{ orientation: 'h', y: 1.15, font: {{ size: 10 }} }},
    xaxis: {{ gridcolor: 'rgba(120,100,200,0.2)', zeroline: false }},
    yaxis: {{ gridcolor: 'rgba(120,100,200,0.2)', zeroline: false }},
  }}), {{responsive: true, displayModeBar: false}});

  Plotly.react('bp-plot-heat', [{{
    z: D.heat, x: D.heat_x, type: 'heatmap',
    colorscale: [[0,'#1e1b4b'],[0.5,'#6d28d9'],[1,'#93c5fd']],
    showscale: false
  }}], Object.assign({{}}, layoutDark, {{
    title: {{ text: 'State dims 0–31', font: {{ size: 12, color: '#c4b5fd' }} }},
    xaxis: {{ title: 't', gridcolor: 'rgba(0,0,0,0)' }},
    yaxis: {{ title: 'dim', autorange: 'reversed' }},
    margin: {{ l: 40, r: 10, t: 28, b: 30 }},
  }}), {{responsive: true, displayModeBar: false}});

  function onClick(ev) {{
    const p = ev.points && ev.points[0];
    if (!p) return;
    const n = p.customdata || nodes[p.pointIndex];
    if (n) detailEl.textContent = detailText(n);
  }}
  document.getElementById('bp-plot3d').on('plotly_click', onClick);
  document.getElementById('bp-plot-norm').on('plotly_click', function(ev) {{
    const p = ev.points && ev.points[0];
    if (!p) return;
    const i = Math.round(p.x);
    if (nodes[i]) detailEl.textContent = detailText(nodes[i]);
  }});
}})();
</script>
</body></html>
"""


def sticky_text(eng: OnlineLLM) -> str:
    return format_memory_panel(eng)


def status_line(eng: OnlineLLM, phase: str = "", route: str = "") -> str:
    online = "暂停(处理中)" if is_busy() else "永久在线演化中"
    route_s = f"  |  路由={route}" if route else ""
    return (
        f"[{online}]{route_s}  phase={phase or '-'}  |  tick=#{getattr(eng, 'online_tick', 0)}  |  "
        f"trace={len(eng.trace)}  |  ||s||={eng.persistent_state.float().norm():.2f}  |  "
        f"KV≈{eng._cache_len()}"
    )


def _viz_bundle(eng: OnlineLLM, phase: str = "", focus: int = -1) -> Tuple[str, str, int]:
    n = len(eng.trace)
    if focus < 0:
        focus = max(0, n - 1)
    focus = min(focus, max(0, n - 1))
    html = build_viz_html(eng.trace, phase, focus_idx=focus)
    node = None
    if eng.trace:
        xyz = pca_nd(np.stack([t["state"] for t in eng.trace[-TRACE_KEEP:]], axis=0), 3)
        local = eng.trace[-TRACE_KEEP:]
        # map focus to local index
        off = max(0, len(eng.trace) - TRACE_KEEP)
        li = focus - off if focus >= off else len(local) - 1
        li = max(0, min(li, len(local) - 1))
        node = _node_payload(local[li], li, xyz)
    return html, format_node_detail(node), max(0, n - 1)


def always_on_tick(history: list):
    """
    永久在线：idle + 驱力检测；超阈则在同一 Chatbot 里追加一条新的 assistant 消息
   （group_consecutive_messages=False，不会并进上一条回复气泡）。
    """
    global _VIZ_COUNTER, _LAST_VIZ_FOCUS
    eng = load_engine()
    hist = list(history or [])
    chat_out = gr.skip()  # chatbot 不是 timer input；仅开口时更新
    drive_line = ""

    if not is_busy():
        with torch.no_grad():
            info = eng.idle_tick(1, snapshot_each=True, capture_thought=True)
        prune_trace(eng)
        drive = (info or {}).get("drive") or getattr(eng, "_last_drive", {}) or {}
        drive_line = (
            f"drive={drive.get('score', 0):.3f}/{drive.get('threshold', 0):.3f} "
            f"cur={drive.get('curiosity', 0):.3f} sur={drive.get('surprise', 0):.3f} "
            f"xtal={drive.get('crystallize', 0):.3f} epi={drive.get('epistemic', 0):.3f} "
            f"rel={drive.get('relevance', 0):.2f} urg={drive.get('urgency', 0):.2f} "
            f"ref={int(drive.get('refractory', 0))} speak={int(drive.get('should_speak', 0))}"
        )
        t = int(getattr(eng, "online_tick", 0))

        if t > 0 and t % TTT_REHEARSE_EVERY == 0:
            try:
                if eng.idle_rehearse_ttt():
                    prune_trace(eng)
            except Exception as e:
                print(f"[ttt rehearse] {e}", flush=True)

        if _ALLOW_PROACTIVE and float(drive.get("should_speak", 0)) >= 1.0:
            try:
                set_busy(True)
                utter = eng.proactive_speak(max_new_tokens=48)
                if utter:
                    # 新消息条目（不是改 history[-1]），配合 group_consecutive_messages=False
                    hist = hist + [
                        {
                            "role": "assistant",
                            "content": utter,
                            "metadata": {"title": "主动开口"},
                        }
                    ]
                    chat_out = hist
                    prune_trace(eng)
            except Exception as e:
                print(f"[proactive] {e}", flush=True)
            finally:
                set_busy(False)

    t = getattr(eng, "online_tick", 0)
    mx = max(0, len(eng.trace) - 1)
    d = getattr(eng, "_last_drive", {}) or {}
    badge = (
        "思考中…"
        if is_busy()
        else (
            f"在线 · tick {t} · 驱力 {d.get('score', 0):.2f}"
            + (" · 准备开口" if float(d.get("should_speak", 0)) >= 1 else "")
        )
    )
    st = status_line(eng, "paused" if is_busy() else f"idle#{t}")
    if drive_line and not is_busy():
        st = st + "  |  " + drive_line
    mem = sticky_text(eng)

    _VIZ_COUNTER += 1
    do_viz = bool(_FOLLOW) and (not is_busy()) and (_VIZ_COUNTER % FOLLOW_EVERY_N == 0)

    if do_viz:
        _LAST_VIZ_FOCUS = mx
        html, detail, _ = _viz_bundle(eng, f"idle#{t}", mx)
        return chat_out, hist, html, st, mem, badge + " · 图已跟随更新", detail, slider_value(mx)

    return chat_out, hist, gr.skip(), st, mem, badge, gr.skip(), gr.skip()


def refresh_viz(focus: float):
    """手动快照：科研查看用。"""
    global _LAST_VIZ_FOCUS
    eng = load_engine()
    mx = max(0, len(eng.trace) - 1)
    fi = int(focus) if focus is not None else mx
    fi = max(0, min(fi, mx, FOCUS_CAP))
    _LAST_VIZ_FOCUS = fi
    html, detail, _ = _viz_bundle(eng, "manual_refresh", fi)
    return (
        html,
        detail,
        slider_value(fi),
        status_line(eng, "manual_refresh"),
        f"📸 轨迹已快照刷新 · tick=#{getattr(eng, 'online_tick', 0)} · points={len(eng.trace)} · focus={fi}",
    )


def on_focus_change(focus: float):
    """拖动时间步查看某一帧。"""
    global _LAST_VIZ_FOCUS
    if is_busy():
        return gr.skip(), gr.skip(), gr.skip()
    eng = load_engine()
    mx = max(0, len(eng.trace) - 1)
    raw = int(focus) if focus is not None else mx
    fi = max(0, min(raw, mx, FOCUS_CAP))
    if _LAST_VIZ_FOCUS == fi:
        # 仍可能需要把越界的拇指钳回有效区间
        if raw != fi:
            return gr.skip(), gr.skip(), slider_value(fi)
        return gr.skip(), gr.skip(), gr.skip()
    _LAST_VIZ_FOCUS = fi
    html, detail, _ = _viz_bundle(eng, "inspect", fi)
    if raw != fi:
        return html, detail, slider_value(fi)
    return html, detail, gr.skip()


def reset_toggles():
    set_follow_flag(False)
    set_proactive_flag(True)
    return _follow_btn_update(), _proactive_btn_update()


def _should_stream_viz(phase: str, gen_i: int = 0) -> bool:
    """对话过程中节流：关键相位才刷图，避免逐 token 闪烁。"""
    if phase in ("ingest", "silent", "done", "ttt", "proactive") or phase.startswith("consolidate"):
        return True
    if phase.startswith("coconut"):
        return True
    if phase.startswith("gen_"):
        try:
            i = int(phase.split("_", 1)[1])
        except Exception:
            i = gen_i
        return i == 1 or i % 8 == 0
    return False


def respond_stream(message: str, history: list):
    """Unified online dialogue — chatbot + chat_state 同步。"""
    eng = load_engine()
    if not message or not message.strip():
        h = history or []
        yield (h, gr.skip(), status_line(eng), sticky_text(eng), message or "", gr.skip(), gr.skip(), h)
        return

    text = message.strip()
    set_busy(True)
    try:
        history = list(history or [])
        history = history + [
            {"role": "user", "content": text},
            {"role": "assistant", "content": "…（在线连续推理中）"},
        ]
        last_html, last_detail, mx = _viz_bundle(eng, "online")
        yield (
            history,
            last_html,
            status_line(eng, "online"),
            sticky_text(eng),
            "",
            last_detail,
            slider_value(mx),
            history,
        )

        with torch.no_grad():
            for ev in eng.on_input_stream(
                text,
                output_tokens=True,
                max_new_tokens=384,
                do_ttt=True,
                n_latent=3,
            ):
                txt = ev.get("text")
                phase = ev.get("phase", "")
                if txt:
                    history[-1] = {"role": "assistant", "content": txt}
                elif phase == "ttt":
                    tinfo = ev.get("ttt") or {}
                    history[-1] = {
                        "role": "assistant",
                        "content": (
                            f"（In-Place TTT 巩固中… loss={tinfo.get('loss', 0):.3f} "
                            f"Δw={tinfo.get('delta', 0):.2e}）"
                        ),
                    }
                elif phase.startswith("coconut"):
                    history[-1] = {
                        "role": "assistant",
                        "content": f"（连续思维 {phase}…）",
                    }
                elif phase == "ingest":
                    history[-1] = {"role": "assistant", "content": "（摄入 / GDN2 更新中…）"}
                prune_trace(eng)
                mx = max(0, len(eng.trace) - 1)
                if _should_stream_viz(phase):
                    last_html, last_detail, _ = _viz_bundle(eng, phase, mx)
                    yield (
                        history,
                        last_html,
                        status_line(eng, phase),
                        sticky_text(eng),
                        "",
                        last_detail,
                        slider_value(mx),
                        history,
                    )
                else:
                    yield (
                        history,
                        gr.skip(),
                        status_line(eng, phase),
                        sticky_text(eng),
                        "",
                        gr.skip(),
                        gr.skip(),
                        history,
                    )
    finally:
        set_busy(False)


def hard_reset():
    global _LAST_VIZ_FOCUS, _VIZ_COUNTER
    set_busy(True)
    try:
        eng = load_engine()
        eng.hard_reset_session()
        eng.snapshot("boot")
        _LAST_VIZ_FOCUS = 0
        _VIZ_COUNTER = 0
        html, detail, mx = _viz_bundle(eng, "hard_reset", 0)
        return (
            [],
            html,
            status_line(eng, "hard_reset"),
            sticky_text(eng),
            "",
            "已重置 · 会话清空",
            detail,
            slider_value(0),
            [],
        )
    finally:
        set_busy(False)


def initial_load():
    global _LAST_VIZ_FOCUS, _VIZ_COUNTER
    eng = load_engine()
    eng.hard_reset_session(seed=0)
    eng.snapshot("boot")
    _LAST_VIZ_FOCUS = 0
    _VIZ_COUNTER = 0
    set_follow_flag(False)
    set_proactive_flag(True)
    html, detail, mx = _viz_bundle(eng, "boot", 0)
    return (
        [],
        html,
        status_line(eng, "boot"),
        sticky_text(eng),
        "",
        "在线 · 表征驱动",
        detail,
        slider_value(0),
        [],
    )


def build_ui():
    with gr.Blocks(title="Online", fill_width=True) as demo:
        gr.HTML(
            """
            <div id="brand">
              <h1>Online</h1>
              <p>一直在想的语言模型 · 开口来自表征，不是指令催促</p>
            </div>
            <script>
            (function(){
              const forceLight = () => {
                document.documentElement.style.colorScheme = 'light';
                document.body && document.body.classList.remove('dark');
                document.querySelectorAll('.dark').forEach(el => el.classList.remove('dark'));
              };
              forceLight();
              new MutationObserver(forceLight).observe(document.documentElement, {
                subtree: true, attributes: true, attributeFilter: ['class']
              });
            })();
            </script>
            """,
        )
        online_badge = gr.Textbox(
            elem_id="status_pill",
            show_label=False,
            value="启动中…",
            interactive=False,
            lines=1,
            max_lines=1,
        )
        chat_state = gr.State([])
        chatbot = gr.Chatbot(
            show_label=False,
            height=320,
            group_consecutive_messages=False,
            elem_id="chat_panel",
            layout="bubble",
            placeholder="说点什么吧……",
        )
        msg = gr.Textbox(
            show_label=False,
            placeholder="写入消息",
            lines=2,
            max_lines=5,
            elem_id="composer",
        )
        with gr.Row(elem_id="actions"):
            send = gr.Button("发送", variant="primary", scale=3)
        with gr.Row(elem_id="toggles"):
            btn_follow = gr.Button("跟随轨迹  ·  关", variant="secondary", scale=1)
            btn_proactive = gr.Button("主动开口  ·  开", variant="primary", scale=1)
        with gr.Row(elem_id="meta_row"):
            btn_refresh = gr.Button("刷新轨迹", variant="stop", scale=1)
            reset = gr.Button("重置会话", variant="stop", scale=1)

        with gr.Accordion("实验室 · 连续表征", open=False, elem_id="lab_box"):
            sticky = gr.Textbox(
                label="状态",
                lines=6,
                max_lines=7,
                interactive=False,
                elem_id="sticky_panel",
            )
            status = gr.Textbox(
                label="驱力",
                interactive=False,
                lines=2,
                max_lines=2,
                elem_id="status_box",
            )
            viz = gr.HTML(elem_id="viz_html")
            focus = gr.Slider(
                minimum=0,
                maximum=FOCUS_CAP,
                value=0,
                step=1,
                label="回放",
                interactive=True,
            )
            detail = gr.Textbox(
                elem_id="node_detail",
                label="节点",
                lines=5,
                max_lines=6,
                interactive=False,
            )

        timer = gr.Timer(value=IDLE_INTERVAL, active=True)
        outs_chat = [chatbot, viz, status, sticky, msg, detail, focus, chat_state]

        demo.load(
            initial_load,
            outputs=outs_chat[:5] + [online_badge, detail, focus, chat_state],
        )
        demo.load(lambda: (_follow_btn_update(), _proactive_btn_update()), outputs=[btn_follow, btn_proactive])

        btn_follow.click(
            toggle_follow,
            outputs=[btn_follow],
            concurrency_id="user_ui",
            concurrency_limit=1,
            show_progress="hidden",
        )
        btn_proactive.click(
            toggle_proactive,
            outputs=[btn_proactive],
            concurrency_id="user_ui",
            concurrency_limit=1,
            show_progress="hidden",
        )
        timer.tick(
            always_on_tick,
            inputs=[chat_state],
            outputs=[chatbot, chat_state, viz, status, sticky, online_badge, detail, focus],
            concurrency_id="idle_timer",
            concurrency_limit=1,
            show_progress="hidden",
        )
        focus.change(
            on_focus_change,
            inputs=[focus],
            outputs=[viz, detail, focus],
            concurrency_id="user_ui",
            concurrency_limit=1,
            show_progress="hidden",
        )
        btn_refresh.click(
            refresh_viz,
            inputs=[focus],
            outputs=[viz, detail, focus, status, online_badge],
            concurrency_id="user_ui",
            concurrency_limit=1,
        )
        send.click(
            fn=respond_stream,
            inputs=[msg, chatbot],
            outputs=outs_chat,
            concurrency_id="user_chat",
            concurrency_limit=1,
        )
        msg.submit(
            fn=respond_stream,
            inputs=[msg, chatbot],
            outputs=outs_chat,
            concurrency_id="user_chat",
            concurrency_limit=1,
        )
        reset.click(
            fn=hard_reset,
            outputs=outs_chat[:5] + [online_badge, detail, focus, chat_state],
            concurrency_id="user_chat",
            concurrency_limit=1,
        ).then(reset_toggles, outputs=[btn_follow, btn_proactive])
    return demo


if __name__ == "__main__":
    load_engine()
    ui = build_ui()
    ui.queue(default_concurrency_limit=3)
    ui.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=THEME_CSS,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    )
