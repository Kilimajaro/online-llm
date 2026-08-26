#!/usr/bin/env python3.10
"""
Always-On MiniCPM5-1B（面壁智能 OpenBMB）

把预训练 MiniCPM5-1B（~1.08B，LlamaForCausalLM）接到
continuous_lm_numpy.py / 0.md 的事件驱动接口上：

  persistent_state  会话内永不重置的 last-hidden
  idle_tick()       Coconut：hidden 作为下一步 embedding，不发 token、不写对话 KV
  on_input()        事件到达 → 融合状态 → latent loop → 按需生成
  LiveMem           有界 KV 窗口，淘汰最旧 cache
  In-Place TTT      仅更新最后一层 MLP down_proj（NTP）

主干冻结。门控为固定系数（未再训练 1B）。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(ROOT, "models", "MiniCPM5-1B")
VIZ_DIR = os.path.join(ROOT, "viz")


def pca2(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    k = min(2, vt.shape[0])
    return X @ vt[:k].T


class MiniCPMAlwaysOn:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        kv_window: int = 256,
        idle_gate: float = 0.25,
        input_gate: float = 0.65,
        n_latent: int = 2,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.kv_window = kv_window
        self.idle_gate = idle_gate
        self.input_gate = input_gate
        self.n_latent = n_latent

        print(f" loading {model_path}  → {self.device}", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            device_map=str(self.device),
            trust_remote_code=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.hidden_size = int(self.model.config.hidden_size)
        self.embed_tokens = self.model.get_input_embeddings()
        eos = self.model.config.eos_token_id
        self.eos_ids = eos if isinstance(eos, list) else [eos]
        self.reset_session()

    def reset_session(self):
        self.history: List[dict] = []
        self.input_ids: Optional[torch.Tensor] = None
        g = torch.Generator(device=self.device)
        g.manual_seed(123)
        self.persistent_state = torch.randn(
            1, self.hidden_size, generator=g, device=self.device, dtype=torch.bfloat16
        ) * 0.02

    def _cache_len(self) -> int:
        return 0 if self.input_ids is None else int(self.input_ids.shape[1])

    def _trim_history_to_window(self, add_generation_prompt: bool) -> torch.Tensor:
        """LiveMem：丢掉最旧消息，直到编码长度不超过 kv_window。"""
        while True:
            ids = self._encode_chat(self.history, add_generation_prompt=add_generation_prompt)
            if ids.shape[1] <= self.kv_window or len(self.history) <= 1:
                return ids
            self.history.pop(0)

    def _as_ids(self, ids) -> torch.Tensor:
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"] if not hasattr(ids, "input_ids") else ids.input_ids
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        return ids.to(self.device)

    def _encode_chat(self, messages: List[dict], add_generation_prompt: bool = True) -> torch.Tensor:
        kwargs = dict(tokenize=True, add_generation_prompt=add_generation_prompt, return_tensors="pt")
        try:
            ids = self.tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            ids = self.tokenizer.apply_chat_template(messages, **kwargs)
        return self._as_ids(ids)

    def _user_suffix_ids(self, text: str) -> torch.Tensor:
        chunk = (
            f"<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        return self.tokenizer(chunk, add_special_tokens=False, return_tensors="pt")["input_ids"].to(
            self.device
        )

    def _fuse(self, new_h: torch.Tensor, gate: float) -> torch.Tensor:
        return gate * new_h + (1.0 - gate) * self.persistent_state

    @torch.no_grad()
    def _thought_step(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Coconut：hidden → embedding，不写入对话 KV。"""
        out = self.model(
            inputs_embeds=self.persistent_state.unsqueeze(1).to(self.model.dtype),
            use_cache=False,
            output_hidden_states=True,
        )
        return out.hidden_states[-1][:, -1, :], out.logits[:, -1, :]

    def idle_tick(self, n_steps: int = 1) -> dict:
        last_logits = None
        for _ in range(n_steps):
            h, last_logits = self._thought_step()
            fused = self._fuse(h, self.idle_gate)
            # 未训练 Coconut 会放大范数；对齐到当前 hidden 的尺度
            scale = h.float().norm(dim=-1, keepdim=True) / (fused.float().norm(dim=-1, keepdim=True) + 1e-6)
            self.persistent_state = (fused.float() * scale).to(h.dtype)
        top1 = float(torch.softmax(last_logits.float(), dim=-1).max().item()) if last_logits is not None else 0.0
        return {"top1": top1, "cache_len": self._cache_len()}

    def coconut_think(self, n: Optional[int] = None):
        for _ in range(self.n_latent if n is None else n):
            h, _ = self._thought_step()
            self.persistent_state = self._fuse(h, self.idle_gate)

    def snapshot(self, event: str, extra: Optional[dict] = None) -> dict:
        s = self.persistent_state.detach().float().cpu().numpy()[0]
        rec = {
            "event": event,
            "state": s,
            "state_norm": float(np.linalg.norm(s)),
            "cache_len": self._cache_len(),
        }
        if extra:
            rec.update(extra)
        return rec

    @torch.no_grad()
    def on_input(
        self,
        text: str,
        output_tokens: bool = True,
        max_new_tokens: int = 80,
        coconut_prefix: bool = False,
        n_prefix: int = 4,
    ) -> Optional[str]:
        self.history.append({"role": "user", "content": text})
        ids = self._trim_history_to_window(add_generation_prompt=output_tokens)
        self.input_ids = ids

        if coconut_prefix:
            prefix = self.persistent_state.unsqueeze(1).expand(1, n_prefix, -1)
            embeds = torch.cat([prefix, self.embed_tokens(ids)], dim=1).to(self.model.dtype)
            out = self.model(inputs_embeds=embeds, output_hidden_states=True, use_cache=False)
            self.persistent_state = self._fuse(out.hidden_states[-1][:, -1, :], self.input_gate)
            self.coconut_think()
            if not output_tokens:
                return None
            text_out = self._greedy_from_embeds(out.logits[:, -1, :], embeds, max_new_tokens)
            self.history.append({"role": "assistant", "content": text_out})
            return text_out

        out = self.model(input_ids=ids, output_hidden_states=True, use_cache=False)
        self.persistent_state = self._fuse(out.hidden_states[-1][:, -1, :], self.input_gate)
        self.coconut_think()
        if not output_tokens:
            return None

        gen = self.model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.eos_ids,
            pad_token_id=self.tokenizer.pad_token_id or self.eos_ids[0],
        )
        new_ids = gen[:, ids.shape[1] :]
        text_out = self.tokenizer.decode(new_ids[0], skip_special_tokens=True)
        text_out = re.sub(r"</?think>", "", text_out, flags=re.S)
        text_out = re.sub(r"\n{2,}", "\n", text_out).strip()
        self.history.append({"role": "assistant", "content": text_out})
        self.input_ids = gen
        return text_out

    @torch.no_grad()
    def _greedy_from_embeds(self, logits: torch.Tensor, embeds: torch.Tensor, max_new: int) -> str:
        pieces = []
        cur = logits
        running = embeds
        for _ in range(max_new):
            tok = int(cur.float().argmax(dim=-1).item())
            if tok in self.eos_ids:
                break
            pieces.append(tok)
            nxt = self.embed_tokens(torch.tensor([[tok]], device=self.device))
            running = torch.cat([running, nxt], dim=1)
            out = self.model(
                inputs_embeds=running.to(self.model.dtype),
                use_cache=False,
                output_hidden_states=True,
            )
            cur = out.logits[:, -1, :]
            self.persistent_state = self._fuse(out.hidden_states[-1][:, -1, :], self.input_gate)
        text_out = self.tokenizer.decode(pieces, skip_special_tokens=True)
        text_out = re.sub(r"</?think>", "", text_out, flags=re.S)
        return re.sub(r"\n{2,}", "\n", text_out).strip()

    def inplace_ttt_ntp(self, text: str, lr: float = 5e-4) -> float:
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        if ids.shape[1] < 2:
            return 0.0
        layer = self.model.model.layers[-1].mlp.down_proj
        w = layer.weight
        w.requires_grad_(True)
        self.model.train()
        out = self.model(input_ids=ids[:, :-1], use_cache=False)
        loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), ids[:, 1:].reshape(-1))
        grad = torch.autograd.grad(loss, w)[0]
        with torch.no_grad():
            w.add_(-lr * grad)
        w.requires_grad_(False)
        self.model.eval()
        return float(loss.item())


def run_traced_session(lm: MiniCPMAlwaysOn) -> List[dict]:
    log = []
    log.append(lm.snapshot("boot"))
    for i in range(4):
        info = lm.idle_tick(1)
        log.append(lm.snapshot(f"idle_boot_{i+1}", {"top1": info["top1"]}))

    fact = "请记住一个事实：我叫李明，最喜欢的水果是荔枝，住在杭州。"
    out = lm.on_input(fact, output_tokens=True, max_new_tokens=40)
    log.append(lm.snapshot("ingest_fact", {"tokens_in": fact, "tokens_out": out}))
    fact_state = log[-1]["state"].copy()

    for i in range(6):
        info = lm.idle_tick(1)
        rec = lm.snapshot(f"idle_after_fact_{i+1}", {"top1": info["top1"]})
        rec["cos_fact"] = float(
            np.dot(rec["state"], fact_state)
            / (np.linalg.norm(rec["state"]) * np.linalg.norm(fact_state) + 1e-8)
        )
        log.append(rec)

    q1 = "我叫什么名字？最喜欢什么水果？住在哪？"
    out = lm.on_input(q1, output_tokens=True, max_new_tokens=60)
    rec = lm.snapshot("question", {"tokens_in": q1, "tokens_out": out})
    rec["cos_fact"] = float(
        np.dot(rec["state"], fact_state)
        / (np.linalg.norm(rec["state"]) * np.linalg.norm(fact_state) + 1e-8)
    )
    log.append(rec)
    return log


def plot_traces(log: List[dict], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    states = np.stack([e["state"] for e in log], axis=0)
    xy = pca2(states)
    colors = []
    for e in log:
        ev = e["event"]
        if ev.startswith("idle"):
            colors.append("#7aa2c8")
        elif "fact" in ev:
            colors.append("#d95f02")
        elif "question" in ev:
            colors.append("#1b9e77")
        else:
            colors.append("#999999")

    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.plot(xy[:, 0], xy[:, 1], color="#bbbbbb", lw=1)
    ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=40, zorder=3)
    for i, e in enumerate(log):
        if e["event"] in ("boot", "ingest_fact", "question"):
            ax.annotate(e["event"], (xy[i, 0], xy[i, 1]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_title("MiniCPM5-1B persistent-state PCA")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "minicpm_state_pca.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(states[:, :64].T, aspect="auto", interpolation="nearest", cmap="coolwarm")
    ax.set_title("State dims 0–63 over session")
    ax.set_xlabel("tick")
    ax.set_ylabel("dim")
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "minicpm_state_heatmap.png"), dpi=140)
    plt.close(fig)

    ts = list(range(len(log)))
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.plot(ts, [e["state_norm"] for e in log], label="||state||")
    ax.plot(ts, [e["cache_len"] for e in log], label="KV length")
    ax.legend()
    ax.set_title("State norm and LiveMem KV length")
    ax.set_xlabel("tick")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "minicpm_gates.png"), dpi=140)
    plt.close(fig)

    if any("cos_fact" in e for e in log):
        fig, ax = plt.subplots(figsize=(8.5, 3.8))
        xs, ys = [], []
        for i, e in enumerate(log):
            if "cos_fact" in e:
                xs.append(i)
                ys.append(e["cos_fact"])
        ax.plot(xs, ys, marker="o")
        ax.set_ylim(-1.05, 1.05)
        ax.set_title("Cosine to fact-encoding state")
        ax.set_xlabel("tick")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "minicpm_cosine_memory.png"), dpi=140)
        plt.close(fig)


def contains_all(text: str, keys: List[str]) -> bool:
    return all(k in (text or "") for k in keys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--window", type=int, default=96)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.makedirs(VIZ_DIR, exist_ok=True)

    lm = MiniCPMAlwaysOn(args.model, device=args.device, kv_window=args.window, n_latent=2)
    n_params = sum(p.numel() for p in lm.model.parameters())
    print(f" params={n_params:,}  hidden={lm.hidden_size}  window={args.window}", flush=True)
    report: Dict = {"model": "openbmb/MiniCPM5-1B", "params": n_params, "tests": {}}

    print("\n[1] generation", flush=True)
    lm.reset_session()
    intro = lm.on_input("请用两句话介绍你自己。", output_tokens=True, max_new_tokens=80)
    print(f"  Q: 请用两句话介绍你自己。\n  A: {intro}", flush=True)
    report["tests"]["intro"] = intro

    print("\n[2] in-session memory (KV 连续)", flush=True)
    lm.reset_session()
    lm.kv_window = 4096
    a = lm.on_input("请记住：我叫李明，最喜欢的水果是荔枝，住在杭州。只需简短确认。", max_new_tokens=40)
    print(f"  ingest → {a}", flush=True)
    b = lm.on_input("根据刚才记住的事实短答：那个用户叫什么名字？最喜欢什么水果？住在哪？", max_new_tokens=60)
    print(f"  query  → {b}", flush=True)
    hit = contains_all(b or "", ["李明", "荔枝", "杭州"])
    print(f"  hit={hit}", flush=True)
    report["tests"]["in_session"] = {"reply": b, "hit": hit}

    print("\n[3] silent ingest → idle → query", flush=True)
    lm.reset_session()
    lm.kv_window = 4096
    silent = lm.on_input("秘密事实：密码代号是蓝鲸，日期是2026年8月26日。", output_tokens=False)
    print(f"  silent return={silent}", flush=True)
    lm.idle_tick(n_steps=5)
    c = lm.on_input("密码代号是什么？日期是哪天？请短答。", max_new_tokens=50)
    print(f"  query → {c}", flush=True)
    hit_s = ("蓝鲸" in (c or "")) or ("2026" in (c or ""))
    print(f"  hit={hit_s}", flush=True)
    report["tests"]["silent"] = {"reply": c, "hit": hit_s}

    print("\n[4] LiveMem turnover：小窗口 + 干扰文本挤出事实 KV", flush=True)
    lm.reset_session()
    lm.kv_window = 48
    lm.on_input("请记住：项目名称是星火，负责人是赵敏。只需确认。", max_new_tokens=20)
    kv0 = lm._cache_len()
    filler = "以下是无关天气预报。今天多云，明天小雨，后天晴，风力三级，气温适中。"
    for _ in range(8):
        lm.on_input(filler, output_tokens=False)
    kv1 = lm._cache_len()
    d = lm.on_input(
        "项目名称是什么？负责人是谁？请短答。",
        max_new_tokens=50,
        coconut_prefix=True,
        n_prefix=4,
    )
    print(f"  KV {kv0} → filler ×8 → {kv1} (window={lm.kv_window})", flush=True)
    print(f"  query+coconut prefix → {d}", flush=True)
    hit_t = ("星火" in (d or "")) or ("赵敏" in (d or ""))
    print(f"  hit={hit_t}", flush=True)
    report["tests"]["turnover"] = {"reply": d, "hit": hit_t, "kv_before": kv0, "kv_after": kv1, "window": 48}

    print("\n[5] In-Place TTT（最后一层 W_down，一步 NTP）", flush=True)
    lm.reset_session()
    probe = "星火项目的负责人是"
    ids = lm.tokenizer(probe, return_tensors="pt").input_ids.to(lm.device)
    with torch.no_grad():
        p0 = torch.softmax(lm.model(input_ids=ids).logits[0, -1].float(), dim=-1)
        top0 = lm.tokenizer.decode(int(p0.argmax()))
    layer = lm.model.model.layers[-1].mlp.down_proj
    w_saved = layer.weight.detach().clone()
    loss = lm.inplace_ttt_ntp("星火项目的负责人是赵敏。", lr=5e-4)
    with torch.no_grad():
        p1 = torch.softmax(lm.model(input_ids=ids).logits[0, -1].float(), dim=-1)
        top1 = lm.tokenizer.decode(int(p1.argmax()))
        zhao_ids = lm.tokenizer("赵敏", add_special_tokens=False).input_ids
        z0 = float(p0[zhao_ids[0]].item()) if zhao_ids else 0.0
        z1 = float(p1[zhao_ids[0]].item()) if zhao_ids else 0.0
    layer.weight.data.copy_(w_saved)
    print(f"  loss={loss:.4f}  top {top0!r} → {top1!r}  P(赵*) {z0:.4g} → {z1:.4g}", flush=True)
    report["tests"]["ttt"] = {
        "loss": loss,
        "p_zhao_before": z0,
        "p_zhao_after": z1,
        "top_before": top0,
        "top_after": top1,
    }

    print("\n[6] traced session + viz", flush=True)
    lm.reset_session()
    lm.kv_window = 256
    log = run_traced_session(lm)
    plot_traces(log, VIZ_DIR)
    for e in log:
        extra = ""
        if e.get("tokens_in"):
            extra += f"  in={e['tokens_in'][:36]}"
        if e.get("tokens_out"):
            extra += f"  out={(e['tokens_out'] or '')[:72]}"
        print(f"  {e['event']:22s}  ||s||={e['state_norm']:.3f}  KV={e['cache_len']:4d}{extra}", flush=True)

    report["figures"] = [
        "viz/minicpm_state_pca.png",
        "viz/minicpm_state_heatmap.png",
        "viz/minicpm_gates.png",
        "viz/minicpm_cosine_memory.png",
    ]
    with open(os.path.join(VIZ_DIR, "minicpm_report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n saved", report["figures"], flush=True)


if __name__ == "__main__":
    main()
