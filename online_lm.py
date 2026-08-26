#!/usr/bin/env python3.10
"""
Always-On / Online LLM — 最小成本可训练实现

对齐 0.md 与 continuous_lm_numpy.py 的 API：
  persistent_state 永不在一次会话内重置
  idle_tick()      无输入时隐空间自演化
  on_input()       事件到达 → 融合 → 循环 → 按需输出

方法来源（文献在 rw/）：
  Coconut          last hidden 直接作为下一步 embedding
  Huginn           共享 recurrent block + adapter(concat(state, input))
  LiveMem          上下文淘汰后必须仍能从 memory state 读出
  TTT / In-Place   MLP W_down 作为 fast weights，NTP 对齐更新
  CT-LLM           idle 时 Euler 积分 neural ODE；emit gate 决定是否发声

简化（相对原文，已明示）：
  - CT-LLM 的 RL+KL distillation 改为监督 emit + Euler ODE（无教师大模型）
  - LiveMem 的 Gated DeltaNet-2 改为同角色的槽位门控联想记忆
  - Huginn 的 Poisson 深度采样改为 {2,3,4}；early-stop 用相邻状态余弦
  - Coconut curriculum 在合成事实上进行，而非 GSM8k + GPT-2
  - In-Place TTT 使用论文中 NTP 特例：V_hat = 下一 token embedding
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = os.path.dirname(os.path.abspath(__file__))
VIZ_DIR = os.path.join(ROOT, "viz")


# ---------------------------------------------------------------------------
# 词表与合成世界
# ---------------------------------------------------------------------------

NAMES = ["alice", "bob", "carol", "dave", "eve", "frank"]
FOODS = ["apples", "pears", "cakes", "soup", "tea", "rice"]
CITIES = ["paris", "tokyo", "rome", "oslo", "seoul", "cairo"]
COLORS = ["red", "blue", "green", "gold", "pink", "gray"]

SPECIAL = [
    "<pad>",
    "<bos>",
    "<eos>",
    "likes",
    "like",
    "lives",
    "live",
    "in",
    "color",
    "is",
    "what",
    "does",
    "where",
    "who",
    ".",
    "?",
]


def build_vocab() -> Tuple[Dict[str, int], List[str]]:
    words = list(SPECIAL)
    for w in NAMES + FOODS + CITIES + COLORS:
        if w not in words:
            words.append(w)
    stoi = {w: i for i, w in enumerate(words)}
    return stoi, words


def encode(stoi: Dict[str, int], text: str) -> List[int]:
    return [stoi[t] for t in text.strip().split() if t]


def decode(itos: List[str], ids: List[int]) -> str:
    return " ".join(itos[i] for i in ids if itos[i] not in ("<pad>", "<bos>"))


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """与 continuous_lm_numpy.TransformerBlock 同结构；W_down = In-Place TTT fast weight。"""

    def __init__(self, d: int, n_heads: int, mlp_mult: int = 4):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.W_q = nn.Linear(d, d, bias=False)
        self.W_k = nn.Linear(d, d, bias=False)
        self.W_v = nn.Linear(d, d, bias=False)
        self.W_o = nn.Linear(d, d, bias=False)
        self.W_up = nn.Linear(d, d * mlp_mult)
        self.W_down = nn.Linear(d * mlp_mult, d)  # In-Place TTT fast weight
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, causal: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        b, l, _ = x.shape
        h = self.ln1(x)
        q = self.W_q(h).view(b, l, self.n_heads, self.d_h).transpose(1, 2)
        k = self.W_k(h).view(b, l, self.n_heads, self.d_h).transpose(1, 2)
        v = self.W_v(h).view(b, l, self.n_heads, self.d_h).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_h)
        if causal:
            mask = torch.triu(torch.ones(l, l, device=x.device, dtype=torch.bool), diagonal=1)
            att = att.masked_fill(mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        attn_out = torch.matmul(att, v).transpose(1, 2).contiguous().view(b, l, self.d)
        x = x + self.W_o(attn_out)
        h = self.ln2(x)
        z = F.gelu(self.W_up(h))
        x = x + self.W_down(z)
        return x, z


class AssociativeMemory(nn.Module):
    """LiveMem 角色：固定容量、与 token 窗口解耦的记忆状态。

    原文用 Gated DeltaNet-2；此处用槽位门控读写（同：信息必须流经 memory）。
    """

    def __init__(self, d: int, n_slots: int):
        super().__init__()
        self.d = d
        self.n_slots = n_slots
        self.W_key = nn.Linear(d, d, bias=False)
        self.W_erase = nn.Linear(d, d)
        self.W_add = nn.Linear(d, d)
        self.W_out = nn.Linear(d, d)

    def write(self, mem: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # mem: [B, S, D], h: [B, D]
        k = self.W_key(h)
        scale = math.sqrt(self.d)
        w = torch.softmax(torch.einsum("bsd,bd->bs", mem, k) / scale, dim=-1)
        erase = torch.sigmoid(self.W_erase(h))
        add = torch.tanh(self.W_add(h))
        mem = mem * (1.0 - w.unsqueeze(-1) * erase.unsqueeze(1)) + w.unsqueeze(-1) * add.unsqueeze(1)
        return mem, w

    def read(self, mem: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        k = self.W_key(h)
        scale = math.sqrt(self.d)
        w = torch.softmax(torch.einsum("bsd,bd->bs", mem, k) / scale, dim=-1)
        readout = torch.einsum("bs,bsd->bd", w, mem)
        return self.W_out(readout), w


@dataclass
class OnlineConfig:
    d: int = 64
    n_heads: int = 4
    n_backbone: int = 2
    n_slots: int = 6
    recurrent_steps: int = 3
    ode_dt: float = 0.25
    ttt_lr: float = 5e-3
    dropout: float = 0.0


class OnlineLM(nn.Module):
    """事件驱动、持续内在演化的小型 LM。"""

    def __init__(self, vocab_size: int, cfg: OnlineConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, cfg.d)
        self.backbone = nn.ModuleList(
            [TransformerBlock(cfg.d, cfg.n_heads) for _ in range(cfg.n_backbone)]
        )
        self.recurrent_block = TransformerBlock(cfg.d, cfg.n_heads)
        # Huginn: adapter([state; input])
        self.adapter = nn.Linear(cfg.d * 2, cfg.d)
        self.memory = AssociativeMemory(cfg.d, cfg.n_slots)
        # CT-LLM vector field f_θ(s)
        self.ode_net = nn.Sequential(
            nn.Linear(cfg.d, cfg.d),
            nn.Tanh(),
            nn.Linear(cfg.d, cfg.d),
        )
        self.W_state_gate = nn.Linear(cfg.d, 1)
        self.W_input_gate = nn.Linear(cfg.d * 2, cfg.d)
        self.emit_head = nn.Linear(cfg.d, 1)
        self.lm_head = nn.Linear(cfg.d, vocab_size, bias=False)
        self.ln_f = nn.LayerNorm(cfg.d)
        self.lm_head.weight = self.embed.weight  # tying

        self._init_runtime(1)

    def _init_runtime(self, batch: int, device=None, seed: int = 123):
        d = self.cfg.d
        device = device or next(self.parameters()).device
        g = torch.Generator(device=device)
        g.manual_seed(seed)
        self.persistent_state = torch.randn(batch, d, generator=g, device=device) * 0.1
        self.mem_state = torch.zeros(batch, self.cfg.n_slots, d, device=device)

    def reset_session(self, batch: int = 1, device=None):
        self._init_runtime(batch, device=device)

    def _recurrent_refine(self, state: torch.Tensor, n_steps: Optional[int] = None) -> torch.Tensor:
        """Huginn core：共享 recurrent block 迭代；门控残差防发散。"""
        steps = self.cfg.recurrent_steps if n_steps is None else n_steps
        for _ in range(steps):
            new_s, _ = self.recurrent_block(state.unsqueeze(1), causal=False)
            new_s = new_s.squeeze(1)
            gate = torch.sigmoid(self.W_state_gate(new_s))
            state = gate * new_s + (1.0 - gate) * state
        return state

    def _fuse_input(self, input_summary: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([input_summary, self.persistent_state], dim=-1)
        gate = torch.sigmoid(self.W_input_gate(fused))
        return gate * input_summary + (1.0 - gate) * self.persistent_state

    def encode_tokens(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """token_ids: [B, L] → hidden [B, L, D], logits [B, L, V], last [B, D]"""
        x = self.embed(token_ids)
        z_last = None
        for blk in self.backbone:
            x, z = blk(x, causal=True)
            z_last = z
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return x, logits, z_last

    def ingest(
        self, token_ids: torch.Tensor, n_latent: int = 0, write_mem: bool = True
    ) -> Dict[str, torch.Tensor]:
        """把一段输入写入 persistent_state + memory（Coconut latent 可选）。"""
        h, logits, z = self.encode_tokens(token_ids)
        last = h[:, -1]
        write_w = None
        if write_mem:
            self.mem_state, write_w = self.memory.write(self.mem_state, last)
        readout, read_w = self.memory.read(self.mem_state, last)
        last = last + readout
        fused = self._fuse_input(last)
        # Huginn adapter: 把旧状态与输入摘要拼起来再循环
        adapted = self.adapter(torch.cat([fused, last], dim=-1))
        state = self._recurrent_refine(adapted)
        # Coconut: 连续思维，hidden 直接作为下一步 embedding
        for _ in range(n_latent):
            thought = self.ln_f(state).unsqueeze(1)
            y = thought
            for blk in self.backbone:
                y, _ = blk(y, causal=False)
            y = self.ln_f(y[:, -1])
            state = self._recurrent_refine(self._fuse_input(y))
        self.persistent_state = state
        emit_logit = self.emit_head(state).squeeze(-1)
        return {
            "logits": logits,
            "hidden": h,
            "z": z,
            "write_w": write_w,
            "read_w": read_w,
            "emit_logit": emit_logit,
        }

    def idle_tick(self, n_steps: int = 1, do_ttt: bool = False) -> Dict[str, torch.Tensor]:
        """CT-LLM Euler 步 + Huginn 精炼。无 token 输出。"""
        dt = self.cfg.ode_dt
        for _ in range(n_steps):
            s = self.persistent_state
            vel = self.ode_net(s)
            g = torch.sigmoid(self.W_state_gate(s))
            s = s + g * dt * vel
            readout, _ = self.memory.read(self.mem_state, s)
            s = s + 0.25 * readout
            s = self._recurrent_refine(s, n_steps=1)
            self.persistent_state = s
            if do_ttt:
                self.ttt_reconstruction_step(s)
        emit_logit = self.emit_head(self.persistent_state).squeeze(-1)
        return {"emit_logit": emit_logit}

    @torch.no_grad()
    def ttt_reconstruction_step(self, state: torch.Tensor):
        """TTT-LM 最小形式：fast weight 拟合恒等（仅 idle 自监督）。"""
        blk = self.recurrent_block
        z = F.gelu(blk.W_up(blk.ln2(state)))
        pred = blk.W_down(z)
        grad_pred = 2 * (pred - state) / state.shape[-1]
        # dW_down: weight [D, d_ff], dL/dW = grad_pred^T z
        blk.W_down.weight.add_(-self.cfg.ttt_lr * (grad_pred.T @ z) / z.shape[0])

    @torch.no_grad()
    def inplace_ttt_ntp(self, z: torch.Tensor, next_embed: torch.Tensor):
        """In-Place TTT Eq.(1) 的单 token 形式：W_down += η V̂^T Z，V̂=下一 token embedding。"""
        blk = self.backbone[-1]
        # z: [B, L, d_ff] 用最后位置；next_embed: [B, D]
        z_last = z[:, -1]
        eta = self.cfg.ttt_lr
        blk.W_down.weight.add_(eta * (next_embed.T @ z_last) / z_last.shape[0])

    def decode_logits(self, state: Optional[torch.Tensor] = None) -> torch.Tensor:
        s = self.persistent_state if state is None else state
        readout, _ = self.memory.read(self.mem_state, s)
        s = self.ln_f(s + readout)
        return self.lm_head(s)

    def generate(self, max_new: int = 1, eos_id: int = 2) -> torch.Tensor:
        """从当前 persistent_state 贪心解码（属性答案为单 token）。"""
        b = self.persistent_state.shape[0]
        outs = [[] for _ in range(b)]
        for _ in range(max_new):
            logits = self.decode_logits()
            tok = torch.argmax(logits, dim=-1)
            for i in range(b):
                outs[i].append(int(tok[i].item()))
            if bool((tok == eos_id).all()):
                break
        t = max(len(o) for o in outs)
        arr = torch.full((b, t), eos_id, dtype=torch.long, device=self.persistent_state.device)
        for i, o in enumerate(outs):
            arr[i, : len(o)] = torch.tensor(o, device=arr.device)
        return arr

    def on_input(self, token_ids: torch.Tensor, output_tokens: bool = True, n_latent: int = 2):
        """与 continuous_lm_numpy.AlwaysOnLM.on_input 对齐的事件入口。"""
        self.ingest(token_ids, n_latent=n_latent, write_mem=True)
        if not output_tokens:
            return None
        return self.generate()

    def snapshot(self) -> Dict[str, np.ndarray]:
        s = self.persistent_state.detach().cpu().numpy()
        m = self.mem_state.detach().cpu().numpy()
        emit = torch.sigmoid(self.emit_head(self.persistent_state)).detach().cpu().numpy()
        gate = torch.sigmoid(self.W_state_gate(self.persistent_state)).detach().cpu().numpy()
        return {
            "state": s.copy(),
            "mem": m.copy(),
            "emit": emit.copy(),
            "gate": gate.copy(),
            "state_norm": np.linalg.norm(s, axis=-1),
            "mem_norm": np.linalg.norm(m, axis=-1),
        }


# ---------------------------------------------------------------------------
# 数据：记忆导向课程（Coconut stage + LiveMem turnover）
# ---------------------------------------------------------------------------

ATTRS = {
    "food": FOODS,
    "city": CITIES,
    "color": COLORS,
}


def fact_sentence(name: str, kind: str, val: str) -> str:
    if kind == "food":
        return f"{name} likes {val} ."
    if kind == "city":
        return f"{name} lives in {val} ."
    return f"{name} color is {val} ."


def question_sentence(name: str, kind: str) -> str:
    if kind == "food":
        return f"what does {name} like ?"
    if kind == "city":
        return f"where does {name} live ?"
    return f"what color is {name} ?"


def split_pairs(rng: np.random.Generator):
    """训练/测试切分 (name, kind, value)，测试对从未作为事实出现。"""
    all_pairs = []
    for name in NAMES:
        for kind, vals in ATTRS.items():
            for val in vals:
                all_pairs.append((name, kind, val))
    rng.shuffle(all_pairs)
    n_test = max(24, len(all_pairs) // 6)
    return all_pairs[n_test:], all_pairs[:n_test]


def sample_episode(rng: np.random.Generator, pool, n_facts: int = 2):
    # 同一 name+kind 不重复
    chosen = []
    used = set()
    tries = 0
    while len(chosen) < n_facts and tries < 80:
        tries += 1
        triple = pool[int(rng.integers(0, len(pool)))]
        key = (triple[0], triple[1])
        if key in used:
            continue
        used.add(key)
        chosen.append(triple)
    facts_txt = [fact_sentence(*t) for t in chosen]
    qs = []
    ans = []
    for name, kind, val in chosen:
        qs.append(question_sentence(name, kind))
        ans.append(val)
    return chosen, facts_txt, qs, ans


def ids_tensor(stoi, texts: List[str], device) -> torch.Tensor:
    seqs = [encode(stoi, t) for t in texts]
    m = max(len(s) for s in seqs)
    pad = stoi["<pad>"]
    arr = torch.full((len(seqs), m), pad, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = torch.tensor(s, device=device)
    return arr


def shift_ce(logits: torch.Tensor, tokens: torch.Tensor, pad_id: int) -> torch.Tensor:
    # predict token t from prefix < t
    if tokens.size(1) < 2:
        return logits.new_zeros(())
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        tokens[:, 1:].reshape(-1),
        ignore_index=pad_id,
    )


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

def curriculum_flags(step: int, total: int, rng: np.random.Generator):
    p = step / max(total, 1)
    if p < 0.35:
        return False, 0, 0  # turnover, n_latent, n_idle
    if p < 0.65:
        return bool(rng.random() < 0.5), 2, int(rng.integers(0, 2))
    return bool(rng.random() < 0.8), 2, int(rng.integers(1, 4))


def train_model(model: OnlineLM, stoi, train_pool, steps: int, device, seed: int = 42):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    pad_id = stoi["<pad>"]
    history = []
    model.train()
    batch_size = 16
    for step in range(1, steps + 1):
        opt.zero_grad()
        _, n_latent, n_idle = curriculum_flags(step, steps, rng)
        facts, qs0, a0, qs1, a1 = [], [], [], [], []
        for _ in range(batch_size):
            qs = []
            while len(qs) < 2:
                _, facts_txt, qs, ans = sample_episode(rng, train_pool, n_facts=2)
            facts.append(" ".join(facts_txt))
            qs0.append(qs[0])
            a0.append(ans[0])
            qs1.append(qs[1])
            a1.append(ans[1])

        model.reset_session(batch=batch_size, device=device)
        fact_ids = ids_tensor(stoi, facts, device)
        out = model.ingest(fact_ids, n_latent=0)
        lm_fact = shift_ce(out["logits"], fact_ids, pad_id)

        emit_terms = []
        if n_idle > 0:
            idle_out = model.idle_tick(n_steps=n_idle)
            emit_terms.append(
                F.binary_cross_entropy_with_logits(
                    idle_out["emit_logit"], torch.zeros_like(idle_out["emit_logit"])
                )
            )

        q_losses = []
        for qs, ans in ((qs0, a0), (qs1, a1)):
            q_ids = ids_tensor(stoi, qs, device)
            a_ids = ids_tensor(stoi, ans, device)
            q_out = model.ingest(q_ids, n_latent=n_latent, write_mem=False)
            emit_terms.append(
                F.binary_cross_entropy_with_logits(
                    q_out["emit_logit"], torch.ones_like(q_out["emit_logit"])
                )
            )
            q_losses.append(F.cross_entropy(model.decode_logits(), a_ids[:, 0]))
            model.ingest(a_ids, n_latent=0)

        loss = lm_fact * 0.35 + torch.stack(q_losses).mean()
        if emit_terms:
            loss = loss + 0.15 * torch.stack(emit_terms).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(float(loss.item()))
        if step % 50 == 0 or step == 1:
            print(f"  train step {step:4d}/{steps}  loss={loss.item():.4f}", flush=True)
    return history


# ---------------------------------------------------------------------------
# 评测
# ---------------------------------------------------------------------------

@torch.no_grad()
def recall_accuracy(model, stoi, itos, pool, n: int, turnover: bool, n_idle: int, device, seed: int):
    rng = np.random.default_rng(seed)
    model.eval()
    ok = 0
    examples = []
    for i in range(n):
        chosen, facts_txt, qs, ans = sample_episode(rng, pool, n_facts=2)
        model.reset_session(batch=1, device=device)
        fact_ids = ids_tensor(stoi, [" ".join(facts_txt)], device)
        model.ingest(fact_ids, n_latent=2)
        if n_idle:
            model.idle_tick(n_steps=n_idle)
        # turnover：不再把 facts 拼进 question（本来就没拼）。额外扰动：再 idle。
        q_ids = ids_tensor(stoi, [qs[0]], device)
        model.ingest(q_ids, n_latent=2, write_mem=False)
        gen = model.generate(max_new=3, eos_id=stoi["<eos>"])
        pred = decode(itos, gen[0].tolist())
        gold = ans[0]
        hit = gold in pred.split()
        ok += int(hit)
        if i < 6:
            examples.append(
                {
                    "facts": " | ".join(facts_txt),
                    "question": qs[0],
                    "gold": gold,
                    "pred": pred,
                    "hit": hit,
                    "turnover": turnover,
                    "idle": n_idle,
                }
            )
    return ok / n, examples


@torch.no_grad()
def silent_then_query(model, stoi, itos, triple, device):
    """沉默摄入事实，稍后才提问（output_tokens=False 的语义）。"""
    model.eval()
    model.reset_session(batch=1, device=device)
    name, kind, val = triple
    fact = fact_sentence(name, kind, val)
    model.ingest(ids_tensor(stoi, [fact], device), n_latent=2)
    model.idle_tick(n_steps=4)
    q = question_sentence(name, kind)
    model.ingest(ids_tensor(stoi, [q], device), n_latent=2, write_mem=False)
    gen = decode(itos, model.generate(max_new=3, eos_id=stoi["<eos>"])[0].tolist())
    return fact, q, val, gen, val in gen.split()


@torch.no_grad()
def ttt_adaptation_test(model, stoi, itos, triple, device):
    """In-Place TTT：见过事实 token 后，W_down 更新是否改变下一 token 偏好。"""
    model.eval()
    name, kind, val = triple
    fact = fact_sentence(name, kind, val)
    ids = ids_tensor(stoi, [fact], device)
    fast = model.backbone[-1].W_down.weight
    saved = fast.detach().clone()

    def probe():
        model.reset_session(batch=1, device=device)
        model.ingest(ids, n_latent=0)
        q_ids = ids_tensor(stoi, [question_sentence(name, kind)], device)
        model.ingest(q_ids, n_latent=2, write_mem=False)
        logits = model.decode_logits()[0]
        return float(logits[stoi[val]].item())

    before = probe()
    model.reset_session(batch=1, device=device)
    out = model.ingest(ids, n_latent=0)
    next_id = stoi[val]
    model.inplace_ttt_ntp(out["z"], model.embed(torch.tensor([next_id], device=device)))
    q_ids = ids_tensor(stoi, [question_sentence(name, kind)], device)
    model.ingest(q_ids, n_latent=2, write_mem=False)
    after = float(model.decode_logits()[0, stoi[val]].item())
    fast.copy_(saved)
    return before, after, after - before


# ---------------------------------------------------------------------------
# 可视化
# ---------------------------------------------------------------------------

def pca2(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    return X @ vt[:2].T


@torch.no_grad()
def run_traced_session(model, stoi, itos, facts, questions, device) -> List[dict]:
    model.eval()
    model.reset_session(batch=1, device=device)
    log = []
    t = 0

    def rec(event, tokens_in="", tokens_out=""):
        nonlocal t
        snap = model.snapshot()
        log.append(
            {
                "t": t,
                "event": event,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "state": snap["state"][0],
                "mem": snap["mem"][0],
                "emit": float(snap["emit"][0]),
                "gate": float(snap["gate"][0]),
                "state_norm": float(snap["state_norm"][0]),
                "mem_slot_norm": snap["mem_norm"][0],
            }
        )
        t += 1

    rec("boot")
    for i in range(5):
        model.idle_tick(n_steps=1)
        rec(f"idle_boot_{i+1}")
    for i, f in enumerate(facts):
        model.ingest(ids_tensor(stoi, [f], device), n_latent=2)
        rec("ingest_fact", tokens_in=f)
        for j in range(3):
            model.idle_tick(n_steps=1)
            rec(f"idle_after_fact{i+1}_{j+1}")
    rec("turnover")  # 标记：此后提问不再携带事实 token
    for q in questions:
        model.ingest(ids_tensor(stoi, [q], device), n_latent=2, write_mem=False)
        rec("question", tokens_in=q)
        gen = decode(itos, model.generate(max_new=3, eos_id=stoi["<eos>"])[0].tolist())
        rec("generate", tokens_in=q, tokens_out=gen)
        model.idle_tick(n_steps=2)
        rec("idle_after_answer")
    return log


def plot_traces(log: List[dict], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    states = np.stack([e["state"] for e in log], axis=0)
    xy = pca2(states)
    events = [e["event"] for e in log]
    colors = []
    for e in events:
        if e.startswith("idle"):
            colors.append("#7aa2c8")
        elif "fact" in e or e == "ingest_fact":
            colors.append("#d95f02")
        elif e in ("question", "generate"):
            colors.append("#1b9e77")
        elif e == "turnover":
            colors.append("#e7298a")
        else:
            colors.append("#999999")

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.plot(xy[:, 0], xy[:, 1], color="#bbbbbb", lw=1, zorder=1)
    ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=36, zorder=2)
    for i, e in enumerate(log):
        if e["event"] in ("boot", "ingest_fact", "turnover", "question", "generate"):
            ax.annotate(
                e["event"],
                (xy[i, 0], xy[i, 1]),
                fontsize=7,
                xytext=(4, 4),
                textcoords="offset points",
            )
    ax.set_title("Persistent-state trajectory (PCA-2)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "state_pca.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(states.T, aspect="auto", interpolation="nearest", cmap="coolwarm")
    ax.set_title("State dimensions over session time")
    ax.set_xlabel("tick")
    ax.set_ylabel("dim")
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "state_heatmap.png"), dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ts = [e["t"] for e in log]
    ax.plot(ts, [e["state_norm"] for e in log], label="||state||", color="#1f77b4")
    ax.plot(ts, [e["emit"] for e in log], label="P(emit)", color="#d62728")
    ax.plot(ts, [e["gate"] for e in log], label="state gate", color="#2ca02c")
    for e in log:
        if e["event"] in ("ingest_fact", "turnover", "question", "generate"):
            ax.axvline(e["t"], color="#dddddd", lw=0.8)
    ax.legend()
    ax.set_title("Norm / emit / gate")
    ax.set_xlabel("tick")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "gates.png"), dpi=140)
    plt.close(fig)

    slot = np.stack([e["mem_slot_norm"] for e in log], axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for s in range(slot.shape[1]):
        ax.plot(ts, slot[:, s], label=f"slot {s}")
    ax.legend(ncol=3, fontsize=8)
    ax.set_title("LiveMem-style slot L2 norms")
    ax.set_xlabel("tick")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "memory_slots.png"), dpi=140)
    plt.close(fig)

    # 事实锚点：第一次 ingest 后的 state，之后每步余弦
    fact_idx = [i for i, e in enumerate(log) if e["event"] == "ingest_fact"]
    if fact_idx:
        fig, ax = plt.subplots(figsize=(8.5, 4.0))
        for k, idx in enumerate(fact_idx):
            anchor = states[idx]
            sims = states @ anchor / (np.linalg.norm(states, axis=1) * np.linalg.norm(anchor) + 1e-8)
            ax.plot(ts, sims, label=f"cos to fact{k+1} state")
        ax.set_ylim(-1.05, 1.05)
        ax.legend()
        ax.set_title("Memory persistence: cosine to fact-encoding states")
        ax.set_xlabel("tick")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "cosine_memory.png"), dpi=140)
        plt.close(fig)


def plot_training(history, out_dir):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(history, color="#333333", lw=1)
    if len(history) > 20:
        k = 20
        sm = np.convolve(history, np.ones(k) / k, mode="valid")
        ax.plot(range(k - 1, len(history)), sm, color="#d62728", lw=2, label="ma20")
        ax.legend()
    ax.set_title("Training loss")
    ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "train_loss.png"), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-n", type=int, default=40)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    os.makedirs(VIZ_DIR, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")
    stoi, itos = build_vocab()
    rng = np.random.default_rng(args.seed)
    train_pool, test_pool = split_pairs(rng)

    print("=" * 68)
    print(" Online LM  |  Coconut + Huginn + LiveMem + TTT + CT-ODE")
    print(f" vocab={len(stoi)}  train_pairs={len(train_pool)}  test_pairs={len(test_pool)}")
    print("=" * 68)

    cfg = OnlineConfig()
    model = OnlineLM(len(stoi), cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f" parameters: {n_params:,}")
    ckpt = os.path.join(VIZ_DIR, "online_lm.pt")
    history = []

    if args.skip_train and os.path.exists(ckpt):
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        print(f" loaded {ckpt} (skip train)")
    else:
        print("\n[train] Coconut-style curriculum → LiveMem turnover")
        history = train_model(model, stoi, train_pool, args.steps, device, seed=args.seed)
        torch.save({"model": model.state_dict(), "stoi": stoi, "itos": itos, "cfg": cfg.__dict__}, ckpt)
        plot_training(history, VIZ_DIR)
        print(f" saved {ckpt}")

    print("\n[eval] in-session recall  (facts ingested, then asked; no fact tokens in question)")
    acc_in, ex_in = recall_accuracy(
        model, stoi, itos, test_pool, args.eval_n, True, n_idle=0, device=device, seed=1
    )
    acc_idle, ex_idle = recall_accuracy(
        model, stoi, itos, test_pool, args.eval_n, True, n_idle=6, device=device, seed=2
    )
    acc_train, _ = recall_accuracy(
        model, stoi, itos, train_pool, args.eval_n, True, n_idle=2, device=device, seed=3
    )
    print(f"  held-out pairs, idle=0 : {acc_in:.2%}")
    print(f"  held-out pairs, idle=6 : {acc_idle:.2%}")
    print(f"  train pairs,    idle=2 : {acc_train:.2%}")
    print("  examples (held-out, idle=0):")
    for e in ex_in[:4]:
        print(f"    facts: {e['facts']}")
        print(f"    Q: {e['question']}  gold={e['gold']}  pred={e['pred']}  {'OK' if e['hit'] else 'MISS'}")

    print("\n[eval] silent ingest → idle → query")
    silent_hits = 0
    silent_n = min(12, len(test_pool))
    for triple in test_pool[:silent_n]:
        fact, q, gold, pred, hit = silent_then_query(model, stoi, itos, triple, device)
        silent_hits += int(hit)
        if silent_hits <= 3 or not hit:
            print(f"    {fact}  →  {q}  gold={gold} pred={pred} {'OK' if hit else 'MISS'}")
    print(f"  silent-memory accuracy: {silent_hits / silent_n:.2%}")

    print("\n[eval] In-Place TTT  (NTP-aligned W_down update)")
    deltas = []
    for triple in test_pool[:8]:
        b, a, dlt = ttt_adaptation_test(model, stoi, itos, triple, device)
        deltas.append(dlt)
        print(f"    {triple}: logit {b:.3f} → {a:.3f}  Δ={dlt:+.3f}")
    print(f"  mean Δ gold-logit after TTT: {float(np.mean(deltas)):+.3f}")

    print("\n[viz] traced always-on session")
    demo_facts = [
        fact_sentence(*test_pool[0]),
        fact_sentence(*test_pool[1]),
    ]
    demo_qs = [
        question_sentence(test_pool[0][0], test_pool[0][1]),
        question_sentence(test_pool[1][0], test_pool[1][1]),
    ]
    log = run_traced_session(model, stoi, itos, demo_facts, demo_qs, device)
    plot_traces(log, VIZ_DIR)
    # 文本轨迹
    print("  session:")
    for e in log:
        extra = ""
        if e["tokens_in"]:
            extra += f"  in={e['tokens_in']}"
        if e["tokens_out"]:
            extra += f"  out={e['tokens_out']}"
        print(
            f"    t={e['t']:02d} {e['event']:22s}  ||s||={e['state_norm']:.3f}  "
            f"P(emit)={e['emit']:.2f}{extra}"
        )

    report = {
        "params": n_params,
        "steps": args.steps,
        "acc_heldout_idle0": acc_in,
        "acc_heldout_idle6": acc_idle,
        "acc_train_idle2": acc_train,
        "acc_silent": silent_hits / silent_n,
        "ttt_mean_delta": float(np.mean(deltas)),
        "demo_facts": demo_facts,
        "demo_questions": demo_qs,
        "final_loss": history[-1] if history else None,
        "figures": [
            "viz/train_loss.png",
            "viz/state_pca.png",
            "viz/state_heatmap.png",
            "viz/gates.png",
            "viz/memory_slots.png",
            "viz/cosine_memory.png",
        ],
    }
    with open(os.path.join(VIZ_DIR, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("\n figures:", ", ".join(report["figures"]))
    print("=" * 68)


if __name__ == "__main__":
    main()
