"""
类脑内源开口驱力：表征特征检测 → 是否主动开口。

理论锚点（非秒表）：
  1) Pathak et al. 2017 ICM — 前向动力学预测误差 → curiosity（求知欲）
  2) Friston Active Inference / Free Energy — 预测编码 surprise、epistemic value
  3) Inner Thoughts (Liu et al. 2025) — 内言形成 + 内源动机评估
     （relevance / information-gap / expected-impact / urgency）→ 参与决策
  4) Berlyne epistemic curiosity — 信息缺口驱动表达
  5) 自适应阈 + 不应期 — 相对自身基线，而非固定 12s/30s

本模块不替代 generate；只输出 should_speak 与可解释特征。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Set

import torch
import torch.nn.functional as F


@dataclass
class SpeakDriveConfig:
    phi_dim: int = 64
    fwd_lr: float = 0.12
    state_ema: float = 0.94
    logit_ema: float = 0.90
    score_ema: float = 0.92
    # 融合权重（和可 >1，再经 soft clamp）
    w_curiosity: float = 0.18
    w_novelty: float = 0.12
    w_surprise: float = 0.18
    w_epistemic: float = 0.10
    w_crystal: float = 0.18
    w_relevance: float = 0.10
    w_impact: float = 0.08
    w_urgency: float = 0.08
    # 决策
    hard_floor: float = 0.42
    adaptive_margin: float = 0.03
    urgency_tau: float = 28.0  # ticks → soft social homeostasis
    thought_hist: int = 8
    refractory_default: int = 28


class SpeakDriveDetector:
    """
    Online feature detector over Coconut latent state + logits.
    Maintains a low-dim ICM forward model and Inner-Thoughts-style evaluators.
    """

    def __init__(self, hidden: int, device: torch.device, cfg: Optional[SpeakDriveConfig] = None):
        self.hidden = int(hidden)
        self.device = device
        self.cfg = cfg or SpeakDriveConfig()
        d = min(self.cfg.phi_dim, self.hidden)
        self.phi_dim = d
        # Fixed random projection φ(s)=P s  (ICM feature space; Pathak: avoid raw high-dim noise)
        g = torch.Generator(device="cpu")
        g.manual_seed(20260326)
        P = torch.randn(d, self.hidden, generator=g)
        P = P / (P.norm(dim=1, keepdim=True) + 1e-6)
        self.P = P.to(device=device, dtype=torch.float32)
        # Forward dynamics: φ̂_{t+1} = W φ_t + b  (online LMS)
        self.W = torch.eye(d, device=device, dtype=torch.float32) * 0.5
        self.b = torch.zeros(d, device=device, dtype=torch.float32)
        self._phi_prev: Optional[torch.Tensor] = None
        self._state_ema: Optional[torch.Tensor] = None
        self._prev_state: Optional[torch.Tensor] = None
        self._logit_ema: Optional[torch.Tensor] = None
        self._user_anchor: Optional[torch.Tensor] = None
        self._err_ema: float = 0.0
        self._score_ema: float = 0.0
        self._ticks_since_overt: int = 0
        self._speak_refractory: int = 0
        self._thought_sets: Deque[Set[int]] = deque(maxlen=self.cfg.thought_hist)
        self.last: Dict[str, float] = {}

    def reset(self):
        d = self.phi_dim
        self.W = torch.eye(d, device=self.device, dtype=torch.float32) * 0.5
        self.b = torch.zeros(d, device=self.device, dtype=torch.float32)
        self._phi_prev = None
        self._state_ema = None
        self._prev_state = None
        self._logit_ema = None
        self._user_anchor = None
        self._err_ema = 0.0
        self._score_ema = 0.0
        self._ticks_since_overt = 0
        self._speak_refractory = 0
        self._thought_sets.clear()
        self.last = {}

    def note_overt_turn(self, state: Optional[torch.Tensor] = None):
        """User or assistant overt speech → reset social homeostasis; refresh relevance anchor."""
        self._ticks_since_overt = 0
        if state is not None:
            s = state.detach().float().reshape(-1)
            if s.numel() == self.hidden:
                self._user_anchor = s.clone()

    def mark_spoke(self, refractory_ticks: Optional[int] = None):
        r = self.cfg.refractory_default if refractory_ticks is None else int(refractory_ticks)
        self._speak_refractory = max(r, 1)
        self._ticks_since_overt = 0

    def _phi(self, s: torch.Tensor) -> torch.Tensor:
        return self.P @ s

    def _icm_step(self, s: torch.Tensor) -> tuple[float, float]:
        """
        Pathak ICM-style curiosity on residual dynamics in φ-space:
          Δφ ≈ f(φ_t) ; curiosity ∝ ||Δφ - f(φ_t)||
        Residual form matches Coconut idle's local evolution better than absolute φ.
        """
        phi = self._phi(s)
        curiosity = 0.0
        progress = 0.0
        if self._phi_prev is not None:
            dphi = phi - self._phi_prev
            pred_d = self.W @ self._phi_prev + self.b
            err_vec = dphi - pred_d
            err = float(err_vec.norm())
            # relative surprise vs recent error baseline（滤掉 Coconut 常态抖动）
            base = max(self._err_ema, 1e-4)
            relative = (err - base) / (base + 1e-4)
            curiosity = float(torch.sigmoid(torch.tensor(relative)))  # ~0.5 when on-baseline
            # map: on-baseline→中性；高于基线→好奇升高
            curiosity = float(max(0.0, (curiosity - 0.5) * 2.0))  # ∈ [0,1]
            progress = float(base - err)
            self._err_ema = 0.88 * self._err_ema + 0.12 * err if self._err_ema > 0 else err
            lr = self.cfg.fwd_lr
            step = err_vec.clamp(-1.5, 1.5)
            self.W = self.W + lr * torch.outer(step, self._phi_prev)
            self.b = self.b + lr * step
            with torch.no_grad():
                nrm = float(self.W.norm())
                if nrm > 6.0:
                    self.W *= 6.0 / nrm
        self._phi_prev = phi.detach().clone()
        return curiosity, progress

    def _thought_crystal(self, logits: Optional[torch.Tensor]) -> tuple[float, float, float]:
        """
        Inner Thoughts: thought formation → crystallization.
        Returns (peakiness, crystallize, surprise_kl).
        """
        peakiness = 0.0
        crystallize = 0.0
        surprise = 0.0
        if logits is None:
            return peakiness, crystallize, surprise
        logits_f = logits.float().reshape(-1)
        p = F.softmax(logits_f, dim=0)
        eps = 1e-8
        ent = float(-(p * (p + eps).log()).sum())
        peakiness = float(p.max()) * float(1.0 / (1.0 + ent / 12.0))

        topk = torch.topk(logits_f, k=min(8, logits_f.numel()))
        ids: Set[int] = set(int(i) for i in topk.indices.tolist())
        if self._thought_sets:
            # Jaccard stability across recent latent top-tokens
            overlaps = []
            for prev in self._thought_sets:
                inter = len(ids & prev)
                union = len(ids | prev) or 1
                overlaps.append(inter / union)
            stability = float(sum(overlaps) / len(overlaps))
            crystallize = stability * peakiness
        self._thought_sets.append(ids)

        # Predictive-coding surprise: KL(p || q_ema)
        if self._logit_ema is None or self._logit_ema.numel() != logits_f.numel():
            self._logit_ema = logits_f.detach().clone()
        else:
            q = F.softmax(self._logit_ema, dim=0)
            # KL(p||q) = Σ p (log p - log q)
            surprise = float((p * ((p + eps).log() - (q + eps).log())).sum().clamp(min=0.0))
            surprise = float(torch.tanh(torch.tensor(surprise / 4.0)))
            self._logit_ema = self.cfg.logit_ema * self._logit_ema + (1.0 - self.cfg.logit_ema) * logits_f.detach()
        return peakiness, crystallize, surprise

    def update(
        self,
        state: torch.Tensor,
        logits: Optional[torch.Tensor] = None,
        mem_energy: float = 0.0,
        has_dialogue_ctx: bool = False,
    ) -> Dict[str, float]:
        """
        One idle / coconut tick → drive features + should_speak.
        """
        s = state.detach().float().reshape(-1)
        if s.numel() != self.hidden:
            self.last = {"score": 0.0, "should_speak": 0.0}
            return self.last

        if self._state_ema is None or self._prev_state is None:
            self._state_ema = s.clone()
            self._prev_state = s.clone()
            self._phi_prev = self._phi(s).detach().clone()
            self.last = {
                "score": 0.0,
                "delta": 0.0,
                "novelty": 0.0,
                "curiosity": 0.0,
                "progress": 0.0,
                "surprise": 0.0,
                "epistemic": 0.0,
                "peakiness": 0.0,
                "crystallize": 0.0,
                "relevance": 0.0,
                "impact": 0.0,
                "urgency": 0.0,
                "mem_energy": float(mem_energy),
                "should_speak": 0.0,
                "refractory": float(self._speak_refractory),
                "threshold": float(self.cfg.hard_floor),
            }
            return self.last

        eps = 1e-6
        cfg = self.cfg
        delta = float(torch.norm(s - self._prev_state) / (torch.norm(s) + eps))
        novelty = float(torch.norm(s - self._state_ema) / (torch.norm(self._state_ema) + eps))
        self._state_ema = cfg.state_ema * self._state_ema + (1.0 - cfg.state_ema) * s
        self._prev_state = s.clone()

        curiosity, progress = self._icm_step(s)
        peakiness, crystallize, surprise = self._thought_crystal(logits)

        # Active-inference epistemic value: high curiosity that is still learnable
        epistemic = float(
            curiosity * (0.45 + 0.55 * float(torch.sigmoid(torch.tensor(progress * 4.0))))
        )

        # Inner Thoughts · relevance: still near post-user anchor
        relevance = 0.0
        if self._user_anchor is not None:
            relevance = float(
                F.cosine_similarity(s.unsqueeze(0), self._user_anchor.unsqueeze(0), dim=-1).clamp(0, 1)
            )

        # expected impact ≈ crystallized intention + mem energy (richer working memory)
        mem_term = float(torch.tanh(torch.tensor(mem_energy / 4.0)))
        impact = 0.65 * crystallize + 0.35 * mem_term

        # social homeostasis urgency (soft; not a hard timer gate)
        self._ticks_since_overt += 1
        urgency = float(torch.tanh(torch.tensor(self._ticks_since_overt / max(cfg.urgency_tau, 1.0))))

        # weighted fusion（curiosity 已 ∈[0,1)）
        score = (
            cfg.w_curiosity * curiosity
            + cfg.w_novelty * min(novelty * 6.0, 1.5)
            + cfg.w_surprise * surprise
            + cfg.w_epistemic * min(epistemic, 1.5)
            + cfg.w_crystal * min(crystallize * 3.0, 1.5)
            + cfg.w_relevance * relevance
            + cfg.w_impact * impact
            + cfg.w_urgency * urgency
            + 0.08 * min(delta * 8.0, 1.2)  # residual motion cue
        )

        if self._speak_refractory > 0:
            self._speak_refractory -= 1

        # adaptive threshold：用「更新前」的 score EMA，避免当前分被吸入基线后永远够不着
        prev_ema = float(self._score_ema) if self._score_ema > 0 else float(score)
        urgency_ease = 1.0 - 0.4 * urgency
        thresh = max(
            cfg.hard_floor * (1.0 - 0.25 * urgency),
            cfg.hard_floor * 0.75,
            prev_ema + cfg.adaptive_margin * urgency_ease,
        )
        # 二次门控：至少有一类「想法成型 / 好奇 / 惊讶」信号
        motive_ok = bool(
            crystallize >= 0.015 or curiosity >= 0.06 or surprise >= 0.12 or urgency >= 0.85
        )
        should = bool(
            has_dialogue_ctx
            and self._speak_refractory == 0
            and score >= thresh
            and motive_ok
        )
        # 高紧迫 + 有惊讶/结晶时，允许略低于自适应阈（仍须过 hard_floor）
        if (
            not should
            and has_dialogue_ctx
            and self._speak_refractory == 0
            and urgency >= 0.9
            and score >= cfg.hard_floor * 0.95
            and (surprise >= 0.35 or crystallize >= 0.02 or curiosity >= 0.08)
        ):
            should = True
        if self._score_ema <= 0:
            self._score_ema = score
        else:
            self._score_ema = cfg.score_ema * self._score_ema + (1.0 - cfg.score_ema) * score

        self.last = {
            "score": float(score),
            "delta": delta,
            "novelty": novelty,
            "curiosity": float(curiosity),
            "progress": float(progress),
            "surprise": float(surprise),
            "epistemic": float(epistemic),
            "peakiness": float(peakiness),
            "crystallize": float(crystallize),
            "relevance": float(relevance),
            "impact": float(impact),
            "urgency": float(urgency),
            "mem_energy": float(mem_energy),
            "should_speak": 1.0 if should else 0.0,
            "refractory": float(self._speak_refractory),
            "threshold": float(thresh),
        }
        return self.last
