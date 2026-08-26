"""Gated DeltaNet-2 (GDN2) — LiveMem eqs. (7)–(9).

For one recurrent head, state S ∈ R^{dk × dv}:
  S̄_t = Diag(exp(g_t)) S_{t-1}                         # forget (g_t ≤ 0)
  ρ_t  = w_t ⊙ v_t − S̄_t^⊤ (b_t ⊙ k_t)                 # erase & prepare
  S_t  = S̄_t + k_t ρ_t^⊤                                 # write
  r_t  = S_t^⊤ q_t                                       # read

Hatamizadeh et al. 2026 (GDN2); LiveMem Liu et al. 2026.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GDN2HeadBank(nn.Module):
    """Multi-head GDN2 over a sequence. State: [B, H, dk, dv]."""

    def __init__(self, d_model: int, n_heads: int = 4, d_k: int = 64, d_v: int = 64):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        self.q_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.g_proj = nn.Linear(d_model, n_heads, bias=True)          # log-decay ≤ 0 via softplus neg
        self.b_proj = nn.Linear(d_model, n_heads * d_k, bias=True)    # erase gate
        self.w_proj = nn.Linear(d_model, n_heads * d_v, bias=True)    # write gate
        self.out_proj = nn.Linear(n_heads * d_v, d_model, bias=False)
        # LiveMem: zero-init output so side branch starts as identity (attn only)
        nn.init.zeros_(self.out_proj.weight)
        # mild per-token forget: softplus(-5)≈0.0067 → retain≈0.993 / token (long-horizon LiveMem)
        nn.init.constant_(self.g_proj.bias, -5.0)

    def init_state(self, batch: int, device, dtype) -> torch.Tensor:
        return torch.zeros(batch, self.n_heads, self.d_k, self.d_v, device=device, dtype=dtype)

    def copy_attn_qkv_(self, q_w: torch.Tensor, k_w: torch.Tensor, v_w: torch.Tensor):
        """LiveMem: init side q/k/v from backbone attention (scaled slice)."""
        scale = 0.1
        with torch.no_grad():
            for dst, src in ((self.q_proj.weight, q_w), (self.k_proj.weight, k_w), (self.v_proj.weight, v_w)):
                rows = min(dst.shape[0], src.shape[0])
                cols = min(dst.shape[1], src.shape[1])
                dst[:rows, :cols].copy_(src[:rows, :cols].to(dst.dtype) * scale)

    def step(
        self, h: torch.Tensor, S: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single token. h: [B, D], S: [B, H, dk, dv] → r: [B, D], S_new."""
        B = h.shape[0]
        H, dk, dv = self.n_heads, self.d_k, self.d_v
        q = self.q_proj(h).view(B, H, dk)
        k = self.k_proj(h).view(B, H, dk)
        v = self.v_proj(h).view(B, H, dv)
        # stabilize associations (DeltaNet-style unit keys/queries)
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        v = v / math.sqrt(dv)
        # g ≤ 0
        g = -F.softplus(self.g_proj(h)).view(B, H, 1, 1)  # [B,H,1,1]
        b = torch.sigmoid(self.b_proj(h)).view(B, H, dk)  # erase
        w = torch.sigmoid(self.w_proj(h)).view(B, H, dv)  # write

        # (7) forget
        S_bar = torch.exp(g) * S
        # (8) erase & prepare: ρ = w⊙v − S̄^T (b⊙k)
        erased = b * k  # [B,H,dk]
        S_bar_T_erased = torch.einsum("bhkv,bhk->bhv", S_bar, erased)
        rho = w * v - S_bar_T_erased
        # (9) write
        S_new = S_bar + torch.einsum("bhk,bhv->bhkv", k, rho)
        S_new = torch.clamp(S_new, -20.0, 20.0)
        # read r = S^T q
        r_h = torch.einsum("bhkv,bhk->bhv", S_new, q)
        r = self.out_proj(r_h.reshape(B, H * dv))
        return r, S_new

    def forward_sequence(
        self, h: torch.Tensor, S: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """h: [B, L, D] → r: [B, L, D], S_final."""
        B, L, _ = h.shape
        if S is None:
            S = self.init_state(B, h.device, h.dtype)
        outs = []
        for t in range(L):
            r, S = self.step(h[:, t], S)
            outs.append(r)
        return torch.stack(outs, dim=1), S
