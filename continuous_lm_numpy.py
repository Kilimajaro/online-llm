"""
================================================================================
Always-On LLM (NumPy 纯实现)：最少改动实现"持续内部演化 + 事件驱动输出"
================================================================================

对应论文/研究方向：
  - Coconut (Chain of Continuous Thought, Hao et al. 2024, Meta FAIR)
  - Latent Recurrent Depth (Geiping et al. 2025)
  - TTT-LM / In-Place TTT (Sun et al. 2024; ByteDance 2026)
  - LiveMem (2026) — 持续运行的 LLM 的状态连续性
  - CT-LLM (ICML 2026) — 将文本生成建模为连续时间隐动力学

核心设计：
  persistent_state: 永不重置的 [D] 向量 —— "当前的持续表征"
  idle_tick():      无输入时，recurrent block 反复精炼 state（纯隐空间，无 token）
  on_input():       事件到达 → 融合输入 → 内循环 → 按需输出
================================================================================
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


# ============================================================================
# 工具函数
# ============================================================================

def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Layer normalization along last axis"""
    mu = x.mean(axis=-1, keepdims=True)
    sigma = x.std(axis=-1, keepdims=True)
    return (x - mu) / (sigma + eps)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)))


def multihead_attention(x: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray, num_heads: int) -> np.ndarray:
    """简化版 multi-head self-attention（x: [L, D]）"""
    D = x.shape[-1]
    d_h = D // num_heads
    L = x.shape[0]
    Q = x @ W_q                     # [L, D]
    K = x @ W_k
    V = x @ W_v
    # 分头: [L, num_heads, d_h]
    Q = Q.reshape(L, num_heads, d_h).transpose(1, 0, 2)
    K = K.reshape(L, num_heads, d_h).transpose(1, 0, 2)
    V = V.reshape(L, num_heads, d_h).transpose(1, 0, 2)
    # 缩放点积
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_h)   # [H, L, L]
    attn = softmax(scores)
    out = attn @ V                                        # [H, L, D_h]
    out = out.transpose(1, 0, 2).reshape(L, D)            # [L, D]
    return out


# ============================================================================
# 极简 Transformer Block
# ============================================================================

class TransformerBlock:
    """一个可复用的 Transformer block；实际中 = 现有 LLM 的任意一层"""

    def __init__(self, D: int, num_heads: int = 4, rng: np.random.Generator = None):
        if rng is None:
            rng = np.random.default_rng(42)
        self.D = D
        self.num_heads = num_heads

        # Attention 参数
        self.W_q = rng.standard_normal((D, D)) * 0.02
        self.W_k = rng.standard_normal((D, D)) * 0.02
        self.W_v = rng.standard_normal((D, D)) * 0.02
        self.W_o = rng.standard_normal((D, D)) * 0.02

        # MLP 参数
        self.W1 = rng.standard_normal((D, D * 4)) * 0.02
        self.b1 = np.zeros(D * 4)
        self.W2 = rng.standard_normal((D * 4, D)) * 0.02
        self.b2 = np.zeros(D)

        # LayerNorm "参数"（此处用无参数的 ln）
        self.rng = rng

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: [L, D] 或 [1, D]"""
        # Self-attention + 残差
        attn_out = multihead_attention(x, self.W_q, self.W_k, self.W_v, self.num_heads)
        attn_out = attn_out @ self.W_o
        x = x + attn_out
        x = layer_norm(x)

        # MLP + 残差
        h = gelu(x @ self.W1 + self.b1)
        mlp_out = h @ self.W2 + self.b2
        x = x + mlp_out
        x = layer_norm(x)
        return x


# ============================================================================
# 核心：Always-On LM
# ============================================================================

@dataclass
class Config:
    D: int = 64
    vocab_size: int = 100
    num_backbone_layers: int = 2
    recurrent_steps: int = 3       # 每次内循环的迭代次数
    fast_lr: float = 1e-3


class AlwaysOnLM:
    """
    最少改动的"常驻 LLM"：

    标准 LM:  embed → blocks → lm_head → token
    本模型 +:
      - persistent_state: [D]   永不被重置
      - idle_tick()             无输入时的隐空间自演化
      - on_input()              事件到达 → 融合 → 循环 → 输出
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        rng = np.random.default_rng(42)

        # ---- 原有 LLM 组件（假设已预训练）----
        self.embed = rng.standard_normal((cfg.vocab_size, cfg.D)) * 0.1
        self.lm_head = rng.standard_normal((cfg.D, cfg.vocab_size)) * 0.1

        self.backbone = [TransformerBlock(cfg.D, rng=rng) for _ in range(cfg.num_backbone_layers)]

        # ---- 最少改动新增 ----

        # [新增 1] 内循环 block（工程上可直接 = backbone[-1]，零新增参数）
        self.recurrent_block = TransformerBlock(cfg.D, rng=rng)

        # [新增 2] 输入融合门：如何混合"新输入"与"旧状态"
        self.W_gate = rng.standard_normal((cfg.D * 2, cfg.D)) * 0.02
        self.b_gate = np.zeros(cfg.D)

        # [新增 3] 演化速度门（防止 idle loop 发散）
        self.W_state_gate = rng.standard_normal((cfg.D, 1)) * 0.02
        self.b_state_gate = np.zeros(1)

        # [新增 4] TTT fast weights（可在线更新的小矩阵）
        self.fast_weight = np.zeros((cfg.D, cfg.D))

        # [持久状态] —— 核心！永不重置
        self.persistent_state: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _ensure_state(self, D: int):
        if self.persistent_state is None:
            # 用小随机值初始化 → idle loop 从一开始就有非平凡动力学
            self.persistent_state = np.random.default_rng(123).standard_normal(D) * 0.1

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def _recurrent_refine(self, state: np.ndarray, steps: int) -> np.ndarray:
        """
        ★ 核心内循环 ★
        将 state 反复通过 recurrent block —— 持续表征的自我精炼
        不产生任何 token，不接触外部世界
        """
        for _ in range(steps):
            new_state = self.recurrent_block.forward(state.reshape(1, -1)).reshape(-1)
            # 门控残差：控制演化速度
            gate = self._sigmoid(new_state @ self.W_state_gate + self.b_state_gate).squeeze()
            state = gate * new_state + (1 - gate) * state
        return state

    def _ttt_step(self, state: np.ndarray):
        """
        Test-Time Training：用当前状态作为自监督信号微调 fast_weight
        这是"参数持续学习"的最小实现
        """
        # 目标：fast_weight @ state ≈ state（恒等映射 + 微小扰动）
        pred = self.fast_weight @ state
        loss_grad_wrt_pred = 2 * (pred - state) / state.shape[0]
        # ∂loss/∂fast_weight = grad @ state.T
        grad = np.outer(loss_grad_wrt_pred, state)
        self.fast_weight -= self.cfg.fast_lr * grad

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------

    def idle_tick(self, do_ttt: bool = False):
        """
        ★ 无输入时的"心跳" ★
        - 持续精炼 persistent_state
        - 可选：执行 TTT 自训练
        - 零 token 输出
        """
        self._ensure_state(self.cfg.D)   # 惰性初始化（非零 → 有动力学）
        self.persistent_state = self._recurrent_refine(self.persistent_state, self.cfg.recurrent_steps)
        if do_ttt:
            self._ttt_step(self.persistent_state)

    def on_input(self, input_ids: np.ndarray, output_tokens: bool = True, max_new_tokens: int = 5) -> Optional[np.ndarray]:
        """
        ★ 事件驱动入口 ★

        参数:
            input_ids:      [L] 新到达的 token id 序列
            output_tokens:  True → 自回归输出；False → 沉默（仅更新状态）
            max_new_tokens: 最大输出长度

        返回:
            若 output_tokens=True: [L + new_tokens]
            否则: None
        """
        D = self.cfg.D
        self._ensure_state(D)

        # ---- Step 1: 输入通过主干 ----
        x = self.embed[input_ids]                  # [L, D]
        for block in self.backbone:
            x = block.forward(x)

        # ---- Step 2: 与持久状态融合 ----
        input_summary = x[-1]                       # [D] 取最后位置作为摘要
        fused = np.concatenate([input_summary, self.persistent_state])
        gate = self._sigmoid(fused @ self.W_gate + self.b_gate)
        fused_state = gate * input_summary + (1 - gate) * self.persistent_state

        # ---- Step 3: 内循环精炼 ----
        fused_state = self._recurrent_refine(fused_state, self.cfg.recurrent_steps)
        self.persistent_state = fused_state

        # ---- Step 4: 按需输出 ----
        if not output_tokens:
            return None

        # 极简自回归生成（greedy）
        generated = list(input_ids)
        current = fused_state.copy()
        for _ in range(max_new_tokens):
            logits = self.lm_head.T @ current      # [vocab_size]
            next_tok = int(np.argmax(logits))
            generated.append(next_tok)
            if next_tok == 0:                       # EOS
                break
            # 将新 token 继续演化
            tok_emb = self.embed[next_tok]
            current = self.recurrent_block.forward(current.reshape(1, -1)).reshape(-1)
            self.persistent_state = current

        return np.array(generated, dtype=np.int64)

    def reset(self):
        """重置持久状态"""
        self.persistent_state = None


# ============================================================================
# 演示
# ============================================================================

def main():
    np.random.seed(42)
    cfg = Config(D=64, vocab_size=50, num_backbone_layers=2, recurrent_steps=3)
    model = AlwaysOnLM(cfg)

    print("=" * 68)
    print(" Always-On LLM — 最少改动实现")
    print(" 核心：persistent_state 永不重置")
    print("   idle_tick()  = 无输入 → 隐空间自演化")
    print("   on_input()   = 有输入 → 融合 + 循环 + 按需输出")
    print("=" * 68)

    # ---- 阶段 1：idle ----
    print("\n[阶段 1] 系统启动，持续 idle（无输出，纯内部演化）")
    for t in range(6):
        model.idle_tick()
        n = np.linalg.norm(model.persistent_state)
        print(f"   tick {t+1:2d}:  ‖state‖ = {n:.4f}")

    # ---- 阶段 2：输入 1 ----
    print("\n[阶段 2] 事件：用户输入到达 → on_input(output_tokens=True)")
    inp1 = np.array([3, 7, 1, 42], dtype=np.int64)
    out1 = model.on_input(inp1, output_tokens=True, max_new_tokens=3)
    print(f"   输入 : {inp1.tolist()}")
    print(f"   输出 : {out1.tolist()}")

    # ---- 阶段 3：再次 idle（"消化"输入）----
    print("\n[阶段 3] 回归 idle —— 状态在持续演化（携带了输入 1 的记忆）")
    for t in range(5):
        before = np.linalg.norm(model.persistent_state)
        model.idle_tick()
        after = np.linalg.norm(model.persistent_state)
        print(f"   tick {t+1:2d}:  ‖state‖ = {after:.4f}   Δ={after - before:+.4f}")

    # ---- 阶段 4：输入 2 ----
    print("\n[阶段 4] 事件：第二个输入（状态已积累历史）")
    inp2 = np.array([5, 12, 8], dtype=np.int64)
    out2 = model.on_input(inp2, output_tokens=True, max_new_tokens=3)
    print(f"   输入 : {inp2.tolist()}")
    print(f"   输出 : {out2.tolist()}")

    # ---- 阶段 5：沉默模式 ----
    print("\n[阶段 5] 沉默模式：on_input(output_tokens=False)")
    print("   （输入被整合进隐空间，但不产生外部输出）")
    inp3 = np.array([20, 30], dtype=np.int64)
    result = model.on_input(inp3, output_tokens=False)
    print(f"   输出 : {result}  ← None（状态已更新但不发声）")
    print(f"   ‖state‖ 仍为 : {np.linalg.norm(model.persistent_state):.4f}")

    # ---- 阶段 6：idle + TTT ----
    print("\n[阶段 6] idle + TTT 自训练（fast_weight 在线更新）")
    for t in range(3):
        before = np.linalg.norm(model.fast_weight)
        model.idle_tick(do_ttt=True)
        after = np.linalg.norm(model.fast_weight)
        print(f"   tick {t+1:2d}:  ‖fast_weight‖ = {after:.4f}   Δ={after - before:+.6f}")

    print("\n" + "=" * 68)
    print(" 架构改动总结（最小化）:")
    print("   [1] +persistent_state      : 一个 [D] 向量，永不重置")
    print("   [2] +recurrent_block       : 可复用现有层（零新增参数）")
    print("   [3] +input_gate            : 融合新输入与旧状态")
    print("   [4] +state_gate            : 控制演化速度/休眠")
    print("   [5] +fast_weight (可选)     : TTT 在线自训练")
    print("   [6] +idle_tick() / on_input() API")
    print("=" * 68)


if __name__ == "__main__":
    main()
