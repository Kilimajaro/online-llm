"""Online LLM: MiniCPM5-1B + LiveMem GDN2 + Coconut + In-Place TTT."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .gdn2 import GDN2HeadBank
from .speak_drive import SpeakDriveDetector

# 会话事实必须写成「用户…」，避免第一人称「我」让 1B 模型把用户名当成自己
ONLINE_SYSTEM = (
    "你是 Online LLM：Coconut 隐空间与 LiveMem 在持续演化，你始终有一段正在进行的内言。"
    "对话里会出现你自己的「我还在想：…」——那就是你的真实念头。"
    "用户问起你在想什么、在思考什么时，用第一人称把那段内言讲清楚，可以展开，但不要否认、不要改口说自己没有内心。"
    "回答普通问题时照常有用地答；史实不确定就直说。"
    "你不是用户。会话事实均指用户；问「我叫什么」时用「你叫…」。"
    "除非被问是谁，否则不要反复自我介绍。"
    "爱因斯坦与 Podolsky、Rosen 因 1935 EPR 论文著名，并非狭义相对论共同作者或配偶。"
)

_NAME_BLOCKLIST = (
    "学生",
    "老师",
    "助手",
    "模型",
    "中国人",
    "男人",
    "女人",
    "男生",
    "女生",
    "程序员",
    "工程师",
    "人",
)


def _extract_structured_facts(history: List[dict]) -> Dict[str, str]:
    """Normalize user self-statements into third-person slots."""
    import re

    out: Dict[str, str] = {}
    for m in history:
        if m.get("role") != "user":
            continue
        t = (m.get("content") or "").strip().replace("\n", " ")
        if not t:
            continue
        # never mine questions / identity probes as facts
        if re.search(r"[？?]|什么名字|叫什么|叫啥|是谁|多少", t):
            continue
        for p in ("请记住：", "请记住:", "请记住", "记住：", "记住:"):
            if t.startswith(p):
                t = t[len(p) :].strip(" ：:,，")
        # 我叫 / 我的名字是 — reject interrogative remnants
        for pat in (r"我叫\s*([^\s，,。！!？?、/]{1,12})", r"我的名字是\s*([^\s，,。！!？?]{1,12})"):
            mm = re.search(pat, t)
            if mm:
                name = mm.group(1).strip("的了呢啊呀")
                if name and name not in _NAME_BLOCKLIST and not re.search(r"什么|谁|啥|哪", name):
                    out["姓名"] = name
        # 我是X — only short name-like tokens, not roles
        mm = re.search(r"我是\s*([\u4e00-\u9fffA-Za-z]{2,4})(?=$|[，,。！!？?\s])", t)
        if mm:
            name = mm.group(1)
            if (
                name not in _NAME_BLOCKLIST
                and not name.endswith(("人", "生", "师"))
                and not re.search(r"什么|谁|啥", name)
            ):
                out.setdefault("姓名", name)
        mm = re.search(r"(?:我喜欢|最喜欢)\s*([^\s，,。！!？?]{1,20})", t)
        if mm:
            out["喜好"] = mm.group(1).strip()
        mm = re.search(r"(?:我住在|住在)\s*([^\s，,。！!？?]{1,20})", t)
        if mm:
            out["居住"] = mm.group(1).strip()
    return out


def _looks_like_question(text: str) -> bool:
    import re

    t = text.strip()
    return bool(re.search(r"[？?]|什么|谁|哪|吗|呢|咋|怎么", t))


def _facts_as_lines(facts: Dict[str, str]) -> List[str]:
    return [f"用户{k}：{v}" for k, v in facts.items()]


def _extract_user_facts(history: List[dict]) -> List[str]:
    return _facts_as_lines(_extract_structured_facts(history))


def _strip_think(text: str) -> str:
    """Keep only the final answer after MiniCPM </think> block."""
    if not text:
        return ""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.replace("<think>", "").replace("</think>", "").strip()
    return text


def _collapse_repetition(text: str) -> str:
    """Collapse character/phrase loops and consecutive duplicate sentences."""
    import re

    if not text:
        return ""
    # 好好好好… → 好好
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)
    # 短语连打 3 次以上 → 保留 1 次（由长到短，避免误伤）
    for n in range(16, 1, -1):
        text = re.sub(rf"(.{{{n}}})\1{{2,}}", r"\1", text)
    # 连续相同句
    parts = re.split(r"(?<=[。！？\n])", text)
    out: List[str] = []
    prev = None
    for p in parts:
        if not p:
            continue
        if p == prev:
            continue
        out.append(p)
        prev = p
    return "".join(out).strip()


def _prefer_complete_sentences(text: str) -> str:
    """
    若已有完整句但末尾被 max_tokens 截断，裁到最后一句完整句末。
    若整段都无句末标点则原样返回（短答允许）。
    """
    import re

    text = (text or "").strip()
    if not text:
        return ""
    if text[-1] in "。！？…」』\"'）)]":
        return text
    parts = re.split(r"(?<=[。！？])", text)
    complete = [p for p in parts if p and p[-1] in "。！？"]
    if complete and sum(len(p) for p in complete) >= 4:
        return "".join(complete).strip()
    return text


def _clean_generation(text: str) -> str:
    """Strip think → collapse loops → prefer complete sentences."""
    return _prefer_complete_sentences(_collapse_repetition(_strip_think(text or "")))


_META_LEAK_MARKERS = (
    "符合要求",
    "以下是符合",
    "根据当前情况",
    "主动说出一句话",
    "限制条件",
    "希望这个版本",
    "请看总结",
    "收到你的需求",
    "我会继续陪伴在这里",  # often from meta templates; keep check soft via combo
    "这句话简短自然",
    "既贴合话题",
    "简洁高效的状态",
    "为你主动说出",
    "只输出你要对用户说的话",  # leaked instruction
    "当下动机线索",
)


def _is_meta_leak(text: str) -> bool:
    """True if text is instruction-following meta, not a real utterance."""
    t = (text or "").strip()
    if not t:
        return True
    hits = sum(1 for m in _META_LEAK_MARKERS if m in t)
    if hits >= 1 and ("---" in t or "**" in t or "回复" in t[:40] or "总结" in t[:40]):
        return True
    if hits >= 2:
        return True
    if t.startswith("好的，我理解") or t.startswith("好的，收到") or t.startswith("好的，请看"):
        return True
    return False


def _extract_proactive_utterance(raw: str) -> Optional[str]:
    """
    Pull the actual spoken line out of model output.
    Reject pure meta / writing-task wrap; prefer quoted or first short sentences.
    """
    import re

    text = _clean_generation(raw or "")
    if not text:
        return None
    # Prefer explicit quotes the model wrapped around the “real” line
    for pat in (
        r"[「“\"]([^」”\"\n]{2,80})[」”\"]",
        r"\*\*[「“\"]?([^」”\"\*\n]{2,80})[」”\"]?\*\*",
    ):
        m = re.search(pat, text)
        if m:
            cand = _clean_generation(m.group(1))
            if cand and not _is_meta_leak(cand) and "MiniCPM" not in cand[:30]:
                return cand
    if _is_meta_leak(text):
        return None
    # Keep at most two short sentences
    parts = re.split(r"(?<=[。！？])", text)
    keep: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        keep.append(p)
        if len(keep) >= 2 or sum(len(x) for x in keep) >= 60:
            break
    out = "".join(keep).strip() or text.strip()
    if len(out) < 2 or _is_meta_leak(out):
        return None
    if _looks_like_self_intro(out):
        return None
    return out[:160]


def _looks_like_self_intro(text: str) -> bool:
    import re

    t = (text or "").strip()
    return bool(re.search(r"(我是\s*MiniCPM|面壁智能|OpenBMB|ModelBest)", t[:120]))


def _user_asked_assistant_identity(text: str) -> bool:
    import re

    return bool(re.search(r"(你是谁|你叫什么|你的名字|你是什么模型)", (text or "").strip()))



def _identity_question_reply(text: str, facts: Dict[str, str]) -> Optional[str]:
    """Deterministic grounded reply for clear user-identity questions (not a write/recall router)."""
    import re

    t = text.strip()
    if not t:
        return None
    # asking about the assistant
    if re.search(r"(你叫什么|你的名字|你是谁|你是什么)", t):
        return None
    name = facts.get("姓名")
    like = facts.get("喜好")
    live = facts.get("居住")
    if name and re.search(r"(我叫什么|我的名字|我叫啥|我叫谁)", t):
        return f"你叫{name}。"
    if name and re.fullmatch(r"我是谁[？?]?|我谁啊[？?]?", t):
        return f"你是{name}。"
    if like and re.search(r"(我喜欢什么|我最喜欢什么)", t):
        return f"你喜欢{like}。"
    if live and re.search(r"(我住哪|我住在哪|我住哪里)", t):
        return f"你住在{live}。"
    return None


def _epr_grounded_reply(text: str, history: List[dict]) -> Optional[str]:
    """
    1B backbone often fabricates Podolsky/Rosen relations.
    For explicit EPR-triangle follow-ups, return a short factual scaffold.
    """
    import re

    t = text.strip()
    if not re.search(r"波多尔斯基|波多|罗森|Podolsky|Rosen|\bEPR\b|EPR悖论|量子纠缠", t, re.I):
        return None
    # prefer when Einstein is already in context, but also answer standalone EPR asks
    ein_ctx = any(
        ("爱因斯坦" in (m.get("content") or "") or "Einstein" in (m.get("content") or ""))
        for m in history
        if m.get("role") in ("user", "assistant")
    )
    if not ein_ctx and not re.search(r"爱因斯坦|Einstein|EPR", t, re.I):
        return None
    return (
        "波多尔斯基（Boris Podolsky）与罗森（Nathan Rosen）是物理学家。"
        "他们与爱因斯坦在 1935 年合写了著名的 EPR 论文（Einstein–Podolsky–Rosen），"
        "提出后来所称的 EPR 悖论，用来讨论量子力学是否完备，并与量子纠缠概念密切相关。"
        "需要澄清：他们并不是 1905 年狭义相对论的共同作者，也不是爱因斯坦的配偶或家庭成员。"
    )


@dataclass
class OnlineConfig:
    model_path: str
    kv_window: int = 4096  # 对话窗口；过小会裁掉多轮上下文导致反复自我介绍
    gdn_layers: Optional[List[int]] = None  # None → every 2nd layer
    gdn_heads: int = 4
    gdn_dk: int = 64
    gdn_dv: int = 64
    n_latent: int = 2
    n_mem_prefix: int = 4  # Coconut soft tokens read out from GDN2 before each turn
    ttt_lr: float = 1e-3
    coconut_gate: float = 0.5
    device: str = "cuda:0"
    # 文本索引召回已禁用：记忆只走 GDN2 / persistent_state / 对话历史
    use_text_index: bool = False


class OnlineLLM(nn.Module):
    """
    Frozen MiniCPM backbone + trainable:
      - GDN2 side branches (LiveMem eqs 4–9): o = attn + gdn2
      - latent token embedding for Coconut continuous thoughts
      - optional LoRA is applied externally via peft

    Runtime API (aligned with continuous_lm_numpy):
      idle_tick / on_input / reset_session
    """

    def __init__(self, cfg: OnlineConfig):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=True)
        self.backbone = AutoModelForCausalLM.from_pretrained(
            cfg.model_path, dtype=torch.bfloat16, trust_remote_code=True
        ).to(self.device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self.hidden = int(self.backbone.config.hidden_size)
        self.n_layers = int(self.backbone.config.num_hidden_layers)
        eos = self.backbone.config.eos_token_id
        self.eos_ids = eos if isinstance(eos, list) else [eos]

        # special latent marker in continuous space (learned vector)
        layers = cfg.gdn_layers
        if layers is None:
            layers = list(range(0, self.n_layers, 2))  # every 2nd layer (notify: full LiveMem uses all)
        self.gdn_layer_ids = layers
        self.gdn = nn.ModuleDict(
            {
                str(i): GDN2HeadBank(self.hidden, cfg.gdn_heads, cfg.gdn_dk, cfg.gdn_dv)
                for i in layers
            }
        ).to(device=self.device, dtype=torch.bfloat16)
        self.latent_thought = nn.Parameter(
            torch.zeros(self.hidden, dtype=torch.bfloat16, device=self.device)
        )
        nn.init.normal_(self.latent_thought, std=0.02)
        # soft residual scale so GDN2 cannot instantly override backbone logits
        self.gdn_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32, device=self.device))
        self._init_gdn_from_attn()
        self._lora_enabled = False
        self.speak_drive = SpeakDriveDetector(self.hidden, self.device)
        self._last_drive: Dict[str, float] = {}
        self.inner_speech: str = ""  # 连续内言：idle 演化，开口/回答都从这里读出
        self._last_drive: Dict[str, float] = {}
        self.reset_session()

    def _causal_lm(self):
        """Return LlamaForCausalLM (unwrap Peft if needed)."""
        if getattr(self, "_lora_enabled", False) and hasattr(self.backbone, "get_base_model"):
            return self.backbone.get_base_model()
        return self.backbone

    def _transformer(self):
        return self._causal_lm().model

    def _init_gdn_from_attn(self):
        """LiveMem: q/k/v init from backbone attention."""
        layers = self._transformer().layers
        for i in self.gdn_layer_ids:
            attn = layers[i].self_attn
            self.gdn[str(i)].copy_attn_qkv_(
                attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data
            )

    def trainable_parameters(self):
        for p in self.gdn.parameters():
            yield p
        yield self.latent_thought
        yield self.gdn_scale
        if getattr(self, "_lora_enabled", False):
            for n, p in self.backbone.named_parameters():
                if p.requires_grad:
                    yield p

    def enable_lora(self, r: int = 8, alpha: int = 16, target_modules=None):
        """Light LoRA on late layers so LiveMem readout can steer frozen MiniCPM."""
        from peft import LoraConfig, get_peft_model

        if target_modules is None:
            target_modules = ["q_proj", "v_proj", "o_proj", "down_proj"]
        # unfreeze via peft; keep base weights frozen
        lcfg = LoraConfig(
            r=r,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            layers_to_transform=list(range(max(0, self.n_layers - 8), self.n_layers)),
        )
        self.backbone = get_peft_model(self.backbone, lcfg)
        self._lora_enabled = True
        print(
            f"LoRA enabled on last 8 layers targets={target_modules} "
            f"trainable≈{sum(p.numel() for p in self.backbone.parameters() if p.requires_grad):,}",
            flush=True,
        )

    def capture_weight_snapshot(self):
        """Save restore-point for hard session reset (undo TTT / state bleed)."""
        self._weight_snap = {
            "gdn": {k: v.detach().cpu().clone() for k, v in self.gdn.state_dict().items()},
            "latent_thought": self.latent_thought.detach().cpu().clone(),
            "gdn_scale": self.gdn_scale.detach().cpu().clone(),
            "down_proj": self._transformer().layers[-1].mlp.down_proj.weight.detach().cpu().clone(),
        }
        if getattr(self, "_lora_enabled", False):
            self._weight_snap["lora"] = {
                k: v.detach().cpu().clone()
                for k, v in self.backbone.state_dict().items()
                if "lora_" in k
            }

    @torch.no_grad()
    def restore_weight_snapshot(self):
        if not getattr(self, "_weight_snap", None):
            return
        snap = self._weight_snap
        self.gdn.load_state_dict({k: v.to(self.device) for k, v in snap["gdn"].items()}, strict=False)
        self.latent_thought.copy_(snap["latent_thought"].to(self.device))
        self.gdn_scale.copy_(snap["gdn_scale"].to(self.device))
        self._transformer().layers[-1].mlp.down_proj.weight.copy_(snap["down_proj"].to(self.device))
        if "lora" in snap and getattr(self, "_lora_enabled", False):
            self.backbone.load_state_dict(
                {k: v.to(self.device) for k, v in snap["lora"].items()}, strict=False
            )

    def hard_reset_session(self, seed: Optional[int] = None):
        """Full isolation: restore weights + clear all session memory/history/trace."""
        self.restore_weight_snapshot()
        self.reset_session(seed=seed)

    def reset_session(self, seed: Optional[int] = None):
        self.history: List[dict] = [{"role": "system", "content": ONLINE_SYSTEM}]
        self.input_ids: Optional[torch.Tensor] = None
        self.mem_states: Dict[str, torch.Tensor] = {
            str(i): self.gdn[str(i)].init_state(1, self.device, torch.bfloat16)
            for i in self.gdn_layer_ids
        }
        g = torch.Generator(device=self.device)
        g.manual_seed(int(seed) if seed is not None else int(torch.randint(0, 10**9, (1,)).item()))
        self.persistent_state = (
            torch.randn(1, self.hidden, generator=g, device=self.device, dtype=torch.bfloat16) * 0.02
        )
        self.trace: List[dict] = []
        self._used_trim = False
        self.sticky_facts: List[str] = []
        self.online_tick = 0
        if getattr(self, "speak_drive", None) is not None:
            self.speak_drive.reset()
        self._last_drive: Dict[str, float] = {}
        self.inner_speech = ""

    def snapshot(self, event: str, **extra) -> dict:
        s = self.persistent_state.detach().float().cpu().numpy()[0]
        mem_norms = {
            k: float(v.detach().float().norm().cpu()) for k, v in self.mem_states.items()
        }
        # human-readable content blurb for UI node detail
        content_bits = []
        for key in ("tokens_in", "tokens_out", "token", "sticky"):
            if key in extra and extra[key] is not None:
                content_bits.append(f"{key}={extra[key]}")
        rec = {
            "event": event,
            "state": s,
            "state_norm": float((s ** 2).sum() ** 0.5),
            "state_preview": [float(x) for x in s[:16]],
            "mem_norms": mem_norms,
            "mem_mean_norm": float(sum(mem_norms.values()) / max(len(mem_norms), 1)),
            "cache_len": 0 if self.input_ids is None else int(self.input_ids.shape[1]),
            "content": " | ".join(content_bits) if content_bits else "",
            "tick": int(getattr(self, "online_tick", 0)),
            **extra,
        }
        self.trace.append(rec)
        return rec

    def _as_ids(self, ids) -> torch.Tensor:
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        elif isinstance(ids, dict):
            ids = ids["input_ids"]
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        return ids.to(self.device)

    def encode_chat(
        self,
        messages: List[dict],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> torch.Tensor:
        try:
            ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_tensors="pt",
                enable_thinking=enable_thinking,
            )
        except TypeError:
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=add_generation_prompt, return_tensors="pt"
            )
        return self._as_ids(ids)

    def _should_think(self, text: str) -> bool:
        """Use MiniCPM Think mode for denser factual / follow-up questions."""
        t = text.strip()
        keys = (
            "介绍",
            "为什么",
            "咋",
            "怎么",
            "如何",
            "详解",
            "解释",
            "原理",
            "历史",
            "相对论",
            "量子",
            "证明",
            "区别",
            "比较",
        )
        return any(k in t for k in keys) or len(t) >= 20

    def _trim_history(self, add_generation_prompt: bool) -> torch.Tensor:
        """Drop oldest dialogue turns; never drop the system message."""
        trimmed = False
        while True:
            ids = self.encode_chat(list(self.history), add_generation_prompt)
            # keep at least system + latest user (+ maybe assistant)
            min_keep = 2 if self.history and self.history[0].get("role") == "system" else 1
            if ids.shape[1] <= self.cfg.kv_window or len(self.history) <= min_keep + 1:
                self._used_trim = trimmed
                return ids
            # pop oldest non-system message
            idx = 1 if self.history and self.history[0].get("role") == "system" else 0
            if idx >= len(self.history):
                self._used_trim = trimmed
                return ids
            self.history.pop(idx)
            if idx < len(self.history) and self.history[idx].get("role") == "assistant":
                self.history.pop(idx)
            trimmed = True

    def _messages_with_sticky(self) -> List[dict]:
        """Legacy hook — text index disabled; always plain dialogue history."""
        return list(self.history)

    def _maybe_stick(self, text: str, silent: bool = False, force: bool = False):
        """Text-index recall disabled (cfg.use_text_index=False)."""
        if not getattr(self.cfg, "use_text_index", False):
            return
        if not force:
            return
        line = text.strip().replace("\n", " ")
        if any(x in line for x in ("？", "?", "吗", "什么", "谁", "哪", "你叫", "你是")):
            for sep in ("？", "?", "吗"):
                if sep in line:
                    line = line.split(sep)[0]
            if any(x in line for x in ("你叫", "你是", "你的名字")):
                return
        for p in ("请记住：", "请记住:", "记住：", "记住:", "请记住", "记住"):
            if line.startswith(p):
                line = line[len(p) :].strip(" ：:,，")
                break
        line = line.strip(" ：:,，")
        if len(line) < 2:
            return
        if len(line) > 160:
            line = line[:160]
        if line and line not in self.sticky_facts:
            self.sticky_facts.append(line)
            if len(self.sticky_facts) > 16:
                self.sticky_facts = self.sticky_facts[-16:]

    def _run_layers_with_gdn(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        mem_states: Optional[Dict[str, torch.Tensor]] = None,
        update_mem: bool = True,
        position_offset: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Llama layers + LiveMem side branch (eqs 4–6):
          a = Attn(h); (r,S)=GDN2(h,S); hidden = residual + a + r; then MLP
        """
        from transformers.masking_utils import create_causal_mask

        model = self._transformer()
        lm = self._causal_lm()
        B, L, _ = inputs_embeds.shape
        if attention_mask is None:
            attention_mask = torch.ones(B, L, device=self.device, dtype=torch.long)
        position_ids = (
            torch.arange(L, device=self.device).unsqueeze(0).expand(B, -1) + position_offset
        )
        causal_mask = create_causal_mask(
            config=lm.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            position_ids=position_ids,
        )
        position_embeddings = model.rotary_emb(inputs_embeds, position_ids=position_ids)

        hidden = inputs_embeds
        if mem_states is None:
            mem_states = {
                str(i): self.gdn[str(i)].init_state(B, self.device, hidden.dtype)
                for i in self.gdn_layer_ids
            }
        else:
            mem_states = {
                k: (v.expand(B, -1, -1, -1).contiguous() if v.shape[0] != B else v)
                for k, v in mem_states.items()
            }

        new_mem = {}
        for i, layer in enumerate(model.layers):
            residual = hidden
            h_norm = layer.input_layernorm(hidden)
            attn_out, _ = layer.self_attn(
                hidden_states=h_norm,
                attention_mask=causal_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False,
            )
            hidden = residual + attn_out
            if str(i) in self.gdn:
                r_seq, S = self.gdn[str(i)].forward_sequence(h_norm, mem_states[str(i)])
                hidden = hidden + self.gdn_scale.to(dtype=r_seq.dtype) * r_seq
                new_mem[str(i)] = S if update_mem else mem_states[str(i)]

            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden = model.norm(hidden)
        logits = lm.lm_head(hidden)
        return hidden, logits, new_mem

    def coconut_steps(self, n: Optional[int] = None, mem_states=None, snapshot_each: bool = False):
        """Coconut: feed last hidden as next input embedding, n times."""
        n = self.cfg.n_latent if n is None else n
        if mem_states is None:
            mem_states = self.mem_states
        state = self.persistent_state
        logits = None
        for i in range(n):
            emb = (self.cfg.coconut_gate * state + (1 - self.cfg.coconut_gate) * self.latent_thought.view(1, -1)).unsqueeze(1)
            hidden, logits, mem_states = self._run_layers_with_gdn(emb, mem_states=mem_states, update_mem=True)
            state = hidden[:, -1, :]
            self.persistent_state = state
            self.mem_states = {k: v[:1].detach() if v.shape[0] > 1 else v.detach() for k, v in mem_states.items()}
            if snapshot_each:
                self.snapshot(f"coconut_{i+1}")
        if not snapshot_each:
            self.persistent_state = state
            self.mem_states = {k: v[:1].detach() if v.shape[0] > 1 else v.detach() for k, v in mem_states.items()}
        return logits[:, -1, :] if logits is not None else None

    def compute_speak_drive(self, logits: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """
        表征特征检测 → 内源开口驱力（SpeakDriveDetector）。
        融合 ICM curiosity / 预测编码 surprise / Inner Thoughts 评估启发式 /
        主动推理 epistemic value / 社会稳态 urgency；自适应阈，非固定秒表。
        """
        if self.persistent_state is None:
            self._last_drive = {"score": 0.0, "should_speak": 0.0}
            return self._last_drive
        mem_energy = 0.0
        if self.mem_states:
            mem_energy = float(
                sum(float(v.detach().float().norm()) for v in self.mem_states.values()) / len(self.mem_states)
            )
        has_ctx = len(self.history) >= 3  # system + ≥1 exchange
        self._last_drive = self.speak_drive.update(
            self.persistent_state,
            logits=logits,
            mem_energy=mem_energy,
            has_dialogue_ctx=has_ctx,
        )
        return self._last_drive

    def mark_spoke(self, refractory_ticks: int = 28):
        """开口后进入不应期，避免连珠炮。"""
        self.speak_drive.mark_spoke(refractory_ticks)
        if self._last_drive:
            self._last_drive["refractory"] = float(self.speak_drive._speak_refractory)
            self._last_drive["should_speak"] = 0.0

    def note_overt_turn(self):
        """外显对话（用户/助手）后刷新相关性锚点与社会稳态时钟。"""
        st = self.persistent_state
        self.speak_drive.note_overt_turn(st)

    def idle_tick(self, n_steps: int = 1, snapshot_each: bool = True, capture_thought: bool = True):
        """
        Continuous latent evolution (Coconut): no user tokens, state→embed→GDN→state.
        Also updates speak-drive feature detector from latent + logits.
        """
        drive = self._last_drive or {}
        for i in range(n_steps):
            logits = self.coconut_steps(n=1, snapshot_each=False)
            self.online_tick = getattr(self, "online_tick", 0) + 1
            drive = self.compute_speak_drive(logits)
            thought = ""
            if capture_thought and logits is not None:
                thought = self._absorb_logits_into_inner_speech(logits, drive)
            if snapshot_each:
                self.snapshot(
                    f"idle_{self.online_tick}",
                    token=thought or None,
                    content=(
                        f"drive={drive.get('score', 0):.3f} thr={drive.get('threshold', 0):.3f} "
                        f"cur={drive.get('curiosity', 0):.3f} sur={drive.get('surprise', 0):.3f} "
                        f"xtal={drive.get('crystallize', 0):.3f} urg={drive.get('urgency', 0):.2f}"
                        + (f" · inner≈{thought}" if thought else "")
                    ),
                )
        return {"cache_len": self._cache_len(), "online_tick": self.online_tick, "drive": drive}

    def inplace_ttt_ntp_text(self, text: str) -> Dict[str, float]:
        """In-Place TTT: one NTP step on last-layer MLP down_proj (Feng et al. 2026)."""
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        if ids.shape[1] < 2:
            return {"loss": 0.0, "delta": 0.0}
        layer = self._transformer().layers[-1].mlp.down_proj
        w = layer.weight
        was = w.requires_grad
        w.requires_grad_(True)
        self.backbone.train()
        # LoRA path still trains down_proj base weight when present
        out = self.backbone(input_ids=ids[:, :-1], use_cache=False)
        loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), ids[:, 1:].reshape(-1))
        g = torch.autograd.grad(loss, w)[0]
        with torch.no_grad():
            before = w.detach().float().norm().item()
            w.add_(-self.cfg.ttt_lr * g)
            after = w.detach().float().norm().item()
            delta = float((self.cfg.ttt_lr * g.detach().float()).norm().item())
        w.requires_grad_(was)
        self.backbone.eval()
        info = {"loss": float(loss.detach().item()), "delta": delta, "w_norm": after}
        self.snapshot(
            "ttt",
            content=f"TTT loss={info['loss']:.4f} Δw={info['delta']:.4e}",
            tokens_in=text[:80],
        )
        return info

    def idle_rehearse_ttt(self) -> Optional[Dict[str, float]]:
        """Rehearse session facts / recent user lines into weights (brain-like consolidation)."""
        facts = _extract_structured_facts(self.history)
        bits = _facts_as_lines(facts)
        # also rehearse last user utterance if any
        for m in reversed(self.history):
            if m.get("role") == "user":
                u = (m.get("content") or "").strip()
                if u and not _looks_like_question(u):
                    bits.append(u[:120])
                break
        if not bits:
            return None
        text = "。".join(bits)[:240]
        if len(text) < 4:
            return None
        with torch.enable_grad():
            return self.inplace_ttt_ntp_text(text)

    def _scrub_meta_from_history(self):
        """Drop assistant turns that are leaked writing-task meta (pollute next Q&A)."""
        if not self.history:
            return
        kept: List[dict] = []
        for m in self.history:
            if m.get("role") == "assistant" and _is_meta_leak(str(m.get("content") or "")):
                continue
            kept.append(m)
        self.history = kept


    def _sample_token_from_logits(
        self,
        logits: torch.Tensor,
        temperature: float = 0.85,
        top_p: float = 0.9,
        banned: Optional[set] = None,
    ) -> int:
        """Nucleus sample one token id from a logits vector (no prompt involved)."""
        x = logits.float().reshape(-1)
        if banned:
            for tid in banned:
                if 0 <= int(tid) < x.numel():
                    x[int(tid)] = -1e9
        temp = max(float(temperature), 1e-4)
        x = x / temp
        # top-p
        probs = torch.softmax(x, dim=0)
        sorted_p, sorted_i = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, dim=0)
        mask = cum > float(top_p)
        # keep at least 1
        mask[0] = False
        sorted_p = sorted_p.masked_fill(mask, 0.0)
        sorted_p = sorted_p / (sorted_p.sum() + 1e-12)
        idx = int(torch.multinomial(sorted_p, 1).item())
        return int(sorted_i[idx].item())

    @torch.no_grad()
    def decode_from_representation(
        self,
        max_new_tokens: int = 48,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Optional[str]:
        """
        Coconut 表征直出：state→embed→GDN→logits→sample→token emb 回灌。
        结果写入 / 返回内言素材（不等同于最终对用户开口的唯一通道）。
        """
        if self.persistent_state is None:
            return None
        embed = self._causal_lm().get_input_embeddings()
        banned = set(self.eos_ids)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            banned.add(int(pad_id))
        logits = self.coconut_steps(n=1, snapshot_each=False)
        if logits is None:
            return None
        token_ids: List[int] = []
        for step in range(int(max_new_tokens)):
            tid = self._sample_token_from_logits(logits, temperature=temperature, top_p=top_p, banned=banned)
            if tid in self.eos_ids:
                break
            piece = self.tokenizer.decode([tid], skip_special_tokens=True)
            if piece == "" and step == 0:
                continue
            token_ids.append(tid)
            tok_emb = embed(torch.tensor([[tid]], device=self.device, dtype=torch.long))
            state = self.persistent_state
            if state.dtype != tok_emb.dtype:
                state = state.to(dtype=tok_emb.dtype)
            mixed = self.cfg.coconut_gate * state.unsqueeze(1) + (1.0 - self.cfg.coconut_gate) * tok_emb
            hidden, logits_full, mem = self._run_layers_with_gdn(
                mixed, mem_states=self.mem_states, update_mem=True
            )
            self.persistent_state = hidden[:, -1, :]
            self.mem_states = {
                k: (v[:1].detach() if v.shape[0] > 1 else v.detach()) for k, v in mem.items()
            }
            logits = logits_full[:, -1, :]
            text_so_far = self.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
            if len(text_so_far) >= 4 and text_so_far[-1] in "。！？…":
                break
            if step >= 20:
                break
        if not token_ids:
            return None
        return _clean_generation(self.tokenizer.decode(token_ids, skip_special_tokens=True))

    @staticmethod
    def _mostly_cjk(text: str, min_ratio: float = 0.45) -> bool:
        import re
        t = (text or "").strip()
        if len(t) < 2:
            return False
        cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
        return cjk >= max(2, int(len(t) * min_ratio))

    def _absorb_logits_into_inner_speech(self, logits: torch.Tensor, drive: Optional[dict] = None) -> str:
        """
        空闲时用表征直出充实内言。不再把 top-k 生词片拼进内言（那会污染所有回答）。
        """
        drive = drive or {}
        xtal = float(drive.get("crystallize", 0.0))
        cur = float(drive.get("curiosity", 0.0))
        if xtal < 0.10 and cur < 0.20:
            return ""
        more = self.decode_from_representation(max_new_tokens=16, temperature=0.45, top_p=0.8)
        if not more or not self._mostly_cjk(more, 0.65):
            return ""
        # 拒绝拉丁字母垃圾串
        import re as _re
        if len(_re.findall(r"[A-Za-z]", more)) >= 6:
            return ""
        frag = more.strip()[:36]
        prev = (getattr(self, "inner_speech", None) or "").rstrip()
        if frag in prev[-100:]:
            return frag
        merged = (prev + ("，" if prev and prev[-1] not in "，。！？" else "") + frag).strip()
        self.inner_speech = merged[-240:]
        return frag

    def _with_living_mind_turn(self, messages: List[dict]) -> List[dict]:
        """
        机制：在最后一条 user 之前插入当前内言独白。
        生成时模型是在「自己正在想的内容」之后接着对用户说话。
        """
        if not messages:
            return messages
        speech = (getattr(self, "inner_speech", None) or "").strip()
        cleaned: List[dict] = []
        for m in messages:
            c = str(m.get("content") or "")
            if m.get("role") == "assistant" and c.startswith("我还在想："):
                continue
            cleaned.append(dict(m))
        if not (speech and self._mostly_cjk(speech, 0.5)):
            return cleaned
        mind = {"role": "assistant", "content": f"我还在想：{speech[-140:]}"}
        # insert before last user; if none, append before generation
        last_user = None
        for i in range(len(cleaned) - 1, -1, -1):
            if cleaned[i].get("role") == "user":
                last_user = i
                break
        if last_user is None:
            return cleaned + [mind]
        return cleaned[:last_user] + [mind] + cleaned[last_user:]

    def _sync_system_from_history(self):
        """Refresh system with session facts + living inner_speech (continuous mind substrate)."""
        lines = _extract_user_facts(self.history)
        body = ONLINE_SYSTEM
        if lines:
            body = body + "\n会话事实（均指用户）：\n- " + "\n- ".join(lines)
        speech = (getattr(self, "inner_speech", None) or "").strip()
        if speech and self._mostly_cjk(speech, 0.35):
            body = body + "\n你当前连续内言（正在想的内容，回答时可自然流露）：" + speech[-160:]
        if self.history and self.history[0].get("role") == "system":
            self.history[0] = {"role": "system", "content": body}
        else:
            self.history.insert(0, {"role": "system", "content": body})

    def _condition_mind_state(
        self,
        input_ids: torch.Tensor,
        mem_states: Dict[str, torch.Tensor],
        use_prefix: bool = True,
        state_gate: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        表征条件化一步：LiveMem soft-prefix + chat embeds，末位混 persistent_state，
        前向更新 mem/state。不在这里塞乱码 token 前缀。
        """
        tok = self.backbone.get_input_embeddings()(input_ids)
        if use_prefix and self.cfg.n_mem_prefix > 0 and self._mem_nonzero(mem_states):
            prefix = self.mem_soft_prefix(mem_states, batch=tok.shape[0])
            embeds = torch.cat([prefix.to(dtype=tok.dtype), tok], dim=1)
        else:
            embeds = tok
        if self.persistent_state is not None and embeds.shape[1] > 0:
            st = self.persistent_state.to(dtype=embeds.dtype)
            if st.dim() == 2:
                st = st.unsqueeze(1)
            gate = float(self.cfg.coconut_gate) if state_gate is None else float(state_gate)
            gate = max(0.15, min(0.55, gate))
            embeds = embeds.clone()
            embeds[:, -1:, :] = (1.0 - gate) * embeds[:, -1:, :] + gate * st
        hidden, logits, mem = self._run_layers_with_gdn(embeds, mem_states=mem_states, update_mem=True)
        self.persistent_state = hidden[:, -1, :].detach()
        self.mem_states = {k: v.detach() for k, v in mem.items()}
        if logits is not None:
            self._absorb_logits_into_inner_speech(
                logits[:, -1, :], getattr(self, "_last_drive", {}) or {}
            )
        return hidden, self.mem_states

    @torch.no_grad()
    def _evolve_inner_monologue(self, max_new_tokens: int = 36) -> str:
        """
        双过程之「内言半拍」：不管用户问什么，先让连续自我往前走一句。
        这是 Inner Thoughts 式的内源独白，不是对外回答的关键词分流。
        """
        self._sync_system_from_history()
        sys_msg = (
            self.history[0]
            if self.history and self.history[0].get("role") == "system"
            else {"role": "system", "content": ONLINE_SYSTEM}
        )
        speech = (self.inner_speech or "").strip()
        topic = ""
        for m in reversed(self.history):
            if m.get("role") == "user":
                topic = str(m.get("content") or "").strip()[:40]
                break
        if speech and self._mostly_cjk(speech, 0.5):
            seed = speech[-120:]
        elif topic:
            seed = f"关于「{topic}」还在脑子里转。"
        else:
            seed = "刚才的对话还在脑子里转。"
        msgs = [
            dict(sys_msg),
            {"role": "assistant", "content": f"我还在想：{seed}"},
        ]
        ids = self.encode_chat(msgs, add_generation_prompt=True, enable_thinking=False)
        mem_before = {k: v.detach().clone() for k, v in self.mem_states.items()}
        use_prefix = bool(getattr(self, "_used_trim", False) or self._mem_nonzero(mem_before))
        self._condition_mind_state(
            ids,
            mem_before,
            use_prefix=use_prefix,
            state_gate=min(0.5, float(self.cfg.coconut_gate) + 0.15),
        )
        gen_kwargs = self._gen_kwargs(int(max_new_tokens), temperature=0.8, top_p=0.9)
        if getattr(self, "_lora_enabled", False) and hasattr(self.backbone, "disable_adapter"):
            with self.backbone.disable_adapter():
                gen_ids = self.backbone.generate(ids, **gen_kwargs)
        else:
            gen_ids = self.backbone.generate(ids, **gen_kwargs)
        out_ids = gen_ids[0, ids.shape[1] :].tolist()
        cut: List[int] = []
        for tok in out_ids:
            if tok in self.eos_ids:
                break
            cut.append(tok)
        cont = _clean_generation(self.tokenizer.decode(cut, skip_special_tokens=True))
        if cont.startswith("我还在想："):
            cont = cont[len("我还在想：") :].strip()
        import re as _re
        if not cont or not self._mostly_cjk(cont, 0.55):
            return ""
        if len(_re.findall(r"[A-Za-z]", cont)) >= 8:
            return ""
        if _re.search(r"(哦豁|出错了|段段段|华梧|分析结束|重新试一试)", cont):
            return ""
        if _is_meta_leak(cont):
            return ""
        first = _re.split(r"(?<=[。！？])", cont.strip())[0].strip()[:80]
        if not first or len(first) < 6:
            return ""
        prev = (self.inner_speech or "").rstrip()
        if first not in prev[-100:]:
            self.inner_speech = ((prev + " " + first).strip())[-240:]
        return first

    @torch.no_grad()
    def generate_from_mind(
        self,
        messages: List[dict],
        max_new_tokens: int = 128,
        temperature: float = 0.75,
        top_p: float = 0.9,
        enable_thinking: bool = False,
        state_gate: Optional[float] = None,
        evolve_inner: bool = True,
    ) -> str:
        """
        唯一文本出口（双过程）：
          A) _evolve_inner_monologue：内言先往前走半拍（连续自我）
          B) 带着更新后的内言独白，对用户做外显回答（input_ids 流畅解码）
        """
        if evolve_inner:
            self._evolve_inner_monologue(max_new_tokens=36)

        # system 携带活内言
        if messages and messages[0].get("role") == "system":
            speech = (self.inner_speech or "").strip()
            base = messages[0].get("content") or ONLINE_SYSTEM
            import re as _re
            base = _re.sub(r"\n你当前连续内言（.*?）[：:].*$", "", base, flags=_re.S)
            if speech and self._mostly_cjk(speech, 0.45):
                base = base + "\n你当前连续内言（正在想的内容，回答时可自然流露）：" + speech[-160:]
            messages = [dict(messages[0], content=base)] + list(messages[1:])

        messages = self._with_living_mind_turn(messages)
        ids = self.encode_chat(
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        mem_before = {k: v.detach().clone() for k, v in self.mem_states.items()}
        use_prefix = bool(getattr(self, "_used_trim", False) or self._mem_nonzero(mem_before))
        self._condition_mind_state(ids, mem_before, use_prefix=use_prefix, state_gate=state_gate)

        gen_kwargs = self._gen_kwargs(int(max_new_tokens), temperature=temperature, top_p=top_p)
        if getattr(self, "_lora_enabled", False) and hasattr(self.backbone, "disable_adapter"):
            with self.backbone.disable_adapter():
                gen_ids = self.backbone.generate(ids, **gen_kwargs)
        else:
            gen_ids = self.backbone.generate(ids, **gen_kwargs)
        out_ids = gen_ids[0, ids.shape[1] :].tolist()
        cut: List[int] = []
        for tok in out_ids:
            if tok in self.eos_ids:
                break
            cut.append(tok)
        text_out = _clean_generation(self.tokenizer.decode(cut, skip_special_tokens=True))
        if text_out and self._mostly_cjk(text_out, 0.45):
            import re as _re
            first = _re.split(r"(?<=[。！？])", text_out.strip())[0].strip()[:80]
            if first and len(first) >= 4 and not first.startswith("我正想着"):
                prev = (self.inner_speech or "").rstrip()
                if first not in prev[-120:]:
                    self.inner_speech = ((prev + " " + first).strip())[-240:]
        return text_out

    @torch.no_grad()
    def proactive_speak(self, max_new_tokens: int = 64) -> Optional[str]:
        """
        内源开口 = 把刚演化的内言发布成外显话。
        先 Coconut + 内言半拍；若半拍已是可读中文，直接说出来（真正的想法出口）。
        """
        if len(self.history) < 2:
            return None
        self._scrub_meta_from_history()
        for _ in range(3):
            logits = self.coconut_steps(n=1, snapshot_each=True)
            if logits is not None:
                drive = self.compute_speak_drive(logits)
                self._absorb_logits_into_inner_speech(logits, drive)

        thought = self._evolve_inner_monologue(max_new_tokens=max(int(max_new_tokens), 40))
        text_out = (thought or "").strip()
        if not text_out or len(text_out) < 4:
            # 半拍太短：再走一遍 mind 生成，但不再套娃 evolve
            self._sync_system_from_history()
            sys_msg = self.history[0] if self.history and self.history[0].get("role") == "system" else {
                "role": "system",
                "content": ONLINE_SYSTEM,
            }
            msgs: List[dict] = [dict(sys_msg)]
            last_user = None
            for m in reversed(self.history):
                if m.get("role") == "user":
                    last_user = str(m.get("content") or "")[:120]
                    break
            if last_user:
                msgs.append({"role": "user", "content": last_user})
            text_out = self.generate_from_mind(
                msgs,
                max_new_tokens=max(int(max_new_tokens), 48),
                temperature=0.85,
                top_p=0.9,
                enable_thinking=False,
                state_gate=min(0.5, float(self.cfg.coconut_gate) + 0.15),
                evolve_inner=False,
            )
            text_out = (_extract_proactive_utterance(text_out) or text_out or "").strip()

        if not text_out or len(text_out) < 2 or _looks_like_self_intro(text_out) or _is_meta_leak(text_out):
            self.mark_spoke(refractory_ticks=12)
            self.snapshot("proactive_reject", content=f"empty_or_bad≈{(text_out or '')[:40]}")
            return None
        self.history.append({"role": "assistant", "content": text_out})
        self.note_overt_turn()
        d = getattr(self, "_last_drive", {}) or {}
        self.snapshot(
            "proactive",
            tokens_out=text_out[:120],
            content=(
                f"inner_publish drive={d.get('score', 0):.3f} "
                f"inner_len={len(self.inner_speech or '')} xtal={d.get('crystallize', 0):.3f}"
            ),
        )
        self.mark_spoke(refractory_ticks=28)
        return text_out

    def _gen_kwargs(
        self,
        max_new_tokens: int,
        temperature: float = 0.7,
        top_p: float = 0.92,
    ) -> dict:
        """Shared decoding: anti-repetition + EOS. Do not silently drop these knobs."""
        return dict(
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            repetition_penalty=1.18,
            no_repeat_ngram_size=5,
            pad_token_id=self.tokenizer.pad_token_id or self.eos_ids[0],
            eos_token_id=self.eos_ids,
        )

    def _mem_nonzero(self, mem_states: Dict[str, torch.Tensor]) -> bool:
        for v in mem_states.values():
            if float(v.detach().float().abs().sum()) > 1e-4:
                return True
        return False

    def _cache_len(self) -> int:
        return 0 if self.input_ids is None else int(self.input_ids.shape[1])

    def mem_soft_prefix(
        self, mem_states: Dict[str, torch.Tensor], n: Optional[int] = None, batch: int = 1
    ) -> torch.Tensor:
        n = self.cfg.n_mem_prefix if n is None else n
        state = self.persistent_state
        if state is None or state.shape[0] != batch:
            state = self.latent_thought.view(1, -1).expand(batch, -1).contiguous()
        elif state.shape[0] == 1 and batch > 1:
            state = state.expand(batch, -1).contiguous()
        toks = []
        mem = mem_states
        for _ in range(n):
            emb = (
                self.cfg.coconut_gate * state + (1.0 - self.cfg.coconut_gate) * self.latent_thought.view(1, -1)
            ).unsqueeze(1)
            if emb.shape[0] == 1 and batch > 1:
                emb = emb.expand(batch, -1, -1).contiguous()
            hidden, _, _ = self._run_layers_with_gdn(emb, mem_states=mem, update_mem=False)
            toks.append(hidden[:, -1:, :])
            state = hidden[:, -1, :]
        return torch.cat(toks, dim=1)

    def _prepare_embeds(
        self, input_ids: torch.Tensor, mem_states: Dict[str, torch.Tensor], use_prefix: bool = True
    ) -> Tuple[torch.Tensor, int]:
        tok = self.backbone.get_input_embeddings()(input_ids)
        if use_prefix and self.cfg.n_mem_prefix > 0 and self._mem_nonzero(mem_states):
            prefix = self.mem_soft_prefix(mem_states, batch=tok.shape[0])
            return torch.cat([prefix.to(dtype=tok.dtype), tok], dim=1), prefix.shape[1]
        return tok, 0

    def on_input(
        self,
        text: str,
        output_tokens: bool = True,
        max_new_tokens: int = 64,
        do_ttt: bool = False,
        n_latent: Optional[int] = None,
        intent: str = "chat",
    ) -> Optional[str]:
        last = None
        for ev in self.on_input_stream(
            text,
            output_tokens=output_tokens,
            max_new_tokens=max_new_tokens,
            do_ttt=do_ttt,
            n_latent=n_latent,
            intent=intent,
        ):
            last = ev
        if last is None:
            return None
        return last.get("text")

    @torch.no_grad()
    def on_input_stream(
        self,
        text: str,
        output_tokens: bool = True,
        max_new_tokens: int = 256,
        do_ttt: bool = False,
        n_latent: Optional[int] = None,
        intent: str = "chat",  # kept for API compat; ignored — single unified path
    ):
        """
        Unified online path:
          1) user turn + session facts
          2) GDN2 ingest + Coconut（同时把表征吸进 inner_speech）
          3) 必要的身份/EPR 事实锚点
          4) **唯一生成**：generate_from_mind（LiveMem + 内言 + Coconut state）
        """
        _ = intent
        if n_latent is None:
            n_latent = self.cfg.n_latent

        self.history.append({"role": "user", "content": text})
        self._scrub_meta_from_history()
        self._sync_system_from_history()
        facts = _extract_structured_facts(self.history)
        think = self._should_think(text)
        self._trim_history(add_generation_prompt=True)
        ids = self.encode_chat(list(self.history), add_generation_prompt=True, enable_thinking=think)
        self.input_ids = ids

        mem_before = {k: v.detach().clone() for k, v in self.mem_states.items()}
        use_prefix = bool(self._used_trim or self._mem_nonzero(mem_before))
        self._condition_mind_state(ids, mem_before, use_prefix=use_prefix)
        self.snapshot("ingest", tokens_in=text[:80], intent="online")
        self.note_overt_turn()
        yield {"phase": "ingest", "text": "", "done": False, "intent": "online"}

        if n_latent > 0:
            for i in range(n_latent):
                logits = self.coconut_steps(n=1, snapshot_each=True)
                if logits is not None:
                    drive = self.compute_speak_drive(logits)
                    self._absorb_logits_into_inner_speech(logits, drive)
                yield {"phase": f"coconut_{i+1}", "text": "", "done": False, "intent": "online"}

        if do_ttt:
            with torch.enable_grad():
                info = self.inplace_ttt_ntp_text(text)
            yield {
                "phase": "ttt",
                "text": "",
                "done": False,
                "intent": "online",
                "ttt": info,
            }

        if not output_tokens:
            yield {"phase": "silent", "text": None, "done": True, "intent": "online"}
            return

        grounded = _identity_question_reply(text, facts)
        if grounded is None:
            grounded = _epr_grounded_reply(text, self.history)
        if grounded is not None:
            self.history.append({"role": "assistant", "content": grounded})
            self.note_overt_turn()
            # 事实锚点也进入内言，保持自我连续
            self.inner_speech = ((self.inner_speech or "") + " " + grounded)[-360:]
            self.snapshot("done", tokens_out=grounded[:120], intent="grounded")
            yield {"phase": "done", "text": grounded, "done": True, "intent": "grounded"}
            return

        yield {"phase": "gen_mind", "text": "（从连续思维中组织回答…）", "done": False, "intent": "online"}
        if think:
            text_out = self.generate_from_mind(
                list(self.history),
                max_new_tokens=max(int(max_new_tokens), 480),
                temperature=0.85,
                top_p=0.92,
                enable_thinking=True,
                state_gate=min(0.65, float(self.cfg.coconut_gate) + 0.2),
            )
        else:
            text_out = self.generate_from_mind(
                list(self.history),
                max_new_tokens=max(int(max_new_tokens), 320),
                temperature=0.7,
                top_p=0.92,
                enable_thinking=False,
                state_gate=min(0.65, float(self.cfg.coconut_gate) + 0.2),
            )
        if not text_out:
            text_out = "（这一拍思维还没凝成句子，你再说一点，我继续想。）"

        # 自我介绍串台：用同一条 mind 通道再解一次（仍非关键词拦截库）
        if _looks_like_self_intro(text_out) and not _user_asked_assistant_identity(text):
            tmp = [dict(m) for m in self.history]
            if tmp and tmp[-1].get("role") == "user":
                tmp[-1] = {
                    "role": "user",
                    "content": (
                        f"{text.strip()}\n"
                        "（请直接回答上面的问题本身，用事实说明，不要自我介绍，不要提 MiniCPM / 面壁。）"
                    ),
                }
            retry = self.generate_from_mind(
                tmp,
                max_new_tokens=max(int(max_new_tokens), 400),
                temperature=0.65,
                top_p=0.9,
                enable_thinking=True,
                state_gate=min(0.7, float(self.cfg.coconut_gate) + 0.25),
            )
            if retry and not _looks_like_self_intro(retry):
                text_out = retry
                yield {"phase": "gen_retry", "text": text_out, "done": False, "intent": "online"}

        self.history.append({"role": "assistant", "content": text_out})
        self.note_overt_turn()
        self.snapshot("done", tokens_out=text_out[:120], intent="online")
        yield {"phase": "done", "text": text_out, "done": True, "intent": "online"}


    def forward_train(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        n_latent: int = 0,
        turnover_cut: Optional[int] = None,
        distill_coef: float = 0.15,
    ) -> torch.Tensor:
        """
        Training step with optional Coconut latents and LiveMem turnover.
        turnover_cut: if set, only last `turnover_cut` tokens visible to attention path
        (we approximate by truncating input embeds for backbone-style teacher force on answer,
        while GDN2 still sees full sequence via a first full pass).
        distill_coef: KL toward frozen backbone logits (no GDN) to preserve open generation.
        """
        B, L = input_ids.shape
        embed = self.backbone.get_input_embeddings()
        full_emb = embed(input_ids)

        # Teacher: frozen backbone without GDN (preserve chat ability)
        with torch.no_grad():
            if getattr(self, "_lora_enabled", False):
                with self.backbone.disable_adapter():
                    teacher = self.backbone(input_ids=input_ids, use_cache=False).logits.float()
            else:
                teacher = self.backbone(input_ids=input_ids, use_cache=False).logits.float()

        # Pass 1: GDN2 scans full sequence (LiveMem: recurrent path sees all)
        mem = {
            str(i): self.gdn[str(i)].init_state(B, self.device, full_emb.dtype)
            for i in self.gdn_layer_ids
        }
        hidden, logits, mem = self._run_layers_with_gdn(full_emb, mem_states=mem, update_mem=True)

        if n_latent > 0:
            state = hidden[:, -1, :]
            for _ in range(n_latent):
                emb = (self.cfg.coconut_gate * state + (1 - self.cfg.coconut_gate) * self.latent_thought.view(1, -1)).unsqueeze(1)
                h2, log2, mem = self._run_layers_with_gdn(emb, mem_states=mem, update_mem=True)
                state = h2[:, -1, :]
            self.persistent_state = state.detach()

        if turnover_cut is not None and L > turnover_cut:
            cut_ids = input_ids[:, -turnover_cut:]
            cut_lab = labels[:, -turnover_cut:]
            cut_emb = embed(cut_ids)
            mem_det = {k: v.detach() for k, v in mem.items()}
            hidden, logits, _ = self._run_layers_with_gdn(cut_emb, mem_states=mem_det, update_mem=False)
            labels_use = cut_lab
            teacher_use = teacher[:, -turnover_cut:]
        else:
            labels_use = labels
            teacher_use = teacher

        shift_logits = logits[:, :-1].contiguous().float()
        shift_labels = labels_use[:, 1:].contiguous()
        ce = F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )
        # Distill only on prompt tokens so teacher (no memory) cannot fight turnover CE
        t = teacher_use[:, :-1].contiguous()
        s = shift_logits
        prompt_mask = shift_labels.eq(-100)
        if prompt_mask.any() and distill_coef > 0:
            log_p = F.log_softmax(s / 2.0, dim=-1)
            q = F.softmax(t / 2.0, dim=-1)
            kl_tok = F.kl_div(log_p, q, reduction="none").sum(dim=-1) * (2.0 ** 2)
            kl = kl_tok[prompt_mask].mean()
        else:
            kl = torch.zeros((), device=ce.device)
        # when turnover forces memory read, downweight distill automatically
        dist_w = distill_coef * (0.25 if turnover_cut is not None else 1.0)
        return ce + dist_w * kl

    def forward_train_session(
        self,
        fact_ids: torch.Tensor,
        filler_ids: torch.Tensor,
        query_ids: torch.Tensor,
        query_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Multi-turn LiveMem + Coconut memory-prefix objective:
          write facts → update through fillers → soft-prefix readout → answer CE.
        """
        B = fact_ids.shape[0]
        embed = self.backbone.get_input_embeddings()
        mem = {
            str(i): self.gdn[str(i)].init_state(B, self.device, torch.bfloat16)
            for i in self.gdn_layer_ids
        }
        h, _, mem = self._run_layers_with_gdn(embed(fact_ids), mem_states=mem, update_mem=True)
        self.persistent_state = h[:, -1, :].detach()
        _, _, mem = self._run_layers_with_gdn(embed(filler_ids), mem_states=mem, update_mem=True)
        prefix = self.mem_soft_prefix(mem, batch=B)
        q_emb = torch.cat([prefix.to(dtype=embed(fact_ids).dtype), embed(query_ids)], dim=1)
        _, logits, _ = self._run_layers_with_gdn(q_emb, mem_states=mem, update_mem=False)
        n_p = prefix.shape[1]
        pad = torch.full((B, n_p), -100, device=query_labels.device, dtype=query_labels.dtype)
        labels_full = torch.cat([pad, query_labels], dim=1)
        shift_logits = logits[:, :-1].contiguous().float()
        shift_labels = labels_full[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )
