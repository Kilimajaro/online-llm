"""Curriculum data for Coconut + LiveMem memory-oriented post-training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

NAMES = ["李明", "赵敏", "王芳", "陈浩", "刘洋", "周杰"]
FOODS = ["荔枝", "芒果", "苹果", "梨", "葡萄", "西瓜"]
CITIES = ["杭州", "北京", "上海", "深圳", "成都", "西安"]
COLORS = ["蓝色", "红色", "绿色", "金色", "紫色", "灰色"]
PROJECTS = ["星火", "青鸾", "沧海", "白泽", "玄鸟", "赤兔"]
CODES = ["蓝鲸", "赤狐", "银杉", "墨玉", "金乌", "霜叶"]


@dataclass
class Sample:
    kind: str
    prompt: str
    answer: str
    facts: List[str]
    cot_steps: List[str]
    n_latent_replace: int = 0  # Coconut: how many leading CoT steps → continuous thoughts


def _pick(rng: random.Random, xs):
    return rng.choice(xs)


def make_person_fact(rng: random.Random):
    name, food, city, color = _pick(rng, NAMES), _pick(rng, FOODS), _pick(rng, CITIES), _pick(rng, COLORS)
    facts = [
        f"{name}最喜欢的水果是{food}。",
        f"{name}住在{city}。",
        f"{name}喜欢的颜色是{color}。",
    ]
    return name, food, city, color, facts


def sample_memory_qa(rng: random.Random, stage: int) -> Sample:
    name, food, city, color, facts = make_person_fact(rng)
    # distractors to force turnover
    fillers = [
        f"天气预报：明天{_pick(rng, CITIES)}多云，气温适宜。",
        f"无关新闻：{_pick(rng, PROJECTS)}展览将于下周举行。",
        f"系统提示：请保持回答简洁。",
    ]
    qtype = rng.randint(0, 2)
    if qtype == 0:
        q, ans, cot = f"{name}最喜欢什么水果？", food, [f"从记忆中查找{name}的水果偏好。", f"答案是{food}。"]
    elif qtype == 1:
        q, ans, cot = f"{name}住在哪里？", city, [f"从记忆中查找{name}的居住地。", f"答案是{city}。"]
    else:
        q, ans, cot = f"{name}喜欢什么颜色？", color, [f"从记忆中查找{name}的颜色偏好。", f"答案是{color}。"]

    # Coconut curriculum: stage 0 keep CoT tokens; stage≥1 replace leading steps
    n_rep = 0 if stage == 0 else min(stage, len(cot))
    history = " ".join(facts + fillers[: 1 + stage])
    prompt = (
        f"记住：{history}\n"
        f"问题：{q}\n请思考后回答。"
    )
    return Sample("memory", prompt, ans, facts, cot, n_latent_replace=n_rep)


def sample_project_qa(rng: random.Random, stage: int) -> Sample:
    proj, lead, code = _pick(rng, PROJECTS), _pick(rng, NAMES), _pick(rng, CODES)
    facts = [f"项目名称是{proj}。", f"负责人是{lead}。", f"密码代号是{code}。"]
    fillers = [f"日志{i}：巡检正常。" for i in range(2 + stage)]
    qtype = rng.randint(0, 2)
    if qtype == 0:
        q, ans, cot = "项目名称是什么？", proj, ["检索项目名称。", f"项目名称是{proj}。"]
    elif qtype == 1:
        q, ans, cot = "负责人是谁？", lead, ["检索负责人。", f"负责人是{lead}。"]
    else:
        q, ans, cot = "密码代号是什么？", code, ["检索密码代号。", f"密码代号是{code}。"]
    n_rep = 0 if stage == 0 else min(stage, len(cot))
    prompt = f"历史：{' '.join(facts + fillers)}\n问题：{q}\n请思考后回答。"
    return Sample("project", prompt, ans, facts, cot, n_latent_replace=n_rep)


def sample_arith_cot(rng: random.Random, stage: int) -> Sample:
    a, b, c = rng.randint(2, 20), rng.randint(2, 20), rng.randint(2, 9)
    steps = [f"先计算{a}+{b}={a+b}。", f"再乘以{c}得到{(a+b)*c}。"]
    ans = str((a + b) * c)
    n_rep = 0 if stage == 0 else min(stage, len(steps))
    prompt = f"计算 ({a}+{b})*{c}。请分步推理后给出答案。"
    return Sample("arith", prompt, ans, [], steps, n_latent_replace=n_rep)


def format_target(sample: Sample, style: str = "short") -> str:
    """Language-space target: remaining CoT after latent replacement + answer.

    style:
      short — 只输出答案（利于在线对话，避免「最终答案」崩塌）
      cot   — 保留剩余 CoT + 简短收束
    """
    remain = sample.cot_steps[sample.n_latent_replace :]
    if style == "short" or not remain:
        return sample.answer
    body = "".join(remain)
    return f"{body}答案是{sample.answer}。"


def sample_chat_keep(rng: random.Random, stage: int) -> Sample:
    """普通对话样本：稳住骨干生成，防止 GDN 侧支把 logits 拉崩。"""
    prompts = [
        "用一句话介绍你自己。",
        "请用中文简洁确认你已准备好帮助用户。",
        "什么是在线记忆？请用一句话说明。",
        "请复述：今天天气晴朗。",
    ]
    answers = [
        "我是基于 MiniCPM 的在线语言模型，可持续更新内部记忆。",
        "我已准备好，可以帮你记录与回答。",
        "在线记忆指模型在交互中持续写入与读取内部状态。",
        "今天天气晴朗。",
    ]
    i = rng.randrange(len(prompts))
    return Sample("chat", prompts[i], answers[i], [], [], n_latent_replace=0)


def sample_turnover_stress(rng: random.Random, stage: int) -> Sample:
    """Explicit long-filler sample so turnover_cut must rely on GDN2 memory."""
    proj, lead, code = _pick(rng, PROJECTS), _pick(rng, NAMES), _pick(rng, CODES)
    facts = [f"项目名称是{proj}。", f"负责人是{lead}。", f"密码代号是{code}。"]
    fillers = [f"填充句{i}：今天讨论了无关话题{_pick(rng, CITIES)}。" for i in range(8 + stage)]
    qtype = rng.randint(0, 2)
    if qtype == 0:
        q, ans = "项目名称是什么？", proj
    elif qtype == 1:
        q, ans = "负责人是谁？", lead
    else:
        q, ans = "密码代号是什么？", code
    cot = [f"从早期记忆读取。", f"答案{ans}。"]
    n_rep = 0 if stage == 0 else min(stage, len(cot))
    prompt = (
        f"请先记住：{' '.join(facts)}\n"
        f"以下是干扰：{' '.join(fillers)}\n"
        f"问题：{q}\n短答。"
    )
    return Sample("turnover", prompt, ans, facts, cot, n_latent_replace=n_rep)


def make_session_tensors(tokenizer, device, rng, stage: int, max_fact=64, max_fill=96, max_q=64):
    """Build fact / filler / query+answer tensors for multi-turn LiveMem CE."""
    proj, lead, code = _pick(rng, PROJECTS), _pick(rng, NAMES), _pick(rng, CODES)
    facts = [f"项目名称是{proj}。", f"负责人是{lead}。", f"密码代号是{code}。"]
    qtype = rng.randint(0, 2)
    if qtype == 0:
        q, ans = "项目名称是什么？请只答名称。", proj
    elif qtype == 1:
        q, ans = "负责人是谁？请只答姓名。", lead
    else:
        q, ans = "密码代号是什么？请只答代号。", code
    fact = "请记住：" + "".join(facts)
    fillers = "\n".join([f"无关填充{i}：天气多云，继续巡检。" for i in range(6 + stage)])

    def tok(text, max_len, suffix=""):
        messages = [{"role": "user", "content": text}]
        try:
            p = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=bool(suffix), enable_thinking=False
            )
        except TypeError:
            p = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=bool(suffix)
            )
        if suffix:
            p = p + suffix
        return tokenizer(
            p, add_special_tokens=False, truncation=True, max_length=max_len, return_tensors="pt"
        ).input_ids.to(device)

    fact_ids = tok(fact, max_fact)
    filler_ids = tok(fillers, max_fill)
    full_q = tok(q, max_q, suffix=ans)
    try:
        p_only = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        p_only = tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
    n_prompt = len(tokenizer(p_only, add_special_tokens=False).input_ids)
    labels = full_q.clone()
    labels[:, : min(n_prompt, labels.size(1))] = -100
    if (labels != -100).sum().item() == 0:
        labels[:, -2:] = full_q[:, -2:]
    return fact_ids, filler_ids, full_q, labels, ans


def build_batch(rng: random.Random, stage: int, n: int) -> List[Sample]:
    makers = [sample_memory_qa, sample_project_qa, sample_arith_cot, sample_chat_keep]
    if stage >= 1:
        makers.append(sample_turnover_stress)
    return [makers[i % len(makers)](rng, stage) for i in range(n)]
