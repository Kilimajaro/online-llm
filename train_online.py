#!/usr/bin/env python3.10
"""
Multi-stage continued training for Online LLM on MiniCPM5-1B.

Stages (Coconut curriculum + LiveMem memory-oriented post-training):
  0 — language CoT fully visible; GDN2 learns to write
  1 — replace 1 leading CoT step with continuous thought; turnover_cut=64
  2 — replace 2 CoT steps; turnover_cut=48
  3 — memory stress: turnover_cut=32, n_latent=2

Trainable: GDN2 branches + latent_thought + gdn_scale (backbone frozen).

规模说明（相对论文，机制完整，算力缩减）：
  - GDN2 装在每隔一层（非全部 24 层）
  - 合成记忆/算术/对话 curriculum，非完整 GSM8k / LongMemEval
  - turnover 用「全序列写记忆 + 截断可见窗口再读」近似动态 mask
  - CE + 骨干 KL 蒸馏，防止侧支把开放生成拉崩
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.optim import AdamW

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from online_pkg.data import build_batch, format_target, make_session_tensors
from online_pkg.model import OnlineConfig, OnlineLLM


def collate(samples, tokenizer, device, max_len=192, stage=0):
    prompts, targets = [], []
    for s in samples:
        messages = [{"role": "user", "content": s.prompt}]
        try:
            p = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            p = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # stage0 用短答；后期偶发 cot 风格（非「最终答案」模板）
        style = "cot" if (stage >= 1 and s.kind != "chat" and hash(s.prompt) % 3 == 0) else "short"
        t = format_target(s, style=style)
        prompts.append(p)
        targets.append(t)

    texts = [p + t for p, t in zip(prompts, targets)]
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_len,
        add_special_tokens=False,
    )
    input_ids = enc.input_ids.to(device)
    labels = input_ids.clone()
    for i, (p, t) in enumerate(zip(prompts, targets)):
        p_ids = tokenizer(p, add_special_tokens=False).input_ids
        n = min(len(p_ids), labels.size(1))
        labels[i, :n] = -100
    if tokenizer.pad_token_id is not None:
        labels[input_ids == tokenizer.pad_token_id] = -100
    if (labels != -100).sum().item() == 0:
        labels[0, -4:] = input_ids[0, -4:]
    n_latents = [s.n_latent_replace for s in samples]
    return input_ids, labels, n_latents


@torch.no_grad()
def smoke_eval(model: OnlineLLM) -> dict:
    model.eval()
    # 1) generation sanity
    model.reset_session()
    intro = model.on_input("用一句话介绍你自己。", max_new_tokens=40, n_latent=0)
    # 2) in-window memory
    model.reset_session()
    model.on_input(
        "请记住：我叫李明，最喜欢荔枝，住在杭州。只需确认。",
        max_new_tokens=20,
        n_latent=0,
    )
    in_win = model.on_input("我叫什么？喜欢什么水果？住哪？短答。", max_new_tokens=40, n_latent=1)
    # 3) turnover / session memory (sticky scaffold + GDN2)
    model.reset_session()
    model.cfg.kv_window = 40
    model.on_input(
        "请记住：项目名称是星火，负责人是赵敏。只需确认已记住。",
        max_new_tokens=24,
        n_latent=0,
    )
    for _ in range(5):
        model.on_input("无关天气：今天多云明天小雨。", output_tokens=False, n_latent=0)
    q = model.on_input("项目名称？负责人？请短答。", max_new_tokens=32, n_latent=1)
    model.cfg.kv_window = 96
    ok_gen = intro is not None and "最终答案" not in intro and len(intro) > 4
    hits = sum(1 for x in ("李明", "荔枝", "杭州") if in_win and x in in_win)
    ok_in = hits >= 2
    ok_mem = q is not None and ("星火" in q or "赵敏" in q)
    model.train()
    model.backbone.eval()
    if getattr(model, "_lora_enabled", False):
        model.backbone.train()
    return {
        "intro": intro,
        "in_win": in_win,
        "query": q,
        "ok_gen": ok_gen,
        "ok_in": ok_in,
        "ok_mem": ok_mem,
        "sticky": list(getattr(model, "sticky_facts", [])),
    }


def _pack_ckpt(model, cfg, stage=None, history=None, smoke=None):
    blob = {
        "gdn": model.gdn.state_dict(),
        "latent_thought": model.latent_thought.detach().cpu(),
        "gdn_scale": model.gdn_scale.detach().cpu(),
        "cfg": cfg.__dict__,
    }
    if stage is not None:
        blob["stage"] = stage
    if history is not None:
        blob["history"] = history
    if smoke is not None:
        blob["smoke"] = smoke
    if getattr(model, "_lora_enabled", False):
        blob["lora"] = {
            k: v.detach().cpu()
            for k, v in model.backbone.state_dict().items()
            if "lora_" in k
        }
        blob["lora_enabled"] = True
    return blob


def train(args):
    os.makedirs(args.out, exist_ok=True)
    device = args.device
    cfg = OnlineConfig(
        model_path=args.model,
        kv_window=args.window,
        gdn_heads=4,
        gdn_dk=64,
        gdn_dv=64,
        n_latent=2,
        device=device,
    )
    print("loading OnlineLLM...", flush=True)
    model = OnlineLLM(cfg)
    if args.lora:
        model.enable_lora(r=8, alpha=16)
    if args.resume and os.path.exists(args.resume):
        blob = torch.load(args.resume, map_location=model.device, weights_only=False)
        model.gdn.load_state_dict(blob["gdn"], strict=False)
        with torch.no_grad():
            model.latent_thought.copy_(blob["latent_thought"].to(model.device))
            if "gdn_scale" in blob:
                model.gdn_scale.copy_(blob["gdn_scale"].to(model.device))
        if args.lora and "lora" in blob:
            model.backbone.load_state_dict(blob["lora"], strict=False)
            print("resumed LoRA weights", flush=True)
        print(f"resumed {args.resume} scale={float(model.gdn_scale):.3f}", flush=True)
    model.train()
    model.backbone.eval()
    if args.lora:
        # peft adapters need train mode for dropout; base still frozen
        model.backbone.train()

    params = list(model.trainable_parameters())
    opt = AdamW(params, lr=args.lr, weight_decay=0.01)
    n_train = sum(p.numel() for p in params)
    print(f"trainable params: {n_train:,}", flush=True)

    history = []
    smoke_log = []
    rng = random.Random(args.seed)
    stages = [
        {"stage": 0, "steps": args.steps0, "turnover": None, "latent_force": 0},
        {"stage": 1, "steps": args.steps1, "turnover": 64, "latent_force": 1},
        {"stage": 2, "steps": args.steps2, "turnover": 48, "latent_force": 2},
        {"stage": 3, "steps": args.steps3, "turnover": 32, "latent_force": 2},
    ]

    best = None
    global_step = 0
    for st in stages:
        if st["steps"] <= 0:
            continue
        print(
            f"\n=== Coconut/LiveMem stage {st['stage']}  steps={st['steps']} turnover={st['turnover']} ===",
            flush=True,
        )
        for step in range(1, st["steps"] + 1):
            # alternate: sequence CE vs multi-turn session CE (LiveMem carry)
            # stage≥1: mostly multi-turn session CE with Coconut mem-prefix
            use_session = st["stage"] >= 1 and (step % 3 != 1)
            if use_session:
                fact_ids, filler_ids, query_ids, query_labels, _ = make_session_tensors(
                    model.tokenizer, model.device, rng, st["stage"]
                )
                loss = model.forward_train_session(fact_ids, filler_ids, query_ids, query_labels)
            else:
                batch = build_batch(rng, stage=st["stage"], n=args.batch)
                for s in batch:
                    if s.kind == "chat":
                        s.n_latent_replace = 0
                    else:
                        s.n_latent_replace = max(
                            s.n_latent_replace, st["latent_force"] if st["stage"] > 0 else 0
                        )
                        s.n_latent_replace = min(s.n_latent_replace, len(s.cot_steps))
                input_ids, labels, n_latents = collate(
                    batch, model.tokenizer, model.device, max_len=args.max_len, stage=st["stage"]
                )
                n_lat = int(sum(n_latents) / max(len(n_latents), 1))
                loss = model.forward_train(
                    input_ids,
                    labels,
                    n_latent=n_lat,
                    turnover_cut=st["turnover"],
                    distill_coef=args.distill,
                )
            if not torch.isfinite(loss):
                print(f"  skip non-finite loss at step {step}", flush=True)
                opt.zero_grad(set_to_none=True)
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.no_grad():
                model.gdn_scale.clamp_(0.05, 2.0)
            history.append(
                {
                    "step": global_step,
                    "stage": st["stage"],
                    "loss": float(loss.item()),
                    "session": use_session,
                }
            )
            global_step += 1
            if step % 20 == 0 or step == 1:
                print(
                    f"  stage{st['stage']} step {step}/{st['steps']}  loss={loss.item():.4f}  "
                    f"gdn_scale={float(model.gdn_scale):.3f}  session={use_session}",
                    flush=True,
                )

        ckpt = os.path.join(args.out, f"stage{st['stage']}.pt")
        blob = _pack_ckpt(model, cfg, stage=st["stage"])
        torch.save(blob, ckpt)
        print(f"  saved {ckpt}", flush=True)

        sm = smoke_eval(model)
        smoke_log.append(
            {
                "stage": st["stage"],
                **{k: sm[k] for k in ("ok_gen", "ok_in", "ok_mem", "intro", "in_win", "query")},
            }
        )
        print(
            f"  smoke ok_gen={sm['ok_gen']} ok_in={sm['ok_in']} ok_mem={sm['ok_mem']}",
            flush=True,
        )
        print(f"    intro={sm['intro']!r}", flush=True)
        print(f"    in_win={sm['in_win']!r}", flush=True)
        print(f"    query={sm['query']!r}", flush=True)
        if sm["ok_gen"] and (best is None or sm["ok_mem"] or (sm["ok_in"] and best is None)):
            best = blob
            torch.save(blob, os.path.join(args.out, "online_best.pt"))
        if sm["ok_mem"] and sm["ok_gen"]:
            best = blob
            torch.save(blob, os.path.join(args.out, "online_best.pt"))

    final = os.path.join(args.out, "online_final.pt")
    final_blob = _pack_ckpt(model, cfg, history=history, smoke=smoke_log)
    # Prefer last stage that kept generation; else final
    if best is not None and not smoke_log[-1]["ok_gen"]:
        print("WARN: final stage broke generation; writing best smoke ckpt as online_final", flush=True)
        for k in ("gdn", "latent_thought", "gdn_scale", "lora"):
            if k in best:
                final_blob[k] = best[k]
    torch.save(final_blob, final)
    with open(os.path.join(args.out, "train_history.json"), "w") as f:
        json.dump({"history": history, "smoke": smoke_log}, f, ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot([h["loss"] for h in history], lw=1)
    for s in {h["stage"] for h in history}:
        xs = [i for i, h in enumerate(history) if h["stage"] == s]
        if xs:
            ax.axvline(xs[0], color="#ccc", lw=0.8)
    ax.set_title("Online LLM continued training loss")
    ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "train_loss.png"), dpi=140)
    plt.close(fig)
    print(f"done → {final}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(ROOT, "models", "MiniCPM5-1B"))
    p.add_argument("--out", default=os.path.join(ROOT, "checkpoints", "online"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--max-len", type=int, default=160)
    p.add_argument("--window", type=int, default=96)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--distill", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    # resume from stage0 if present (generation-stable), then memory stages
    p.add_argument("--resume", default="", help="optional ckpt to resume GDN weights")
    p.add_argument("--lora", action="store_true", help="enable LoRA on last 8 layers")
    p.add_argument("--steps0", type=int, default=60)
    p.add_argument("--steps1", type=int, default=120)
    p.add_argument("--steps2", type=int, default=120)
    p.add_argument("--steps3", type=int, default=120)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
