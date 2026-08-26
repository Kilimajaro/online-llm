# Online LLM

**Continuous online language model on MiniCPM5-1B** — Coconut latent idle, LiveMem (GDN2), in-place TTT, inner speech, and proactive speaking.

[中文说明](README_zh.md) · [Mechanism notes](ONLINE_LLM.md)

---

## What this is

A research / prototype stack that keeps a language model **always on**:

| Piece | Role |
|--------|------|
| **Coconut idle** | Latent self-evolution with no user tokens |
| **LiveMem GDN2** | Gated delta memory every other layer + soft prefix readout |
| **In-place TTT** | Local plasticity on last-layer MLP `down_proj` |
| **`inner_speech`** | Rolling Chinese inner monologue from continuous thought |
| **`generate_from_mind`** | Dual-process: evolve monologue → answer with mind turn + state conditioning |
| **Proactive speak** | Speak-drive decides *when*; publish evolved inner speech as *what* |

Base model: [openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) (download separately; not shipped in this repo).

---

## Repository layout

```
app_gradio.py          # Gradio demo (Apple/Pi-style UI)
train_online.py        # Multi-stage Coconut + LiveMem training
online_pkg/            # Core package
  model.py             # OnlineLLM, mind path, proactive speak
  speak_drive.py       # ICM / surprise / crystallize speak drive
  gdn2.py              # LiveMem GDN2 heads
  data.py              # Curriculum batches
  router.py            # Memory panel helpers
online_lm.py           # Earlier online LM experiments
online_minicpm.py      # MiniCPM-oriented online probes
continuous_lm_numpy.py # Numpy continuous-LM sketch
checkpoints/online/online_final.pt   # Trained side-branch checkpoint
ONLINE_LLM.md          # Short mechanism card (中文)
```

Large local backbone weights under `models/` are **gitignored**. Intermediate `stage*.pt` files are also ignored; ship `online_final.pt` only.

---

## Setup

```bash
# Python 3.10+ recommended; CUDA GPU strongly preferred
pip install -r requirements.txt

# Backbone (example)
huggingface-cli download openbmb/MiniCPM5-1B --local-dir models/MiniCPM5-1B
# or: git lfs clone https://huggingface.co/openbmb/MiniCPM5-1B models/MiniCPM5-1B
```

Paths in `app_gradio.py` default to:

- `models/MiniCPM5-1B`
- `checkpoints/online/online_final.pt`

---

## Run the demo

```bash
python3.10 app_gradio.py
# open http://127.0.0.1:7860
```

UI highlights: chat-first layout, button toggles for **follow trajectory** / **proactive speak**, accordion lab for continuous-state viz.

---

## Train (optional)

```bash
python3.10 train_online.py --help
# typical multi-stage run (see script docstring for curriculum)
python3.10 train_online.py --steps0 80 --steps1 100 --steps2 100 --steps3 120 \
  --lr 1e-4 --distill 0.12 --device cuda:0
```

Trainable: GDN2 branches + `latent_thought` + `gdn_scale` (backbone frozen; optional LoRA on late layers).

---

## Honest limits

- 1B backbone world knowledge is limited; factual answers can still hallucinate.
- Latent-only decode is weak; fluent speech still uses the chat LM head, **conditioned** on LiveMem / Coconut / inner speech.
- This is a mechanism prototype, not a production assistant.

---

## License & attribution

Code in this repository is provided for research and education.  
MiniCPM5 weights and tokenizer remain under their upstream license (OpenBMB / ModelBest). Please respect Hugging Face model card terms.
