# Online LLM

基于 **面壁 MiniCPM5-1B** 的持续在线语言模型：Coconut 隐空间空转、LiveMem（GDN2）、In-Place TTT、内言流与主动开口。

[English README](README.md) · [机制速览](ONLINE_LLM.md)

---

## 这是什么

让语言模型保持「一直在线」的研究原型：

| 组件 | 作用 |
|------|------|
| **Coconut idle** | 无用户 token 时隐空间自演化 |
| **LiveMem GDN2** | 每隔一层 gated delta 记忆 + 软前缀读出 |
| **In-Place TTT** | 末层 MLP `down_proj` 上的局部可塑性 |
| **`inner_speech`** | 由连续思维写入的滚动中文内言 |
| **`generate_from_mind`** | 双过程：内言半拍 → 带「我还在想」独白与表征条件的回答 |
| **主动开口** | 驱力决定**是否**说；发布刚演化的内言作为**说什么** |

骨干模型：[openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)（需自行下载，不在本仓库内）。

---

## 目录结构

```
app_gradio.py          # Gradio 演示（简约聊天 UI）
train_online.py        # Coconut + LiveMem 多阶段训练
online_pkg/            # 核心包
  model.py             # OnlineLLM、思维路径、主动开口
  speak_drive.py       # ICM / surprise / 凝实等开口驱力
  gdn2.py              # LiveMem GDN2
  data.py              # 课程数据
  router.py            # 记忆面板等
online_lm.py / online_minicpm.py / continuous_lm_numpy.py  # 前期实验
checkpoints/online/online_final.pt   # 侧支训练后的可加载权重
ONLINE_LLM.md          # 机制速记
```

`models/` 下的完整骨干权重已加入 `.gitignore`。中间阶段 `stage*.pt` 不入库，只保留 `online_final.pt`。

---

## 环境

```bash
# 建议 Python 3.10+，需要 CUDA GPU
pip install -r requirements.txt

# 下载骨干
huggingface-cli download openbmb/MiniCPM5-1B --local-dir models/MiniCPM5-1B
```

`app_gradio.py` 默认路径：

- `models/MiniCPM5-1B`
- `checkpoints/online/online_final.pt`

---

## 启动演示

```bash
python3.10 app_gradio.py
# 浏览器打开 http://127.0.0.1:7860
```

界面：聊天优先；**跟随轨迹 / 主动开口**为按钮开关；下方「实验室」可回放连续表征轨迹。

---

## 训练（可选）

```bash
python3.10 train_online.py --help
python3.10 train_online.py --steps0 80 --steps1 100 --steps2 100 --steps3 120 \
  --lr 1e-4 --distill 0.12 --device cuda:0
```

可训练部分：GDN2 + `latent_thought` + `gdn_scale`（骨干冻结；可选末层 LoRA）。

---

## 诚实边界

- 1B 骨干世界知识有限，史实仍可能编造。
- 纯隐空间直出较弱；流畅说话仍走 chat LM head，但用 LiveMem / Coconut / 内言做条件。
- 这是机制原型，不是上线客服。

---

## 许可与归属

本仓库代码用于研究与教学。  
MiniCPM5 权重与分词器遵循上游（OpenBMB / ModelBest）及 Hugging Face 模型卡条款。
