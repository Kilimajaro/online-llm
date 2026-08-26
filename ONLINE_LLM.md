# Online LLM（MiniCPM5-1B · 类脑连续语言系统）

面壁 `MiniCPM5-1B` 上的持续在线语言模型：**连续表征 + 可塑性 + 可主动开口**。

完整安装与运行说明见 [README_zh.md](README_zh.md) / [README.md](README.md)。

## 机制（对齐「人脑语言系统」的工程近似）

| 组件 | 作用 |
|------|------|
| **Coconut idle** | 无输入时隐空间自演化（每秒一步），写入长程轨迹（默认可回放约 2 万步） |
| **LiveMem GDN2** | 每隔一层 gated delta 记忆；软前缀读出 |
| **In-Place TTT** | 每轮对话 + 空闲复述：改 last-layer MLP `down_proj` 权重（真可塑性） |
| **内言 `inner_speech`** | idle / Coconut 表征直出 + 每轮「内言半拍」写入；只收可读中文 |
| **双过程 `generate_from_mind`** | A) `_evolve_inner_monologue` 内言先走半拍；B) 对话中插入「我还在想：…」+ LiveMem/state 条件化后 `generate(input_ids)` |
| **主动开口** | 驱力门控后**直接发布**刚演化的内言 |
| **硬重置** | 恢复权重快照，清空轨迹 / 历史 / 内言 / 驱力 |

说明：对外回答走统一 mind 路径，而不是「你在想什么」关键词拦截。1B 骨干仍可能编造史实；思维出口来自连续内言机制本身。

## 命令

```bash
python3.10 train_online.py --lora ...
python3.10 app_gradio.py   # http://0.0.0.0:7860
```
