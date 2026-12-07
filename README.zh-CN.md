# Transformer 内部观测台

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Frontend: no build step](https://img.shields.io/badge/frontend-no%20build%20step-success.svg)](#)

本地自托管的 Transformer 内部机制观测台。输入一句话，看每一层、每个注意力头、每个 logit 的真实数值，
并且可以把**同一段输入喂给多个模型，并排对比它们的逐层流程**。

它的重点不是"再画一张注意力热力图"，而是现有工具都没做的两件事：

- **可下钻的前向流程图**
- **多模型对比**，直接回答"这两个模型到底差在哪"

![细节视图](docs/preview.png)

![流程对比](docs/preview-compare.png)

> **截图是真实 GPT-2 激活，不是假数据。** 输入：`The opposite of hot is`。
>
> **细节视图** —— 注意力大量集中在 BOS token 上；Logit Lens 从 `not` 漂移到
> `now → sometimes → cooler → cold`，在第 10 层锁定答案。
>
> **对比视图** —— `gpt2`（12 层，对 `" cold"` 置信度 10.0%）vs `gpt2-medium`（24 层，68.7%）。
> 预测一致，但置信度与"锁定深度"差别很大：小模型用掉 83% 的深度，中模型只用了 58%。

---

## 为什么还要再做一遍？

| | [Transformer Explainer] | [LLM Visualization] | 本项目 |
|---|---|---|---|
| 强项 | 任意输入、采样参数、真实 GPT-2 | 矩阵形状、QKV 拆分、3D 布局 | 兼有，且补结构 |
| 结构认知 | 只有纵向管线 | 有，但输入写死 | **可点击的流程图** |
| 横向对照 | — | — | **同输入多模型并排** |
| 回答的问题 | "为什么选了这个词" | "矩阵长什么样" | **"两个模型差在哪"** |

[Transformer Explainer]: https://poloclub.github.io/transformer-explainer/
[LLM Visualization]: https://bbycroft.net/llm

---

## 两个视图

**细节视图**（单模型 × 单层 × 单头）：

- 注意力矩阵，悬停查权重，行列高亮
- 下一 token 分布，温度 / top-k **在前端重算**（即时，不请求服务端）
- **Logit Lens**：每一层单独解码，看第几层"想好"答案
- **头消融**：把某个头置零，用 KL 散度衡量它对最终预测的影响

**流程对比**（最多 4 个模型，同一输入）：

- 完整管线 `Tokens → Embedding → Block×N → LayerNorm → Unembed → Softmax → 下一 token`
- 每个 Block 显示注意力缩略图、残差流范数、该层 Logit Lens 猜测
- **点任意一层**即可下钻到该模型该层的注意力细节
- 自动结论：预测是否一致、各自在多少**相对深度**锁定答案、架构与分词差异

**中英双语界面** —— 标题栏一键切换，也可用 `?lang=en` / `?lang=zh` 直接指定。

---

## 快速开始（零依赖）

```bash
python server/app.py --mock
```

打开 <http://127.0.0.1:8420>。不需要 `pip install`，不下载任何权重——三个 mock 模型
（4L×4H / 6L×6H / 12L×12H）足够把界面和对比视图跑通。

Windows 也可以双击 `run.bat mock`；macOS / Linux 用 `./run.sh mock`。

## 接真模型

```bash
pip install -r requirements.txt

python server/app.py --models gpt2
python server/app.py --models gpt2,pythia-70m   # 多模型对比
```

首次运行会从 HuggingFace 下载权重（GPT-2 ≈ 500 MB）。某个模型加载失败时，服务**不会崩**，
会退回 mock 并打印原因。

看右上角 badge：`MOCK` 是假数据，`gpt2 · 12L×12H` 是真模型。

## 命令行参数

```text
python server/app.py [options]

  --mock                使用假数据，不加载权重
  --port INT            端口（默认 8420）
  --host STR            监听地址（默认 127.0.0.1）
  --models a,b          逗号分隔的模型名
  --device cpu|cuda
  --max-tokens INT      序列长度上限（默认 48）
```

环境变量（`TV_MOCK` / `TV_PORT` / `TV_MODELS` / `TV_DEVICE` / `TV_MAX_TOKENS`）同样生效。

深度链接：`#detail` / `#compare`，可附带输入、模型列表和界面语言。

```text
http://127.0.0.1:8420/?q=The%20opposite%20of%20hot%20is&lang=zh&models=gpt2,gpt2-medium#compare
```

## 接口

```text
GET  /api/models                      -> 可用模型 + 运行模式
POST /api/trace    {text, model, top_k}       -> tokens、top-k logits、logit lens、头统计
POST /api/overview {text, model}              -> 逐层缩略图（流程图用）
POST /api/attn     {text, model, layer, head} -> 单个 T×T 注意力矩阵
POST /api/ablate   {text, model, layer, head} -> 消融该头后的输出变化
POST /api/compare  {text, models: [...]}      -> 多模型一次返回
```

错误统一返回 `400 {"error": "..."}`，不会把服务搞崩。

---

## 设计取舍

**数据契约比模型更关键。** 12 层 × 12 头 × 100 token = 144 万浮点数，fp32 5.7 MB，
JSON 序列化约 15 MB。所以：首屏只发 ~20 KB 摘要，注意力按 `层×头` 分片拉取，
流程图用 24×24 的 uint8 缩略图。

**采样放前端。** `p^(1/T)` 与 `softmax(logit/T)` 等价，温度与 top-k 直接用已有概率重算，
拖滑块是即时的，不是每次等一次网络往返。

**Mock 也要像真的。** 三个 mock 模型共享同一份偏好先验，所以 top-1 一致，
只在置信度（0.36 → 0.50 → 0.68）和收敛深度上分化——这正是不同规模模型的真实规律，
避免用假数据教会错误的直觉。

**没有构建步骤。** `web/` 是纯 HTML/CSS/ES2019，改完刷新即可。

---

## 目录结构

```text
server/model.py    运行时：MockRuntime + HookedRuntime（TransformerLens），接口一致
server/app.py      标准库 HTTP 服务，端点都是 dict->dict 纯函数，带 LRU 缓存
web/               单页界面，Canvas 渲染，无框架
scripts/           smoke_test.py——起服务、打全部接口、断言不变量
.github/workflows  CI：Ubuntu + Windows，Python 3.10 + 3.12
```

## 路线图

1. **激活 patching** —— 把 A 模型第 L 层激活注入 B，看输出怎么变。单位代码量研究价值最高。
2. **Direct Logit Attribution** —— 把最终 logit 分解到每个头、每层。
3. **注意力头自动分类** —— 用已有 `head_stats` 标记 previous-token / induction head。
4. **更合理的跨模型对齐** —— 目前按相对深度对齐，应当按计算对应关系对齐。

## 已知限制

- **只做推理**，不涉及训练与反向传播。
- **mock 是假数据**，不要用它得出任何结论。
- 多模型对比要求所有模型同时装得下内存。
- 单请求单序列（`batch=1`）。
- 注意力是 O(T²)，默认上限 48 token。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。提交 PR 前请先跑 `python scripts/smoke_test.py`。

## 许可证

[MIT](LICENSE)。

## 致谢

灵感来自佐治亚理工的 [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)
与 Brendan Bycroft 的 [LLM Visualization](https://bbycroft.net/llm)。
基于 [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)；
mock 任务的设计致敬 Andrej Karpathy 的 [minGPT](https://github.com/karpathy/minGPT)。
