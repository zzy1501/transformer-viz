# Transformer Internals Observatory

[English](README.md) · [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Frontend: no build step](https://img.shields.io/badge/frontend-no%20build%20step-success.svg)](#)
[![CI](https://github.com/zzy1501/transformer-viz/actions/workflows/ci.yml/badge.svg)](https://github.com/zzy1501/transformer-viz/actions/workflows/ci.yml)

A self-hosted observatory for the internals of a transformer: type a prompt, then look at
every attention head, every logit, every layer — and **compare several models on the same
input side by side**.

It runs a real GPT-2 in your browser session, but the interesting part is not "another
attention heatmap". It is the two things existing explainers do not do:

- a **drill-down flow diagram** of the forward pass, and
- a **multi-model comparison** that answers *"what is different between these two models?"*

![Detail view](docs/preview.png)

![Flow comparison](docs/preview-compare.png)

> **These are real GPT-2 activations, not mock data.** Prompt: `The opposite of hot is`.
>
> **Detail view** — attention piles onto the BOS token, and the logit lens drifts
> `not → now → sometimes → cooler → cold` before committing at layer 10.
>
> **Comparison view** — `gpt2` (12L, 10.0% on `" cold"`) vs `gpt2-medium` (24L, 68.7%).
> Same prediction, very different confidence and depth: the verdict panel reports that
> the small model commits at 83% of its depth, the medium one at 58%.

---

## Why another one?

| | [Transformer Explainer] | [LLM Visualization] | This project |
|---|---|---|---|
| Strong at | any prompt, sampling knobs, real GPT-2 | matrix shapes, QKV split, 3D layout | both, plus structure |
| Structure | vertical pipeline only | yes, but input is hard-coded | **clickable flow diagram** |
| Cross-model | — | — | **same input, N models side by side** |
| Question it answers | "why this token?" | "what does a matrix look like?" | **"how do two models differ?"** |

[Transformer Explainer]: https://poloclub.github.io/transformer-explainer/
[LLM Visualization]: https://bbycroft.net/llm

---

## What you get

**Detail view** — one model, one layer, one head:

- attention matrix with hover inspection and row/column highlighting
- next-token distribution with temperature / top-k recomputed **client-side** (instant, no round trip)
- **logit lens**: what each layer would predict on its own
- **head ablation**: zero out a head and measure the KL divergence it causes

**Flow comparison** — up to 4 models, same prompt:

- the full pipeline `Tokens → Embedding → Block×N → LayerNorm → Unembed → Softmax → next token`
- every block shows an attention thumbnail, residual-stream norm, and its logit-lens guess
- **click any block** to drill into that exact layer of that exact model
- an automatic verdict: do the models agree, at what relative depth did each commit to its answer,
  how do the architectures and tokenizations differ

**Bilingual UI** — English and 中文, toggled in the header or via `?lang=en` / `?lang=zh`.

---

## Quick start (zero dependencies)

```bash
python server/app.py --mock
```

Open <http://127.0.0.1:8420>. No `pip install`, no model download — three mock models
(4L×4H / 6L×6H / 12L×12H) are enough to exercise the whole UI and the comparison view.

On Windows you can also double-click `run.bat mock`; on macOS/Linux, `./run.sh mock`.

## Real models

```bash
pip install -r requirements.txt

python server/app.py --models gpt2
python server/app.py --models gpt2,pythia-70m   # multi-model comparison
```

The first run downloads weights from HuggingFace (GPT-2 ≈ 500 MB). If a model fails to
load, the server **keeps running** and falls back to mock data, printing the reason.

Check the badge in the top-right corner: `MOCK` means fake data, `gpt2 · 12L×12H` means real.

## CLI

```text
python server/app.py [options]

  --mock                fake data, load no weights
  --port INT            listen port (default 8420)
  --host STR            bind address (default 127.0.0.1)
  --models a,b          comma-separated model names
  --device cpu|cuda
  --max-tokens INT      sequence cap (default 48)
```

Environment variables (`TV_MOCK`, `TV_PORT`, `TV_MODELS`, `TV_DEVICE`, `TV_MAX_TOKENS`)
work too and take precedence when both are set through a launcher.

Deep links: `#detail` / `#compare`, optionally with a prompt, a model list and a language.

```text
http://127.0.0.1:8420/?q=The%20opposite%20of%20hot%20is&lang=en&models=gpt2,gpt2-medium#compare
```

## API

```text
GET  /api/models                      -> available models + runtime mode
POST /api/trace    {text, model, top_k}       -> tokens, top-k logits, logit lens, head stats
POST /api/overview {text, model}              -> per-layer thumbnails for the flow diagram
POST /api/attn     {text, model, layer, head} -> one T×T attention matrix
POST /api/ablate   {text, model, layer, head} -> output change after zeroing that head
POST /api/compare  {text, models: [...]}      -> several models, one request
```

Errors return `400 {"error": "..."}` rather than crashing the server.

---

## Design notes

**The data contract matters more than the model.** 12 layers × 12 heads × 100 tokens is
1.44M floats — 5.7 MB as fp32, ~15 MB as JSON. So: the first screen ships a ~20 KB summary,
attention is fetched per `layer×head`, and the flow diagram uses 24×24 uint8 thumbnails.

**Sampling belongs in the client.** `p^(1/T)` is equivalent to `softmax(logit/T)`, so
temperature and top-k are recomputed from the already-fetched probabilities. Dragging a
slider is instant instead of a network round trip.

**Mocks should behave like real models.** The three mock models share one preference prior,
so they agree on the top token and differ only in confidence (0.36 → 0.50 → 0.68) and in
how early they commit. That is the actual pattern across model sizes, and it keeps the demo
from teaching the wrong intuition.

**No build step.** `web/` is plain HTML/CSS/ES2019. Clone, run, edit, refresh.

---

## Project layout

```text
server/model.py    runtimes: MockRuntime + HookedRuntime (TransformerLens), identical API
server/app.py      stdlib HTTP server, pure dict->dict endpoint functions, LRU cache
web/               single-page UI, Canvas rendering, no framework
scripts/           smoke_test.py — boots the server, hits every endpoint
.github/workflows  CI: Ubuntu + Windows, Python 3.10 + 3.12
```

## Roadmap

1. **Activation patching** — inject layer L of model A into model B and watch the output move.
   Highest research value per line of code.
2. **Direct logit attribution** — decompose the final logit per head and per layer.
3. **Head classification** — label previous-token / induction heads from the existing `head_stats`.
4. **Smarter cross-model alignment** — align by computation rather than by relative depth.

## Limitations

- Inference only. No training, no gradients, no backprop.
- Mock data is fake. Never draw conclusions from it.
- Comparisons require every model to fit in memory at once.
- Single request, single sequence (`batch=1`).
- Attention is O(T²); the default cap is 48 tokens.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Run `python scripts/smoke_test.py` before a PR.

## License

[MIT](LICENSE).

## Acknowledgements

Inspired by [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) (Georgia Tech)
and [LLM Visualization](https://bbycroft.net/llm) (Brendan Bycroft).
Built on [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens);
the mock task design nods to Andrej Karpathy's [minGPT](https://github.com/karpathy/minGPT).
