"""推理层：多模型注册表。真实 TransformerLens 模型 / 无依赖 Mock，接口一致。

真实模式安装：
    pip install torch transformer-lens

环境变量：
    TV_MODELS      逗号分隔的模型名，默认 gpt2（如 gpt2,pythia-70m）
    TV_MOCK        置 1 强制走 mock
    TV_MAX_TOKENS  序列长度上限，默认 48
    TV_DEVICE      cpu / cuda
"""

from __future__ import annotations

import math
import os
import random
import re
import threading
import zlib

MAX_TOKENS = int(os.environ.get("TV_MAX_TOKENS", "48"))
DEVICE = os.environ.get("TV_DEVICE", "cpu")
FORCE_MOCK = os.environ.get("TV_MOCK", "0") == "1"

# mock 假词表
_VOCAB = [
    " the", " a", " of", " to", " and", " in", " is", " that", " for", " it",
    " as", " with", " was", " on", " be", " by", " this", " are", " or", " from",
    " at", " an", " not", " but", " they", " you", " we", " can", " will", " more",
    " data", " model", " visual", " user", " text", " token", " Paris", " France",
    " city", " capital", " answer", " question", " layer", " attention", ".\n", ",",
]

# name, 展示名, 层数, 头数, d_model
MOCK_SPECS = [
    ("mock-tiny", "Mock Tiny · 4L×4H", 4, 4, 256),
    ("mock-small", "Mock Small · 6L×6H", 6, 6, 512),
    ("mock", "Mock Base · 12L×12H", 12, 12, 768),
]


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    es = [math.exp(x - m) for x in xs]
    s = sum(es) or 1.0
    return [e / s for e in es]


def _stable_hash(s: str) -> int:
    """跨进程稳定的哈希。内置 hash() 对字符串加了盐，重启后会变。"""
    return zlib.crc32(s.encode("utf-8"))


def _jitter(seed: str, i: int) -> float:
    """0.00~0.59 的确定性小扰动。"""
    return (_stable_hash(f"{seed}|{i}") % 60) / 100


def thumbnail(mat: list[list[float]], size: int = 24) -> list[list[int]]:
    """把 T×T 注意力压到 ≤size×size 的 0-255 缩略图，用于流程图里的迷你热力图。"""
    T = len(mat)
    if T == 0:
        return []
    bin_ = max(1, math.ceil(T / size))
    out = []
    for i in range(0, T, bin_):
        row = []
        for j in range(0, T, bin_):
            block = [
                mat[r][c]
                for r in range(i, min(i + bin_, T))
                for c in range(j, min(j + bin_, T))
            ]
            row.append(int(round(max(block) * 255)))
        out.append(row)
    return out


# ---------------------------------------------------------------- mock 运行时


class MockRuntime:
    """确定性假模型：按 name 区分不同"规模"，让对比模式有真实差异。"""

    kind = "mock"

    def __init__(self, name: str = "mock", label: str = "Mock", n_layers: int = 12,
                 n_heads: int = 12, d_model: int = 768) -> None:
        self.name = name
        self.label = label
        self.meta = {
            "name": name,
            "label": label,
            "model": label,
            "kind": self.kind,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_model": d_model,
            "n_ctx": 1024,
            "d_vocab": 50257,
            "max_tokens": MAX_TOKENS,
            "device": "none",
        }

    @staticmethod
    def _raw_tokens(text: str) -> list[str]:
        return [t for t in re.findall(r"\s*[A-Za-z']+|\s*[^\sA-Za-z]", text) if t]

    @classmethod
    def _tokens(cls, text: str) -> list[str]:
        toks = cls._raw_tokens(text)[:MAX_TOKENS]
        return toks or ["."]

    def _candidates(self, text: str) -> list[str]:
        seen: dict[str, None] = {}
        for t in self._tokens(text)[-3:] + _VOCAB:
            seen.setdefault(t.strip() or t, None)
        return list(seen)

    def _scores(self, text: str, layer: int, cands: list[str]) -> list[float]:
        """所有 mock 模型共享同一份"基准偏好"，只在置信度和收敛速度上分化。

        真实世界里同一家族的模型对同一输入往往给出相同的 top-1，
        差别在概率大小和"第几层就定下来"，这里刻意模拟这个性质。
        """
        base = random.Random(f"base|{text}")
        base_map = {c: base.gauss(0, 2) for c in cands}
        noise = random.Random(f"{self.name}|noise|{text}|{layer}")
        conf = 1 + 0.04 * self.meta["n_layers"]        # 层数越多略自信，但别让 softmax 饱和
        k = (self.meta["n_layers"] - layer) / self.meta["n_layers"]
        return [base_map[c] * conf + noise.gauss(0, 1) * 2.0 * k for c in cands]

    def _norms(self, text: str) -> list[float]:
        """残差流范数：随层数单调增长，量级随模型宽度放大。"""
        width = self.meta["d_model"] / 768
        return [round((8 + L * 1.7) * width + _jitter(self.name + text, L), 3)
                for L in range(self.meta["n_layers"])]

    def _pattern(self, text: str, layer: int) -> list[list[list[float]]]:
        toks = self._tokens(text)
        T = len(toks)
        out = []
        for h in range(self.meta["n_heads"]):
            rng = random.Random(f"{self.name}|{text}|{layer}|{h}")
            rows = []
            for i in range(T):
                raw = [rng.random() ** (1 + layer / 6) for _ in range(i + 1)]
                rows.append(softmax(raw) + [0.0] * (T - i - 1))
            out.append(rows)
        return out

    def _head_stats(self, patterns):
        row = []
        for h, mat in enumerate(patterns):
            last = mat[-1]
            ent = -sum(p * math.log(p + 1e-12) for p in last if p > 0) / math.log(max(len(last), 2))
            row.append({"head": h, "entropy": round(ent, 4), "max": round(max(last), 4)})
        return row

    def trace(self, text: str, top_k: int = 20) -> dict:
        toks = self._tokens(text)
        n_layers = self.meta["n_layers"]

        cands = self._candidates(text)
        final = softmax(self._scores(text, n_layers - 1, cands))
        order = sorted(range(len(cands)), key=lambda i: -final[i])[:top_k]

        lens, head_stats = [], []
        for L in range(n_layers):
            p = softmax(self._scores(text, L, cands))
            best = max(range(len(cands)), key=lambda i: p[i])
            lens.append({"layer": L, "token": cands[best], "prob": round(p[best], 4)})
            head_stats.append(self._head_stats(self._pattern(text, L)))

        return {
            "kind": self.kind,
            "model": self.name,
            "label": self.label,
            "meta": self.meta,
            "tokens": toks,
            "ids": [_stable_hash(t) % self.meta["d_vocab"] for t in toks],
            "truncated": len(self._raw_tokens(text)) > MAX_TOKENS,
            "logits_top": {
                "tokens": [cands[i] for i in order],
                "probs": [round(final[i], 6) for i in order],
            },
            "logit_lens": lens,
            "resid_norm": self._norms(text),
            "head_stats": head_stats,
        }

    def overview(self, text: str) -> dict:
        """逐层概览：流程图里每个 Block 一张缩略图。"""
        layers = []
        norms = self._norms(text)
        for L in range(self.meta["n_layers"]):
            patterns = self._pattern(text, L)
            T = len(patterns[0])
            avg = [
                [sum(patterns[h][i][j] for h in range(len(patterns))) / len(patterns) for j in range(T)]
                for i in range(T)
            ]
            stats = self._head_stats(patterns)
            layers.append({
                "layer": L,
                "thumb": thumbnail(avg),
                "resid_norm": norms[L],
                "entropy": round(sum(s["entropy"] for s in stats) / len(stats), 4),
            })
        return {"model": self.name, "layers": layers, "tokens": self._tokens(text)}

    def attention(self, text: str, layer: int, head: int) -> dict:
        return {
            "layer": layer, "head": head,
            "pattern": self._pattern(text, layer)[head],
            "tokens": self._tokens(text),
        }

    def ablate(self, text: str, layer: int, head: int) -> dict:
        cands = self._candidates(text)
        before = softmax(self._scores(text, self.meta["n_layers"] - 1, cands))
        noise = random.Random(f"{self.name}|ablated|{text}|{layer}|{head}")
        base = random.Random(f"{self.name}|base|{text}")
        base_map = {c: base.gauss(0, 1) for c in cands}
        after = softmax([base_map[c] + noise.gauss(0, 1) * 0.6 for c in cands])

        def top(p, n=5):
            idx = sorted(range(len(p)), key=lambda i: -p[i])[:n]
            return [{"token": cands[i], "prob": round(p[i], 5)} for i in idx]

        kl = sum(a * math.log((a + 1e-12) / (b + 1e-12)) for a, b in zip(before, after))
        return {
            "layer": layer, "head": head,
            "kl": round(kl, 4),
            "before": top(before), "after": top(after),
            "changed": top(before, 1)[0]["token"] != top(after, 1)[0]["token"],
        }


# ------------------------------------------------------- 真实 TransformerLens


class HookedRuntime:
    kind = "transformer-lens"

    def __init__(self, name: str = "gpt2", label: str | None = None) -> None:
        import torch
        from transformer_lens import HookedTransformer

        self.name = name
        self.label = label or name
        self.torch = torch
        self.model = HookedTransformer.from_pretrained(name, device=DEVICE)
        self.model.eval()
        cfg = self.model.cfg
        self.meta = {
            "name": name,
            "label": self.label,
            "model": name,
            "kind": self.kind,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "d_model": cfg.d_model,
            "n_ctx": cfg.n_ctx,
            "d_vocab": cfg.d_vocab,
            "max_tokens": MAX_TOKENS,
            "device": DEVICE,
        }

    def _tokens(self, text: str) -> list[str]:
        return self.model.to_str_tokens(text)[:MAX_TOKENS]

    def _forward(self, text: str):
        torch = self.torch
        tokens = self.model.to_tokens(text)[:, :MAX_TOKENS]
        with torch.no_grad():
            logits, cache = self.model.run_with_cache(tokens)
        return logits, cache, tokens

    def _unembed(self, resid):
        try:
            return self.model.unembed(self.model.ln_final(resid))
        except Exception:
            return self.model.ln_final(resid) @ self.model.W_U + self.model.b_U

    def trace(self, text: str, top_k: int = 20) -> dict:
        torch = self.torch
        logits, cache, tokens = self._forward(text)
        n_layers = self.meta["n_layers"]

        final = torch.softmax(logits[0, -1].float(), dim=-1)
        top = torch.topk(final, min(top_k, final.shape[-1]))

        lens, norms = [], []
        for L in range(n_layers):
            resid = cache["resid_post", L][0, -1]
            norms.append(round(float(resid.float().norm()), 4))
            p = torch.softmax(self._unembed(resid).float(), dim=-1)
            best = int(torch.argmax(p))
            lens.append({"layer": L, "token": self.model.to_string([best]),
                         "prob": round(float(p[best]), 5)})

        head_stats = []
        for L in range(n_layers):
            pattern = cache["pattern", L][0].float()
            last = pattern[:, -1, :]
            ent = -(last * torch.log(last + 1e-12)).sum(-1) / math.log(max(last.shape[-1], 2))
            mx = last.max(-1).values
            head_stats.append([
                {"head": h, "entropy": round(float(ent[h]), 4), "max": round(float(mx[h]), 4)}
                for h in range(pattern.shape[0])
            ])

        return {
            "kind": self.kind,
            "model": self.name,
            "label": self.label,
            "meta": self.meta,
            "tokens": self._tokens(text),
            "ids": [int(t) for t in tokens[0]],
            "truncated": self.model.to_tokens(text).shape[1] > MAX_TOKENS,
            "logits_top": {
                "tokens": [self.model.to_string([int(i)]) for i in top.indices],
                "probs": [round(float(v), 6) for v in top.values],
            },
            "logit_lens": lens,
            "resid_norm": norms,
            "head_stats": head_stats,
        }

    def overview(self, text: str) -> dict:
        import torch
        _, cache, _ = self._forward(text)
        layers = []
        for L in range(self.meta["n_layers"]):
            pattern = cache["pattern", L][0].float()      # [H, T, T]
            avg = pattern.mean(0)                          # 对头取平均
            layers.append({
                "layer": L,
                "thumb": thumbnail(avg.tolist()),
                "resid_norm": round(float(cache["resid_post", L][0, -1].float().norm()), 4),
                "entropy": round(float(
                    -(avg[-1] * torch.log(avg[-1] + 1e-12)).sum() / math.log(max(avg.shape[-1], 2))
                ), 4),
            })
        return {"model": self.name, "layers": layers, "tokens": self._tokens(text)}

    def attention(self, text: str, layer: int, head: int) -> dict:
        _, cache, _ = self._forward(text)
        pattern = cache["pattern", layer][0].float()
        return {"layer": layer, "head": head, "pattern": pattern[head].tolist(),
                "tokens": self._tokens(text)}

    def ablate(self, text: str, layer: int, head: int) -> dict:
        import torch
        from transformer_lens import utils

        orig_logits, _, tokens = self._forward(text)

        def hook_z(z, hook):
            z[:, :, head, :] = 0.0
            return z

        with torch.no_grad():
            abl_logits = self.model.run_with_hooks(
                tokens, fwd_hooks=[(utils.get_act_name("z", layer), hook_z)])

        p = torch.softmax(orig_logits[0, -1].float(), -1)
        q = torch.softmax(abl_logits[0, -1].float(), -1)
        kl = float((p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).sum())

        def top(probs, n=5):
            t = torch.topk(probs, n)
            return [{"token": self.model.to_string([int(i)]), "prob": round(float(v), 5)}
                    for i, v in zip(t.indices, t.values)]

        return {"layer": layer, "head": head, "kl": round(kl, 4),
                "before": top(p), "after": top(q),
                "changed": bool(torch.argmax(p) != torch.argmax(q))}


# ------------------------------------------------------------------ 注册表


def _torch_available() -> bool:
    if FORCE_MOCK:
        return False
    try:
        import torch  # noqa: F401
        import transformer_lens  # noqa: F401
        return True
    except Exception:
        return False


_REAL = _torch_available()


def model_specs() -> list[dict]:
    """返回可用模型列表（不含加载状态）。"""
    if not _REAL:
        specs = [{
            "name": n, "label": label, "kind": "mock",
            "n_layers": L, "n_heads": H, "d_model": D,
        } for n, label, L, H, D in MOCK_SPECS]
        # --models 在 mock 模式下按名字过滤；若指定的都是真模型名，就退回全部 mock
        wanted = [s.strip() for s in os.environ.get("TV_MODELS", "").split(",") if s.strip()]
        if wanted:
            picked = [s for s in specs if s["name"] in wanted]
            if picked:
                return picked
        return specs

    names = [s.strip() for s in os.environ.get("TV_MODELS", "gpt2").split(",") if s.strip()]
    return [{"name": n, "label": n, "kind": "real",
             "n_layers": None, "n_heads": None, "d_model": None} for n in names]


_instances: dict[str, object] = {}
_lock = threading.Lock()
_specs = {s["name"]: s for s in model_specs()}


def model_names() -> list[str]:
    return list(_specs)


def get_runtime(name: str):
    """懒加载 + 缓存。首次调用真模型会触发权重下载。"""
    if name in _instances:
        return _instances[name]
    with _lock:
        if name in _instances:
            return _instances[name]
        spec = _specs.get(name)
        if spec is None:
            raise ValueError(f"未知模型 {name!r}，可选：{', '.join(_specs)}")
        if spec["kind"] == "mock":
            rt = MockRuntime(spec["name"], spec["label"], spec["n_layers"],
                             spec["n_heads"], spec["d_model"])
        else:
            try:
                rt = HookedRuntime(spec["name"], spec["label"])
            except Exception as e:
                print(f"[runtime] 加载 {name} 失败（{type(e).__name__}: {e}），该模型退回 mock")
                rt = MockRuntime(spec["name"], f"{spec['label']} (fallback)",
                                 12, 12, 768)
        print(f"[runtime] {name} -> {rt.kind} 已就绪")
        _instances[name] = rt
        return rt


def runtime_mode() -> str:
    return "real" if _REAL else "mock"
