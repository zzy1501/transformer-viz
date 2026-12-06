"""零依赖 HTTP 服务：只用 Python 标准库。

    python server/app.py
    # 打开 http://127.0.0.1:8420

接口：
    GET  /api/models                     -> 可用模型列表
    POST /api/trace    {text, model, top_k}      -> tokens / logits / logit lens / 头统计
    POST /api/overview {text, model}             -> 逐层缩略图（流程图用）
    POST /api/attn     {text, model, layer, head}-> 单层单头注意力矩阵
    POST /api/ablate   {text, model, layer, head}-> 消融该头后的输出变化
    POST /api/compare  {text, models: [...]}     -> 多模型同一输入的同框结果
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def _apply_cli() -> None:
    """命令行参数必须在 import model 之前写进环境变量。

    model.py 在导入时就会读取 TV_MOCK / TV_MODELS / TV_MAX_TOKENS，
    所以这里先解析、先落环境，再导入。
    """
    import argparse

    p = argparse.ArgumentParser(
        prog="transformer-viz",
        description="Transformer Internals Observatory — 本地可视化 Transformer 内部机制",
    )
    p.add_argument("--mock", action="store_true", help="使用假数据，不加载任何模型权重")
    p.add_argument("--port", type=int, help="监听端口（默认 8420）")
    p.add_argument("--host", help="监听地址（默认 127.0.0.1）")
    p.add_argument("--models", help="逗号分隔的模型名，如 gpt2,pythia-70m")
    p.add_argument("--device", help="cpu / cuda")
    p.add_argument("--max-tokens", type=int, dest="max_tokens", help="序列长度上限（默认 48）")
    args, _ = p.parse_known_args()

    if args.mock:
        os.environ["TV_MOCK"] = "1"
    if args.port:
        os.environ["TV_PORT"] = str(args.port)
    if args.host:
        os.environ["TV_HOST"] = args.host
    if args.models:
        os.environ["TV_MODELS"] = args.models
    if args.device:
        os.environ["TV_DEVICE"] = args.device
    if args.max_tokens:
        os.environ["TV_MAX_TOKENS"] = str(args.max_tokens)


_apply_cli()

from model import MAX_TOKENS, get_runtime, model_names, model_specs, runtime_mode  # noqa: E402

# Windows 控制台默认 GBK，直接打印非 ASCII 会抛 UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

WEB = os.path.join(ROOT, "web")
PORT = int(os.environ.get("TV_PORT", "8420"))
HOST = os.environ.get("TV_HOST", "127.0.0.1")

CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
CACHE_MAX = 128


def cached(key: tuple, fn):
    if key in CACHE:
        CACHE.move_to_end(key)
        return CACHE[key]
    val = fn()
    CACHE[key] = val
    if len(CACHE) > CACHE_MAX:
        CACHE.popitem(last=False)
    return val


def _text_of(body: dict) -> str:
    text = (body.get("text") or "").strip()
    if not text:
        raise ValueError("text 不能为空")
    return text


def _model_of(body: dict) -> str:
    name = body.get("model") or model_names()[0]
    if name not in model_names():
        raise ValueError(f"未知模型 {name!r}，可选：{', '.join(model_names())}")
    return name


def api_models(_body: dict | None = None) -> dict:
    specs = model_specs()
    return {"mode": runtime_mode(), "models": specs, "max_tokens": MAX_TOKENS}


def api_trace(body: dict) -> dict:
    text, name = _text_of(body), _model_of(body)
    top_k = max(1, min(int(body.get("top_k", 20)), 100))
    return cached(("trace", name, text, top_k), lambda: get_runtime(name).trace(text, top_k))


def api_overview(body: dict) -> dict:
    text, name = _text_of(body), _model_of(body)
    return cached(("ov", name, text), lambda: get_runtime(name).overview(text))


def api_attn(body: dict) -> dict:
    text, name = _text_of(body), _model_of(body)
    rt = get_runtime(name)
    layer, head = int(body.get("layer", 0)), int(body.get("head", 0))
    n_layers, n_heads = rt.meta["n_layers"], rt.meta["n_heads"]
    if not 0 <= layer < n_layers:
        raise ValueError(f"layer 需在 0..{n_layers - 1} 之间")
    if not 0 <= head < n_heads:
        raise ValueError(f"head 需在 0..{n_heads - 1} 之间")
    return cached(("attn", name, text, layer, head), lambda: rt.attention(text, layer, head))


def api_ablate(body: dict) -> dict:
    text, name = _text_of(body), _model_of(body)
    layer, head = int(body.get("layer", 0)), int(body.get("head", 0))
    return cached(("abl", name, text, layer, head),
                  lambda: get_runtime(name).ablate(text, layer, head))


def api_compare(body: dict) -> dict:
    """同一输入跑多个模型。结果按传入顺序返回，供前端并排渲染。"""
    text = _text_of(body)
    names = body.get("models") or model_names()[:2]
    if not isinstance(names, list) or not names:
        raise ValueError("models 必须是非空数组")
    if len(names) > 4:
        raise ValueError("一次最多对比 4 个模型")
    for n in names:
        if n not in model_names():
            raise ValueError(f"未知模型 {n!r}")

    results = []
    for n in names:
        rt = get_runtime(n)
        results.append({
            "model": n,
            "label": rt.meta["label"],
            "meta": rt.meta,
            "trace": cached(("trace", n, text, 20), lambda n=n: rt.trace(text, 20)),
            "overview": cached(("ov", n, text), lambda n=n: rt.overview(text)),
        })
    return {"text": text, "mode": runtime_mode(), "results": results}


ROUTES = {
    "/api/models": api_models,
    "/api/trace": api_trace,
    "/api/overview": api_overview,
    "/api/attn": api_attn,
    "/api/ablate": api_ablate,
    "/api/compare": api_compare,
}

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "TransformerViz/0.2"

    def _send(self, raw: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _json(self, obj, status: int = 200) -> None:
        self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", status)

    def _static(self, rel: str) -> None:
        path = os.path.normpath(os.path.join(WEB, rel))
        if not path.startswith(WEB) or not os.path.isfile(path):
            return self._json({"error": "not found"}, 404)
        with open(path, "rb") as f:
            raw = f.read()
        self._send(raw, CONTENT_TYPES.get(os.path.splitext(path)[1], "application/octet-stream"))

    def do_GET(self) -> None:
        p = urlparse(self.path).path
        if p == "/api/models":
            return self._json(api_models())
        if p == "/":
            return self._static("index.html")
        return self._static(p.lstrip("/"))

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self) -> None:
        p = urlparse(self.path).path
        fn = ROUTES.get(p)
        if fn is None:
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("请求体必须是 JSON 对象")
            self._json(fn(body))
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[http] %s\n" % (fmt % args))


def main() -> None:
    url = f"http://{HOST}:{PORT}"
    specs = model_specs()
    print("=" * 66)
    print(f"  Transformer Internals Observatory  ->  {url}")
    print(f"  mode: {runtime_mode():<6} models: {len(specs)}   max_tokens: {MAX_TOKENS}")
    for s in specs:
        print(f"    - {s['name']:<16} {s['label']}")
    if runtime_mode() == "mock":
        print("  [!] Mock data (fake numbers, for UI work only).")
        print("      For real models:  pip install -r requirements.txt")
        print("      and:              python server/app.py --models gpt2,pythia-70m")
    print("=" * 66)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
