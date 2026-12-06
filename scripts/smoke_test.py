"""Smoke test: boot the server in mock mode and exercise every endpoint.

    python scripts/smoke_test.py

No third-party dependencies, no model download. Used by CI and locally.
Exits non-zero on the first failed assertion.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = os.environ.get("SMOKE_PORT", "8899")
BASE = f"http://127.0.0.1:{PORT}"


def _get(path: str) -> dict:
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read())


def _post(path: str, body: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read())


def _wait_ready(timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            return _get("/api/models")
        except Exception:
            time.sleep(0.4)
    raise SystemExit("smoke: server did not become ready in time")


def main() -> None:
    env = dict(os.environ, TV_MOCK="1", TV_PORT=PORT)
    proc = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "server", "app.py"), "--mock", "--port", PORT],
        cwd=ROOT,
        env=env,
    )
    try:
        info = _wait_ready()
        assert info["mode"] == "mock", f"expected mock mode, got {info['mode']}"
        names = [m["name"] for m in info["models"]]
        assert len(names) >= 2, f"need at least 2 mock models, got {names}"

        # --- trace
        tr = _post("/api/trace", {"text": "The capital of France is", "model": names[-1]})
        assert tr["tokens"], "trace returned no tokens"
        assert len(tr["logit_lens"]) == tr["meta"]["n_layers"], "logit lens length != n_layers"
        total = sum(tr["logits_top"]["probs"])
        assert abs(total - 1) < 0.05, f"top-k probs not normalized: {total}"

        # --- overview (flow diagram thumbnails)
        ov = _post("/api/overview", {"text": "hello", "model": names[0]})
        assert len(ov["layers"]) == info["models"][0]["n_layers"], "overview layer count mismatch"
        assert ov["layers"][0]["thumb"], "overview thumbnail is empty"

        # --- attention: causal mask + rows sum to 1
        at = _post("/api/attn", {"text": "hello", "model": names[0], "layer": 0, "head": 0})
        pattern = at["pattern"]
        assert len(pattern) == len(at["tokens"]), "pattern is not T x T"
        for i, row in enumerate(pattern):
            assert abs(sum(row[: i + 1]) - 1) < 1e-6, f"row {i} does not sum to 1"
            assert all(v == 0 for v in row[i + 1 :]), f"row {i} leaks into the future"

        # --- ablation
        ab = _post("/api/ablate", {"text": "hello", "model": names[0], "layer": 0, "head": 0})
        assert ab["before"] and ab["after"], "ablation payload incomplete"
        assert ab["kl"] >= 0, "KL divergence must be non-negative"

        # --- multi-model compare
        cmp_ = _post("/api/compare", {"text": "hello", "models": names[:2]})
        assert len(cmp_["results"]) == 2, "compare did not return 2 results"
        for r in cmp_["results"]:
            assert r["trace"]["tokens"], "compare: empty trace"
            assert r["overview"]["layers"], "compare: empty overview"

        # --- error paths must be 4xx, not 500
        for bad in ({"text": "", "model": names[0]}, {"text": "hi", "model": "nope"}):
            try:
                _post("/api/trace", bad)
                raise AssertionError(f"expected 400 for {bad}")
            except urllib.error.HTTPError as e:
                assert e.code == 400, f"expected 400, got {e.code}"

        # --- static page
        with urllib.request.urlopen(BASE + "/", timeout=10) as r:
            html = r.read().decode("utf-8")
        assert "Transformer" in html, "index.html not served"
        assert "app.js" in html, "index.html does not reference app.js"

        print("smoke: all checks passed")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
