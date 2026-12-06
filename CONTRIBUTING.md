# Contributing

Thanks for taking a look. This project is small on purpose — a single-page UI and a
dependency-free backend — so contributions stay easy to review.

## Development setup

```bash
git clone <your-fork>
cd transformer-viz
python server/app.py --mock        # zero dependencies, fake data
```

Then open <http://127.0.0.1:8420>.

To work with real models:

```bash
pip install -r requirements.txt
python server/app.py --models gpt2
```

## Before opening a PR

```bash
python scripts/smoke_test.py
```

It boots the server in mock mode, exercises every endpoint, and asserts the invariants
(causal mask, rows sum to 1, error paths return 4xx). CI runs the same script on
Ubuntu and Windows, Python 3.10 and 3.12.

## Code layout

| Path | What lives there |
|---|---|
| `server/model.py` | Runtimes. `MockRuntime` and `HookedRuntime` must keep the **same interface** (`trace` / `overview` / `attention` / `ablate`). |
| `server/app.py` | Stdlib HTTP routing + LRU cache. Endpoints are plain `dict -> dict` functions. |
| `web/app.js` | Rendering, sampling, comparison. No build step, no framework. |
| `web/style.css` | All styling. |

## Adding a model

- **Mock variants**: add a row to `MOCK_SPECS` in `server/model.py`.
- **Real models**: any [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)-supported
  name works — pass it via `--models`.

## Adding an endpoint

1. Write a pure function `api_xxx(body: dict) -> dict` in `server/app.py`.
2. Register it in `ROUTES`.
3. Add a case to `scripts/smoke_test.py`.
4. Document it in the README.

## Style

- Python: stdlib only in `server/` and `scripts/`. Keep it 3.9+ compatible.
- JavaScript: no build step. Plain ES2019, no dependencies.
- Comments explain *why*, not *what*.

## Known rough edges (good first issues)

- UI strings are Chinese-only; an English locale is welcome.
- Cross-model layer alignment (comparing models with different depths) is naive — it is
  currently done by relative depth, not by matched computation.
- No activation patching yet.
