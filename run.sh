#!/usr/bin/env bash
# Transformer Internals Observatory — launcher for macOS / Linux
#
#   ./run.sh              real model (needs pip install -r requirements.txt)
#   ./run.sh mock         zero-dependency fake data
#   ./run.sh mock 8500    custom port
#
# Override the interpreter if needed:  PYTHON=python ./run.sh mock

set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
ARGS=()

if [[ "${1:-}" == "mock" ]]; then
  ARGS+=(--mock)
  shift
fi

if [[ -n "${1:-}" ]]; then
  ARGS+=(--port "$1")
fi

exec "$PY" server/app.py "${ARGS[@]}"
