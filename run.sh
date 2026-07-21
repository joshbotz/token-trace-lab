#!/bin/bash
# Sets up an isolated Python 3.12 env and runs the token trace. Logs to results/run.log.
set -e
cd "$(dirname "$0")"

echo "[run] creating venv (python 3.12) ..."
uv venv --python 3.12 .venv

echo "[run] installing deps ..."
uv pip install --python .venv/bin/python torch transformers accelerate matplotlib numpy

echo "[run] starting trace ..."
.venv/bin/python trace.py

echo "[run] complete."
