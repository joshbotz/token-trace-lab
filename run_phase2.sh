#!/bin/bash
# Phase 2: real attention capture on the small models + a 7B trace (echo attempt).
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python

echo "[p2] attention 1.5B ..."
$PY attention_run.py "Qwen/Qwen2.5-1.5B-Instruct"

echo "[p2] attention 3B ..."
$PY attention_run.py "Qwen/Qwen2.5-3B-Instruct"

echo "[p2] 7B trace (bf16) ..."
$PY run7b.py

echo "[p2] complete."
