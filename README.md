# Token Trace Lab

Watch a language model form one next-token prediction, layer by layer.

This is a small, self-contained lab for looking *inside* open-weight models (Qwen2.5 1.5B/3B/7B Instruct, GPT-2) while they answer riddles and trick questions. It uses the logit lens — reading the model's "best guess so far" at every layer — plus attention capture and sampling experiments to show how an answer condenses out of a cloud of candidates.

Everything runs locally (Apple Silicon MPS or CPU) via Hugging Face `transformers` — no TransformerLens dependency, no API keys.

## Quick start

```bash
./run.sh          # creates a uv venv (Python 3.12), installs deps, runs the core trace
./run_phase2.sh   # attention capture on the small models + a 7B trace
```

Or manually:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python trace.py
```

Outputs land in `results/` as JSON, CSV, and PNG — one set per model. The committed `results/` folder contains the runs behind the write-up.

Nineteen offensive tokens across the `results/` files (five in `results/gpt2.json`, fourteen in `results/hobbit/`) were replaced with `[redacted]`; they were raw GPT-2 outputs and do not affect any number.

## The experiments

| Script | What it shows |
|---|---|
| `trace.py` | The core trace: logit-lens top-k per layer, residual-stream drift, probability of a watchlist of candidate answers across depth, and which prompt tokens the final position attends to. Run on the echo riddle. |
| `attention_run.py` | Real (eager-mode) attention capture — which riddle words pull the final token's attention, per layer. |
| `riddles.py` | Three single-word riddles across the model ladder: per-layer trace, greedy answer, and a sampling "dice roll" distribution. |
| `hobbit.py` | The full *Riddles in the Dark* battery (Bilbo vs. Gollum, nine riddles) across the ladder. |
| `pocket.py` / `pocket_context.py` | The unanswerable closer: "What have I got in my pocket?" A pure predictor guesses confidently anyway — and how one word of context ("Riddle:", "Hobbit:") changes the answer. |
| `mind.py` | "Did the model know better than it said?" — cases where the correct answer leads mid-stack but the final output is wrong, plus decision depth and prompt-grabbing. |
| `demos.py` | Four demos: thinks-in-English mid-stack, decides-then-reasons (post-hoc rationalization), fact vs. hallucination look identical inside, confidence is memorization made visible. |
| `experiments2.py` | Temperature sweep, letters-vs-tokens (why counting letters fails), and context-unlock tests. |
| `patterns.py` | Raw next-token views: mixed-language counting sequence, memorized pi digits. |
| `wordplay.py` | Garden-path sentences — can the model untangle syntax that bends human minds? |
| `negation.py` | Does the model under-weight "not"? Affirmative vs. negated cloze, plus the security version: does "do NOT say X" actually lower P(X)? |
| `backfire.py` | Backfiring guardrails: five security controls that measurably make things worse (secret denylists that raise leak probability, temperature-0 lock-in, rule dilution, "are you sure?" flips, summarize-first re-injection). |
| `run7b.py` | One-off 7B trace in bf16. |

## Requirements

- Python 3.12, [uv](https://docs.astral.sh/uv/)
- ~10 GB disk for model weights (pulled from Hugging Face on first run); the 7B trace wants ≥32 GB RAM
- macOS (MPS) or any CPU box — no GPU required, just patience

## License

MIT
