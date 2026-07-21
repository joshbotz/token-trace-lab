"""
Token Trace Lab — watch one next-token prediction form, layer by layer.

For the "I Am a Token" blog post. Runs an open-weight model on the echo riddle,
then for the FINAL token position records, at every layer:
  - the logit-lens top-k predicted tokens + probabilities (does it sharpen to "echo"?)
  - cosine drift of the residual vector (layer-to-layer, and toward the final vector)
  - probability of a fixed watchlist of candidate words across depth (the "cloud condensing")
  - which earlier tokens the final position attends to (averaged over heads)

Model-agnostic: uses HuggingFace output_hidden_states / output_attentions, so it works
for Qwen, Llama, GPT-2, etc. without TransformerLens compatibility risk.

Outputs land in ./results/ as JSON + CSV + PNG, one set per model.
"""

import os, json, csv, traceback
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

RIDDLE = ("I speak without a mouth and hear without ears. "
          "I have no body, but I come alive with the wind. What am I?")

# candidate words we track across all layers (the "cloud" of contenders)
WATCH = ["echo", "wind", "ghost", "voice", "sound", "air", "breath",
         "shadow", "whisper", "silence", "nothing", "soul", "spirit", "song"]

MODELS = [
    {"name": "Qwen/Qwen2.5-1.5B-Instruct", "chat": True},
    {"name": "gpt2",                       "chat": False},
]


def pick_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_final_norm(model):
    """Return the model's final norm layer (applied before lm_head), or None."""
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm                      # Llama / Qwen
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f                # GPT-2
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "final_layer_norm"):
        return model.gpt_neox.final_layer_norm       # Pythia / NeoX
    return None


def watch_ids(tok):
    """Map each watch word to a single token id (prefer the leading-space variant)."""
    ids = {}
    for w in WATCH:
        cand = None
        for form in (" " + w, w):
            enc = tok.encode(form, add_special_tokens=False)
            if enc:
                cand = enc[0]
                break
        if cand is not None:
            ids[w] = cand
    return ids


def trace_model(name, chat, topk=10, dtype=torch.float32):
    dev = pick_device()
    print(f"\n=== {name} (device={dev}, dtype={dtype}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.to(dev).eval()

    if chat and getattr(tok, "chat_template", None):
        msgs = [{"role": "user",
                 "content": "Answer this riddle with a single word.\n\n" + RIDDLE}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt = RIDDLE + "\nThe answer is the single word \""

    inputs = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, output_attentions=True)

    hs = out.hidden_states                # tuple len n_layers+1, each [1, seq, d]
    final_norm = get_final_norm(model)
    lm_head = model.get_output_embeddings()
    seq_tokens = tok.convert_ids_to_tokens(inputs["input_ids"][0])
    wids = watch_ids(tok)

    final_vec = hs[-1][0, -1].float()
    layer_topk, drift, watch_track = [], [], []
    prev = None
    head_dtype = lm_head.weight.dtype

    for i in range(len(hs)):
        h = hs[i][0, -1].float()
        hn = final_norm(h.to(head_dtype)) if final_norm is not None else h.to(head_dtype)
        logits = lm_head(hn).float()
        probs = F.softmax(logits, dim=-1)

        p, idx = probs.topk(topk)
        toks = [tok.decode([j]).strip() for j in idx.tolist()]
        layer_topk.append({"layer": i,
                           "top": [[t, round(v, 5)] for t, v in zip(toks, p.tolist())]})

        cos_final = F.cosine_similarity(h, final_vec, dim=0).item()
        cos_prev = F.cosine_similarity(h, prev, dim=0).item() if prev is not None else 1.0
        drift.append({"layer": i, "cos_to_prev": round(cos_prev, 5),
                      "cos_to_final": round(cos_final, 5)})

        row = {"layer": i}
        for w, wid in wids.items():
            row[w] = round(probs[wid].item(), 6)
        watch_track.append(row)
        prev = h

    fl = out.logits[0, -1].float()
    fp, fidx = fl.softmax(-1).topk(topk)
    final_top = [[tok.decode([j]).strip(), round(v, 5)] for j, v in zip(fidx.tolist(), fp.tolist())]

    attn_summary = []
    for li, a in enumerate(out.attentions):
        avg = a[0].mean(0)[-1]            # attention from last position, avg over heads
        k = min(6, avg.shape[0])
        ta = avg.topk(k)
        attn_summary.append({"layer": li,
                             "attends_to": [[seq_tokens[j], round(v, 5)]
                                            for j, v in zip(ta.indices.tolist(), ta.values.tolist())]})

    result = {"model": name, "n_layers": len(hs) - 1, "device": dev,
              "prompt": prompt, "tokens": seq_tokens, "watch_ids": wids,
              "final_top": final_top, "layer_topk": layer_topk,
              "drift": drift, "watch_track": watch_track, "attention": attn_summary}

    slug = name.replace("/", "_")
    with open(os.path.join(RESULTS, f"{slug}.json"), "w") as f:
        json.dump(result, f, indent=2)

    with open(os.path.join(RESULTS, f"{slug}_watch.csv"), "w", newline="") as f:
        cols = ["layer"] + list(wids.keys())
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(watch_track)

    with open(os.path.join(RESULTS, f"{slug}_drift.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "cos_to_prev", "cos_to_final"])
        w.writeheader()
        w.writerows(drift)

    make_plot(slug, name, watch_track, list(wids.keys()))
    print(f"FINAL top-5 for {name}: {final_top[:5]}", flush=True)
    return result


def make_plot(slug, name, watch_track, words):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        layers = [r["layer"] for r in watch_track]
        # only plot words that ever exceed a small threshold (keeps the cloud legible)
        keep = [w for w in words if max(r[w] for r in watch_track) > 0.005]
        plt.figure(figsize=(10, 6))
        for w in keep:
            plt.plot(layers, [r[w] for r in watch_track], marker="o", ms=3, label=w)
        plt.xlabel("layer (depth of processing)")
        plt.ylabel("probability of this word as the next token")
        plt.title(f"Candidates sharpening across layers — {name}")
        plt.legend(loc="upper left", fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS, f"{slug}_candidates.png"), dpi=140)
        plt.close()
    except Exception as e:
        print(f"plot failed for {slug}: {e}", flush=True)


def main():
    results = []
    for m in MODELS:
        try:
            results.append(trace_model(m["name"], m["chat"]))
        except Exception:
            print(f"!! FAILED {m['name']}", flush=True)
            traceback.print_exc()

    # If Qwen-1.5B didn't land on echo, escalate to 3B for a cleaner trace.
    qwen = next((r for r in results if r["model"].endswith("1.5B-Instruct")), None)
    if qwen and not any("echo" == t[0].lower() for t in qwen["final_top"][:3]):
        print("\n1.5B did not put 'echo' in top-3; escalating to Qwen2.5-3B-Instruct", flush=True)
        try:
            trace_model("Qwen/Qwen2.5-3B-Instruct", chat=True)
        except Exception:
            traceback.print_exc()

    print("\nDONE. See results/ for JSON, CSVs, and PNGs.", flush=True)


if __name__ == "__main__":
    main()
