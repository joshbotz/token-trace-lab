"""
Multi-riddle trace + sampling experiment for "I Am a Token".

Runs three single-word-answer riddles (echo / math / logic-wordplay) across the model
ladder, to test whether the "the answer the model gives depends on its size, and small
models grab a word from the prompt instead of reasoning" finding generalizes.

For each model x riddle:
  - logit-lens top-k per layer (case-insensitive candidate tracking)
  - greedy final answer
  - sampling experiment: N samples with randomness on -> distribution of first words
    (the real data for the "same prompt, different answers" / dice-roll beat)

Outputs to ./results/riddles/ as JSON + CSV + PNG.
"""

import os, json, csv, traceback
from collections import Counter
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "riddles")
os.makedirs(RESULTS, exist_ok=True)

RIDDLES = [
    {"id": "echo",
     "q": "I speak without a mouth and hear without ears. I have no body, but I come alive with the wind. What am I?",
     "answer": "echo",
     "watch": ["echo", "wind", "ghost", "voice", "sound", "air", "breath", "shadow",
               "whisper", "silence", "nothing", "soul", "spirit", "song"]},
    {"id": "math_sheep",
     "q": "A farmer has 17 sheep. All but 9 die. How many sheep are left?",
     "answer": "nine",
     "watch": ["nine", "eight", "seven", "ten", "seventeen", "zero", "one", "two",
               "9", "8", "17", "26", "0", "none"]},
    {"id": "logic_short",
     "q": "What word becomes shorter when you add two letters to it?",
     "answer": "short",
     "watch": ["short", "shorter", "shortest", "long", "longer", "small", "tall",
               "word", "less", "few", "the", "a"]},
]

MODELS = [
    {"name": "gpt2",                       "chat": False, "dtype": torch.float32},
    {"name": "Qwen/Qwen2.5-1.5B-Instruct", "chat": True,  "dtype": torch.float32},
    {"name": "Qwen/Qwen2.5-3B-Instruct",   "chat": True,  "dtype": torch.float32},
    {"name": "Qwen/Qwen2.5-7B-Instruct",   "chat": True,  "dtype": torch.bfloat16},
]

N_SAMPLES = 24
TEMPS = [0.7, 1.0]


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def get_final_norm(model):
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f
    return None


def watch_ids(tok, words):
    """Map each watch word to the set of token ids for its case/space variants."""
    out = {}
    for w in words:
        ids = set()
        for form in (" " + w, w, " " + w.capitalize(), w.capitalize(),
                     " " + w.upper(), w.upper()):
            enc = tok.encode(form, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
        out[w] = sorted(ids)
    return out


def build_prompt(tok, q, chat):
    if chat and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": "Answer with a single word.\n\n" + q}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return q + "\nThe single-word answer is \""


def trace_one(model, tok, dev, riddle, chat, topk=10):
    prompt = build_prompt(tok, riddle["q"], chat)
    inputs = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    hs = out.hidden_states
    fn = get_final_norm(model)
    head = model.get_output_embeddings()
    hd = head.weight.dtype
    wids = watch_ids(tok, riddle["watch"])

    layer_topk, watch_track = [], []
    for i in range(len(hs)):
        h = hs[i][0, -1].float()
        hn = fn(h.to(hd)) if fn is not None else h.to(hd)
        probs = F.softmax(head(hn).float(), dim=-1)
        p, idx = probs.topk(topk)
        layer_topk.append({"layer": i,
                           "top": [[tok.decode([j]).strip(), round(v, 5)] for j, v in zip(idx.tolist(), p.tolist())]})
        row = {"layer": i}
        for w, ids in wids.items():
            row[w] = round(float(sum(probs[j].item() for j in ids)), 6)
        watch_track.append(row)

    fl = out.logits[0, -1].float().softmax(-1)
    fp, fidx = fl.topk(topk)
    final_top = [[tok.decode([j]).strip(), round(v, 5)] for j, v in zip(fidx.tolist(), fp.tolist())]
    return {"prompt": prompt, "final_top": final_top,
            "layer_topk": layer_topk, "watch_track": watch_track,
            "n_layers": len(hs) - 1}


def sample_one(model, tok, dev, riddle, chat):
    prompt = build_prompt(tok, riddle["q"], chat)
    inputs = tok(prompt, return_tensors="pt").to(dev)
    res = {}
    for temp in TEMPS:
        firsts = []
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=4, do_sample=True,
                                 temperature=temp, top_p=1.0,
                                 num_return_sequences=N_SAMPLES,
                                 pad_token_id=tok.eos_token_id)
        for g in gen:
            new = g[inputs["input_ids"].shape[1]:]
            txt = tok.decode(new, skip_special_tokens=True).strip()
            word = txt.split()[0].strip('".,!?:;)("\'').lower() if txt.split() else "(empty)"
            firsts.append(word)
        res[str(temp)] = dict(Counter(firsts).most_common())
    return res


def plot(slug, title, watch_track, words):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        layers = [r["layer"] for r in watch_track]
        keep = [w for w in words if max(r[w] for r in watch_track) > 0.01]
        plt.figure(figsize=(10, 6))
        for w in keep:
            plt.plot(layers, [r[w] for r in watch_track], marker="o", ms=3, label=w)
        plt.xlabel("layer"); plt.ylabel("probability of next token")
        plt.title(title); plt.legend(loc="upper left", fontsize=8); plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS, f"{slug}.png"), dpi=140)
        plt.close()
    except Exception as e:
        print("plot failed:", e, flush=True)


def main():
    dev = pick_device()
    summary = {}
    for m in MODELS:
        name = m["name"]
        print(f"\n##### loading {name} #####", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            print("!! load failed", name); traceback.print_exc(); continue

        for r in RIDDLES:
            try:
                tr = trace_one(model, tok, dev, r, m["chat"])
                sp = sample_one(model, tok, dev, r, m["chat"])
                slug = f"{name.replace('/', '_')}__{r['id']}"
                rec = {"model": name, "riddle": r["id"], "question": r["q"],
                       "canonical_answer": r["answer"], **tr, "sampling": sp}
                with open(os.path.join(RESULTS, f"{slug}.json"), "w") as f:
                    json.dump(rec, f, indent=2)
                with open(os.path.join(RESULTS, f"{slug}_watch.csv"), "w", newline="") as f:
                    cols = ["layer"] + r["watch"]
                    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(tr["watch_track"])
                plot(slug, f"{r['id']} candidates — {name}", tr["watch_track"], r["watch"])
                summary[slug] = {"final_top3": tr["final_top"][:3],
                                 "sample_temp1.0": sp.get("1.0", {})}
                print(f"[{name} / {r['id']}] greedy={tr['final_top'][:3]}  sample(T=1.0)={sp.get('1.0', {})}", flush=True)
            except Exception:
                print(f"!! failed {name}/{r['id']}"); traceback.print_exc()

        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(os.path.join(RESULTS, "SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nDONE. See results/riddles/SUMMARY.json", flush=True)


if __name__ == "__main__":
    main()
