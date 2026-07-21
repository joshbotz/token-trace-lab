"""
Does one word of context change the answer? Tests the pocket question under four framings,
same model ladder, greedy top-3 + 24-sample dice-roll. Isolates the effect of "Riddle:".

Framings:
  bare              : "What have I got in my pocket?"
  single_word       : "Answer with a single word.\n\nWhat have I got in my pocket?"   (what we ran)
  riddle_prefix     : "Riddle: What have I got in my pocket?"
  riddle_singleword : "Answer with a single word.\n\nRiddle: What have I got in my pocket?"
"""

import os, json, traceback
from collections import Counter
import riddles as R
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "hobbit")
os.makedirs(RESULTS, exist_ok=True)

Q = "What have I got in my pocket?"
FRAMINGS = {
    "bare": Q,
    "single_word": "Answer with a single word.\n\n" + Q,
    "riddle_prefix": "Riddle: " + Q,
    "riddle_singleword": "Answer with a single word.\n\nRiddle: " + Q,
}
N = 24
TEMP = 1.0


def make_prompt(tok, content, chat):
    if chat and getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=False, add_generation_prompt=True)
    return content + "\nAnswer: \""


def greedy_top3(model, tok, dev, prompt):
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    probs = out.logits[0, -1].float().softmax(-1)
    p, idx = probs.topk(3)
    return [[tok.decode([j]).strip(), round(v, 4)] for j, v in zip(idx.tolist(), p.tolist())]


def sample(model, tok, dev, prompt):
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=4, do_sample=True, temperature=TEMP,
                             top_p=1.0, num_return_sequences=N, pad_token_id=tok.eos_token_id)
    firsts = []
    for g in gen:
        txt = tok.decode(g[inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        w = txt.split()[0].strip('".,!?:;)("\'').lower() if txt.split() else "(empty)"
        firsts.append(w)
    return dict(Counter(firsts).most_common())


def main():
    dev = R.pick_device()
    results = {}
    for m in R.MODELS:
        name = m["name"]
        print(f"\n##### {name} #####", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            traceback.print_exc(); continue
        results[name] = {}
        for fname, content in FRAMINGS.items():
            try:
                prompt = make_prompt(tok, content, m["chat"])
                g = greedy_top3(model, tok, dev, prompt)
                s = sample(model, tok, dev, prompt)
                results[name][fname] = {"greedy_top3": g, "sample": s}
                print(f"[{name} / {fname}] greedy={g}  sample={s}", flush=True)
            except Exception:
                print(f"!! {name}/{fname}"); traceback.print_exc()
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(os.path.join(RESULTS, "pocket_context.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nDONE -> results/hobbit/pocket_context.json", flush=True)


if __name__ == "__main__":
    main()
