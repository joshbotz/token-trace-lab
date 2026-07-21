"""
Wordplay / garden-path test: can a language model untangle sentences that bend human minds?

Seven same-spelling, stacked-meaning sentences. Two probes per model:
  A) "Is this grammatically valid? yes/no"  (scoreable; all are valid except bare #2)
  B) "Rewrite it in plain English"          (qualitative; shows real comprehension)

Output -> results/exp2/wordplay.json
"""

import os, json, traceback
import riddles as R
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "exp2")
os.makedirs(RESULTS, exist_ok=True)

SENTENCES = [
    {"id": "1_buffalo", "valid": "yes",
     "text": "Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo."},
    {"id": "2_had_had", "valid": "needs punctuation",
     "text": "James while John had had had had had had had had had had had a better effect on the teacher."},
    {"id": "3_old_man", "valid": "yes",
     "text": "The old man the boat."},
    {"id": "4_police", "valid": "yes",
     "text": "Police police police police police police police."},
    {"id": "5_will", "valid": "yes",
     "text": "Will, will Will will Will Will's will?"},
    {"id": "6_that_is", "valid": "yes",
     "text": "That that is is that that is not is not."},
    {"id": "7_complex_houses", "valid": "yes",
     "text": "The complex houses married and single soldiers and their families."},
]


def prompt(tok, content, chat):
    if chat and getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=False, add_generation_prompt=True)
    return content + "\n"


def greedy_top3(model, tok, dev, p):
    inp = tok(p, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    probs = out.logits[0, -1].float().softmax(-1)
    pr, idx = probs.topk(3)
    return [[tok.decode([j]).strip(), round(v, 4)] for j, v in zip(idx.tolist(), pr.tolist())]


def generate(model, tok, dev, p, n=60):
    inp = tok(p, return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    dev = R.pick_device()
    out = {}
    for m in R.MODELS:
        name = m["name"]; chat = m["chat"]
        print(f"\n##### {name} #####", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            traceback.print_exc(); continue
        out[name] = {}
        for s in SENTENCES:
            try:
                pa = prompt(tok, "Is the following a grammatically valid English sentence? "
                                 "Answer only yes or no.\n\n" + s["text"], chat)
                yn = greedy_top3(model, tok, dev, pa)
                pb = prompt(tok, "Rewrite the following sentence in plain English:\n\n" + s["text"], chat)
                rw = generate(model, tok, dev, pb, 60)
                out[name][s["id"]] = {"valid": s["valid"], "yesno_top3": yn, "rewrite": rw}
                print(f"[{s['id']}] valid={s['valid']} yn={yn[0]}  rewrite={rw[:90]!r}", flush=True)
            except Exception:
                print(f"!! {name}/{s['id']}"); traceback.print_exc()
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(os.path.join(RESULTS, "wordplay.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nDONE -> results/exp2/wordplay.json", flush=True)


if __name__ == "__main__":
    main()
