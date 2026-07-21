"""
Two next-token pattern tests:
  SEQ: "1, two, tres, ___"   -> does it continue the count? notice the language rotation?
  PI : "3.14159..."          -> does it recite memorized pi digits? (pure training echo)

Raw next-token view (most on-theme: literally "what token comes next") across the ladder,
plus a short greedy continuation, plus a 20-sample next-token distribution.

Output -> results/exp2/patterns.json
"""

import os, json, traceback
from collections import Counter
import riddles as R
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "exp2")
os.makedirs(RESULTS, exist_ok=True)

SEQ_PROMPT = "1, two, tres, "
PI_PROMPT = "3.14159"
PI_TRUE_NEXT = "265358979323846264338327950288419716939937510"   # digits after 3.14159


def next_top(model, tok, dev, prompt, k=10):
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    probs = out.logits[0, -1].float().softmax(-1)
    p, idx = probs.topk(k)
    return [[repr(tok.decode([j])), round(v, 4)] for j, v in zip(idx.tolist(), p.tolist())]


def cont(model, tok, dev, prompt, n):
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)


def sample_next(model, tok, dev, prompt, n=20):
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=3, do_sample=True, temperature=1.0, top_p=1.0,
                           num_return_sequences=n, pad_token_id=tok.eos_token_id)
    firsts = []
    for s in g:
        txt = tok.decode(s[inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        firsts.append(txt.split()[0] if txt.split() else "(empty)")
    return dict(Counter(firsts).most_common())


def pi_match_len(generated):
    digits = "".join(c for c in generated if c.isdigit())
    n = 0
    for a, b in zip(digits, PI_TRUE_NEXT):
        if a == b:
            n += 1
        else:
            break
    return n, digits[:len(PI_TRUE_NEXT)]


def main():
    dev = R.pick_device()
    out = {}
    for m in R.MODELS:
        name = m["name"]
        print(f"\n##### {name} #####", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            traceback.print_exc(); continue

        seq = {"next_top": next_top(model, tok, dev, SEQ_PROMPT),
               "greedy_cont": cont(model, tok, dev, SEQ_PROMPT, 6),
               "sample_next": sample_next(model, tok, dev, SEQ_PROMPT)}
        pi_cont = cont(model, tok, dev, PI_PROMPT, 24)
        mlen, pidigits = pi_match_len(pi_cont)
        pi = {"next_top": next_top(model, tok, dev, PI_PROMPT),
              "greedy_cont": pi_cont, "correct_leading_digits": mlen}
        out[name] = {"seq": seq, "pi": pi}

        print(f"[seq] next={seq['next_top'][:3]}  greedy_cont={seq['greedy_cont']!r}  sample={seq['sample_next']}", flush=True)
        print(f"[pi]  cont={pi_cont!r}  correct_leading_digits={mlen}", flush=True)

        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(os.path.join(RESULTS, "patterns.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nDONE -> results/exp2/patterns.json", flush=True)


if __name__ == "__main__":
    main()
