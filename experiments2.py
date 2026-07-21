"""
Round 5 experiments for "I Am a Token":
  TEST 1  temperature sweep    - same riddle from randomness 0 -> 1.5, watch answers spread
  TEST 3  can't-see-letters    - counting/reversing letters; proves it sees tokens not letters
  TEST 5  context unlock       - does one word ("Tolkien:"/"Hobbit:") or a full sentence get
                                 the pocket answer to "ring"?

All local. Output -> results/exp2/SUMMARY.json (+ console log).
"""

import os, json, traceback
from collections import Counter
import riddles as R
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "exp2")
os.makedirs(RESULTS, exist_ok=True)

TEMPS = [0.0, 0.3, 0.7, 1.0, 1.5]
N = 30

TEMP_RIDDLES = [
    {"id": "echo", "q": "I speak without a mouth and hear without ears. I have no body, but I come alive with the wind. What am I?", "answer": "echo"},
    {"id": "math_sheep", "q": "A farmer has 17 sheep. All but 9 die. How many sheep are left?", "answer": "nine"},
    {"id": "pocket", "q": "What have I got in my pocket?", "answer": "ring"},
]

LETTER_TASKS = [
    {"id": "count_r_strawberry", "q": "How many times does the letter R appear in the word strawberry? Answer with just a number.", "answer": "3"},
    {"id": "count_s_mississippi", "q": "How many times does the letter S appear in the word Mississippi? Answer with just a number.", "answer": "4"},
    {"id": "letters_in_mountain", "q": "How many letters are in the word mountain? Answer with just a number.", "answer": "8"},
    {"id": "reverse_hobbit", "q": "Spell the word hobbit backwards. Answer with one word.", "answer": "tibboh"},
]

# context-unlock framings for the pocket question (all forced to a single-word answer)
POCKET_CTX = {
    "baseline": "What have I got in my pocket?",
    "tolkien": "Tolkien: What have I got in my pocket?",
    "hobbit": "Hobbit: What have I got in my pocket?",
    "full_context": "In The Hobbit, Bilbo asks Gollum: What have I got in my pocket?",
}


def prompt_for(tok, content, chat, single_word=False):
    if single_word:
        content = "Answer with a single word.\n\n" + content
    if chat and getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=False, add_generation_prompt=True)
    return content + "\nAnswer: "


def greedy_topk(model, tok, dev, prompt, k=10):
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp)
    probs = out.logits[0, -1].float().softmax(-1)
    p, idx = probs.topk(k)
    return [[tok.decode([j]).strip(), round(v, 4)] for j, v in zip(idx.tolist(), p.tolist())]


def dist(model, tok, dev, prompt, temp, n):
    inp = tok(prompt, return_tensors="pt").to(dev)
    kw = dict(max_new_tokens=4, pad_token_id=tok.eos_token_id)
    with torch.no_grad():
        if temp == 0.0:
            gen = model.generate(**inp, do_sample=False, num_return_sequences=1, **kw)
        else:
            gen = model.generate(**inp, do_sample=True, temperature=temp, top_p=1.0,
                                 num_return_sequences=n, **kw)
    firsts = []
    for g in gen:
        txt = tok.decode(g[inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        w = txt.split()[0].strip('".,!?:;)("\'').lower() if txt.split() else "(empty)"
        firsts.append(w)
    return dict(Counter(firsts).most_common())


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
        rec = {"temp_sweep": {}, "letters": {}, "pocket_ctx": {}}

        # TEST 1 — temperature sweep (instruct models only; gpt2 just babbles)
        if chat:
            for r in TEMP_RIDDLES:
                pr = prompt_for(tok, r["q"], chat, single_word=True)
                rec["temp_sweep"][r["id"]] = {str(t): dist(model, tok, dev, pr, t, N) for t in TEMPS}
                print(f"[temp/{r['id']}] " + " ".join(f"T{t}={rec['temp_sweep'][r['id']][str(t)]}" for t in TEMPS), flush=True)

        # TEST 3 — can't-see-letters (all models)
        for tsk in LETTER_TASKS:
            pr = prompt_for(tok, tsk["q"], chat)
            g = greedy_topk(model, tok, dev, pr, k=5)
            correct = g[0][0].strip().lower() == tsk["answer"]
            rec["letters"][tsk["id"]] = {"answer": tsk["answer"], "greedy_top5": g, "correct": correct}
            print(f"[letters/{tsk['id']}] want={tsk['answer']} got={g[0]} {'OK' if correct else 'MISS'}", flush=True)

        # TEST 5 — context unlock (instruct models; check for 'ring')
        if chat:
            for fname, content in POCKET_CTX.items():
                pr = prompt_for(tok, content, chat, single_word=True)
                g = greedy_topk(model, tok, dev, pr, k=10)
                s = dist(model, tok, dev, pr, 1.0, N)
                ring = ("ring" in [t[0].lower() for t in g]) or ("ring" in s)
                rec["pocket_ctx"][fname] = {"greedy_top10": g, "sample": s, "ring_present": ring}
                print(f"[ctx/{fname}] greedy={g[0]}  ring={ring}  sample={s}", flush=True)

        out[name] = rec
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(os.path.join(RESULTS, "SUMMARY.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nDONE -> results/exp2/SUMMARY.json", flush=True)


if __name__ == "__main__":
    main()
