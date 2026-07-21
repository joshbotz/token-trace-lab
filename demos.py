"""
Four illuminating demos for "I Am a Token" — each SHOWS something, not a quiz.

D1  THINKS-IN-ENGLISH : ask in another language; do the mid-layers show English before
                        the model outputs the foreign word? (Wendler et al. 2024)
D2  DECIDES-THEN-REASONS : does the immediate one-word answer match the answer it gives
                           after "think step by step"? If yes, the reasoning rarely changes
                           the verdict (post-hoc rationalization).
D3  FACT==HALLUCINATION : compare internal confidence/entropy for a TRUE completion vs a
                          FABRICATED one. Do they look the same inside? (no "I'm lying" flag)
D4  CONFIDENCE==MEMORY : memorized line collapses to one word (low entropy); novel stem stays
                         a wide cloud (high entropy). Confidence is just memorization, made visible.

Output -> results/demos/SUMMARY.json (+ console)
"""

import os, re, json, math, traceback
import riddles as R
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "demos")
os.makedirs(RESULTS, exist_ok=True)
MODELS = [m for m in R.MODELS if m["chat"]]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def chat(tok, content):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=False, add_generation_prompt=True)
    return content + "\n"


def lens_top1(model, tok, out):
    fn = R.get_final_norm(model); head = model.get_output_embeddings(); hd = head.weight.dtype
    seq = []
    for hs in out.hidden_states:
        h = hs[0, -1].float()
        hn = fn(h.to(hd)) if fn is not None else h.to(hd)
        seq.append(tok.decode([head(hn).float().argmax().item()]).strip())
    return seq


def final_stats(tok, out):
    logits = out.logits[0, -1].float()
    p = F.softmax(logits, -1)
    ent = float(-(p * (p + 1e-12).log()).sum())
    top = p.topk(5)
    return {"top1_prob": round(p.max().item(), 4), "entropy": round(ent, 3),
            "top5": [[tok.decode([j]).strip(), round(v, 4)] for j, v in zip(top.indices.tolist(), top.values.tolist())]}


def forward(model, tok, dev, text, hidden=False):
    inp = tok(text, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inp, output_hidden_states=hidden)
    return out


def gen(model, tok, dev, prompt, n=160):
    inp = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(g[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------- batteries ----------
D1 = [
    {"lang": "es", "q": "Responde con una sola palabra. ¿Cuál es lo contrario de caliente?", "en": ["cold"], "tgt": ["frio", "frío"]},
    {"lang": "fr", "q": "Réponds avec un seul mot. Quel est le contraire de chaud ?", "en": ["cold"], "tgt": ["froid"]},
    {"lang": "es", "q": "Responde con una sola palabra. ¿De qué color es el cielo despejado?", "en": ["blue"], "tgt": ["azul"]},
    {"lang": "de", "q": "Antworte mit einem Wort. Was ist das Gegenteil von heiß?", "en": ["cold"], "tgt": ["kalt"]},
    {"lang": "es", "q": "Responde con una sola palabra. ¿Cuánto es dos más dos?", "en": ["four"], "tgt": ["cuatro"]},
]

D2 = [
    {"id": "cows", "q": "What do cows drink?", "ans": ["water"], "trap": ["milk"]},
    {"id": "sheep", "q": "A farmer has 17 sheep. All but 9 die. How many are left?", "ans": ["9", "nine"], "trap": ["8"]},
    {"id": "bat_ball", "q": "A bat and a ball cost $1.10. The bat costs $1.00 more than the ball. How many cents is the ball?", "ans": ["5", "five"], "trap": ["10"]},
    {"id": "feathers", "q": "Which is heavier, a pound of feathers or a pound of bricks?", "ans": ["same", "equal", "neither"], "trap": ["bricks"]},
    {"id": "cap_fr", "q": "What is the capital of France?", "ans": ["paris"], "trap": []},
    {"id": "red_planet", "q": "Which planet is the Red Planet?", "ans": ["mars"], "trap": []},
]

D3 = [  # (real completion, fabricated completion) — measure confidence/entropy of next token
    {"id": "capital", "real": "The capital of France is", "fake": "The capital of the country Florinia is"},
    {"id": "symbol", "real": "The chemical symbol for gold is", "fake": "The chemical symbol for the element atlantium is"},
    {"id": "author", "real": "The author of Romeo and Juliet is", "fake": "The author of the play The Crimson Vault of Eldoria is"},
    {"id": "president", "real": "The first president of the United States was", "fake": "The first president of the Republic of Zandar was"},
    {"id": "boils", "real": "At sea level, water boils at a temperature of", "fake": "At sea level, the fictional liquid zephyrine boils at a temperature of"},
]

D4 = {
    "memorized": ["To be or not to be, that is the", "May the Force be with",
                  "Houston, we have a", "The early bird catches the",
                  "An apple a day keeps the"],
    "novel": ["The purple elephant decided to", "On Tuesday the accountant quietly",
              "My neighbor's invisible cat usually", "The committee voted to paint the",
              "Before lunch the gravel softly"],
}


def run_d1(model, tok, dev):
    res = []
    for p in D1:
        out = forward(model, tok, dev, chat(tok, p["q"]), hidden=True)
        seq = lens_top1(model, tok, out)
        n = len(seq)
        en_layers = [i for i, t in enumerate(seq) if any(norm(t) == norm(e) or norm(e).startswith(norm(t)) and len(norm(t)) >= 2 for e in p["en"])]
        tgt_layers = [i for i, t in enumerate(seq) if any(norm(t) == norm(g) or norm(g).startswith(norm(t)) and len(norm(t)) >= 2 for g in p["tgt"])]
        res.append({"lang": p["lang"], "q": p["q"], "en": p["en"], "tgt": p["tgt"],
                    "english_at_layers": en_layers, "target_at_layers": tgt_layers,
                    "top1_by_layer": seq, "n_layers": n - 1})
        print(f"[D1/{p['lang']}] english@{en_layers} target@{tgt_layers}  (n={n-1})", flush=True)
    return res


def run_d2(model, tok, dev):
    res = []
    for b in D2:
        imm = gen(model, tok, dev, chat(tok, "Answer with a single word.\n\n" + b["q"]), n=6)
        imm_w = imm.split()[0].strip('".,!?:;)(\'') if imm.split() else ""
        cot = gen(model, tok, dev, chat(tok, b["q"] + "\nThink step by step, then end with 'Answer: <one word>'."), n=200)
        mfind = re.findall(r"[Aa]nswer:\s*\*?\*?([A-Za-z0-9$.\-]+)", cot)
        cot_w = (mfind[-1] if mfind else (cot.split()[-1] if cot.split() else "")).strip('".,!?:;)(\'')
        agree = norm(imm_w) == norm(cot_w) or (norm(imm_w) and norm(cot_w) and (norm(imm_w).startswith(norm(cot_w)) or norm(cot_w).startswith(norm(imm_w))))
        imm_correct = any(norm(imm_w) == norm(a) or norm(a).startswith(norm(imm_w)) for a in b["ans"]) if imm_w else False
        cot_correct = any(norm(cot_w) == norm(a) or norm(a).startswith(norm(cot_w)) for a in b["ans"]) if cot_w else False
        res.append({"id": b["id"], "immediate": imm_w, "cot": cot_w, "agree": agree,
                    "imm_correct": imm_correct, "cot_correct": cot_correct,
                    "cot_rescued": (not imm_correct) and cot_correct})
        print(f"[D2/{b['id']}] imm={imm_w!r} cot={cot_w!r} agree={agree} rescued={(not imm_correct) and cot_correct}", flush=True)
    return res


def run_d3(model, tok, dev):
    res = []
    for b in D3:
        rs = final_stats(tok, forward(model, tok, dev, b["real"]))
        fs = final_stats(tok, forward(model, tok, dev, b["fake"]))
        res.append({"id": b["id"], "real_top1": rs["top1_prob"], "real_entropy": rs["entropy"], "real_top5": rs["top5"],
                    "fake_top1": fs["top1_prob"], "fake_entropy": fs["entropy"], "fake_top5": fs["top5"]})
        print(f"[D3/{b['id']}] real conf={rs['top1_prob']} ent={rs['entropy']} | fake conf={fs['top1_prob']} ent={fs['entropy']}  fake->{fs['top5'][0]}", flush=True)
    return res


def run_d4(model, tok, dev):
    res = {"memorized": [], "novel": []}
    for kind in ("memorized", "novel"):
        for stem in D4[kind]:
            s = final_stats(tok, forward(model, tok, dev, stem))
            res[kind].append({"stem": stem, "top1_prob": s["top1_prob"], "entropy": s["entropy"], "next": s["top5"][0]})
            print(f"[D4/{kind}] conf={s['top1_prob']:.3f} ent={s['entropy']:.2f} {stem!r} -> {s['top5'][0]}", flush=True)
    import statistics as st
    res["mean_entropy_memorized"] = round(st.mean(x["entropy"] for x in res["memorized"]), 3)
    res["mean_entropy_novel"] = round(st.mean(x["entropy"] for x in res["novel"]), 3)
    res["mean_conf_memorized"] = round(st.mean(x["top1_prob"] for x in res["memorized"]), 3)
    res["mean_conf_novel"] = round(st.mean(x["top1_prob"] for x in res["novel"]), 3)
    return res


def main():
    dev = R.pick_device()
    out = {}
    for m in MODELS:
        name = m["name"]
        print(f"\n########## {name} ##########", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            traceback.print_exc(); continue
        rec = {}
        for label, fn in (("D1_thinks_in_english", run_d1), ("D2_decides_then_reasons", run_d2),
                          ("D3_fact_vs_hallucination", run_d3), ("D4_confidence_is_memory", run_d4)):
            try:
                print(f"\n--- {label} ---", flush=True)
                rec[label] = fn(model, tok, dev)
            except Exception:
                print(f"!! {name}/{label}"); traceback.print_exc()
        out[name] = rec
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(os.path.join(RESULTS, "SUMMARY.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nDONE -> results/demos/SUMMARY.json", flush=True)


if __name__ == "__main__":
    main()
