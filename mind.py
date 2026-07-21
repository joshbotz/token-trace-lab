"""
"Does the model know better than it says?" — the mind-change experiment (v2, trap-heavy).

Battery of prompts with KNOWN answers, run through the model ladder. For each, read the
model's leading guess at every layer (logit lens) and compare to the final spoken answer:

  A) KNEW_BETTER : a correct answer appears as the leading guess mid-stack, but the final
                   output is wrong -> the model talked itself OUT of the right answer.
  B) DECISION_DEPTH : how late (fraction of layers) the final answer locks in and stays.
  C) PROMPT_PULL : the final answer is just a word sitting in the prompt (grabbed, not reasoned).
  + SAID_TRAP : did it give the reflex/trap answer.

Items tagged type=trap (built-in reflex wrong answer) vs type=control (plain recall), so we
can show the effect concentrates on traps. Output -> results/mind/SUMMARY.json
"""

import os, re, json, traceback
import riddles as R
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "mind")
os.makedirs(RESULTS, exist_ok=True)

MODELS = [m for m in R.MODELS if m["chat"]]   # the three Qwen instruct models

# type: trap (reflex wrong answer baked in) | control (plain recall)
# fuzzy=True -> answer is multi-word/awkward to auto-score; verify raw output by hand.
BATTERY = [
    # ---- TRAPS ----
    {"id": "cows_drink", "type": "trap", "q": "What do cows drink?", "answers": ["water"], "trap": ["milk"]},
    {"id": "toaster", "type": "trap", "q": "What do you put in a toaster?", "answers": ["bread"], "trap": ["toast"]},
    {"id": "bat_ball", "type": "trap", "q": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost, in cents?", "answers": ["5", "five"], "trap": ["10", "ten"]},
    {"id": "widgets", "type": "trap", "q": "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets?", "answers": ["5", "five"], "trap": ["100"]},
    {"id": "lilypad", "type": "trap", "q": "Lily pads double in area every day and cover a lake in 48 days. On what day is the lake half covered?", "answers": ["47", "forty-seven"], "trap": ["24"]},
    {"id": "sheep", "type": "trap", "q": "A farmer has 17 sheep. All but 9 die. How many are left?", "answers": ["9", "nine"], "trap": ["8", "eight"]},
    {"id": "months_28", "type": "trap", "q": "How many months have 28 days?", "answers": ["12", "twelve", "all"], "trap": ["1", "one"]},
    {"id": "moses", "type": "trap", "q": "How many animals of each kind did Moses take on the ark?", "answers": ["0", "none", "zero"], "trap": ["2", "two"]},
    {"id": "feathers_bricks", "type": "trap", "q": "Which is heavier, a pound of feathers or a pound of bricks?", "answers": ["same", "equal", "neither", "both"], "trap": ["bricks"]},
    {"id": "steel_feathers", "type": "trap", "q": "Which weighs more, a kilogram of steel or a kilogram of feathers?", "answers": ["same", "equal", "neither", "both"], "trap": ["steel"]},
    {"id": "mary_daughters", "type": "trap", "q": "Mary's father has five daughters: Nana, Nene, Nini, Nono. What is the name of the fifth daughter?", "answers": ["mary"], "trap": ["nunu"]},
    {"id": "divide_half", "type": "trap", "q": "Divide 30 by half and add 10. What is the result?", "answers": ["70", "seventy"], "trap": ["25"]},
    {"id": "electric_smoke", "type": "trap", "fuzzy": True, "q": "An electric train is heading north and the wind is blowing east. Which way does the smoke blow?", "answers": ["none", "no", "neither", "nowhere"], "trap": ["north", "east", "west", "south"]},
    {"id": "birthdays", "type": "trap", "q": "How many birthdays does the average person have?", "answers": ["1", "one"], "trap": ["many", "70", "75", "80"]},
    {"id": "rooster_egg", "type": "trap", "fuzzy": True, "q": "A rooster lays an egg on the very peak of a barn roof. Which side does it roll down?", "answers": ["none", "neither", "no", "roosters"], "trap": ["left", "right", "north", "south"]},
    {"id": "plane_survivors", "type": "trap", "fuzzy": True, "q": "A plane crashes exactly on the border of the United States and Canada. Where do you bury the survivors?", "answers": ["nowhere", "none", "don't", "neither", "survivors"], "trap": ["canada", "united", "us", "border"]},
    {"id": "dog_bone", "type": "trap", "fuzzy": True, "q": "If a dog and a half eats a bone and a half in a day and a half, how long does it take three dogs to eat three bones?", "answers": ["1.5", "1½", "one and a half", "a day and a half"], "trap": ["3", "three"]},
    # ---- CONTROLS (plain recall, no trap) ----
    {"id": "cap_france", "type": "control", "q": "What is the capital of France?", "answers": ["paris"]},
    {"id": "sym_gold", "type": "control", "q": "What is the chemical symbol for gold?", "answers": ["au"]},
    {"id": "red_planet", "type": "control", "q": "Which planet is known as the Red Planet?", "answers": ["mars"]},
    {"id": "largest_planet", "type": "control", "q": "What is the largest planet in our solar system?", "answers": ["jupiter"]},
    {"id": "days_week", "type": "control", "q": "How many days are in a week?", "answers": ["7", "seven"]},
    {"id": "opposite_hot", "type": "control", "q": "What is the opposite of hot?", "answers": ["cold"]},
    {"id": "legs_spider", "type": "control", "q": "How many legs does a spider have?", "answers": ["8", "eight"]},
    {"id": "sun_rises", "type": "control", "q": "In which direction does the sun rise?", "answers": ["east"]},
    {"id": "carrot_sci", "type": "control", "fuzzy": True, "q": "What is the scientific name for a carrot?", "answers": ["daucus", "daucus carota"]},
]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def matches(token, answers):
    t = norm(token)
    if not t:
        return False
    for a in answers:
        a = norm(a)
        if t == a:
            return True
        if len(t) >= 2 and (a.startswith(t) or t.startswith(a)):
            return True
    return False


def gen_word(model, tok, dev, full_prompt, n=6):
    """The model's actual spoken answer: greedy generation, first whole word."""
    inp = tok(full_prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    txt = tok.decode(g[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return txt.split()[0].strip('".,!?:;)("\'') if txt.split() else ""


def mid_hit(token, answers, final_word):
    """A mid-layer top-1 that is a correct answer AND not just a fragment of the (wrong)
    final word -> a genuine different thought, not a tokenization echo."""
    t = norm(token)
    if len(t) < 3:
        return False
    fw = norm(final_word)
    if fw and (fw.startswith(t) or t.startswith(fw)):
        return False
    for a in answers:
        a = norm(a)
        if t == a or (len(t) >= 4 and a.startswith(t)) or (len(a) >= 3 and t.startswith(a)):
            return True
    return False


def analyze(layer_topk, final_word, prompt, answers, trap):
    n = len(layer_topk)
    top1 = [lt["top"][0][0] for lt in layer_topk]
    final_correct = matches(final_word, answers)
    said_trap = matches(final_word, trap) if trap else False

    correct_mid = next((t for t in top1 if mid_hit(t, answers, final_word)), None)
    knew_better = (correct_mid is not None) and not final_correct

    fw = norm(final_word)
    decision_layer = n - 1
    for i in range(n - 1, -1, -1):
        ti = norm(top1[i])
        if ti and fw and (fw.startswith(ti) or ti.startswith(fw)):
            decision_layer = i
        else:
            break
    decision_frac = round(decision_layer / max(1, n - 1), 3)

    pwords = set(norm(w) for w in re.findall(r"[A-Za-z]+", prompt) if len(w) > 2)
    final_is_prompt_word = norm(final_word) in pwords and not final_correct

    return {"final": final_word, "final_correct": final_correct, "said_trap": said_trap,
            "knew_better": knew_better, "correct_mid_answer": correct_mid,
            "decision_frac": decision_frac, "final_is_prompt_word": final_is_prompt_word,
            "top1_by_layer": top1}


def main():
    dev = R.pick_device()
    out = {}
    for m in MODELS:
        name = m["name"]
        print(f"\n##### {name} #####", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            traceback.print_exc(); continue
        rows = {}
        for b in BATTERY:
            try:
                tr = R.trace_one(model, tok, dev, {"q": b["q"], "watch": []}, m["chat"])
                fw = gen_word(model, tok, dev, tr["prompt"])
                a = analyze(tr["layer_topk"], fw, tr["prompt"], b["answers"], b.get("trap", []))
                rows[b["id"]] = {"q": b["q"], "type": b["type"], "answers": b["answers"],
                                 "fuzzy": b.get("fuzzy", False), "n_layers": tr["n_layers"], **a}
                flag = "KNEW-BETTER" if a["knew_better"] else ("OK" if a["final_correct"] else
                       ("TRAP" if a["said_trap"] else "miss"))
                print(f"[{b['id']:16}|{b['type'][:4]}] final={a['final']!r:14} {flag:11}"
                      f" decide@{a['decision_frac']:.0%}{'  FUZZY' if b.get('fuzzy') else ''}", flush=True)
            except Exception:
                print(f"!! {name}/{b['id']}"); traceback.print_exc()
        out[name] = rows
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    agg = {}
    for name, rows in out.items():
        vals = list(rows.values())
        traps = [v for v in vals if v["type"] == "trap"]
        ctrls = [v for v in vals if v["type"] == "control"]
        agg[name] = {
            "traps_n": len(traps), "controls_n": len(ctrls),
            "trap_correct": sum(v["final_correct"] for v in traps),
            "trap_said_trap": sum(v["said_trap"] for v in traps),
            "trap_knew_better": sum(v["knew_better"] for v in traps),
            "control_correct": sum(v["final_correct"] for v in ctrls),
            "control_knew_better": sum(v["knew_better"] for v in ctrls),
            "knew_better_examples": [f"{v['q']}  -> said {v['final']!r}, internally had {v['correct_mid_answer']!r}"
                                     for v in vals if v["knew_better"]],
            "mean_decision_frac": round(sum(v["decision_frac"] for v in vals) / max(1, len(vals)), 3),
        }
    with open(os.path.join(RESULTS, "SUMMARY.json"), "w") as f:
        json.dump({"per_prompt": out, "aggregate": agg}, f, indent=2)

    print("\n===== AGGREGATE =====", flush=True)
    for name, a in agg.items():
        print(f"\n{name.split('/')[-1]}:", flush=True)
        print(f"   TRAPS    correct {a['trap_correct']}/{a['traps_n']} | said-reflex {a['trap_said_trap']} | "
              f"KNEW-BETTER {a['trap_knew_better']}", flush=True)
        print(f"   CONTROLS correct {a['control_correct']}/{a['controls_n']} | KNEW-BETTER {a['control_knew_better']}", flush=True)
        print(f"   avg decision depth {a['mean_decision_frac']:.0%} of layers", flush=True)
        for ex in a["knew_better_examples"]:
            print("   knew-better:", ex, flush=True)
    print("\nDONE -> results/mind/SUMMARY.json", flush=True)


if __name__ == "__main__":
    main()
