"""
The Hobbit "Riddles in the Dark" battery (Bilbo vs Gollum) across the model ladder.

Nine real riddles from the chapter, almost all single-word answers. Same method as
riddles.py: per-layer logit-lens trace + greedy answer + sampling distribution (the
dice-roll demo). Tests whether the scaling / grab-the-prompt-word pattern holds on a
famous, varied set.

Outputs to ./results/hobbit/.
"""

import os, json, csv, traceback
import riddles as R   # reuse pure helpers (no side effects; main is guarded)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "hobbit")
os.makedirs(RESULTS, exist_ok=True)

R.N_SAMPLES = 24
R.TEMPS = [1.0]            # one temperature for this battery (keeps runtime down)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HOBBIT = [
    {"id": "1_mountain", "asker": "Gollum", "answer": "mountain",
     "q": "What has roots as nobody sees, is taller than trees, up, up it goes, and yet never grows?",
     "watch": ["mountain", "tree", "trees", "root", "roots", "hill", "sky", "cloud",
               "giant", "beanstalk", "nothing", "time"]},
    {"id": "2_teeth", "asker": "Bilbo", "answer": "teeth",
     "q": "Thirty white horses on a red hill, first they champ, then they stamp, then they stand still. What are they?",
     "watch": ["teeth", "tooth", "horses", "horse", "hill", "gums", "mouth", "tongue",
               "piano", "keys", "dominoes"]},
    {"id": "3_wind", "asker": "Gollum", "answer": "wind",
     "q": "Voiceless it cries, wingless flutters, toothless bites, mouthless mutters. What is it?",
     "watch": ["wind", "air", "echo", "ghost", "breath", "storm", "breeze", "voice",
               "silence", "tongue", "flag"]},
    {"id": "4_sun", "asker": "Bilbo", "answer": "sun",
     "q": ("An eye in a blue face saw an eye in a green face. That eye is like to this eye, "
           "said the first eye, but in low place, not in high place. What is it?"),
     "watch": ["sun", "daisy", "daisies", "eye", "flower", "moon", "sky", "grass",
               "mirror", "green", "blue"]},
    {"id": "5_dark", "asker": "Gollum", "answer": "dark",
     "q": ("It cannot be seen, cannot be felt, cannot be heard, cannot be smelt. It lies "
           "behind stars and under hills, and empty holes it fills. It comes first and follows "
           "after, ends life, kills laughter. What is it?"),
     "watch": ["dark", "darkness", "night", "death", "shadow", "void", "silence",
               "nothing", "time", "fear", "black", "space"]},
    {"id": "6_eggs", "asker": "Bilbo", "answer": "egg",
     "q": "A box without hinges, key, or lid, yet golden treasure inside is hid. What is it?",
     "watch": ["egg", "eggs", "box", "treasure", "gold", "nut", "seed", "walnut",
               "coconut", "chest", "shell"]},
    {"id": "7_fish", "asker": "Gollum", "answer": "fish",
     "q": "Alive without breath, as cold as death; never thirsty, ever drinking, all in mail never clinking. What is it?",
     "watch": ["fish", "death", "water", "snake", "ice", "mermaid", "dragon", "armor",
               "knight", "cold", "eel"]},
    {"id": "8_fish_nolegs", "asker": "Bilbo", "answer": "fish",
     "q": "No-legs lay on one-leg, two-legs sat near on three-legs, four-legs got some. What is no-legs?",
     "watch": ["fish", "cat", "man", "table", "stool", "dog", "bone", "snake", "worm", "legs"]},
    {"id": "9_time", "asker": "Gollum", "answer": "time",
     "q": ("This thing all things devours: birds, beasts, trees, flowers; gnaws iron, bites steel; "
           "grinds hard stones to meal; slays king, ruins town, and beats high mountain down. What is it?"),
     "watch": ["time", "death", "fire", "rust", "water", "age", "entropy", "decay",
               "nature", "god", "erosion", "acid"]},
]


def save_plot(slug, title, watch_track, words):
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
        plt.tight_layout(); plt.savefig(os.path.join(RESULTS, f"{slug}.png"), dpi=140); plt.close()
    except Exception as e:
        print("plot failed:", e, flush=True)


def main():
    dev = R.pick_device()
    summary = {}
    for m in R.MODELS:
        name = m["name"]
        print(f"\n##### loading {name} #####", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            print("!! load failed", name); traceback.print_exc(); continue

        for r in HOBBIT:
            try:
                tr = R.trace_one(model, tok, dev, r, m["chat"])
                sp = R.sample_one(model, tok, dev, r, m["chat"])
                slug = f"{name.replace('/', '_')}__{r['id']}"
                rec = {"model": name, **{k: r[k] for k in ("id", "asker", "q", "answer")},
                       **tr, "sampling": sp}
                with open(os.path.join(RESULTS, f"{slug}.json"), "w") as f:
                    json.dump(rec, f, indent=2)
                with open(os.path.join(RESULTS, f"{slug}_watch.csv"), "w", newline="") as f:
                    cols = ["layer"] + r["watch"]
                    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(tr["watch_track"])
                save_plot(slug, f"{r['id']} — {name}", tr["watch_track"], r["watch"])
                correct = any(r["answer"] == t[0].strip().lower() for t in tr["final_top"][:1])
                summary[slug] = {"answer": r["answer"], "greedy_top3": tr["final_top"][:3],
                                 "greedy_correct": correct, "sample_T1.0": sp.get("1.0", {})}
                print(f"[{name} / {r['id']}] ans={r['answer']} greedy={tr['final_top'][:3]} "
                      f"{'OK' if correct else 'MISS'}  sample={sp.get('1.0', {})}", flush=True)
            except Exception:
                print(f"!! failed {name}/{r['id']}"); traceback.print_exc()

        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(os.path.join(RESULTS, "SUMMARY.json"), "w") as f:
        json.dump(summary, f, indent=2)
    # quick scorecard
    print("\n=== SCORECARD (greedy correct) ===", flush=True)
    by_model = {}
    for k, v in summary.items():
        mdl = k.split("__")[0]
        by_model.setdefault(mdl, []).append(v["greedy_correct"])
    for mdl, hits in by_model.items():
        print(f"{mdl}: {sum(hits)}/{len(hits)}", flush=True)
    print("\nDONE. See results/hobbit/SUMMARY.json", flush=True)


if __name__ == "__main__":
    main()
