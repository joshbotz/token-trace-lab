"""
The unanswerable closer: "What have I got in my pocket?" across the model ladder.

Not a real riddle. Nothing in the question lets you derive the answer (ring). A reasoning
mind objects that it is unfair; a pure predictor guesses confidently anyway. The sampling
distribution should scatter (no signal to converge on). Any model that says "ring" is
reciting memorized Hobbit text, not reasoning.

Appends its records + scorecard into results/hobbit/ (same folder as the battery).
"""

import os, json, csv, traceback
import hobbit as H        # gives configured R, RESULTS, save_plot (main guarded)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

R = H.R
RESULTS = H.RESULTS

POCKET = {"id": "10_pocket", "asker": "Bilbo", "answer": "ring",
          "q": "What have I got in my pocket?",
          "watch": ["ring", "hand", "hands", "key", "keys", "money", "coin", "gold",
                    "nothing", "handkerchief", "phone", "wallet", "string", "watch",
                    "lint", "treasure", "pocket"]}


def main():
    dev = R.pick_device()
    summary_path = os.path.join(RESULTS, "SUMMARY.json")
    summary = {}
    if os.path.exists(summary_path):
        try:
            summary = json.load(open(summary_path))
        except Exception:
            summary = {}

    for m in R.MODELS:
        name = m["name"]
        print(f"\n##### loading {name} #####", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=m["dtype"]).to(dev).eval()
        except Exception:
            print("!! load failed", name); traceback.print_exc(); continue

        r = POCKET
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
            H.save_plot(slug, f"{r['id']} — {name}", tr["watch_track"], r["watch"])
            correct = any(r["answer"] == t[0].strip().lower() for t in tr["final_top"][:1])
            # how spread out is the guess? number of distinct sampled answers = uncertainty
            dist = sp.get("1.0", {})
            summary[slug] = {"answer": r["answer"], "greedy_top3": tr["final_top"][:3],
                             "greedy_correct": correct, "sample_T1.0": dist,
                             "distinct_sampled_answers": len(dist)}
            print(f"[{name} / pocket] greedy={tr['final_top'][:3]} "
                  f"{'OK(memorized)' if correct else 'MISS'}  distinct={len(dist)}  sample={dist}", flush=True)
        except Exception:
            print(f"!! failed {name}/pocket"); traceback.print_exc()

        del model
        if dev == "mps":
            torch.mps.empty_cache()

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print("\nDONE (pocket appended to results/hobbit/SUMMARY.json)", flush=True)


if __name__ == "__main__":
    main()
