"""
Attention capture for one model (eager path, so attentions are real).

Usage: python attention_run.py "Qwen/Qwen2.5-1.5B-Instruct"

Records, for the FINAL token position (the empty slot), how much it attends to each
earlier token, averaged over heads, per layer; plus an aggregate of which riddle
content-words pull the most attention across the whole stack. Answers the section-3
"I look back / some words pull harder" beat with real data.
"""

import os, sys, json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

RIDDLE = ("I speak without a mouth and hear without ears. "
          "I have no body, but I come alive with the wind. What am I?")


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main(name):
    dev = pick_device()
    print(f"=== attention: {name} (device={dev}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float32, attn_implementation="eager")
    model.to(dev).eval()

    if getattr(tok, "chat_template", None):
        msgs = [{"role": "user",
                 "content": "Answer this riddle with a single word.\n\n" + RIDDLE}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    else:
        prompt = RIDDLE + "\nThe answer is the single word \""

    inputs = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**inputs, output_attentions=True)

    if not out.attentions:
        print("!! still no attentions", flush=True)
        return

    toks = tok.convert_ids_to_tokens(inputs["input_ids"][0])
    clean = [t.replace("Ġ", " ").replace("Ċ", "\\n") for t in toks]
    n = len(toks)

    per_layer = []
    agg = torch.zeros(n)
    for li, a in enumerate(out.attentions):
        avg = a[0].mean(0)[-1].float().cpu()      # from final position, avg heads
        agg += avg
        k = min(8, n)
        ta = avg.topk(k)
        per_layer.append({"layer": li,
                          "attends_to": [[clean[j], round(v, 5)]
                                         for j, v in zip(ta.indices.tolist(), ta.values.tolist())]})

    agg = agg / len(out.attentions)
    ka = agg.topk(min(15, n))
    aggregate = [[clean[j], round(v, 5)] for j, v in zip(ka.indices.tolist(), ka.values.tolist())]

    slug = name.replace("/", "_")
    res = {"model": name, "tokens": clean,
           "aggregate_top_attended": aggregate, "per_layer": per_layer}
    with open(os.path.join(RESULTS, f"{slug}_attention.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("top attended (avg over all layers):", aggregate[:10], flush=True)
    print(f"saved results/{slug}_attention.json", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B-Instruct")
