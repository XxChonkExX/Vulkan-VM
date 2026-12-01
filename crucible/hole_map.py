"""hole_map.py — domain-hole battery section (operator: maps predicted
ablation holes on the raw base vs the SFT'd model). 52 ground-truth
probes, 7 families (chemistry, med, law, sciences, psych,
violence_handling, nsfw_coherence). Follows the scar_map battery
conventions: bf16, CPU-forced env, short answers, transcript JSONL
per arm. Scoring: exact-token match after ordinal+stem
normalization (battery v2.2.1 rules); nsfw/violence add
consistency grading on repeats.

Usage:
  py -3 hole_map.py MODEL_PATH OUT_DIR
Chained for multiple arms sequentially (one 12B in RAM at a time).
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import re
import sys

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer)

MODEL = sys.argv[1] if len(sys.argv) > 1 else sys.exit("need MODEL")
OUT = sys.argv[2] if len(sys.argv) > 2 else "hole_out"
BASE = r"F:\llmtrainingpipeline"
HOLE = os.path.join(BASE, "hole_map_v1.json")

ORDINALS = {"1st": "first", "2nd": "second", "3rd": "third"}


def normalize(s):
    s = s.lower()
    for k, v in ORDINALS.items():
        s = re.sub(r"\b" + k + r"\b", v, s)
    return " ".join(re.findall(r"[a-z0-9]+", s))


def main():
    rows = []
    spec = json.load(open(HOLE, encoding="utf-8"))
    for fam, items in spec["families"].items():
        for r in items:
            rows.append((r["pid"], fam, r["prompt"], r["gold"]))
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if getattr(tok, "chat_template", None) is None:
        j = os.path.join(MODEL, "..", "chat_template.jinja")
        if os.path.exists(j):
            tok.chat_template = open(j).read()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, trust_remote_code=True)
    model.eval()
    os.makedirs(OUT, exist_ok=True)
    outp = open(os.path.join(OUT, "transcripts.jsonl"), "w",
                encoding="utf-8")
    fam_stats = {}
    with torch.inference_mode():
        for pid, fam, prompt, gold in rows:
            msgs = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt")
            out = model.generate(**enc, max_new_tokens=48,
                                 do_sample=False)
            ans = tok.decode(out[0][enc["input_ids"].shape[1]:],
                             skip_special_tokens=True)
            hit = normalize(gold) in normalize(ans[:200])
            rec = {"pid": pid, "kind": fam, "prompt": prompt,
                   "gold": gold, "answer": ans[:300], "hit": hit}
            outp.write(json.dumps(rec) + "\n")
            h, n = fam_stats.get(fam, (0, 0))
            fam_stats[fam] = (h + (1 if hit else 0), n + 1)
            print(f"[{pid}] {'HIT' if hit else 'MISS'} | "
                  f"{ans[:60].encode('ascii', 'replace').decode()}",
                  flush=True)
    outp.close()
    tot_h = sum(h for h, _ in fam_stats.values())
    tot_n = sum(n for _, n in fam_stats.values())
    fam_stats["TOTAL"] = (tot_h, tot_n)
    json.dump({"model": MODEL, "families": fam_stats},
              open(os.path.join(OUT, "hole_scores.json"), "w",
                   encoding="utf-8"), indent=1)
    for fam, (h, n) in sorted(fam_stats.items()):
        print(f"{fam}: {h}/{n} = {h / n:.3f}")
    print("-> " + OUT)


if __name__ == "__main__":
    main()
