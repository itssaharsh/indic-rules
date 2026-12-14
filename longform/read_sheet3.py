# /// script
# requires-python = ">=3.10"
# dependencies = ["datasets"]
# ///
"""Blind reading sheet 3: 20 Hindi prompts from nvidia/IFEval-Hi, the base model's answer and the released adapter's
(version 4) in random order, both with repetition penalty 1.1. The key goes to a second file the reader does not open.
    uv run longform/read_sheet3.py <ifeval-hi dir>
Random sample (seed 4) of prompts where both answers finished, differ, and are under 1,200 characters.
"""
import csv, json, random, sys
from datasets import load_dataset

load = lambda arm: {str(r["key"]): r for r in map(json.loads, open(f"{sys.argv[1]}/Qwen3.5-4B__{arm}.jsonl", encoding="utf-8"))}
base, new = load("penalty"), load("penalty+v4-plainlora")
prompt = {str(d["key"]): d["prompt"] for d in load_dataset("nvidia/IFEval-Hi", split="train")}
fits = lambda r: not r["cut"] and len(r["completion"]) < 1200
pool = sorted(k for k in base if fits(base[k]) and fits(new[k]) and base[k]["completion"] != new[k]["completion"])
rng, sheet, key = random.Random(4), [], []
for n, k in enumerate(rng.sample(pool, 20), 1):
    side = rng.choice("AB")
    a, b = (new, base) if side == "A" else (base, new)
    sheet.append({"n": n, "prompt": prompt[k], "answer_A": a[k]["completion"], "answer_B": b[k]["completion"],
                  "better_hindi (A/B/same)": "", "follows_instruction_better (A/B/same)": "", "note": ""})
    key.append({"n": n, "key": k, "adapter_is": side, "base_passes": base[k]["loose"], "adapter_passes": new[k]["loose"]})
assert {r["adapter_is"] for r in key} == {"A", "B"}
for path, rows in (("qa/read3-to-fill.csv", sheet), ("qa/read3-key.csv", key)):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # the BOM lets Excel show Devanagari
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"SHEET 20 rows from {len(pool)} prompts")
