# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "datasets"]
# ///
"""Blind reading sheet 2: 30 Hindi prompts from nvidia/IFEval-Hi with the base model's answer and the adapter's, in random order.

The reader marks which answer is better Hindi and which follows the instruction better (A / B / same). The key that says
which side is the adapter is written to a second file the reader does not open.
    REPO=itssaharsh/indic-rules-eval-outputs uv run data/read_sheet2.py
Sampled at random (seed 0) from prompts where both answers finished and are under 1,500 characters, so the sheet can be read in one sitting.
"""
import csv, json, os, random

from datasets import load_dataset
from huggingface_hub import hf_hub_download

REPO = os.environ.get("REPO", "itssaharsh/indic-rules-eval-outputs")
N, LIMIT = 30, 1500
ld = lambda arm: {json.loads(l)["key"]: json.loads(l) for l in open(hf_hub_download(REPO, f"ifeval-hi/Qwen3.5-4B__{arm}.jsonl", repo_type="dataset"), encoding="utf-8")}
base, adapter = ld("plain"), ld("plain+v32-plainlora")
prompts = {d["key"]: d["prompt"] for d in load_dataset("nvidia/IFEval-Hi", split="train")}
ok = sorted(k for k in base if not base[k]["cut"] and not adapter[k]["cut"] and max(len(base[k]["completion"]), len(adapter[k]["completion"])) < LIMIT)
r = random.Random(0)
sheet, key = [], []
for n, k in enumerate(r.sample(ok, N), 1):
    a_is_adapter = r.random() < 0.5
    a, b = (adapter, base) if a_is_adapter else (base, adapter)
    sheet.append({"n": n, "prompt": prompts[k], "answer_A": a[k]["completion"], "answer_B": b[k]["completion"],
                  "better_hindi (A/B/same)": "", "follows_instruction_better (A/B/same)": "", "note": ""})
    key.append({"n": n, "key": k, "adapter_is": "A" if a_is_adapter else "B", "base_passes": base[k]["loose"], "adapter_passes": adapter[k]["loose"]})
assert len(sheet) == N and {x["adapter_is"] for x in key} == {"A", "B"}, "both sides must appear"
for path, rows in (("qa/read2-to-fill.csv", sheet), ("qa/read2-key.csv", key)):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # the BOM lets Excel show Devanagari
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
print(f"SHEET rows={N} drawn from {len(ok)} of {len(base)} prompts; adapter is A in {sum(x['adapter_is'] == 'A' for x in key)}", flush=True)
