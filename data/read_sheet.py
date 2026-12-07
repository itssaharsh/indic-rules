# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub"]
# ///
"""Draw a sheet of answers for a human to read: per language, some that pass the code check and some that fail it.

The reader fills two columns: is the checker's verdict right (y/n), and does the answer read as good text in that
language (y/n). Output is a CSV in the dataset repo.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e REPO=<dataset> -e NAME=pilot500-9lang -e LANGS="hi mr" data/read_sheet.py
"""
import csv, json, os, random

from huggingface_hub import HfApi, hf_hub_download

REPO, NAME = os.environ["REPO"], os.environ["NAME"]
LANGS = os.environ.get("LANGS", "hi mr").split()
N_PASS, N_FAIL = int(os.environ.get("N_PASS", "20")), int(os.environ.get("N_FAIL", "5"))
OUT = os.environ.get("OUT", "read1")

rows = [json.loads(l) for l in open(hf_hub_download(REPO, f"verified/{NAME}.jsonl", repo_type="dataset"), encoding="utf-8")]
r = random.Random(0)
sheet = []
for lang in LANGS:
    mine = [x for x in rows if x["lang"] == lang]
    r.shuffle(mine)
    picked = [x for x in mine if x["pass"]][:N_PASS] + [x for x in mine if not x["pass"]][:N_FAIL]
    r.shuffle(picked)
    for x in picked:
        rules = "; ".join(k["id"].split(":")[1] + (" " + " ".join(str(v) for v in k["kwargs"].values()) if k["kwargs"] else "") for k in json.loads(x["rules"]))
        sheet.append({"n": len(sheet) + 1, "language": lang, "id": x["id"], "rules": rules, "english_task": x["task"], "prompt": x["prompt"],
                      "answer": x["enhanced_completion"], "checker_says": "PASS" if x["pass"] else "FAIL",
                      "checker_right (y/n)": "", "reads_well (y/n)": "", "note": ""})
path = f"/tmp/{OUT}.csv"
with open(path, "w", encoding="utf-8-sig", newline="") as f:  # the BOM lets Excel show Devanagari
    w = csv.DictWriter(f, fieldnames=list(sheet[0]))
    w.writeheader()
    w.writerows(sheet)
HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"qa/{OUT}.csv", repo_id=REPO, repo_type="dataset")
print(f"SHEET rows={len(sheet)} by_lang={ {l: sum(s['language'] == l for s in sheet) for l in LANGS} } uploaded=qa/{OUT}.csv", flush=True)
