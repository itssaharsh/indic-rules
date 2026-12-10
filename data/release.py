# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub"]
# ///
"""Build the released dataset from the filter's output, and print the numbers its card quotes.

Reads the verified files (every adapted row with a verdict per rule, written by verify_rows.py), leaves out rows that
ask for an answer in Marathi (Marathi is reported as an unseen language), and writes two files to OUT:
train.jsonl (every rule kept; the rows the released adapter was trained on) and rejected.jsonl (at least one rule
broken or an argument not read back, with the verdicts). No GPU needed.
    REPO=<working dataset> NAME=v3-1-500-1500-8lang+v3-1-1500-5000-8lang OUT=<released dataset> EXPECT=33066 uv run data/release.py
"""
import collections, json, os

from huggingface_hub import HfApi, hf_hub_download

REPO, NAME, OUT = os.environ["REPO"], os.environ["NAME"], os.environ["OUT"]
EXPECT = int(os.environ["EXPECT"])  # rows in the training file the adapter saw; the build stops if it differs

rows = [json.loads(l) for n in NAME.split("+") for l in open(hf_hub_download(REPO, f"verified/{n}.jsonl", repo_type="dataset"), encoding="utf-8")]
asked = lambda r: {x["kwargs"].get("language") for x in json.loads(r["rules"])}
marathi = sum("mr" in asked(r) for r in rows)
rows = [r for r in rows if "mr" not in asked(r)]
out = lambda r: {"id": r["id"], "lang": r["lang"], "prompt": r["prompt"], "completion": r["enhanced_completion"] or "",
                 # a JSON list of {id, kwargs}; the arguments as read back from the translated prompt, where that worked
                 "rules": r["rules"] if r["rules_checked"] == "null" else r["rules_checked"]}
train = [out(r) for r in rows if r["pass"] and r["enhanced_completion"]]
rejected = [{**out(r), "verdicts": r["verdicts"]} for r in rows if not (r["pass"] and r["enhanced_completion"])]
assert len(train) == EXPECT, (len(train), EXPECT)
assert len(train) + len(rejected) == len(rows)

os.makedirs("/tmp/release", exist_ok=True)
for name, part in (("train", train), ("rejected", rejected)):
    with open(f"/tmp/release/{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in part)
api = HfApi()
api.create_repo(OUT, repo_type="dataset", private=True, exist_ok=True)  # made public by hand when the cards are ready
api.upload_folder(folder_path="/tmp/release", repo_id=OUT, repo_type="dataset")

print(f"ROWS adapted={len(rows) + marathi} asking_for_marathi={marathi} train={len(train)} rejected={len(rejected)}")
print(f"PROMPTS source={len({r['id'] for r in rows})} with_a_kept_row={len({r['id'] for r in train})}")
langs = sorted({r["lang"] for r in rows})
print("| language | rows from Adaptive Data | kept | kept, % |\n|---|---|---|---|")
for l in langs:
    n, k = sum(r["lang"] == l for r in rows), sum(r["lang"] == l for r in train)
    print(f"| {l} | {n} | {k} | {100 * k / n:.0f} |")
by_type = collections.defaultdict(lambda: [0, 0])  # (rule type, English or not) -> [kept, written]
for r in rows:
    for rule, ok in zip(json.loads(r["rules"]), r["verdicts"]):
        cell = by_type[(rule["id"], r["lang"] == "en")]
        cell[0] += ok
        cell[1] += 1
print("| rule type | times written | kept in English, % | kept in the 8 Indian languages, % |\n|---|---|---|---|")
for t in sorted({t for t, _ in by_type}):
    en, indic = by_type[(t, True)], by_type[(t, False)]
    print(f"| {t} | {en[1] + indic[1]} | {100 * en[0] / max(en[1], 1):.0f} | {100 * indic[0] / max(indic[1], 1):.0f} |")
print("RULES PER PROMPT (train)", dict(sorted(collections.Counter(len(json.loads(r["rules"])) for r in train).items())))
print("RELEASE END", flush=True)
