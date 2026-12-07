# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging"]
# ///
"""Check every adapted answer against its rules with IndicIFEval's checker for that row's language.

Writes all rows with a verdict per rule and a `pass` flag (every rule kept), and prints pass rates by language
and by rule type. The verified training set is the rows with pass = true; the unfiltered set is all of them.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e REPO=<dataset> -e NAME=probe20-hi-mr data/verify_rows.py
"""
import collections, contextlib, glob, io, json, os, sys, urllib.request, zipfile

from huggingface_hub import HfApi, hf_hub_download

REPO, NAME = os.environ["REPO"], os.environ["NAME"]
work = "/tmp/indicifeval"
if not os.path.isdir(work):
    with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/refs/heads/main.zip") as f:
        zipfile.ZipFile(io.BytesIO(f.read())).extractall("/tmp/indicifeval_src")
    os.rename(glob.glob("/tmp/indicifeval_src/*")[0], work)
sys.path.insert(0, f"{work}/lm-evaluation-harness/custom_configs/indicifeval-trans")
with contextlib.redirect_stdout(io.StringIO()):
    import instructions_registry as reg


def verdicts(lang, rules, answer):
    out = []
    for rule in rules:
        c = reg.INSTRUCTION_DICT[lang][rule["id"]](rule["id"])
        c.build_description(**{k: v for k, v in rule["kwargs"].items() if v})
        out.append(bool(answer.strip()) and bool(c.check_following(answer)))
    return out


two = [{"id": "detectable_format:number_bullet_lists", "kwargs": {"num_bullets": 2}}]
assert verdicts("hi", two, "* एक\n* दो") == [True] and verdicts("hi", two, "* एक") == [False] and verdicts("hi", two, "") == [False]

rows = [json.loads(l) for l in open(hf_hub_download(REPO, f"adapted/{NAME}.jsonl", repo_type="dataset"), encoding="utf-8")]
by_lang, by_type = collections.defaultdict(list), collections.defaultdict(list)
for r in rows:
    r["lang"] = "en" if r["target_language_code"] == "original" else r["target_language_code"]
    rules = json.loads(r["rules"])
    r["verdicts"] = verdicts(r["lang"], rules, r["enhanced_completion"] or "")
    r["pass"] = all(r["verdicts"])
    by_lang[r["lang"]].append(r["pass"])
    for rule, ok in zip(rules, r["verdicts"]):
        by_type[(rule["id"], r["lang"])].append(ok)
pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%({len(xs)})"
langs = sorted(by_lang)
print("PASS rows " + " ".join(f"{l}={pct(by_lang[l])}" for l in langs), flush=True)
for t in sorted({t for t, _ in by_type}):
    print(f"TYPE {t} " + " ".join(f"{l}={pct(by_type[(t, l)])}" for l in langs if by_type[(t, l)]), flush=True)
for r in [r for r in rows if not r["pass"] and r["lang"] != "en"][:3]:
    print("FAIL", r["id"], r["lang"], r["rules"][:160], "|", repr(r["enhanced_completion"][:300]), flush=True)
os.makedirs("/tmp/verified", exist_ok=True)
out = f"/tmp/verified/{NAME}.jsonl"
with open(out, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
HfApi().upload_file(path_or_fileobj=out, path_in_repo=f"verified/{NAME}.jsonl", repo_id=REPO, repo_type="dataset")
print(f"UPLOADED {REPO} verified/{NAME}.jsonl rows={len(rows)} kept={sum(r['pass'] for r in rows)}", flush=True)
