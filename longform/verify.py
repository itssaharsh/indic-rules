# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging", "absl-py"]
# ///
"""data/verify_rows.py for the version 4 rows, with one change: the checker is the natively written test's
(indicifeval-ground), which checks "begin with the word X" without a paragraph count. The quote read-back, the Urdu
marks and the output columns are the same; data/ is locked, so this is a separate file rather than an option there.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e REPO=<dataset> -e NAME=source-v4-longform-700-bn-gu-hi-ml-pa-ta-te-ur longform/verify.py
"""
import collections, contextlib, glob, hashlib, io, json, os, re, sys, urllib.request, zipfile

from huggingface_hub import HfApi, hf_hub_download

work = "/tmp/indicifeval"
if not os.path.isdir(work):
    with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip") as f:
        zipfile.ZipFile(io.BytesIO(f.read())).extractall("/tmp/indicifeval_src")
    os.rename(glob.glob("/tmp/indicifeval_src/*")[0], work)
sys.path.insert(0, f"{work}/lm-evaluation-harness/custom_configs/indicifeval-ground")
with contextlib.redirect_stdout(io.StringIO()):
    import instructions_registry as reg
import langdetect
langdetect.DetectorFactory.seed = 0

URDU_MARKS = str.maketrans({"۔": ".", "؟": "?", "،": ","})
READS_PUNCTUATION = {"length_constraints:number_sentences", "punctuation:no_comma", "length_constraints:nth_paragraph_first_word"}
FIRST = "length_constraints:nth_paragraph_first_word"


def verdicts(lang, rules, answer):
    out = []
    for rule in rules:
        c = reg.INSTRUCTION_DICT[lang][rule["id"]](rule["id"])
        kwargs = {k: v for k, v in rule["kwargs"].items() if v}
        if rule["id"] == FIRST:  # with no count the checker draws one at random and may redraw nth; it never checks the count
            kwargs["num_paragraphs"] = kwargs["nth_paragraph"]
        c.build_description(**kwargs)
        text = answer.translate(URDU_MARKS) if lang == "ur" and rule["id"] in READS_PUNCTUATION else answer
        out.append(bool(answer.strip()) and bool(c.check_following(text)))
    return out


QUOTE = '"“”„«»'
QUOTED = re.compile(f"[{QUOTE}]\\s*([^{QUOTE}\\n]+?)\\s*[{QUOTE}]")


def reread(rules, prompt):
    """The rules with every word argument replaced by what the translated prompt says, or None if that cannot be read."""
    found, out = QUOTED.findall(prompt), []
    if len(found) != sum(r.get("quoted", (0, 0))[1] for r in rules):
        return None
    for source in rules:
        r = {"id": source["id"], "kwargs": dict(source["kwargs"])}
        key, n = source.get("quoted") or (None, 0)
        if n:
            words, found = found[:n], found[n:]
            r["kwargs"][key] = words if isinstance(r["kwargs"][key], list) else words[0]
        out.append(r)
    return out


first = [{"id": FIRST, "kwargs": {"nth_paragraph": 2, "first_word": "monsoon"}, "quoted": ["first_word", 1]}]
got = reread(first, 'मानसून पर निबंध लिखें।\n\nदूसरा अनुच्छेद "मानसून" शब्द से शुरू करें।')
assert got[0]["kwargs"]["first_word"] == "मानसून", got
for _ in range(20):  # the redraw would make this flaky
    assert verdicts("hi", got, "पहला अनुच्छेद।\n\nमानसून आया।") == [True]
    assert verdicts("hi", got, "पहला अनुच्छेद।\n\nमानसून: आया।") == [False], "the colon habit fails, as in the test"
    assert verdicts("hi", got, "मानसून आया।") == [False]
three = [{"id": "length_constraints:number_sentences", "kwargs": {"relation": "at least", "num_sentences": 3}}, {"id": "punctuation:no_comma", "kwargs": {}}]
assert verdicts("ur", three, "یہ پہلا جملہ ہے۔ یہ دوسرا جملہ ہے۔ یہ تیسرا جملہ ہے۔") == [True, True]
assert verdicts("ur", three, "یہ پہلا، دوسرا جملہ ہے۔") == [False, False]

if __name__ == "__main__":
    REPO, NAME = os.environ["REPO"], os.environ["NAME"]
    rows = [json.loads(l) for l in open(hf_hub_download(REPO, f"adapted/{NAME}.jsonl", repo_type="dataset"), encoding="utf-8")]
    by_lang, by_type, unread = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        r["lang"] = "en" if r["target_language_code"] == "original" else r["target_language_code"]
        source = json.loads(r["rules"])
        rules = reread(source, r["prompt"])
        unread[r["lang"]].append(rules is None)
        r["rules_checked"] = json.dumps(rules, ensure_ascii=False)
        r["verdicts"] = verdicts(r["lang"], rules, r["enhanced_completion"] or "") if rules else [False] * len(source)
        r["pass"] = all(r["verdicts"])
        by_lang[r["lang"]].append(r["pass"])
        for rule, ok in zip(source, r["verdicts"]):
            by_type[(rule["id"], r["lang"])].append(ok)
    pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}%({len(xs)})"
    langs = sorted(by_lang)
    print("PASS rows " + " ".join(f"{l}={pct(by_lang[l])}" for l in langs), flush=True)
    print("ARGUMENTS-NOT-READ-BACK rows " + " ".join(f"{l}={pct(unread[l])}" for l in langs), flush=True)
    for t in sorted({t for t, _ in by_type}):
        print(f"TYPE {t} " + " ".join(f"{l}={pct(by_type[(t, l)])}" for l in langs if by_type[(t, l)]), flush=True)
    for r in [r for r in rows if not r["pass"] and r["lang"] != "en"][:3]:
        print("FAIL", r["id"], r["lang"], r["rules"][:160], "|", repr(r["enhanced_completion"][:300]), flush=True)
    os.makedirs("/tmp/verified", exist_ok=True)
    out = f"/tmp/verified/{NAME}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    HfApi().upload_file(path_or_fileobj=out, path_in_repo=f"verified/{NAME}.jsonl", repo_id=REPO, repo_type="dataset")
    print(f"UPLOADED {REPO} verified/{NAME}.jsonl rows={len(rows)} kept={sum(r['pass'] for r in rows)} verdicts_sha256={hashlib.sha256(json.dumps([r['verdicts'] for r in rows]).encode()).hexdigest()[:12]}", flush=True)
