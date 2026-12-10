# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging"]
# ///
"""Check every adapted answer against its rules with IndicIFEval's checker for that row's language.

A rule argument that is a word (a keyword, a postscript marker, the request to repeat) is first read back from the
translated prompt, where the source wrote it in double quotes; a row whose arguments cannot be read back fails.
Writes all rows with a verdict per rule, the rules as checked (`rules_checked`) and a `pass` flag (every rule kept),
and prints pass rates by language and by rule type. The verified training set is the rows with pass = true; the
unfiltered set is all of them. Files of dataset version 1 (the pilot) predate the quoted arguments.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e REPO=<dataset> -e NAME=probe20-hi-mr data/verify_rows.py
"""
import collections, contextlib, glob, hashlib, io, json, os, re, sys, urllib.request, zipfile

from huggingface_hub import HfApi, hf_hub_download

REPO, NAME = os.environ["REPO"], os.environ["NAME"]
OUT_NAME = os.environ.get("OUT_NAME", NAME)  # the adapted file is NAME; a re-check under a changed filter gets its own name
work = "/tmp/indicifeval"
if not os.path.isdir(work):
    with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip") as f:
        zipfile.ZipFile(io.BytesIO(f.read())).extractall("/tmp/indicifeval_src")
    os.rename(glob.glob("/tmp/indicifeval_src/*")[0], work)
sys.path.insert(0, f"{work}/lm-evaluation-harness/custom_configs/indicifeval-trans")
with contextlib.redirect_stdout(io.StringIO()):
    import instructions_registry as reg
import langdetect
langdetect.DetectorFactory.seed = 0  # the detector samples: unseeded, a few rows per language change verdict between runs


# The benchmark's checker knows only the ASCII comma and the sentence ends . ? ! and the danda: three Urdu sentences
# ending in "\u06d4" count as one, and an Urdu comma passes the no-comma rule. For the three rules that read
# punctuation, an Urdu answer is checked with its own marks mapped to the ones the checker knows, so a row is kept
# for following the rule as an Urdu reader sees it. Other rules compare with text from the prompt and stay as written.
URDU_MARKS = str.maketrans({"\u06d4": ".", "\u061f": "?", "\u060c": ","})
READS_PUNCTUATION = {"length_constraints:number_sentences", "punctuation:no_comma", "length_constraints:nth_paragraph_first_word"}


def verdicts(lang, rules, answer):
    out = []
    for rule in rules:
        c = reg.INSTRUCTION_DICT[lang][rule["id"]](rule["id"])
        c.build_description(**{k: v for k, v in rule["kwargs"].items() if v})
        text = answer.translate(URDU_MARKS) if lang == "ur" and rule["id"] in READS_PUNCTUATION else answer
        out.append(bool(answer.strip()) and bool(c.check_following(text)))
    return out


QUOTE = '"\u201c\u201d\u201e\u00ab\u00bb'  # straight, curly, low and angle double quotes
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
        if r["id"] == "combination:repeat_prompt":
            if prompt.count("\n\n") != min(len(rules), 2):  # task, the other rules if any, then this rule
                return None
            r["kwargs"]["prompt_to_repeat"] = prompt.rsplit("\n\n", 1)[0]
        out.append(r)
    return out


src = [{"id": "keywords:existence", "kwargs": {"keywords": ["river", "road"]}, "quoted": ["keywords", 2]},
       {"id": "combination:repeat_prompt", "kwargs": {"prompt_to_repeat": "x"}}]
got = reread(src, 'नदी के बारे में लिखें।\n\n\u201cनदी\u201d और "सड़क" शब्द शामिल करें।\n\nपहले ऊपर का अनुरोध दोहराएँ।')
assert got[0]["kwargs"]["keywords"] == ["नदी", "सड़क"] and got[1]["kwargs"]["prompt_to_repeat"].endswith("शामिल करें।"), got
assert reread(src, 'नदी के बारे में लिखें। "नदी" शब्द शामिल करें।') is None

two = [{"id": "detectable_format:number_bullet_lists", "kwargs": {"num_bullets": 2}}]
assert verdicts("hi", two, "* एक\n* दो") == [True] and verdicts("hi", two, "* एक") == [False] and verdicts("hi", two, "") == [False]
three = [{"id": "length_constraints:number_sentences", "kwargs": {"relation": "at least", "num_sentences": 3}}, {"id": "punctuation:no_comma", "kwargs": {}}]
assert verdicts("ur", three, "یہ پہلا جملہ ہے\u06d4 یہ دوسرا جملہ ہے\u06d4 یہ تیسرا جملہ ہے\u06d4") == [True, True]
assert verdicts("ur", three, "یہ پہلا\u060c دوسرا جملہ ہے\u06d4") == [False, False]
assert verdicts("ur", src[1:], "x\u06d4 جواب") == [True], "a repeated request keeps its own punctuation"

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
out = f"/tmp/verified/{OUT_NAME}.jsonl"
with open(out, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
HfApi().upload_file(path_or_fileobj=out, path_in_repo=f"verified/{OUT_NAME}.jsonl", repo_id=REPO, repo_type="dataset")
print(f"UPLOADED {REPO} verified/{OUT_NAME}.jsonl rows={len(rows)} kept={sum(r['pass'] for r in rows)} verdicts_sha256={hashlib.sha256(json.dumps([r['verdicts'] for r in rows]).encode()).hexdigest()[:12]}", flush=True)
