# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["datasets", "huggingface_hub", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging"]
# ///
"""How much of the Urdu score depends on punctuation the benchmark's checker does not know?

The checker splits sentences on . ? ! and the danda and looks for the ASCII comma only, so the Urdu full stop,
question mark and comma are invisible to it. This rescoring keeps every stored answer of the `ur` split as generated
and scores it twice: as the benchmark does (the reported number), and with those three marks mapped to . ? , for the
three rules that read punctuation (sentence count, no comma, first word of a paragraph).
No GPU needed.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e REPO=<generations dataset> eval/urdu_punctuation.py
"""
import collections, contextlib, glob, io, json, os, sys, urllib.request, zipfile

REPO = os.environ["REPO"]
URDU_MARKS = str.maketrans({"۔": ".", "؟": "?", "،": ","})  # same mapping and rules as data/verify_rows.py
READS_PUNCTUATION = ["length_constraints:number_sentences", "punctuation:no_comma", "length_constraints:nth_paragraph_first_word"]
WORK = "/tmp/indicifeval"
with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip") as f:
    zipfile.ZipFile(io.BytesIO(f.read())).extractall("/tmp/indicifeval_src")
os.rename(glob.glob("/tmp/indicifeval_src/*")[0], WORK)
sys.path.insert(0, f"{WORK}/lm-evaluation-harness/custom_configs/indicifeval-trans")
with contextlib.redirect_stdout(io.StringIO()):
    import utils
    import instructions_registry as reg
import langdetect
langdetect.DetectorFactory.seed = 0  # both passes must see the same detector, or its noise is counted as a change


def score(doc, text):
    with contextlib.redirect_stdout(io.StringIO()):
        return utils.process_results(doc, [text], "ur")


if __name__ == "__main__":
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    docs = {d["key"]: d for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-trans", split="ur")}
    three = "یہ پہلا جملہ ہے۔ یہ دوسرا جملہ ہے۔ یہ تیسرا جملہ ہے۔"
    from instructions import ur_instructions_util as util
    assert util.count_sentences(three) == 1 and util.count_sentences(three.translate(URDU_MARKS)) == 3, "the checker behaviour this script measures"
    n_rule = collections.Counter(name for d in docs.values() for name in d["instruction_id_list"])
    print(f"PROMPTS ur={len(docs)} with_sentence_rule={n_rule['length_constraints:number_sentences']} with_no_comma_rule={n_rule['punctuation:no_comma']}", flush=True)

    folder = snapshot_download(REPO, repo_type="dataset", allow_patterns="indicifeval-baselines/*.jsonl")
    files = {}
    for path in sorted(glob.glob(f"{folder}/indicifeval-baselines/*.jsonl")):
        rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["split"] == "ur"]
        if rows:
            files[os.path.basename(path)[:-6]] = (rows, [score(docs[r["key"]], r["completion"]) for r in rows])
    # second pass: the three rules that read punctuation see the answer with its Urdu marks mapped
    for name in READS_PUNCTUATION:
        cls = reg.INSTRUCTION_DICT["ur"][name]
        cls.check_following = lambda self, value, f=cls.check_following: f(self, value.translate(URDU_MARKS))
    print("| model | arm | Urdu prompts passed, as scored by the benchmark | with Urdu marks mapped | prompts whose verdict changes | rule types that change (benchmark -> mapped, of n) | stored verdicts not reproduced |")
    print("|---|---|---|---|---|---|---|")
    for label, (rows, first) in files.items():
        official = mapped = changed = unstable = 0
        by_type = collections.defaultdict(lambda: [0, 0, 0])
        for r, a in zip(rows, first):
            d = docs[r["key"]]
            b = score(d, r["completion"])
            unstable += a["prompt_level_loose_acc"] != r["loose"]  # arms scored before the scorer was seeded
            official += a["prompt_level_loose_acc"]; mapped += b["prompt_level_loose_acc"]
            changed += a["prompt_level_loose_acc"] != b["prompt_level_loose_acc"]
            for name, x, y in zip(d["instruction_id_list"], a["inst_level_loose_acc"], b["inst_level_loose_acc"]):
                t = by_type[name]; t[0] += x; t[1] += y; t[2] += 1
        moved = "; ".join(f"{name.split(':')[1]} {x} -> {y} of {n}" for name, (x, y, n) in sorted(by_type.items()) if x != y)
        model, arm = label.split("__")
        print(f"| {model} | {arm} | {100 * official / len(rows):.1f} | {100 * mapped / len(rows):.1f} | {changed} of {len(rows)} | {moved or 'none'} | {unstable} |", flush=True)
    print("URDU END", flush=True)
