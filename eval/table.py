# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["datasets", "huggingface_hub", "numpy"]
# ///
"""Rebuild the arms table from the raw generations, with 95% bootstrap intervals.

Reads every <model>__<arm>.jsonl under indicifeval-baselines/ in REPO (written by baseline_indicifeval.py).
Prompt-level loose accuracy per group of splits; intervals resample the 490 prompts, the same draw in every
language, so a difference against the base arm is paired. No GPU needed.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e REPO=<generations dataset> eval/table.py
"""
import collections, glob, json, os
import numpy as np

REPO = os.environ["REPO"]
BASE = os.environ.get("BASE", "plain")
B = 2000
NATIVE = "as bn gu hi kn ml mr ne or pa sa ta te ur".split()
# languages in the final training set; Marathi was also in the two pilot sets (v1, v2) and was left out after the
# builder's read of its rows and a with/without comparison
TRAINED = "bn gu hi ml pa ta te ur".split()
GROUPS = {"en": ["en"], "native14": NATIVE, "trained8": TRAINED, "unseen6": [l for l in NATIVE if l not in TRAINED],
          "roman14": [f"{l}_roman" for l in NATIVE]}
# rule types by dataset version (data/make_source.py): the twelve in version 1, the eight added in version 2,
# and the four never written into a training prompt
V1 = {"length_constraints:number_paragraphs", "length_constraints:number_sentences", "length_constraints:number_words",
      "detectable_format:number_bullet_lists", "detectable_format:number_highlighted_sections", "detectable_content:number_placeholders",
      "detectable_content:postscript", "detectable_format:title", "punctuation:no_comma", "detectable_format:json_format",
      "startend:quotation", "combination:two_responses"}
NEVER = {"change_case:english_lowercase", "detectable_format:constrained_response", "keywords:letter_frequency", "startend:end_checker"}
KINDS = {"v1": "12 rule types of dataset v1", "v2": "8 rule types added in v2", "never": "4 rule types never trained"}
kind = lambda name: "v1" if name in V1 else "never" if name in NEVER else "v2"


def interval(stat, n):
    """Point value and 95% percentile interval of stat(index array) over resampled prompts."""
    rng = np.random.default_rng(0)  # the same resamples for every cell, so a number does not depend on which arms are in the folder
    draws = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    return stat(np.arange(n)), *np.nanpercentile(draws, [2.5, 97.5])


def group_stat(m, splits):
    """Mean over splits of the per-split pass rate. m: split -> array over prompts (nan where a prompt is missing)."""
    rows = np.array([m[s] for s in splits if s in m])
    return (lambda idx: 100 * np.nanmean(np.nanmean(rows[:, idx], axis=1))) if len(rows) else None


def fmt(v):
    return f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]"


if __name__ == "__main__":
    mid, lo, hi = interval(lambda idx: np.arange(100.0)[idx].mean(), 100)
    assert lo < mid < hi and abs(mid - 49.5) < 1e-9, "the interval must hold the point value"

    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    keys = [d["key"] for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-trans", split="en")]
    pos = {k: i for i, k in enumerate(keys)}
    types = {}  # (split, key) -> rule ids, to split instruction-level results into trained and held-out rule types
    for s in sorted({x for v in GROUPS.values() for x in v}):
        for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-trans", split=s):
            types[(s, d["key"])] = d["instruction_id_list"]

    folder = snapshot_download(REPO, repo_type="dataset", allow_patterns="indicifeval-baselines/*.jsonl")
    arms, types_by_arm = {}, {}
    for path in sorted(glob.glob(f"{folder}/indicifeval-baselines/*.jsonl")):
        model, arm = os.path.basename(path)[:-6].split("__")
        loose = collections.defaultdict(lambda: np.full(len(keys), np.nan))
        ok = {f"{h}_{x}": collections.defaultdict(lambda: np.zeros(len(keys))) for h in KINDS for x in ("ok", "n")}
        by_type = collections.defaultdict(lambda: [0, 0])
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            i = pos[r["key"]]
            loose[r["split"]][i] = r["loose"]
            for name, passed in zip(types[(r["split"], r["key"])], r["inst_loose"]):
                h = kind(name)
                ok[f"{h}_ok"][r["split"]][i] += passed
                ok[f"{h}_n"][r["split"]][i] += 1
                g = "en" if r["split"] == "en" else "roman" if r["split"].endswith("_roman") else "native"
                by_type[(name, g)][0] += passed
                by_type[(name, g)][1] += 1
        arms[(model, arm)] = (dict(loose), ok)
        types_by_arm[(model, arm)] = by_type

    def rules(ok, h, splits):
        """Instruction-level pass rate over all rules of one kind, pooled over the splits of a group."""
        a = sum(ok[f"{h}_ok"][s] for s in splits if s in ok[f"{h}_n"])
        n = sum(ok[f"{h}_n"][s] for s in splits if s in ok[f"{h}_n"])
        return None if isinstance(n, int) else (lambda idx: 100 * a[idx].sum() / n[idx].sum())

    print("Prompt-level loose accuracy by group of splits; the last three columns are instruction-level, native-script splits:")
    print("| model | arm | splits | " + " | ".join(GROUPS) + " | " + " | ".join(KINDS.values()) + " |")
    print("|---|---|---|" + "---|" * (len(GROUPS) + len(KINDS)))
    for (model, arm), (loose, ok) in arms.items():
        cells = [fmt(interval(f, len(keys))) if (f := group_stat(loose, v)) else "-" for v in GROUPS.values()]
        cells += [fmt(interval(f, len(keys))) if (f := rules(ok, h, NATIVE)) else "-" for h in KINDS]
        print(f"| {model} | {arm} | {len(loose)} | " + " | ".join(cells) + " |", flush=True)

    print(f"\nDifference against the `{BASE}` arm of the same model, same prompts, over the splits both arms ran:")
    print("| model | arm | " + " | ".join(GROUPS) + " |")
    print("|---|---|" + "---|" * len(GROUPS))
    for (model, arm), (loose, _) in arms.items():
        if arm == BASE or (model, BASE) not in arms:
            continue
        base = arms[(model, BASE)][0]
        diff = {s: loose[s] - base[s] for s in loose if s in base}
        cells = [fmt(interval(f, len(keys))) if (f := group_stat(diff, v)) else "-" for v in GROUPS.values()]
        print(f"| {model} | {arm} | " + " | ".join(cells) + " |", flush=True)

    order = ["en"] + NATIVE + GROUPS["roman14"]
    print("\nPer split, prompt-level loose accuracy:")
    print("| model | arm | " + " | ".join(order) + " |")
    print("|---|---|" + "---|" * len(order))
    for (model, arm), (loose, _) in arms.items():
        print(f"| {model} | {arm} | " + " | ".join(f"{100 * np.nanmean(loose[s]):.1f}" if s in loose else "-" for s in order) + " |", flush=True)

    model = os.environ.get("TYPE_MODEL", "Qwen3.5-4B")
    cols = [a for (m, a) in arms if m == model and len(arms[(m, a)][0]) == 29]
    print(f"\nPer rule type, instruction-level loose accuracy, {model} (+ = added in dataset v2, * = never trained); cells are en / native / roman:")
    print("| rule type | n per split | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for name in sorted({n for a in cols for n, _ in types_by_arm[(model, a)]}):
        cell = lambda a: " / ".join(f"{100 * v[0] / v[1]:.0f}" if (v := types_by_arm[(model, a)][(name, g)])[1] else "-" for g in ("en", "native", "roman"))
        print(f"| {name}{dict(v1='', v2='+', never='*')[kind(name)]} | {types_by_arm[(model, cols[0])][(name, 'en')][1]} | " + " | ".join(cell(a) for a in cols) + " |", flush=True)
    print("TABLE END", flush=True)
