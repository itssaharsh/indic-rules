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
TRAINED = "bn gu hi ml mr pa ta te ur".split()  # languages in the training set
GROUPS = {"en": ["en"], "native14": NATIVE, "trained9": TRAINED, "unseen5": [l for l in NATIVE if l not in TRAINED],
          "roman14": [f"{l}_roman" for l in NATIVE]}
# rule types never written into training prompts (data/make_source.py HELD_OUT)
HELD_OUT = {"change_case:capital_word_frequency", "change_case:english_capital", "change_case:english_lowercase",
            "combination:repeat_prompt", "detectable_format:constrained_response", "detectable_format:multiple_sections",
            "keywords:existence", "keywords:forbidden_words", "keywords:frequency", "keywords:letter_frequency",
            "language:response_language", "length_constraints:nth_paragraph_first_word", "startend:end_checker"}


def interval(stat, n, rng):
    """Point value and 95% percentile interval of stat(index array) over resampled prompts."""
    draws = np.array([stat(rng.integers(0, n, n)) for _ in range(B)])
    return stat(np.arange(n)), *np.nanpercentile(draws, [2.5, 97.5])


def group_stat(m, splits):
    """Mean over splits of the per-split pass rate. m: split -> array over prompts (nan where a prompt is missing)."""
    rows = np.array([m[s] for s in splits if s in m])
    return (lambda idx: 100 * np.nanmean(np.nanmean(rows[:, idx], axis=1))) if len(rows) else None


def fmt(v):
    return f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]"


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    mid, lo, hi = interval(lambda idx: np.arange(100.0)[idx].mean(), 100, rng)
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
    arms = {}
    for path in sorted(glob.glob(f"{folder}/indicifeval-baselines/*.jsonl")):
        model, arm = os.path.basename(path)[:-6].split("__")
        loose = collections.defaultdict(lambda: np.full(len(keys), np.nan))
        ok = {h: collections.defaultdict(lambda: np.zeros(len(keys))) for h in ("seen_ok", "seen_n", "held_ok", "held_n")}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            i = pos[r["key"]]
            loose[r["split"]][i] = r["loose"]
            for name, passed in zip(types[(r["split"], r["key"])], r["inst_loose"]):
                h = "held" if name in HELD_OUT else "seen"
                ok[f"{h}_ok"][r["split"]][i] += passed
                ok[f"{h}_n"][r["split"]][i] += 1
        arms[(model, arm)] = (dict(loose), ok)

    def rules(ok, h, splits):
        """Instruction-level pass rate over all rules of one kind, pooled over the splits of a group."""
        a = sum(ok[f"{h}_ok"][s] for s in splits if s in ok[f"{h}_n"])
        n = sum(ok[f"{h}_n"][s] for s in splits if s in ok[f"{h}_n"])
        return None if isinstance(n, int) else (lambda idx: 100 * a[idx].sum() / n[idx].sum())

    print("| model | arm | splits | " + " | ".join(GROUPS) + " | trained rule types (native14) | held-out rule types (native14) |")
    print("|---|---|---|" + "---|" * (len(GROUPS) + 2))
    for (model, arm), (loose, ok) in arms.items():
        cells = [fmt(interval(f, len(keys), rng)) if (f := group_stat(loose, v)) else "-" for v in GROUPS.values()]
        cells += [fmt(interval(f, len(keys), rng)) if (f := rules(ok, h, NATIVE)) else "-" for h in ("seen", "held")]
        print(f"| {model} | {arm} | {len(loose)} | " + " | ".join(cells) + " |", flush=True)

    print(f"\nDifference against the `{BASE}` arm of the same model, same prompts, over the splits both arms ran:")
    print("| model | arm | " + " | ".join(GROUPS) + " |")
    print("|---|---|" + "---|" * len(GROUPS))
    for (model, arm), (loose, _) in arms.items():
        if arm == BASE or (model, BASE) not in arms:
            continue
        base = arms[(model, BASE)][0]
        diff = {s: loose[s] - base[s] for s in loose if s in base}
        cells = [fmt(interval(f, len(keys), rng)) if (f := group_stat(diff, v)) else "-" for v in GROUPS.values()]
        print(f"| {model} | {arm} | " + " | ".join(cells) + " |", flush=True)

    order = ["en"] + NATIVE + GROUPS["roman14"]
    print("\nPer split, prompt-level loose accuracy:")
    print("| model | arm | " + " | ".join(order) + " |")
    print("|---|---|" + "---|" * len(order))
    for (model, arm), (loose, _) in arms.items():
        print(f"| {model} | {arm} | " + " | ".join(f"{100 * np.nanmean(loose[s]):.1f}" if s in loose else "-" for s in order) + " |", flush=True)
    print("TABLE END", flush=True)
