"""indicifeval-ground, read after the scores (post hoc, not a prediction): where the adapter's native-script loss sits.

Re-runs the benchmark's own checkers (the scorer's pinned copy) on the stored answers, base and adapter alike:
  1. as scored: must reproduce the stored verdicts, or the script stops;
  2. by rule type: instruction-level kept %, base against adapter;
  3. "word:" forgiven: a colon right after a paragraph's first word is removed before the check, for answers to prompts
     with the rule "start paragraph N with the word X" only (the adapter writes the word as a label far more often);
  4. without the prompts that carry that rule.
Groups and intervals as in eval/ground_table.py (mean over languages, prompts resampled within each language).
    CONFIG=indicifeval-ground uv run --with numpy --with datasets --with langdetect --with immutabledict \
      --with indic-nlp-library --with "nltk>=3.9.1" --with absl-py python eval/ground_rules.py <dir with the four ground jsonl> > results/ground-rules.md
"""
import collections, importlib.util, json, os, re, sys
import numpy as np

assert os.environ.get("CONFIG") == "indicifeval-ground", "set CONFIG=indicifeval-ground so the scorer loads the ground checkers"
here = os.path.dirname(os.path.abspath(__file__))
def module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
os.environ.setdefault("REPO", "-"); os.environ.setdefault("ARM", "-")
scorer, rep, gt = module("baseline_indicifeval"), module("repetition"), module("ground_table")
FIRST = "length_constraints:nth_paragraph_first_word"


def forgive_colon(text):
    """Remove one colon that directly follows the first word of each paragraph ("আসানী: ..." -> "আসানী ...")."""
    return "\n\n".join(re.sub(r"^(\s*\S+?)\s*[:：]", r"\1", p, count=1) for p in text.split("\n\n"))


assert forgive_colon("**आसानी: युवा**\n\nकड़ी: बात\n\nएक: दो: तीन") == "**आसानी युवा**\n\nकड़ी बात\n\nएक दो: तीन"
assert forgive_colon("no colon here") == "no colon here"

if __name__ == "__main__":
    from datasets import load_dataset
    folder = sys.argv[1]
    utils = scorer.checkers()
    docs = {(s, d["key"]): {**d, "split": s} for s in scorer.SPLITS for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-ground", split=s)}
    print("indicifeval-ground, read after the scores (post hoc). Base Qwen3.5-4B against the adapter, the benchmark's own checkers "
          "re-run on the stored answers. Groups: mean over the 14 languages; 95% intervals from 2000 resamples of prompts within each language.")
    for arm in ("plain", "penalty"):
        files = {"base": f"{folder}/Qwen3.5-4B__{arm}.jsonl", "adapter": f"{folder}/Qwen3.5-4B__{arm}+v32-plainlora.jsonl"}
        rows = {who: [json.loads(l) for l in open(p, encoding="utf-8")] for who, p in files.items()}
        variants = {v: {} for v in ("as scored", "word: forgiven", "without first-word prompts")}
        by_type = collections.defaultdict(lambda: [0, 0, 0])  # rule -> [n, base kept, adapter kept], native script
        colon = collections.Counter()
        for who, rs in rows.items():
            for v in variants:
                variants[v][who] = collections.defaultdict(dict)
            for r in rs:
                d = docs[(r["split"], r["key"])]
                text, loop = r["completion"].strip(), rep.repeats(r["completion"])
                again = scorer.score(utils, d, text)
                assert again["prompt_level_loose_acc"] == r["loose"], ("stored verdict not reproduced", who, r["split"], r["key"])
                has_first = FIRST in d["instruction_id_list"]
                ok = again["prompt_level_loose_acc"]
                variants["as scored"][who][r["split"]][r["key"]] = [loop, ok, ok and not loop]
                if has_first:
                    fixed = forgive_colon(text)
                    colon[who, r["split"].endswith("_roman")] += fixed != text
                    ok2 = scorer.score(utils, d, fixed)["prompt_level_loose_acc"] if fixed != text else ok
                else:
                    ok2 = ok
                    variants["without first-word prompts"][who][r["split"]][r["key"]] = [loop, ok, ok and not loop]
                variants["word: forgiven"][who][r["split"]][r["key"]] = [loop, ok2, ok2 and not loop]
                if not r["split"].endswith("_roman"):
                    for name, kept in zip(d["instruction_id_list"], again["inst_level_loose_acc"]):
                        t = by_type[name]; t[0] += who == "base"; t[1 + (who == "adapter")] += kept
        print(f"\n### {arm} decoding" + (" (repetition penalty 1.1 on both)" if arm == "penalty" else ""))
        print(f"\nAnswers changed by forgiving the colon (prompts with the first-word rule, native script): base {colon['base', False]}, adapter {colon['adapter', False]}.")
        print("\nRule kept, native script, instruction level:\n\n| rule | instructions | base | adapter | difference |\n|---|---|---|---|---|")
        for name, (n, kb, ka) in sorted(by_type.items(), key=lambda x: -x[1][0]):
            print(f"| {name} | {n} | {100 * kb / n:.1f} | {100 * ka / n:.1f} | {100 * (ka - kb) / n:+.1f} |")
        print("\nPrompts with every rule kept, base against adapter:\n\n| variant | group | base | adapter | difference |\n|---|---|---|---|---|")
        for v, d in variants.items():
            table = gt.table(d["base"], d["adapter"], np.random.default_rng(0))[0]
            for line in table:
                cells = [c.strip() for c in line.strip("|").split("|")]
                if cells[0] in ("native", "Roman") and cells[2] == "every rule kept":
                    print(f"| {v} | {cells[0]} | {cells[3]} | {cells[4]} | {cells[5]} |")
