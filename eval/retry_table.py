"""Check and retry, from stored answers (added after the results, not a prediction): what a developer who runs the
checkers at serving time and asks once more on a failure gets, with the base model and with the adapter.

An answer passes when it keeps every rule and does not loop (the stricter count; a developer can run both checks).
One try = repetition penalty 1.1 (the card's headline setting). Two tries = a second answer with plain greedy decoding
when the first fails; with greedy decoding both answers are fixed, so this is "either stored answer passes".
    python3 eval/retry_table.py <translated dir> <ground dir> > results/retry.md
Each dir holds Qwen3.5-4B__{plain,penalty}.jsonl and Qwen3.5-4B__{plain,penalty}+<OURS>.jsonl (OURS: v4-plainlora unless set).
"""
import importlib.util, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
def module(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(here, f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
os.environ.setdefault("REPO", "-"); os.environ.setdefault("ARM", "-")
rep, gt = module("repetition"), module("ground_table")


def tries(folder, who):
    """split -> key -> [one try passes, two tries pass, one try passes] in the [loop, kept, stricter] slots paired() reads."""
    suffix = "" if who == "base" else f"+{gt.LABEL}"
    pen, plain = (rep.load(f"{folder}/Qwen3.5-4B__{a}{suffix}.jsonl") for a in ("penalty", "plain"))
    return {s: {k: [pen[s][k][2], pen[s][k][2] or plain[s][k][2], pen[s][k][2]] for k in pen[s] if k in plain.get(s, {})} for s in pen}


if __name__ == "__main__":
    trans, ground = sys.argv[1], sys.argv[2]
    print("Check and retry, added after the results (not a prediction). Pass = every rule kept and the answer does not loop. "
          "One try: repetition penalty 1.1. Two tries: plain greedy decoding again when the first answer fails. Native script, 14 languages. "
          "95% intervals: translated, prompts resampled once across languages (eval/repetition.py); natively written, within each language (eval/ground_table.py).")
    print("\n| test | base, one try | base, two tries | adapter, one try | adapter, two tries | adapter minus base, two tries |\n|---|---|---|---|---|---|")
    b, a = tries(trans, "base"), tries(trans, "adapter")
    nat = [s for s in a if rep.group(s) == "native"]
    one, two = rep.paired(b, a, nat, np.random.default_rng(0))[:2]  # slot 0: one try, slot 1: two tries
    print(f"| IndicIFEval, translated | {one[0]} | {two[0]} | {one[1]} | {two[1]} | {two[2] if two[2].startswith('-') else '+' + two[2]} |")
    b, a = tries(ground, "base"), tries(ground, "adapter")
    rows = gt.table(b, a, np.random.default_rng(0))[0]
    cell = {(c[0], c[2]): c for c in ([x.strip() for x in r.strip("|").split("|")] for r in rows)}
    o, t = cell["native", gt.MEASURES[0]], cell["native", gt.MEASURES[1]]
    print(f"| IndicIFEval-ground, written natively | {o[3]} | {t[3]} | {o[4]} | {t[4]} | {t[5]} |")
