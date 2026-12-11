"""Repetition penalty 1.1 against plain decoding: loops and the stricter count (every rule kept and no loop).

Inputs are answer files as the scorer writes them. Penalty arms ran on a Kaggle T4 (float16): IndicIFEval en hi ta mr kn,
and IFEval-Hi with a plain arm on the same T4. The plain IndicIFEval arms are the stored A10G runs. Base and adapter are
always compared on the same hardware. Intervals: 2,000 resamples of the answers, seed 0.
    python3 eval/penalty_subset.py <stored-indicifeval-dir> <kaggle-penalty-dir> <kaggle-ifeval-hi-dir> > results/penalty-subset.md
"""
import collections, json, random, sys


def loops(t):  # same test as eval/repetition.py: some run of 8 words occurs 5 times or more
    w = t.split()
    c = collections.Counter(tuple(w[i:i + 8]) for i in range(len(w) - 7))
    return bool(c) and max(c.values()) >= 5


def load(path):
    out = {}
    for r in map(json.loads, open(path, encoding="utf-8")):
        out[(r["split"], r["key"])] = (bool(r["loose"]), loops(r["completion"]))
    return out


def row(name, b, a, splits):
    ks = [k for k in a if k[0] in splits and k in b]
    pct = lambda d, i: 100 * sum(d[k][i] for k in ks) / len(ks)
    st = lambda d, k: d[k][0] and not d[k][1]
    sb, sa = (100 * sum(st(d, k) for k in ks) / len(ks) for d in (b, a))
    rnd, diffs = random.Random(0), []
    for _ in range(2000):
        s = [rnd.choice(ks) for _ in ks]
        diffs.append(100 * sum(st(a, k) - st(b, k) for k in s) / len(s))
    diffs.sort()
    print(f"| {name} | {len(ks)} | {pct(b, 1):.1f} | {pct(a, 1):.1f} | {pct(b, 0):.1f} to {pct(a, 0):.1f} ({pct(a, 0) - pct(b, 0):+.1f}) "
          f"| {sb:.1f} to {sa:.1f} ({sa - sb:+.1f} [{diffs[50]:.1f}, {diffs[1949]:.1f}]) |")


stored, pen, hi = sys.argv[1:4]
B, A = load(f"{stored}/Qwen3.5-4B__plain.jsonl"), load(f"{stored}/Qwen3.5-4B__plain+v32-plainlora.jsonl")
P, PA = load(f"{pen}/Qwen3.5-4B__penalty.jsonl"), load(f"{pen}/Qwen3.5-4B__penalty+v32-plainlora.jsonl")
print("Repetition penalty 1.1 against plain decoding, Qwen3.5-4B base against base + adapter. Loop = a run of 8 words 5 times or more.")
print("Stricter count = every rule kept and the answer does not loop. Plain IndicIFEval rows: stored A10G runs; penalty and IFEval-Hi rows: Kaggle T4, float16.\n")
print("| arm | answers | base loops % | adapter loops % | every rule kept (benchmark count) | stricter count, difference [95%] |")
print("|---|---|---|---|---|---|")
for grp, sp in (("native hi ta mr kn", {"hi", "ta", "mr", "kn"}), ("English", {"en"})):
    row(f"plain, {grp}", B, A, sp)
    row(f"penalty 1.1, {grp}", P, PA, sp)
for arm in ("plain", "penalty"):
    row(f"{arm}, IFEval-Hi (T4)", load(f"{hi}/Qwen3.5-4B__{arm}.jsonl"), load(f"{hi}/Qwen3.5-4B__{arm}+v32-plainlora.jsonl"), {"hi"})
