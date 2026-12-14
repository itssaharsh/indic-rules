"""indicifeval-ground (run once, 11-12 Dec, A10G): base against adapter, plain and penalty decoding.
Ground splits hold different prompts in each language (native and Roman of one language share them), so prompts are
resampled within each language, the same draw for its native and Roman split, and groups are the mean over languages.
    python3 eval/ground_table.py <dir with base jsonl> <dir with adapter jsonl> > results/ground.md
"""
import importlib.util, os, sys
import numpy as np

os.environ.setdefault("REPO", "-"); os.environ.setdefault("ARM", "-")  # repetition.py reads these at import; unused here
spec = importlib.util.spec_from_file_location("rep", os.path.join(os.path.dirname(__file__), "repetition.py"))
rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
TRAINED, UNSEEN = "bn gu hi ml pa ta te ur".split(), "as kn mr ne or sa".split()
LABEL = os.environ.get("OURS", "v4-plainlora")  # which adapter's files to read (the scorer uses LABEL for itself)
MEASURES = ("answer loops", "every rule kept", "every rule kept and the answer does not loop")


def table(b, a, rng, B=2000):
    langs = TRAINED + UNSEEN
    keys = {l: sorted(set(b[l]) & set(a[l]) & set(b[l + "_roman"]) & set(a[l + "_roman"])) for l in langs}
    arr = {s: np.array([[b[s][k], a[s][k]] for k in keys[s.split("_")[0]]], float) for s in b}  # prompt x (base, adapter) x measure
    groups = {"native": langs, "native, 8 trained": TRAINED, "native, 6 unseen": UNSEEN,
              "Roman": [l + "_roman" for l in langs], "Roman, 8 trained": [l + "_roman" for l in TRAINED], "Roman, 6 unseen": [l + "_roman" for l in UNSEEN]}
    def stat(draw):  # draw: lang -> prompt indices; returns group -> (base, adapter, diff) x measure
        per = {s: arr[s][draw[s.split("_")[0]]].mean(axis=0) * 100 for s in arr}
        return {g: np.array([np.mean([per[s][i] for s in ss], axis=0) for i in (0, 1)] + [np.mean([per[s][1] - per[s][0] for s in ss], axis=0)]) for g, ss in groups.items()}
    point = stat({l: np.arange(len(keys[l])) for l in langs})
    boots = [stat({l: rng.integers(0, len(keys[l]), len(keys[l])) for l in langs}) for _ in range(B)]
    rows = []
    for g in groups:
        lo, hi = np.percentile([bt[g] for bt in boots], [2.5, 97.5], axis=0)
        for j, name in enumerate(MEASURES):
            p = point[g]
            rows.append(f"| {g} | {len(groups[g])} | {name} | {p[0, j]:.1f} | {p[1, j]:.1f} | {p[2, j]:+.1f} [{lo[2, j]:+.1f}, {hi[2, j]:+.1f}] |")
    per_lang = {l: (arr[l][:, 1, 1] - arr[l][:, 0, 1]).mean() * 100 for l in langs}
    return rows, per_lang, keys


if __name__ == "__main__":
    same = {s: {k: [k % 5 == 0, k % 2, k % 2 and k % 5] for k in range(40)} for l in TRAINED + UNSEEN for s in (l, l + "_roman")}
    assert table(same, same, np.random.default_rng(0), B=50)[0][1].endswith("+0.0 [+0.0, +0.0] |"), "an arm against itself must differ by nothing"
    bdir, adir = sys.argv[1], sys.argv[2]
    print(f"indicifeval-ground, run once: Qwen3.5-4B against Qwen3.5-4B + {LABEL} (A10G, greedy, at most 1,280 new tokens, thinking off). "
          "Ground prompts differ by language, so groups are the mean over languages, and 95% intervals come from 2000 resamples of prompts within each language.")
    for arm in ("plain", "penalty"):
        b, a = rep.load(f"{bdir}/Qwen3.5-4B__{arm}.jsonl"), rep.load(f"{adir}/Qwen3.5-4B__{arm}+{LABEL}.jsonl")
        rows, per_lang, keys = table(b, a, np.random.default_rng(0))
        print(f"\n### {arm} decoding" + (" (repetition penalty 1.1 on both)" if arm == "penalty" else "") + f", {sum(map(len, keys.values()))} prompts per script\n")
        print("| group | languages | measure, % of prompts | base | adapter | difference |\n|---|---|---|---|---|---|")
        print("\n".join(rows))
        print("\nNative script, every rule kept, adapter minus base by language: " + ", ".join(f"{l} {d:+.1f}" for l, d in sorted(per_lang.items(), key=lambda x: x[1])))
