"""Adapter version 4 against the base and against the current adapter (v32-plainlora), and the three keep-or-drop checks
written in HYPOTHESES.md on 13 Dec before any version 4 row existed. Natively written test: eval/ground_table.py's
resampling (prompts within each language). Translated test: eval/repetition.py's loop test and paired resampling.
    python3 longform/v4_tables.py <ground dir: base, v32> <ground dir: v4> <translated dir: base, v32 penalty> <translated dir: v4> [label]
"""
import importlib.util, os, re, sys
import numpy as np

os.environ.setdefault("REPO", "-"); os.environ.setdefault("ARM", "-")  # repetition.py reads these at import; unused here
spec = importlib.util.spec_from_file_location("gt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "ground_table.py"))
gt = importlib.util.module_from_spec(spec); spec.loader.exec_module(gt)
rep = gt.rep
MEASURES = gt.MEASURES
gdir, g4, tdir, t4 = sys.argv[1:5]
V4 = sys.argv[5] if len(sys.argv) > 5 else "v4-plainlora"
ROW = re.compile(r"^\| (.+?) \| \d+ \| (.+?) \| ([\d.]+) \| ([\d.]+) \| ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \|$")

print(f"Adapter {V4} (same recipe as v32-plainlora, 33,066 rows plus the long-form rows) on Qwen3.5-4B. A10G, greedy, at most 1,280 new tokens, thinking off.")
checks = {}
print("\n## Natively written prompts (indicifeval-ground)")
for arm in ("plain", "penalty"):
    new = rep.load(f"{g4}/Qwen3.5-4B__{arm}+{V4}.jsonl")
    for who, path in (("base", f"{gdir}/Qwen3.5-4B__{arm}.jsonl"), ("v32-plainlora", f"{gdir}/Qwen3.5-4B__{arm}+v32-plainlora.jsonl")):
        rows, per_lang, keys = gt.table(rep.load(path), new, np.random.default_rng(0))
        print(f"\n### {arm} decoding, {V4} against {who}, {sum(map(len, keys.values()))} prompts per script\n")
        print(f"| group | languages | measure, % of prompts | {who} | {V4} | difference |\n|---|---|---|---|---|---|")
        print("\n".join(rows))
        print(f"\nNative script, every rule kept, {V4} minus {who} by language: " + ", ".join(f"{l} {d:+.1f}" for l, d in sorted(per_lang.items(), key=lambda x: x[1])))
        for r in rows:
            g, measure, *nums = ROW.match(r).groups()
            checks[(arm, who, g, measure)] = tuple(map(float, nums))  # (who, v4, diff, lo, hi)

print("\n## Prompts translated from English (IndicIFEval, 29 splits), repetition penalty 1.1 on both")
new = rep.load(f"{t4}/Qwen3.5-4B__penalty+{V4}.jsonl")
native = [s for s in new if rep.group(s) == "native"]
groups = {"en": ["en"], "native": native, "roman": [s for s in new if rep.group(s) == "roman"],
          "native, 8 trained": gt.TRAINED, "native, 6 unseen": gt.UNSEEN}
mean = lambda d, splits, i: 100 * np.mean([np.mean([v[i] for v in d[s].values()]) for s in splits])
for who, path in (("base", f"{tdir}/Qwen3.5-4B__penalty.jsonl"), ("v32-plainlora", f"{tdir}/Qwen3.5-4B__penalty+v32-plainlora.jsonl")):
    old = rep.load(path)
    print(f"\n| group | splits | measure, % of prompts | {who} | {V4} | difference |\n|---|---|---|---|---|---|")
    for g, splits in groups.items():
        for name, c in zip(MEASURES, rep.paired(old, new, splits, np.random.default_rng(0))):
            print(f"| {g} | {len(splits)} | {name} | {c[0]} | {c[1]} | {c[2]} |")
    checks[("translated", who)] = {"stricter native": (mean(old, native, 2), mean(new, native, 2)), "en kept": (mean(old, ["en"], 1), mean(new, ["en"], 1))}

r1 = checks[("plain", "v32-plainlora", "native", "every rule kept")]
s32, s4 = checks[("translated", "v32-plainlora")]["stricter native"]
e32, e4 = checks[("translated", "v32-plainlora")]["en kept"]
rules = [(f"1. natively written, plain, native, every rule kept: {V4} minus v32-plainlora {r1[2]:+.1f} [{r1[3]:+.1f}, {r1[4]:+.1f}], interval above zero", r1[3] > 0),
         (f"2. translated, penalty, native, stricter count: {V4} {s4:.2f} against v32-plainlora {s32:.2f}, at most 2.0 below", s4 >= s32 - 2.0),
         (f"3. translated, penalty, English, every rule kept: {V4} {e4:.2f} against v32-plainlora {e32:.2f}, at most 2.0 below", e4 >= e32 - 2.0)]
print("\n## Keep-or-drop checks (HYPOTHESES.md, 13 Dec)\n")
print("\n".join(f"- {text}: **{'met' if ok else 'NOT met'}**" for text, ok in rules))
print(f"\n{V4} {'REPLACES' if all(ok for _, ok in rules) else 'does NOT replace'} v32-plainlora.")
