"""AutoScientist's Qwen3.5-2B adapter against the public Qwen3.5-2B (IndicIFEval, 29 splits, plain decoding, A10G, the
pinned scorer), with eval/repetition.py's loop test and paired resampling. Both arms were scored on one machine, 12 Dec.
    python3 extra/as2b_table.py <base jsonl> <adapter jsonl> > results/autoscientist-2b.md
"""
import importlib.util, os, sys
import numpy as np

os.environ.setdefault("REPO", "-"); os.environ.setdefault("ARM", "-")  # repetition.py reads these at import; unused here
spec = importlib.util.spec_from_file_location("rep", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "repetition.py"))
rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
b, a = rep.load(sys.argv[1]), rep.load(sys.argv[2])
assert sorted(b) == sorted(a) and len(a) == 29, sorted(a)
native = [s for s in a if rep.group(s) == "native"]
groups = {"en": ["en"], "native": native, "roman": [s for s in a if rep.group(s) == "roman"],
          "native, 8 trained": "bn gu hi ml pa ta te ur".split(), "native, 6 unseen": "as kn mr ne or sa".split()}
print("AutoScientist adapter (run b3915203-8ddb-4b45-a9aa-2192e447acf5: v3.2 rows, LoRA r 16, learning rate 1e-4, 3 epochs, "
      "win rate 0.6963) on the public Qwen/Qwen3.5-2B, plain decoding (greedy, at most 1,280 new tokens, thinking off), "
      "same prompts, 95% intervals from 2000 paired resamples.\n")
print("| group | splits | measure, % of prompts | Qwen3.5-2B | with the adapter | difference |\n|---|---|---|---|---|---|")
for g, splits in groups.items():
    for name, c in zip(("answer loops", "every rule kept", "every rule kept and the answer does not loop"),
                       rep.paired(b, a, splits, np.random.default_rng(0))):
        print(f"| {g} | {len(splits)} | {name} | {c[0]} | {c[1]} | {c[2]} |")
per = {s: 100 * (np.mean([v[1] for v in a[s].values()]) - np.mean([v[1] for v in b[s].values()])) for s in native}
print("\nNative script, every rule kept, adapter minus base by language: " + ", ".join(f"{s} {d:+.1f}" for s, d in sorted(per.items(), key=lambda x: x[1])))
