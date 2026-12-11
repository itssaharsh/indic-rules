"""Full penalty arm (repetition penalty 1.1, A10G, 29 splits): loops, every rule kept, and the stricter count, base against
adapter, with eval/repetition.py's own loop test and paired resampling. Also trained and unseen languages.
    python3 eval/penalty_table.py <base penalty jsonl> <adapter penalty jsonl> > results/penalty.md
"""
import importlib.util, os, sys
import numpy as np

os.environ.setdefault("REPO", "-"); os.environ.setdefault("ARM", "-")  # repetition.py reads these at import; unused here
spec = importlib.util.spec_from_file_location("rep", os.path.join(os.path.dirname(__file__), "repetition.py"))
rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
b, a = rep.load(sys.argv[1]), rep.load(sys.argv[2])
groups = {"en": ["en"], "native": [s for s in a if rep.group(s) == "native"], "roman": [s for s in a if rep.group(s) == "roman"],
          "native, 8 trained": "bn gu hi ml pa ta te ur".split(), "native, 6 unseen": "as kn mr ne or sa".split()}
print("Repetition penalty 1.1 on base and adapter alike (A10G, greedy, 1,280 tokens, thinking off), same prompts, 95% intervals from 2000 paired resamples.")
print("| group | splits | measure, % of prompts | base | adapter | difference |\n|---|---|---|---|---|---|")
for g, splits in groups.items():
    for name, c in zip(("answer loops", "every rule kept", "every rule kept and the answer does not loop"),
                       rep.paired(b, a, splits, np.random.default_rng(0))):
        print(f"| {g} | {len(splits)} | {name} | {c[0]} | {c[1]} | {c[2]} |")
nat = groups["native"]
m = lambda d, i: 100 * np.mean([np.mean([v[i] for v in d[s].values()]) for s in nat])
print(f"\nUnrounded, native: stricter count base {m(b, 2):.2f}, adapter {m(a, 2):.2f}; every rule kept base {m(b, 1):.2f}, adapter {m(a, 1):.2f}.")
