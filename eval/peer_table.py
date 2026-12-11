"""Other open models of the same size on the same scorer (A10G, greedy, 1,280 tokens, thinking off), against the adapter
under the same decoding, same prompts, with eval/repetition.py's loop test and paired resampling.
    python3 eval/peer_table.py <adapter plain jsonl> <adapter penalty jsonl> <peer jsonl>... > results/peers.md
A peer file's name ends in __plain.jsonl or __penalty.jsonl; it is compared with the adapter file of the same decoding.
"""
import importlib.util, os, sys
import numpy as np

os.environ.setdefault("REPO", "-"); os.environ.setdefault("ARM", "-")  # repetition.py reads these at import; unused here
spec = importlib.util.spec_from_file_location("rep", os.path.join(os.path.dirname(__file__), "repetition.py"))
rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)
ours = {"plain": rep.load(sys.argv[1]), "penalty": rep.load(sys.argv[2])}
print("Same scorer, prompts and settings for every model (A10G, greedy, at most 1,280 new tokens, thinking off). "
      "Native = the 14 native-script splits. Stricter = every rule kept and the answer does not loop. "
      "Last column: our adapter minus this model, with a 95% interval from 2000 paired resamples.")
print("| model | decoding | native, every rule kept | native, stricter | English, every rule kept | adapter minus model, native stricter |")
print("|---|---|---|---|---|---|")
for path in sys.argv[3:]:
    name, arm = os.path.basename(path)[:-len(".jsonl")].rsplit("__", 1)
    peer, a = rep.load(path), ours[arm]
    nat = [s for s in peer if rep.group(s) == "native"]
    assert len(nat) == 14 and "en" in peer, (path, sorted(peer))
    rng = np.random.default_rng(0)
    n, e = rep.paired(peer, a, nat, rng), rep.paired(peer, a, ["en"], rng)  # [measure][peer, adapter, diff]
    d = n[2][2]
    print(f"| {name} | {arm} | {n[1][0]} | {n[2][0]} | {e[1][0]} | {d if d.startswith('-') else '+' + d} |")
for arm, a in ours.items():
    nat = [s for s in a if rep.group(s) == "native"]
    m = lambda i, splits: f"{100 * np.mean([np.mean([v[i] for v in a[s].values()]) for s in splits]):.1f}"
    print(f"| Qwen3.5-4B + this adapter | {arm} | {m(1, nat)} | {m(2, nat)} | {m(1, ['en'])} | |")
