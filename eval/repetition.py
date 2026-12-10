# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub", "numpy"]
# ///
"""Does the adapter keep more rules by writing answers that go round in a loop?

A checker tests the rules, not whether the answer is worth reading. This reads the stored answers of the base arm and
one adapter arm, marks an answer as looping when some run of 8 words occurs at least 5 times (the test token_limit.py
uses), and prints, per group of splits: the share of looping answers, and the share of prompts with every rule kept by
an answer that does not loop, with a 95% paired interval for the difference (prompts resampled as in table.py). No GPU needed.
    REPO=<generations dataset> ARM=plain+v32-plainlora uv run eval/repetition.py
"""
import collections, json, os
import numpy as np

REPO = os.environ["REPO"]
MODEL, ARM = os.environ.get("MODEL", "Qwen3.5-4B"), os.environ["ARM"]
B = 2000
group = lambda split: "en" if split == "en" else "roman" if split.endswith("_roman") else "native"


def repeats(text, n=8, times=5):
    """True if some run of n words occurs at least `times` times: the answer is going round in a loop."""
    words = text.split()
    counts = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return bool(counts) and max(counts.values()) >= times


def load(path):
    """split -> key -> [loops, every rule kept, every rule kept by an answer that does not loop]"""
    out = collections.defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        loop = repeats(r["completion"])
        out[r["split"]][r["key"]] = [loop, r["loose"], r["loose"] and not loop]
    return out


def paired(base, arm, splits, rng):
    """(base, arm, arm minus base) x measure as 'point [low, high]'. The splits hold the same prompts in different
    languages, so prompts are resampled once and the same draw is used in every split, as in table.py."""
    keys = sorted(set.intersection(*(set(base[s]) & set(arm[s]) for s in splits)))
    both = np.array([[[base[s][k], arm[s][k]] for k in keys] for s in splits], float)  # split x prompt x (base, arm) x measure
    def stat(i):
        m = both[:, i].mean(axis=(0, 1)) * 100
        return np.array([m[0], m[1], m[1] - m[0]])
    point = stat(np.arange(len(keys)))
    low, high = np.percentile([stat(rng.integers(0, len(keys), len(keys))) for _ in range(B)], [2.5, 97.5], axis=0)
    return [[f"{point[i, j]:.1f}" + (f" [{low[i, j]:.1f}, {high[i, j]:.1f}]" if i == 2 else "") for i in range(3)] for j in range(3)]


if __name__ == "__main__":
    assert repeats("a b c d e f g h " * 5) and not repeats("a b c d e f g h " * 4) and not repeats("one two three")
    same = {"hi": {k: [k % 5 == 0, k % 2, k % 2 and k % 5] for k in range(60)}}
    assert paired(same, same, ["hi"], np.random.default_rng(0))[2][2] == "0.0 [0.0, 0.0]", "an arm against itself must differ by nothing"

    from huggingface_hub import hf_hub_download
    base, arm = (load(hf_hub_download(REPO, f"indicifeval-baselines/{MODEL}__{a}.jsonl", repo_type="dataset")) for a in (ARM.split("+")[0], ARM))
    print(f"Looping answers and rules kept without looping, {MODEL}: base `{ARM.split('+')[0]}` against `{ARM}`, same prompts, 95% intervals from {B} resamples.")
    print("| group | splits | measure, % of prompts | base | adapter | difference |")
    print("|---|---|---|---|---|---|")
    for g in ("en", "native", "roman"):
        splits = [s for s in arm if s in base and group(s) == g]
        cells = paired(base, arm, splits, np.random.default_rng(0))
        for name, c in zip(("answer loops", "every rule kept", "every rule kept and the answer does not loop"), cells):
            if name == "every rule kept":  # that row is table.py's; it is computed here only as a check against it
                continue
            print(f"| {g} | {len(splits)} | {name} | {c[0]} | {c[1]} | {c[2]} |", flush=True)
    print("REPETITION END", flush=True)
