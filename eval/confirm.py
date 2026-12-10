# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub", "numpy"]
# ///
"""Base against adapter on a set kept unscored until the final adapter was chosen, with 95% paired intervals.

Reads every <model>__<arm>.jsonl under FOLDER in REPO (written by baseline_indicifeval.py with CONFIG=FOLDER) and
compares each adapter arm `x+label` with the base arm `x` of the same model. Prompts are resampled within each
split, the same prompts for both arms; a group's value is the mean over its splits. No GPU needed.
    REPO=<generations dataset> FOLDER=ifeval-hi uv run eval/confirm.py
"""
import collections, glob, json, os
import numpy as np

REPO = os.environ["REPO"]
FOLDER = os.environ["FOLDER"]  # ifeval-hi or indicifeval-ground
B = 2000
METRICS = ("loose", "strict")
group = lambda split: "roman" if split.endswith("_roman") else "native"


def load(path):
    """split -> key -> [loose, strict]"""
    out = collections.defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        out[r["split"]][r["key"]] = [r[m] for m in METRICS]
    return out


def paired(base, arm, splits, rng):
    """Per metric: base, arm and arm minus base, each as 'point [low, high]', averaged over the splits."""
    both = [np.array([[base[s][k], arm[s][k]] for k in base[s] if k in arm[s]], float) for s in splits]  # prompts x (base, arm) x metric
    def stat(draw):
        m = np.mean([p[i].mean(axis=0) for p, i in zip(both, draw)], axis=0) * 100  # (base, arm) x metric
        return np.array([m[0], m[1], m[1] - m[0]])
    point = stat([np.arange(len(p)) for p in both])
    low, high = np.percentile([stat([rng.integers(0, len(p), len(p)) for p in both]) for _ in range(B)], [2.5, 97.5], axis=0)
    cells = lambda j: [f"{point[i, j]:.1f} [{low[i, j]:.1f}, {high[i, j]:.1f}]" for i in range(3)]
    return sum(len(p) for p in both), {m: cells(j) for j, m in enumerate(METRICS)}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    same = {"hi": {k: [k % 2, k % 3 == 0] for k in range(60)}}
    assert paired(same, same, ["hi"], rng)[1]["loose"][2] == "0.0 [0.0, 0.0]", "an arm against itself must differ by nothing"

    from huggingface_hub import snapshot_download
    folder = snapshot_download(REPO, repo_type="dataset", allow_patterns=f"{FOLDER}/*.jsonl")
    arms = {tuple(os.path.basename(p)[:-6].split("__")): load(p) for p in sorted(glob.glob(f"{folder}/{FOLDER}/*.jsonl"))}
    print(f"{FOLDER}: prompt-level accuracy, base against adapter on the same prompts, 95% intervals from {B} resamples:")
    print("| model | arm | group | splits | prompts | metric | base | adapter | difference |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (model, arm), rows in arms.items():
        base = arms.get((model, arm.split("+")[0]))
        if "+" not in arm or base is None:
            continue
        for g in ("native", "roman"):
            splits = [s for s in rows if s in base and group(s) == g]
            if not splits:
                continue
            n, cells = paired(base, rows, splits, rng)
            for m in METRICS:
                print(f"| {model} | {arm} | {g} | {len(splits)} | {n} | {m} | " + " | ".join(cells[m]) + " |", flush=True)
