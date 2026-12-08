# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["transformers", "huggingface_hub", "numpy"]
# ///
"""How many stored answers ran into the benchmark's 1,280-token limit, and what happened to them?

Reads the generation files written by baseline_indicifeval.py, counts tokens with the model's own tokenizer, and
prints per arm and group of splits: the share of answers cut at the limit, the share of those that repeat
themselves, and the pass rate of cut and finished answers. No GPU needed.
Files written since 8 Dec carry the engine's own `cut` flag and that is used. Older files are re-tokenised from the
stored, stripped text, which undercounts when an answer ends in whitespace or special tokens (for two AutoScientist
adapters the engine counted four times as many cut answers); those arms are marked "~".
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e REPO=<generations dataset> eval/token_limit.py
"""
import collections, glob, json, os

REPO = os.environ["REPO"]
MODEL = os.environ.get("MODEL", "Qwen3.5-4B")  # arms of this model; its tokenizer counts
LIMIT = 1280  # max new tokens in every reported run; a stored answer was stripped, so allow a few tokens of slack
SLACK = 8
GROUPS = ("en", "native", "roman")
group = lambda split: "en" if split == "en" else "roman" if split.endswith("_roman") else "native"


def repeats(text, n=8, times=5):
    """True if some run of n words occurs at least `times` times: the answer is going round in a loop."""
    words = text.split()
    counts = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    return bool(counts) and max(counts.values()) >= times


if __name__ == "__main__":
    assert repeats("a b c d e f g h " * 5) and not repeats("a b c d e f g h " * 4) and not repeats("one two three")
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f"Qwen/{MODEL}")
    folder = snapshot_download(REPO, repo_type="dataset", allow_patterns=f"indicifeval-baselines/{MODEL}__*.jsonl")
    print(f"Answers cut at the {LIMIT}-token limit, {MODEL}. Cells are en / native / roman.")
    print("| arm | cut, % of answers | of the cut: repeating, % | pass rate of cut answers, % | pass rate of finished answers, % |")
    print("|---|---|---|---|---|")
    for path in sorted(glob.glob(f"{folder}/indicifeval-baselines/*.jsonl")):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        arm = os.path.basename(path)[:-6].split("__")[1]
        if arm.split("+")[0] in ("think", "long"):  # other limits
            continue
        exact = all("cut" in r for r in rows)
        cuts = [r["cut"] for r in rows] if exact else [len(x) >= LIMIT - SLACK for x in tok([r["completion"] for r in rows], add_special_tokens=False).input_ids]
        arm = arm if exact else "~" + arm
        s = {g: collections.Counter() for g in GROUPS}
        for r, cut in zip(rows, cuts):
            c = s[group(r["split"])]
            c["n"] += 1; c["cut"] += cut
            c["loop"] += cut and repeats(r["completion"])
            c["cut_pass" if cut else "done_pass"] += r["loose"]
        pct = lambda a, b: f"{100 * a / b:.0f}" if b else "-"
        cell = lambda f: " / ".join(f(s[g]) for g in GROUPS)
        print(f"| {arm} | {cell(lambda c: pct(c['cut'], c['n']))} | {cell(lambda c: pct(c['loop'], c['cut']))} | "
              f"{cell(lambda c: pct(c['cut_pass'], c['cut']))} | {cell(lambda c: pct(c['done_pass'], c['n'] - c['cut']))} |", flush=True)
    print("LIMIT END", flush=True)
