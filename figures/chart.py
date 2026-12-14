# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""Draw figures/per-language.png from the output of eval/table.py: base against adapter, one row per language.
    uv run figures/chart.py results/translated-splits.md plain+v32-plainlora
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = dict(en="English", bn="Bengali", gu="Gujarati", hi="Hindi", ml="Malayalam", pa="Punjabi", ta="Tamil", te="Telugu",
             ur="Urdu", **{"as": "Assamese"}, kn="Kannada", mr="Marathi", ne="Nepali", sa="Sanskrit", **{"or": "Odia"})
TRAINED = "bn gu hi ml pa ta te ur".split()
UNSEEN = "as kn mr ne or sa".split()
BASE, ADAPTER, INK, MUTED = "#9cc3f0", "#1a5fb4", "#191919", "#666666"


def per_split(path, model, arm):
    """split -> pass rate, from the 'Per split' table."""
    lines = open(path, encoding="utf-8").read().split("Per split, prompt-level loose accuracy:")[1].split("\n\n")[0].splitlines()
    cells = lambda line: [c.strip() for c in line.strip().strip("|").split("|")]
    head = cells(lines[1])
    row = next(cells(l) for l in lines[3:] if cells(l)[:2] == [model, arm])
    exact = lambda v: round(float(v) * 4.9) / 4.9  # the table is rounded; every split has 490 prompts, so this gives back the exact rate
    return {s: exact(v) for s, v in zip(head[2:], row[2:]) if v != "-"}


if __name__ == "__main__":
    path, arm = sys.argv[1], sys.argv[2]
    base, new = per_split(path, "Qwen3.5-4B", "plain"), per_split(path, "Qwen3.5-4B", arm)
    by_gain = lambda langs: sorted(langs, key=lambda l: new[l] - base[l], reverse=True)
    rows = ["en", None] + by_gain(TRAINED) + [None] + by_gain(UNSEEN)  # None: a gap between groups
    fig, ax = plt.subplots(figsize=(8, 6.4), dpi=200)
    y = len(rows)
    ticks = []
    for l in rows:
        y -= 1
        if l is None:
            continue
        ax.plot([base[l], new[l]], [y, y], color=ADAPTER if new[l] >= base[l] else MUTED, lw=2, zorder=2, solid_capstyle="round")
        ax.scatter([base[l]], [y], s=70, color=BASE, edgecolor="white", lw=1.5, zorder=3)
        ax.scatter([new[l]], [y], s=70, color=ADAPTER, edgecolor="white", lw=1.5, zorder=4)
        ax.text(max(base[l], new[l]) + 1.6, y, f"{new[l] - base[l]:+.1f}", va="center", fontsize=9, color=INK)
        ticks.append((y, NAMES[l]))
    top = len(rows) - 1
    first = by_gain(TRAINED)[0]  # the widest gap: room to name the two dots
    ax.text(base[first], top - 2 + 0.45, "base", ha="center", fontsize=9, color=MUTED)
    ax.text(new[first], top - 2 + 0.45, "with adapter", ha="center", fontsize=9, color=INK)
    ax.text(101, top - 2 - 0.0, "8 languages in\nthe training set", va="top", fontsize=8.5, color=MUTED)
    ax.text(101, top - 3 - len(TRAINED), "6 languages never\nin the training set", va="top", fontsize=8.5, color=MUTED)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=10, color=INK)
    ax.set_xlim(30, 100)
    ax.set_ylim(-0.7, top + 1.1)
    ax.set_xlabel("prompts where every rule was kept, % (490 prompts per language)", fontsize=9.5, color=MUTED)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
    ax.tick_params(axis="both", length=0, labelcolor=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("Qwen3.5-4B on IndicIFEval (translated prompts), before and after the adapter", x=0.02, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, 0, 0.86, 0.97))
    fig.savefig("figures/per-language.png", facecolor="white")
    print("wrote figures/per-language.png")
