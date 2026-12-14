"""Reads the arms written by version_or_path.py and prints the tables of results/autoscientist-version.md."""
import glob, json, os, sys

out = sys.argv[1]
ids = json.load(open(out + "/ids.json"))
size = [len(b) for _, _, b in ids]
arms = sorted((json.load(open(p)) for p in glob.glob(out + "/*.json") if not p.endswith("ids.json")), key=lambda r: r["arm"])
english = [i for i, (lang, _, _) in enumerate(ids) if lang == "en"]
indian = [i for i in range(len(ids)) if i not in english]
mean = lambda per, pick: f"{sum(per[i] for i in pick) / sum(size[i] for i in pick):.3f}" if per else "not run"
print("| arm | transformers | precision | flash-linear-attention installed | hub kernels | answer loss, all 120 | 14 rows in English | 106 in Indian languages | with the AutoScientist adapter |\n|---|---|---|---|---|---|---|---|---|")
for r in arms:
    print(f"| {r['arm']} | {r['transformers']} | {r['dtype']} | {'yes' if r['fla'] else 'no'} | {r['use_kernels']} | {mean(r['base'], range(len(ids)))} | {mean(r['base'], english)} | {mean(r['base'], indian)} | {mean(r.get('adapter'), range(len(ids)))} |")
print()
for r in arms:
    print("NOTES", r["arm"], "torch", r["torch"], "| attention", r["attention"], "| load", r["load"], "|", r["notes"])
first = arms[0]
for r in arms[1:]:
    if r["dtype"] == first["dtype"]:
        for part in ("buffers", "weights"):
            diff = {k: (first[part].get(k), r[part].get(k)) for k in set(first[part]) | set(r[part]) if first[part].get(k) != r[part].get(k)}
            print("DIFFERENT", part, first["arm"], "against", r["arm"], dict(list(diff.items())[:4]), len(diff))
try:
    import torch
except ImportError:
    sys.exit()
if not os.path.exists(f"{out}/{first['arm']}.pt"):
    sys.exit()
hidden = {r["arm"]: torch.load(f"{out}/{r['arm']}.pt") for r in arms}
reference = next(r["arm"] for r in arms if r["dtype"] == "float32" and r["transformers"] == "5.27.0")
print(f"\nrelative difference of each layer's output from {reference}, longest row")
for a, layers in hidden.items():
    print(a, " ".join(f"{((layers[k] - hidden[reference][k]).norm() / hidden[reference][k].norm()).item():.3f}" for k in sorted(layers)))
