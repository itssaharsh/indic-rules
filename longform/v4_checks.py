"""Two checks on version 4's natively written result: do its new training rows share text with the test prompts, and
which rules does the gain come from.
    uv run --with datasets python longform/v4_checks.py <dir with base, v32 ground jsonl> <dir with v4 ground jsonl> <train-v4 jsonl>
"""
import collections, json, re, sys
from datasets import load_dataset

NATIVE = "as bn gu hi kn ml mr ne or pa sa ta te ur".split()
N = 8  # words in a row


def words(t): return re.sub(r"[^\wऀ-෿؀-ۿ]+", " ", t.lower()).split()
def grams(t): w = words(t); return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


assert grams("a b c d e f g h i") == {"a b c d e f g h", "b c d e f g h i"} and not grams("a b c")

if __name__ == "__main__":
    old, new, train = sys.argv[1:4]
    docs = {(s, str(d["key"])): d for s in NATIVE + [f"{l}_roman" for l in NATIVE] for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-ground", split=s)}
    test = collections.Counter(g for d in docs.values() for g in grams(d["prompt"]))
    exact = {" ".join(words(d["prompt"])) for d in docs.values()}
    rows = [json.loads(l) for l in open(train)]
    print(f"Test prompts: {len(docs)}. Training rows: {len(rows)}, of them new in version 4: {sum(r['id'].startswith('L') for r in rows)}.\n")
    for name, part in (("new rows", [r for r in rows if r["id"].startswith("L")]), ("released rows", [r for r in rows if not r["id"].startswith("L")])):
        hit = [(r, g) for r in part for g in [grams(r["prompt"]) & test.keys()] if g]
        print(f"- {name}: {sum(' '.join(words(r['prompt'])) in exact for r in part)} prompts equal to a test prompt; {len(hit)} of {len(part)} share a run of {N} words with one")
        for g, n in collections.Counter(x for _, gs in hit for x in gs).most_common(8): print(f"    - {n} rows: {g}")
    for arm in ("plain", "penalty"):
        got = {}
        for who, path in (("base", f"{old}/Qwen3.5-4B__{arm}.jsonl"), ("v32", f"{old}/Qwen3.5-4B__{arm}+v32-plainlora.jsonl"), ("v4", f"{new}/Qwen3.5-4B__{arm}+v4-plainlora.jsonl")):
            got[who] = {(r["split"], str(r["key"])): r for r in map(json.loads, open(path)) if r["split"] in NATIVE}
        n, ok = collections.Counter(), collections.Counter()
        for k in got["base"]:
            types = docs[k]["instruction_id_list"]
            first = "first_word" if any("first_word" in t for t in types) else "other"
            n["P", first] += 1
            for t in types: n["I", t] += 1
            for who in got:
                ok["P", first, who] += bool(got[who][k]["loose"])
                for t, o in zip(types, got[who][k]["inst_loose"]): ok["I", t, who] += bool(o)
        print(f"\n### {arm} decoding, native script, % kept, pooled over the 14 languages\n\n| what | count | base | v32 | v4 | v4 minus base | v4 minus v32 |\n|---|---|---|---|---|---|---|")
        for key in sorted(n, key=lambda k: (k[0] != "P", -n[k])):
            b, o, v = (100 * ok[(*key, w)] / n[key] for w in ("base", "v32", "v4"))
            print(f"| {'prompts: ' if key[0] == 'P' else 'rule: '}{key[1]} | {n[key]} | {b:.1f} | {o:.1f} | {v:.1f} | {v - b:+.1f} | {v - o:+.1f} |")
