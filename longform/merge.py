"""Version 4 training file: the released adapter's 33,066 rows, then the version 4 rows the checker kept, same columns.
    python3 longform/merge.py <train-v3-2-full-verified.jsonl> <verified v4 rows.jsonl> > train-v4-full-verified.jsonl
"""
import collections, json, sys

old = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
new = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]
assert len(old) == 33066 and all(sorted(r) == ["completion", "id", "lang", "prompt"] for r in old)
kept = [{"completion": r["enhanced_completion"], "id": r["id"], "lang": r["lang"], "prompt": r["prompt"]} for r in new if r["pass"]]
assert kept and all(r["id"].startswith("L") and r["completion"].strip() for r in kept)
sys.stdout.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in old + kept)
print(f"MERGED old={len(old)} new={len(kept)} of {len(new)} by_lang={dict(collections.Counter(r['lang'] for r in kept))}", file=sys.stderr)
