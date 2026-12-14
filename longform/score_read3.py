# /// script
# requires-python = ">=3.10"
# ///
"""Score blind reading sheet 3 against its key.   uv run longform/score_read3.py <filled.csv> <key.csv>"""
import csv, sys
from collections import Counter
from math import comb

read = lambda p: {r["n"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
sheet, key = read(sys.argv[1]), read(sys.argv[2])
assert sheet.keys() == key.keys() and len(sheet) == 20
for col in ("better_hindi (A/B/same)", "follows_instruction_better (A/B/same)"):
    c = Counter("same" if v.lower() == "same" else "adapter" if v == key[n]["adapter_is"] else "base"
                for n, v in ((n, r[col].strip()) for n, r in sheet.items()) if v in ("A", "B") or v.lower() == "same")
    assert sum(c.values()) == 20, f"unfilled or unknown value in {col}"
    n, k = c["adapter"] + c["base"], max(c["adapter"], c["base"])
    p = min(1, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2**n)
    print(f"{col}: adapter {c['adapter']}, base {c['base']}, same {c['same']}; two-sided sign test p={p:.2f}")
