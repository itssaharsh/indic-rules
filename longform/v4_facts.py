"""The smaller numbers the card quotes for version 4: loops by length rule, rules kept one by one, rows by language.
    uv run --with datasets python longform/v4_facts.py <translated dir> <train-v4 jsonl>
"""
import collections, json, sys
from datasets import load_dataset
S=sys.argv[1].rstrip("/")+"/"; N="as bn gu hi kn ml mr ne or pa sa ta te ur".split()
L=lambda p:{(r["split"],str(r["key"])):r for r in map(json.loads,open(S+p)) if r["split"] in N}
def loops(t):
    w=t.split(); c=collections.Counter(tuple(w[i:i+8]) for i in range(len(w)-7)); return bool(c) and max(c.values())>=5
docs={(s,str(d["key"])):d for s in N for d in load_dataset("ai4bharat/IndicIFEval","indicifeval-trans",split=s)}
kw=lambda d:[k if isinstance(k,dict) else json.loads(k) for k in (d["kwargs"] if isinstance(d["kwargs"],list) else json.loads(d["kwargs"]))]
def length(d):
    out=set()
    for t,k in zip(d["instruction_id_list"],kw(d)):
        if t in("length_constraints:number_words","length_constraints:number_sentences"): out.add("at least" if (k or {}).get("relation")=="at least" else "less than")
    return "at least" if "at least" in out else "less than" if out else "none"
for arm in ("plain","penalty"):
    b,a=L(f"Qwen3.5-4B__{arm}.jsonl"),L(f"Qwen3.5-4B__{arm}+v4-plainlora.jsonl"); lb={k:loops(r["completion"]) for k,r in b.items()}; la={k:loops(r["completion"]) for k,r in a.items()}
    g=collections.defaultdict(list)
    for k in a: g[length(docs[k])].append(k)
    print(arm,{n:(len(ks),round(100*sum(lb[k] for k in ks)/len(ks),1),round(100*sum(la[k] for k in ks)/len(ks),1)) for n,ks in g.items()})
    o=[k for k in a if la[k] and not lb[k]]; print(" loops only with adapter",len(o),"cut",sum(bool(a[k].get("cut")) for k in o))
    r=collections.defaultdict(lambda:[0,0,0])
    for k in a:
        for t,x,y in zip(docs[k]["instruction_id_list"],b[k]["inst_loose"],a[k]["inst_loose"]): r[t][0]+=1; r[t][1]+=bool(x); r[t][2]+=bool(y)
    print(" ".join(f"{t.split(':')[1]} {100*x/n:.0f}->{100*y/n:.0f};" for t,(n,x,y) in sorted(r.items())))
rows=[json.loads(l) for l in open(sys.argv[2])]
c=collections.Counter(r["lang"] for r in rows); print("rows",len(rows),dict(c),"Indian %",100*(1-c["en"]/len(rows)),"looping",sum(loops(r["completion"]) for r in rows))
new=[r for r in rows if r["id"].startswith("L")]; W=lambda x:sum(len(r["completion"].split()) for r in x)/len(x); print("mean words new",W(new),"old",W([r for r in rows if not r["id"].startswith("L")]))
