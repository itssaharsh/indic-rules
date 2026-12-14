"""Is the Qwen3.5-4B loss gap the library version, the code path or the precision? One arm per process, same token ids.

Public Qwen/Qwen3.5-4B on the 120 training rows of `as_loss.py`, answer tokens only, without and with the AutoScientist adapter
(run 3b2480e5). Each arm runs in its own environment, which `version_or_path.sh` builds: a transformers version, the
fast linear-attention code on or off, bfloat16 or float32. The first arm writes the token ids, every later arm reads them.
    python version_or_path.py <arm name> <expected version> <bfloat16|float32> <rows.jsonl> <adapter folder> <out folder>
"""
import importlib.util, json, logging, os, sys, time
import torch, transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer

arm, version, dtype, rows_file, adapter, out = sys.argv[1:7]
assert transformers.__version__ == version, transformers.__version__
notes = []
logging.getLogger("transformers").addHandler(type("H", (logging.Handler,), {"emit": lambda self, r: notes.append(r.getMessage())})())

ids_file = out + "/ids.json"
if not os.path.exists(ids_file):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    rows = [json.loads(l) for l in open(rows_file, encoding="utf-8")]
    json.dump([[r["lang"],
                tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids,
                tok(r["completion"].strip() + "<|im_end|>", add_special_tokens=False).input_ids] for r in rows], open(ids_file, "w"))
ids = json.load(open(ids_file))
longest = max(range(len(ids)), key=lambda i: len(ids[i][1]) + len(ids[i][2]))

model, info = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype=getattr(torch, dtype), device_map={"": 0}, output_loading_info=True)
model.eval()
lang_model = next(m for n, m in model.named_modules() if n.endswith("language_model"))
buffers = {k: (str(v.dtype), round(v.double().sum().item(), 5)) for k, v in model.named_buffers() if "visual" not in k}
weights = {k: (str(v.dtype), round(v.double().sum().item(), 2)) for k, v in model.state_dict().items() if ".layers.0." in k or ".layers.3." in k or "lm_head" in k or "embed_tokens" in k}


@torch.no_grad()
def losses(m):
    per = []
    for _, a, b in ids:
        logits = m(input_ids=torch.tensor([a + b], device="cuda")).logits[0, len(a) - 1:-1].float()
        per.append(round(torch.nn.functional.cross_entropy(logits, torch.tensor(b, device="cuda"), reduction="sum").item(), 3))
    return per


layers = {}
hooks = [l.register_forward_hook(lambda m, i, o, n=n: layers.__setitem__(n, (o[0] if isinstance(o, tuple) else o).detach().float().cpu())) for n, l in enumerate(lang_model.layers)]
with torch.no_grad():
    model(input_ids=torch.tensor([ids[longest][1] + ids[longest][2]], device="cuda"))
for h in hooks:
    h.remove()
torch.save(layers, f"{out}/{arm}.pt")

t = time.time()
res = {"arm": arm, "transformers": version, "dtype": dtype, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
       "fla": importlib.util.find_spec("fla") is not None, "use_kernels": getattr(model, "use_kernels", None), "attention": model.config._attn_implementation,
       "load": {k: sorted(map(str, v))[:4] for k, v in info.items() if v}, "buffers": buffers, "weights": weights, "base": losses(model), "seconds": round(time.time() - t)}
if dtype == "bfloat16":
    from peft import PeftModel
    res["adapter"] = losses(PeftModel.from_pretrained(model, adapter).eval())
res["notes"] = sorted({n[:260] for n in notes if any(w in n.lower() for w in ("fall", "fast path", "kernel"))})
json.dump(res, open(f"{out}/{arm}.json", "w"))
n = sum(len(b) for _, _, b in ids)
print("ARM", arm, "answer loss", round(sum(res["base"]) / n, 3), "with the AutoScientist adapter", round(sum(res["adapter"]) / n, 3) if "adapter" in res else "not run", "seconds", res["seconds"], flush=True)
