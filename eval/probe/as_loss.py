# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "transformers", "peft", "accelerate", "huggingface_hub", "pillow", "torchvision"]
# ///
"""Does the adapter archive's config.json explain the loss gap? Base and base+adapter, public config vs archive config, answer-only and all-token loss."""
import json, os, torch, transformers
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
REPO, ADAPTER = os.environ["REPO"], os.environ["ADAPTER"]
print("VERSIONS transformers", transformers.__version__, flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
tok2 = AutoTokenizer.from_pretrained(ADAPTER)
rows = [json.loads(l) for l in open(hf_hub_download(REPO, "train/train-v3-500-1500-8lang-verified.jsonl", repo_type="dataset"), encoding="utf-8")]
rows = [r for r in rows[::37] if len(tok(r["prompt"] + r["completion"]).input_ids) < 900][:120]
text = tok.apply_chat_template([{"role": "user", "content": rows[0]["prompt"]}, {"role": "assistant", "content": rows[0]["completion"]}], tokenize=False)
print("TOKENIZER same ids:", tok(text).input_ids == tok2(text).input_ids, "| archive template same text:", tok2.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], tokenize=False) == tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}], tokenize=False), flush=True)

@torch.no_grad()
def loss(model):
    out = {}
    for name in ("answer only", "all tokens"):
        tot = n = 0
        for r in rows:
            a = tok(tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
            b = tok(r["completion"].strip() + "<|im_end|>", add_special_tokens=False).input_ids
            ids = torch.tensor([a + b], device="cuda")
            labels = torch.tensor([([-100] * len(a) if name == "answer only" else a) + b], device="cuda")
            k = len(b) if name == "answer only" else len(a) + len(b) - 1
            tot += model(input_ids=ids, labels=labels).loss.item() * k; n += k
        out[name] = round(tot / n, 3)
    return out

pub = AutoConfig.from_pretrained("Qwen/Qwen3.5-4B")
arc = AutoConfig.from_pretrained(ADAPTER)
print("ROTARY public:", getattr(pub.text_config, "partial_rotary_factor", "absent"), "| archive:", getattr(arc.text_config, "partial_rotary_factor", "absent"), flush=True)
d1, d2 = pub.text_config.to_dict(), arc.text_config.to_dict()
print("TEXT CONFIG differences as loaded:", {k: (d1.get(k), d2.get(k)) for k in sorted(set(d1) | set(d2)) if d1.get(k) != d2.get(k)}, flush=True)
for label, cfg in (("public config", pub), ("archive config", arc)):
    base = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", config=cfg, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
    print(f"LOSS {label} | base | {loss(base)}", flush=True)
    model = PeftModel.from_pretrained(base, ADAPTER).eval()
    print(f"LOSS {label} | base + adapter | {loss(model)}", flush=True)
    merged = model.merge_and_unload()
    print(f"LOSS {label} | merged | {loss(merged)}", flush=True)
    del base, model, merged; torch.cuda.empty_cache()
print("CONFIG END", flush=True)
