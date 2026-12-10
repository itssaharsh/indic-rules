# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "transformers==5.13.0", "peft", "accelerate", "huggingface_hub", "datasets", "pillow", "torchvision", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging"]
# ///
"""Score base and base+adapter on a few IndicIFEval splits with plain transformers generation (greedy, 1,280 new tokens, thinking off).
Run as committed for the transformers 5.13.0 rows; change the pin in the header to 5.27.0 for the other row.
The transformers version is whatever TF_VERSION pinned at launch; rows go to OUT_DIR in the outputs repo in the usual format."""
import collections, contextlib, glob, io, json, os, sys, urllib.request, zipfile
import torch, transformers
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
REPO, ADAPTER, LABEL = os.environ["REPO"], os.environ.get("ADAPTER", ""), os.environ.get("LABEL", "")
SPLITS = os.environ["SPLITS"].split(); BATCH = int(os.environ.get("BATCH", "32")); ARMS = os.environ.get("ARMS", "base adapter").split()
V = "tf" + transformers.__version__.replace(".", "-")
print("VERSION", transformers.__version__, flush=True)
with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip") as f:
    zipfile.ZipFile(io.BytesIO(f.read())).extractall("/tmp/src")
sys.path.insert(0, glob.glob("/tmp/src/*")[0] + "/lm-evaluation-harness/custom_configs/indicifeval-trans")
with contextlib.redirect_stdout(io.StringIO()):
    import utils
def score(doc, text):
    with contextlib.redirect_stdout(io.StringIO()):
        return utils.process_results(doc, [text], doc["split"])
from datasets import load_dataset
docs = [{**d, "split": s} for s in SPLITS for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-trans", split=s)]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B"); tok.padding_side = "left"
END = tok("<|im_end|>", add_special_tokens=False).input_ids[0]
prompts = [tok.apply_chat_template([{"role": "user", "content": d["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for d in docs]
order = sorted(range(len(docs)), key=lambda i: len(prompts[i]))
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
os.makedirs("/tmp/out", exist_ok=True)
for arm in ARMS:
    if arm == "adapter":
        model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()
    name = V if arm == "base" else f"{V}+{LABEL}"
    texts, cut = {}, 0
    for b in range(0, len(order), BATCH):
        idx = order[b:b + BATCH]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=1280, do_sample=False, eos_token_id=END, pad_token_id=tok.pad_token_id)
        for i, o in zip(idx, out[:, enc.input_ids.shape[1]:]):
            o = o.tolist(); cut += END not in o
            texts[i] = tok.decode(o[:o.index(END)] if END in o else o, skip_special_tokens=True).strip()
        if b % (BATCH * 10) == 0: print(f"PROGRESS {name} {b + len(idx)}/{len(order)}", flush=True)
    rows, by = [], collections.defaultdict(list)
    for i, d in enumerate(docs):
        r = score(d, texts[i]); by[d["split"]].append(r["prompt_level_loose_acc"])
        rows.append({"key": d["key"], "split": d["split"], "model": "Qwen/Qwen3.5-4B", "arm": name, "completion": texts[i], "loose": r["prompt_level_loose_acc"], "strict": r["prompt_level_strict_acc"], "inst_loose": r["inst_level_loose_acc"]})
    path = f"/tmp/out/Qwen3.5-4B__{name}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"{os.environ.get('OUT_DIR', 'engine-probe')}/{os.path.basename(path)}", repo_id=REPO, repo_type="dataset")
    print(f"RESULT {name} hit_token_limit={cut}/{len(docs)} " + " ".join(f"{s}={100 * sum(v) / len(v):.1f}" for s, v in by.items()), flush=True)
print("PROBE END", flush=True)
