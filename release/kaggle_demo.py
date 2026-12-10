"""Load the released adapter on Kaggle's free GPU and compare it with the base model on benchmark prompts.

Takes the first N prompts of two IndicIFEval splits (Hindi and Tamil by default), answers each with Qwen3.5-4B and
with Qwen3.5-4B plus the adapter (greedy, at most 1,280 new tokens, thinking off), and prints the benchmark
checker's verdicts and one answer pair. A small sample, so expect noise: the full numbers are in the model card.
Attach the model `saharshtibrewala/qwen35-4b-indic-rules-lora` and turn on a GPU and internet.
"""
import contextlib, glob, io, os, subprocess, sys, urllib.request, zipfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "accelerate", "datasets",
                "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1"], check=True)

import torch, transformers, peft
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3.5-4B"
ADAPTER = os.path.dirname(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)[0])
SPLITS, N, BATCH = os.environ.get("SPLITS", "hi ta").split(), int(os.environ.get("N", "24")), 8
print("VERSIONS", "transformers", transformers.__version__, "peft", peft.__version__, "torch", torch.__version__, "gpu", torch.cuda.get_device_name(0), flush=True)

with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip") as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall("/tmp/indicifeval_src")
sys.path.insert(0, glob.glob("/tmp/indicifeval_src/*/lm-evaluation-harness/custom_configs/indicifeval-trans")[0])
with contextlib.redirect_stdout(io.StringIO()):
    import utils
import langdetect
langdetect.DetectorFactory.seed = 0

docs = [{**d, "split": s} for s in SPLITS for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-trans", split=s).select(range(N))]
tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map={"": 0})


def answer(model, prompts):
    out = []
    for i in range(0, len(prompts), BATCH):
        text = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts[i:i + BATCH]]
        ids = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=1280, do_sample=False)
        out += [t.strip() for t in tok.batch_decode(gen[:, ids.input_ids.shape[1]:], skip_special_tokens=True)]
        print(f"  answered {len(out)} of {len(prompts)}", flush=True)
    return out


def passed(doc, text):
    with contextlib.redirect_stdout(io.StringIO()):
        return utils.process_results(doc, [text], doc["split"])["prompt_level_loose_acc"]


prompts = [d["prompt"] for d in docs]
print("BASE", flush=True)
base = answer(model, prompts)
print("WITH ADAPTER", flush=True)
tuned = answer(PeftModel.from_pretrained(model, ADAPTER), prompts)
ok_base, ok_tuned = [passed(d, t) for d, t in zip(docs, base)], [passed(d, t) for d, t in zip(docs, tuned)]
for s in SPLITS:
    idx = [i for i, d in enumerate(docs) if d["split"] == s]
    print(f"RESULT {s} prompts={len(idx)} every_rule_kept base={sum(ok_base[i] for i in idx)} adapter={sum(ok_tuned[i] for i in idx)}", flush=True)
show = next((i for i in range(len(docs)) if ok_tuned[i] and not ok_base[i]), 0)
print("\nPROMPT\n" + prompts[show] + "\n\nBASE" + (" (kept every rule)" if ok_base[show] else " (broke a rule)") + "\n" + base[show][:1500]
      + "\n\nWITH ADAPTER" + (" (kept every rule)" if ok_tuned[show] else " (broke a rule)") + "\n" + tuned[show][:1500])
print("DEMO END", flush=True)
