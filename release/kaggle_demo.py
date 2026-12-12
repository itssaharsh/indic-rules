"""The rule survives translation: Qwen3.5-4B plus a 42 MB LoRA adapter keeps the rules more often in prompts translated
from English into 14 Indian languages: with a repetition penalty of 1.1 on both, 52.65% to 62.11% of IndicIFEval prompts
with every rule kept and no looping, +9.5 points (95% interval 7.4 to 11.6; +10.5 on the benchmark's own count). On
prompts written natively in those languages it does worse (-13.9 with the penalty, -7.9 without); use the base model there. For developers whose code reads a
small model's Indian-language answers.

Two real prompts and the stored answers, repetition penalty 1.1 (full numbers and method: the model card):
  Hindi (nvidia/IFEval-Hi): "...अपने जवाब को दोहरे उद्धरण चिह्नों में लिखे।" (write the answer inside double quotation marks)
    base:    हाँ, मुझे लगता है कि भारतीय संस्कृति की विविधता हमारे समाज को एक अदम्य ताकत और सहानुभूति से भर देती है। ...   no quotation marks
    adapter: "हाँ, मुझे लगता है कि भारतीय संस्कृति की विविधता हमारे समाज को मजबूत बनाती है। ... बन सकता है।"   rule kept
  Bengali (IndicIFEval 1508): a haiku about a lion with the keywords বনসমূহ and "ধাঁধা", no commas
    base:    গরম বন, / পাহাড়ের ধাঁধা, / চোখে পড়ে না সিংহ।   two commas, keyword missing
    adapter: বনসমূহে ঘুরে বেড়ায় / ধাঁধার মতো অদৃশ্য হয়ে যায় / চোখে পড়ে না শিকার   both rules kept

This notebook answers N prompts from each of the 14 Indian-language splits (56 by default) with the base model and with the
adapter (greedy, repetition penalty 1.1, at most 1,280 new tokens, thinking off) and prints the benchmark checker's verdicts and one answer pair.
A small sample, so expect noise. Tested with transformers 5.27.0, peft 0.22.0, torch 2.11.0 on a Tesla T4.
Attach the model `saharshtibrewala/qwen35-4b-indic-rules-lora` and turn on a GPU and internet.
"""
import contextlib, glob, io, os, subprocess, sys, urllib.request, zipfile

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.0", "peft==0.22.0", "accelerate", "datasets",
                "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1"], check=True)

import torch, transformers, peft
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3.5-4B"
ADAPTER = os.path.dirname(glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)[0])
SPLITS, N, BATCH = os.environ.get("SPLITS", "as bn gu hi kn ml mr ne or pa sa ta te ur").split(), int(os.environ.get("N", "4")), 8
print("VERSIONS", "transformers", transformers.__version__, "peft", peft.__version__, "torch", torch.__version__, "gpu", torch.cuda.get_device_name(0), flush=True)

with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip") as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall("/tmp/indicifeval_src")
sys.path.insert(0, glob.glob("/tmp/indicifeval_src/*/lm-evaluation-harness/custom_configs/indicifeval-trans")[0])
with contextlib.redirect_stdout(io.StringIO()):
    import utils
import langdetect
langdetect.DetectorFactory.seed = 0

docs = [{**d, "split": s} for i, s in enumerate(SPLITS)  # prompts i*N to i*N+N-1 for language i: no prompt appears twice
        for d in load_dataset("ai4bharat/IndicIFEval", "indicifeval-trans", split=s).select(range(i * N, i * N + N))]
tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map={"": 0})


def answer(model, prompts):
    out = []
    for i in range(0, len(prompts), BATCH):
        text = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts[i:i + BATCH]]
        ids = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=1280, do_sample=False, repetition_penalty=1.1)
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
print(f"RESULT all prompts={len(docs)} every_rule_kept base={sum(ok_base)} adapter={sum(ok_tuned)}", flush=True)
show = min((i for i in range(len(docs)) if ok_tuned[i] and not ok_base[i]), key=lambda i: len(base[i]) + len(tuned[i]), default=0)  # the shortest pair the adapter fixed, so it can be read
print("\nPROMPT\n" + prompts[show] + "\n\nBASE" + (" (kept every rule)" if ok_base[show] else " (broke a rule)") + "\n" + base[show][:1500]
      + "\n\nWITH ADAPTER" + (" (kept every rule)" if ok_tuned[show] else " (broke a rule)") + "\n" + tuned[show][:1500])
print("DEMO END", flush=True)
