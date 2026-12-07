#!/bin/bash
# Headroom probe: sample of the Language Confusion Benchmark on quantised (Q4_K_M) base models, CPU only.
# Results go to the serial console and /var/log/probe-results.txt; the instance stops itself.
shutdown -h +330
export DEBIAN_FRONTEND=noninteractive HOME=/root
{
  apt-get update -qq
  apt-get install -y -qq python3-venv python3-dev build-essential cmake git unzip
  python3 -m venv /opt/v
  /opt/v/bin/pip -q install "numpy==1.26.4" "fasttext==0.9.3" jieba fugashi unidic-lite huggingface_hub
  /opt/v/bin/pip -q install llama-cpp-python
  git clone -q --depth 1 https://github.com/for-ai/language-confusion.git /opt/lcb
  cd /opt/lcb && unzip -qo test_sets.zip
} > /var/log/probe-setup.log 2>&1

# Reprint results on any later boot, so they can be read again from the console.
mkdir -p /var/lib/cloud/scripts/per-boot
printf '#!/bin/bash\ncat /var/log/probe-results.txt > /dev/console 2>/dev/null\n' > /var/lib/cloud/scripts/per-boot/reprint.sh
chmod +x /var/lib/cloud/scripts/per-boot/reprint.sh

cat > /opt/lcb/probe.py <<'PY'
import csv, glob, os, random, re, time
from huggingface_hub import hf_hub_download, list_repo_files
from llama_cpp import Llama
import compute_metrics as cm

MODELS = [  # (label, GGUF repo, max new tokens, minutes allowed)
    ("llama-3.2-3b-instruct", "bartowski/Llama-3.2-3B-Instruct-GGUF", 100, 40),
    ("gemma-3-4b-it", "unsloth/gemma-3-4b-it-GGUF", 100, 45),
    ("qwen3.5-4b", "unsloth/Qwen3.5-4B-GGUF", 400, 70),
    ("mistral-7b-instruct-v0.2", "TheBloke/Mistral-7B-Instruct-v0.2-GGUF", 100, 60),
    ("qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", 400, 30),
]
PER_FILE = {"crosslingual": 3, "monolingual": 4}  # prompts sampled per (source, language) file


def sample():
    rows = []
    for task, k in PER_FILE.items():
        for path in sorted(glob.glob(f"test_sets/{task}/*/*.csv")):
            source, lang = path.split("/")[2], os.path.basename(path)[:-4]
            with open(path, encoding="utf-8") as f:
                items = list(csv.DictReader(f))
            random.Random(path).shuffle(items)
            rows += [{"task": task, "source": source, "language": lang, "prompt": x["prompt"]} for x in items[:k]]
    random.Random(0).shuffle(rows)  # so a time-boxed model still covers every file evenly
    return rows


def report(line):
    print(line, flush=True)
    with open("/var/log/probe-results.txt", "a") as f:
        f.write(line + "\n")


rows = sample()
report(f"PROBE sample={len(rows)} per_file={PER_FILE} decoding=T0.3,top_p0.75 quant=Q4_K_M")
for label, repo, max_new, minutes in MODELS:
    try:
        name = next(f for f in list_repo_files(repo) if re.search(r"Q4_K_M\.gguf$", f) and "mmproj" not in f)
        llm = Llama(hf_hub_download(repo, name), n_ctx=4096, n_threads=os.cpu_count(), seed=0, verbose=False)
        start, outs, think, unfinished, too_long = time.time(), [], 0, 0, 0
        for r in rows:
            if time.time() - start > minutes * 60:
                break
            try:
                text = llm.create_chat_completion(messages=[{"role": "user", "content": r["prompt"]}],
                                                  max_tokens=max_new, temperature=0.3, top_p=0.75, seed=0)["choices"][0]["message"]["content"] or ""
            except ValueError:  # prompt longer than the context window: skip the row, keep the model
                too_long += 1
                continue
            if "<think>" in text:
                think += 1
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
                if "<think>" in text:  # reasoning never closed inside the token budget: not scoreable
                    unfinished += 1
                    continue
            outs.append({**r, "completion": text.strip()})
        report(f"MODEL {label} file={name} done={len(outs)}/{len(rows)} think={think} unfinished={unfinished} too_long={too_long} min={(time.time()-start)/60:.0f}")
        for task in PER_FILE:
            sub = [o for o in outs if o["task"] == task]
            m = cm.compute_all_metrics(sub)
            langs = " ".join(f"{l}={v['lpr']*100:.0f}" for (s, l), v in sorted(m.items()) if s == "all" and l != "all")
            a = m[("all", "all")]
            report(f"RESULT {label} {task} n={len(sub)} LPR={a['lpr']*100:.1f} WPR={a.get('wpr', float('nan'))*100:.1f} | {langs}")
        for o in [o for o in outs if o["task"] == "crosslingual"][:3]:
            report(f"EXAMPLE {label} {o['language']} | {o['completion'][:110]!r}")
        del llm
    except Exception as e:  # one model failing must not lose the others
        report(f"MODEL {label} FAILED {type(e).__name__}: {str(e)[:200]}")
report("PROBE END")
PY

cd /opt/lcb && /opt/v/bin/python probe.py 2> /var/log/probe.err | tee /dev/console
tail -5 /var/log/probe-setup.log /var/log/probe.err > /dev/console 2>&1
shutdown -h now
