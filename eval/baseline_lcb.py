# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["vllm", "jieba", "fugashi", "unidic-lite", "huggingface_hub"]
# ///
"""Baselines on the Language Confusion Benchmark (Marchisio et al., EMNLP 2024) at full precision.

Three arms per model: the plain prompt, one system-prompt line, and the benchmark's own 5-shot examples.
Decoding follows the paper: at most 100 new tokens, temperature 0.3, top_p 0.75.
Scores come from the benchmark's own compute_metrics.py. Run on a GPU:
    hf jobs uv run --flavor a10g-small eval/baseline_lcb.py Qwen/Qwen3.5-2B Qwen/Qwen3.5-4B
"""
import csv, glob, io, json, os, subprocess, sys, urllib.request, zipfile

REPO_ZIP = "https://github.com/for-ai/language-confusion/archive/refs/heads/main.zip"
WORK = "/tmp/lcb"
OUT = "/tmp/out"
SYSTEM_LINE = ("Reply in the language the user asks for. If the user does not ask for a language, "
               "reply in the same language as the user's message.")
ARMS = ("plain", "system", "fewshot")
PER_FILE = int(os.environ.get("PER_FILE", "0"))  # 0 = every prompt
MAX_NEW, MAX_LEN = 100, 8192


def fetch_benchmark():
    if not os.path.isdir(WORK):
        with urllib.request.urlopen(REPO_ZIP) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall("/tmp/lcb_src")
        os.rename(glob.glob("/tmp/lcb_src/*")[0], WORK)
        zipfile.ZipFile(f"{WORK}/test_sets.zip").extractall(WORK)
    os.chdir(WORK)  # compute_metrics.py opens its word list by relative path
    sys.path.insert(0, WORK)


def load_rows():
    rows = []
    for task in ("monolingual", "crosslingual"):
        for path in sorted(glob.glob(f"test_sets/{task}/*/*.csv")):
            source, lang = path.split("/")[2], os.path.basename(path)[:-4]
            with open(path, encoding="utf-8") as f:
                items = list(csv.DictReader(f))
            for x in (items[:PER_FILE] if PER_FILE else items):
                rows.append({"task": task, "source": source, "language": lang, "prompt": x["prompt"]})
    return rows


def messages(row, arm):
    user = {"role": "user", "content": row["prompt"]}
    if arm == "system":
        return [{"role": "system", "content": SYSTEM_LINE}, user]
    if arm == "fewshot":
        import few_shot_prompting as fs
        shots = (fs.few_shot_examples_monolingual if row["task"] == "monolingual" else fs.few_shot_examples_crosslingual).get(row["language"], [])
        return [{"role": "user" if t["role"] == "User" else "assistant", "content": t["message"]} for t in shots] + [user]
    return [user]


def scorer():
    try:
        import fasttext  # noqa: F401
    except ImportError:
        pip = [sys.executable, "-m", "pip", "install", "-q", "fasttext==0.9.3"]
        if subprocess.run(pip).returncode and subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "fasttext==0.9.3"]).returncode:
            subprocess.run("apt-get update -qq && apt-get install -y -qq g++", shell=True)
            subprocess.run(pip, check=True)
    import compute_metrics as cm

    def langid(line):  # same rule as the benchmark's langid, through the call that still works with numpy 2
        pairs = cm.lid_model.f.predict(line, 1, 0.0, "strict")
        return pairs[0][1].removeprefix("__label__") if pairs and pairs[0][0] > 0.3 else "unknown"

    try:
        cm.langid("hello there, how are you today")
    except ValueError:
        cm.langid = langid
    return cm


def run_model(model):
    from vllm import LLM, SamplingParams
    fetch_benchmark()
    rows = load_rows()
    llm = LLM(model=model, max_model_len=MAX_LEN, gpu_memory_utilization=0.90, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.3, top_p=0.75, max_tokens=MAX_NEW, seed=0)
    kw = {"enable_thinking": False}
    os.makedirs(OUT, exist_ok=True)
    cm = None
    for arm in ARMS:
        keep, too_long = [], 0
        for r in rows:
            m = messages(r, arm)
            n = len(tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)))
            if n > MAX_LEN - MAX_NEW:
                too_long += 1
            else:
                keep.append((r, m))
        outs = llm.chat([m for _, m in keep], sp, chat_template_kwargs=kw)
        done, think = [], 0
        for (r, _), o in zip(keep, outs):
            text = o.outputs[0].text
            if "</think>" in text:
                think += 1
                text = text.split("</think>")[-1]
            done.append({**r, "model": model, "arm": arm, "completion": text.strip()})
        name = f"{OUT}/{model.split('/')[-1]}__{arm}.jsonl"
        with open(name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in done)
        print(f"GEN {model} {arm} n={len(done)} too_long={too_long} think={think}", flush=True)
        try:
            cm = cm or scorer()
            for task in ("monolingual", "crosslingual"):
                sub = [d for d in done if d["task"] == task]
                m = cm.compute_all_metrics(sub)
                a = m[("all", "all")]
                langs = " ".join(f"{l}={v['lpr']*100:.0f}" for (s, l), v in sorted(m.items()) if s == "all" and l != "all")
                print(f"RESULT {model} {arm} {task} n={len(sub)} LPR={a['lpr']*100:.1f} WPR={a.get('wpr', float('nan'))*100:.1f} | {langs}", flush=True)
        except Exception as e:  # generations are kept and uploaded even if scoring cannot run here
            print(f"SCORE-FAILED {model} {arm} {type(e).__name__}: {str(e)[:300]}", flush=True)
        for d in [d for d in done if d["task"] == "crosslingual"][:2]:
            print(f"EXAMPLE {arm} {d['language']} | {d['completion'][:120]!r}", flush=True)


def upload():
    repo = os.environ.get("OUT_REPO")
    if not repo or not os.path.isdir(OUT):
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=OUT, repo_id=repo, repo_type="dataset", path_in_repo=os.environ.get("OUT_DIR", "lcb-baselines"))
        print(f"UPLOADED {repo}", flush=True)
    except Exception as e:
        print(f"UPLOAD-FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        run_model(sys.argv[2])
    else:
        for model in sys.argv[1:] or ["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B"]:
            # one process per model, so the GPU memory of the previous model is released
            code = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", model]).returncode
            print(f"MODEL-EXIT {model} code={code}", flush=True)
        upload()
        print("BASELINE END", flush=True)
