# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["vllm", "datasets", "huggingface_hub", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging"]
#
# [tool.uv]
# exclude-newer = "2026-12-07T15:30:00Z"  # the package set every reported run used; a later release broke the engine start
# ///
"""Baselines on IndicIFEval (AI4Bharat, arXiv 2602.22125), translated subset, at full precision.

Default arms: the plain prompt, and one system-prompt line. Decoding follows the benchmark's
task files: greedy, at most 1,280 new tokens, thinking off. ARMS and SPLITS select other arms and splits. Scores come from the benchmark's own checkers.
    hf jobs uv run --flavor a10g-small eval/baseline_indicifeval.py Qwen/Qwen3.5-4B
"""
import collections, contextlib, glob, io, json, os, sys, urllib.request, zipfile

REPO_ZIP = "https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip"
WORK = "/tmp/indicifeval"
OUT = os.environ.get("OUT_DIR", "/tmp/out")
SYSTEM_LINE = ("Follow every instruction in the user's message exactly, including the ones about "
               "length, format, wording and language.")
# plain; one system line; repetition penalty 1.1; thinking on; a 4,096-token limit
ARMS = os.environ.get("ARMS", "plain system").split()
assert set(ARMS) <= {"plain", "system", "penalty", "think", "long"}, ARMS
NATIVE = "as bn gu hi kn ml mr ne or pa sa ta te ur".split()
# indicifeval-trans: the translated subset (29 splits). indicifeval-ground: prompts written in each language from
# native text, no English split; kept unscored until the final adapter was chosen, then run once.
# ifeval-hi: nvidia/IFEval-Hi, 848 Hindi prompts from another team, kept unscored the same way. The checker fork its
# EVAL.md names is offline (404), so its answers are checked with IndicIFEval's Hindi checkers: not an official score.
CONFIG = os.environ.get("CONFIG", "indicifeval-trans")
assert CONFIG in ("indicifeval-trans", "indicifeval-ground", "ifeval-hi"), CONFIG
SPLITS = os.environ.get("SPLITS", "").split() or (["hi"] if CONFIG == "ifeval-hi" else
          ["en"] * (CONFIG == "indicifeval-trans") + NATIVE + [f"{l}_roman" for l in NATIVE])
MAX_NEW, MAX_LONG, MAX_LEN = 1280, 4096, 8192
ADAPTER = os.environ.get("ADAPTER")  # a LoRA repo on Hugging Face, or a local folder; every arm then runs with it
LABEL = os.environ.get("LABEL", "")  # names the adapter in output files and result lines
ADAPTER_SCALE = float(os.environ.get("ADAPTER_SCALE", "1"))  # strength of the update relative to training; give it its own LABEL
assert bool(ADAPTER) == bool(LABEL), "set ADAPTER and LABEL together"
# Extra tokens that end an answer. Qwen3-4B-Base ends generation at <|endoftext|> while its chat template closes a turn
# with <|im_end|>, so an adapter trained on that template writes on past its answer unless STOP="<|im_end|>" is given.
# Arms scored this way carry "-stop" in their name.
STOP = os.environ.get("STOP", "").split()


def checkers():
    if not os.path.isdir(WORK):
        with urllib.request.urlopen(REPO_ZIP) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall("/tmp/indicifeval_src")
        os.rename(glob.glob("/tmp/indicifeval_src/*")[0], WORK)
    sys.path.insert(0, f"{WORK}/lm-evaluation-harness/custom_configs/{'indicifeval-trans' if CONFIG == 'ifeval-hi' else CONFIG}")
    with contextlib.redirect_stdout(io.StringIO()):
        import utils
    import langdetect
    langdetect.DetectorFactory.seed = 0  # the language rule's detector samples; unseeded, about one verdict per split changes between scorings
    return utils


def score(utils, doc, text):
    with contextlib.redirect_stdout(io.StringIO()):  # the strict checker prints its whole registry on every call
        return utils.process_results(doc, [text], doc["split"])


def group(split):
    return "en" if split == "en" else "roman" if split.endswith("_roman") else "native"


def run_model(model):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    utils = checkers()
    load = (lambda s: load_dataset("nvidia/IFEval-Hi", split="train")) if CONFIG == "ifeval-hi" else (lambda s: load_dataset("ai4bharat/IndicIFEval", CONFIG, split=s))
    docs = [{**d, "split": s} for s in SPLITS for d in load(s)]
    assert not score(utils, docs[0], "")["prompt_level_loose_acc"], "an empty reply must fail"
    for d in docs:  # every prompt's arguments must be readable by the checker before the GPU is used
        score(utils, d, "")
    lora = None
    if ADAPTER:
        from huggingface_hub import snapshot_download
        from vllm.lora.request import LoRARequest
        path = ADAPTER if os.path.isdir(ADAPTER) else snapshot_download(ADAPTER)
        if ADAPTER_SCALE != 1:  # a LoRA update is scaled by alpha / r, so scaling alpha scales the update
            import shutil
            path = shutil.copytree(path, "/tmp/adapter_scaled")
            cfg = json.load(open(f"{path}/adapter_config.json"))
            cfg["lora_alpha"] *= ADAPTER_SCALE
            json.dump(cfg, open(f"{path}/adapter_config.json", "w"))
            print(f"ADAPTER_SCALE {ADAPTER_SCALE} lora_alpha={cfg['lora_alpha']} r={cfg['r']}", flush=True)
        lora = LoRARequest(LABEL, 1, path)
    seqs = {"max_num_seqs": int(os.environ["MAX_SEQS"])} if os.environ.get("MAX_SEQS") else {}  # a 16 GB GPU cannot hold the engine's default of 256 answers at once
    llm = LLM(model=model, max_model_len=MAX_LEN, gpu_memory_utilization=0.90, seed=0, enable_lora=bool(ADAPTER), max_lora_rank=64, **seqs)
    os.makedirs(OUT, exist_ok=True)
    stop_ids = [llm.get_tokenizer().convert_tokens_to_ids(t) for t in STOP]
    assert all(isinstance(i, int) and i >= 0 for i in stop_ids), stop_ids
    for arm in ARMS:
        head = [{"role": "system", "content": SYSTEM_LINE}] if arm == "system" else []
        sp = SamplingParams(temperature=0.0, seed=0, max_tokens=MAX_LONG if arm in ("think", "long") else MAX_NEW,
                            repetition_penalty=1.1 if arm == "penalty" else 1.0, stop_token_ids=stop_ids or None)
        kw = {"enable_thinking": arm == "think"}
        outs = llm.chat([head + [{"role": "user", "content": d["prompt"]}] for d in docs], sp, chat_template_kwargs=kw, lora_request=lora)
        arm = (arm + "-stop" * bool(STOP)) + (f"+{LABEL}" if LABEL else "")
        rows, by_split, by_type = [], collections.defaultdict(list), collections.defaultdict(list)
        think = cut = 0
        for d, o in zip(docs, outs):
            text = o.outputs[0].text
            hit = o.outputs[0].finish_reason == "length"
            cut += hit
            if "</think>" in text:
                think += 1
                text = text.split("</think>")[-1]
            r = score(utils, d, text.strip())
            by_split[d["split"]].append(r)
            for name, ok in zip(d["instruction_id_list"], r["inst_level_loose_acc"]):
                by_type[(name, group(d["split"]))].append(ok)
            rows.append({"key": d["key"], "split": d["split"], "model": model, "arm": arm, "completion": text.strip(),
                         "cut": hit, "tokens": len(o.outputs[0].token_ids),  # the engine's own count: the stored text is stripped
                         "loose": r["prompt_level_loose_acc"], "strict": r["prompt_level_strict_acc"],
                         "inst_loose": r["inst_level_loose_acc"]})
        with open(f"{OUT}/{model.split('/')[-1]}__{arm}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        print(f"GEN {model} {arm} n={len(rows)} think={think} hit_token_limit={cut}", flush=True)
        pct = lambda xs: 100 * sum(xs) / max(len(xs), 1)
        means = collections.defaultdict(list)
        for s in SPLITS:
            loose = pct([r["prompt_level_loose_acc"] for r in by_split[s]])
            strict = pct([r["prompt_level_strict_acc"] for r in by_split[s]])
            inst = pct([ok for r in by_split[s] for ok in r["inst_level_loose_acc"]])
            means[group(s)].append(loose)
            print(f"RESULT {model} {arm} {s} n={len(by_split[s])} prompt_loose={loose:.1f} prompt_strict={strict:.1f} inst_loose={inst:.1f}", flush=True)
        print(f"SUMMARY {model} {arm} prompt_loose " + " ".join(f"{g}={sum(v)/len(v):.1f}(splits={len(v)})" for g, v in means.items()), flush=True)
        for name in sorted({n for n, _ in by_type}):
            print(f"TYPE {model} {arm} {name} " + " ".join(f"{g}={pct(by_type[(name, g)]):.0f}" for g in ("en", "native", "roman") if by_type[(name, g)]), flush=True)
        upload()  # after every arm, so a job that runs out of time keeps the arms it finished


def upload():
    repo = os.environ.get("OUT_REPO")
    if not repo or not os.path.isdir(OUT):
        return
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=OUT, repo_id=repo, repo_type="dataset", path_in_repo="indicifeval-baselines" if CONFIG == "indicifeval-trans" else CONFIG)
        print(f"UPLOADED {repo}", flush=True)
    except Exception as e:
        print(f"UPLOAD-FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)


if __name__ == "__main__":
    run_model(sys.argv[1])
    print("BASELINE END", flush=True)
