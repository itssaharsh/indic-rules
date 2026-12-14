# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "transformers==5.27.0", "peft==0.22.0", "accelerate", "datasets", "numpy"]
# ///
"""Does the adapter cost general knowledge? Multiple-choice questions (sarvamai/mmlu-indic, MIT), base against base + adapter.

Every 28th of the 14,042 test questions (502), the same ones in English and 10 Indian languages. The model sees the question
and four options in its chat template, thinking off; the answer is the most likely of the tokens A, B, C, D, so neither the
answer's format nor the decoding matters. One prompt per forward pass, so no padding. Both arms run in one process
(`disable_adapter()` is the base). 95% intervals resample questions, the same draw in every language.
    ADAPTER=<folder or repo> python eval/general_mmlu.py          # one process per GPU, then the table
"""
import json, os, subprocess, sys

LANGS = "en hi bn ta te mr kn gu pa ml or".split()
ADAPTER, OUT = os.environ.get("ADAPTER", ""), os.environ.get("OUT", "general-mmlu")
STEP = int(os.environ.get("STEP", "28"))


def worker(langs, path):
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    letters = [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(x) == 1 for x in letters)
    letters = [x[0] for x in letters]
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, device_map={"": 0}), ADAPTER).eval()
    with open(path, "w") as f:
        for lang in langs:
            data = load_dataset("sarvamai/mmlu-indic", lang, split="test")
            assert len(data) == 14042
            for i in range(0, len(data), STEP):
                d = data[i]
                q = d["question"] + "\n\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", d["choices"])) + "\n\nAnswer with the letter A, B, C or D only."
                text = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = torch.tensor([tok(text, add_special_tokens=False).input_ids], device="cuda")
                with torch.no_grad():
                    adapted = model(input_ids=ids, logits_to_keep=1).logits[0, -1, letters]
                    with model.disable_adapter():
                        base = model(input_ids=ids, logits_to_keep=1).logits[0, -1, letters]
                f.write(json.dumps({"lang": lang, "i": i, "gold": d["answer"], "base": base.argmax().item(), "adapter": adapted.argmax().item(),
                                    "same_logits": bool(torch.equal(base, adapted))}) + "\n")
            f.flush()
            print("DONE", lang, flush=True)


def table(paths):
    import numpy as np
    rows = [json.loads(l) for p in paths for l in open(p)]
    assert not all(r["same_logits"] for r in rows), "the adapter changed nothing: it was not applied"
    questions = sorted({r["i"] for r in rows})
    got = {(r["lang"], r["i"]): (r["base"] == r["gold"], r["adapter"] == r["gold"]) for r in rows}
    ok = np.array([[got[l, i] for i in questions] for l in LANGS], float) * 100  # language x question x (base, adapter)
    rng = np.random.default_rng(0)
    print(f"sarvamai/mmlu-indic, {len(questions)} questions per language, % right (chance 25)\n\n| questions in | base | with the adapter | difference |\n|---|---|---|---|")
    for name, pick in [("10 Indian languages", range(1, len(LANGS)))] + [(l, [k]) for k, l in enumerate(LANGS)]:
        x = ok[list(pick)].mean(0)
        d = x[:, 1] - x[:, 0]
        low, high = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
        print(f"| {name} | {x[:, 0].mean():.1f} | {x[:, 1].mean():.1f} | {d.mean():+.1f} [{low:.1f}, {high:.1f}] |")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        worker(sys.argv[2].split(","), sys.argv[1])
    else:
        import torch
        n = torch.cuda.device_count()
        paths = [f"{OUT}-{g}.jsonl" for g in range(n)]
        jobs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), p, ",".join(LANGS[g::n])], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}) for g, p in enumerate(paths)]
        assert not any([j.wait() for j in jobs]), "a worker failed"
        table(paths)
