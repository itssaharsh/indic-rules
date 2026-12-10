# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "transformers", "peft", "accelerate", "huggingface_hub"]
# ///
"""Train a LoRA on the verified rows with the libraries' default hyperparameters. This is the recipe of the released adapter.

Defaults are those of peft.LoraConfig (r 8, alpha 8, no dropout) and transformers.TrainingArguments
(learning rate 5e-5, 3 epochs, linear schedule); the loss is on the answer only. It began as the control arm for the
AutoScientist runs on the same rows, with nothing tuned, and became the release when those did not carry over to
the public weights (see the README).
The newest checkpoint is kept in OUT_MODEL under checkpoint/ and a restarted job continues from it.
    hf jobs uv run --flavor a10g-small -s HF_TOKEN -e REPO=<dataset> -e FILE=train/<file>.jsonl -e OUT_MODEL=<model repo> eval/plain_lora.py
"""
import json, os
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

REPO, FILE, OUT_MODEL = os.environ["REPO"], os.environ["FILE"], os.environ["OUT_MODEL"]
MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-4B")
MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))  # a small number makes a smoke run
DROP_LANGS = os.environ.get("DROP_LANGS", "").split()  # languages left out of training, to measure what their rows add
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", "500"))  # a stopped job loses at most this many steps
MAX_TOKENS = 1536  # longer rows are dropped, not cut: a cut answer would teach unfinished answers
END = "<|im_end|>"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # the language model's linear layers


def encode(tok, row):
    """Prompt rendered exactly as the evaluation renders it; the loss covers the answer and the end-of-turn token."""
    head = tok.apply_chat_template([{"role": "user", "content": row["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    a = tok(head, add_special_tokens=False).input_ids
    b = tok(row["completion"].strip() + END, add_special_tokens=False).input_ids
    return {"input_ids": a + b, "labels": [-100] * len(a) + b}


def collate(pad):
    def f(batch):
        n = max(len(x["input_ids"]) for x in batch)
        ids = torch.tensor([x["input_ids"] + [pad] * (n - len(x["input_ids"])) for x in batch])
        return {"input_ids": ids, "attention_mask": (torch.arange(n)[None, :] < torch.tensor([[len(x["input_ids"])] for x in batch])).long(),
                "labels": torch.tensor([x["labels"] + [-100] * (n - len(x["labels"])) for x in batch])}
    return f


class ToHub(TrainerCallback):
    """Copies each checkpoint (adapter, optimizer, scheduler, step) to the model repo, replacing the one before."""
    def on_save(self, args, state, control, **kwargs):
        HfApi().upload_folder(folder_path=f"{args.output_dir}/checkpoint-{state.global_step}", path_in_repo="checkpoint", repo_id=OUT_MODEL, delete_patterns="*")
        print(f"CHECKPOINT step={state.global_step}", flush=True)


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(MODEL)
    end_id = tok(END, add_special_tokens=False).input_ids
    assert len(end_id) == 1, end_id
    turn = tok.apply_chat_template([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}], tokenize=False)
    assert turn.rstrip().endswith("b" + END), "the chat template must close an answer with the token we train on"
    rows = [json.loads(l) for l in open(hf_hub_download(REPO, FILE, repo_type="dataset"), encoding="utf-8")]
    rows = [r for r in rows if r["lang"] not in DROP_LANGS]
    data = [encode(tok, r) for r in rows]
    first = [t for t in data[0]["labels"] if t != -100]
    assert tok.decode(first) == rows[0]["completion"].strip() + END, "labels must be the answer and nothing else"
    kept = [d for d in data if len(d["input_ids"]) <= MAX_TOKENS]
    print(f"ROWS file={len(rows)} kept={len(kept)} dropped_over_{MAX_TOKENS}_tokens={len(rows) - len(kept)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
    model = get_peft_model(model, LoraConfig(target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir="/tmp/run", per_device_train_batch_size=1, gradient_accumulation_steps=8, bf16=True,  # one row at a time fits a 24 GB card
                             max_steps=MAX_STEPS, logging_steps=20, save_strategy="steps", save_steps=SAVE_STEPS, save_total_limit=1, report_to=[], seed=0)
    print(f"HYPERPARAMS lr={args.learning_rate} epochs={args.num_train_epochs} max_steps={MAX_STEPS} batch=8 r=8 alpha=8 targets={TARGETS}", flush=True)
    api = HfApi()
    api.create_repo(OUT_MODEL, private=True, exist_ok=True)
    resume = None
    if "checkpoint/trainer_state.json" in api.list_repo_files(OUT_MODEL):
        resume = snapshot_download(OUT_MODEL, allow_patterns="checkpoint/*") + "/checkpoint"
        print("RESUME from the checkpoint in", OUT_MODEL, flush=True)
    out = Trainer(model=model, args=args, train_dataset=kept, data_collator=collate(tok.pad_token_id), callbacks=[ToHub()]).train(resume_from_checkpoint=resume)
    print(f"TRAINED steps={out.global_step} loss={out.training_loss:.4f}", flush=True)
    model.save_pretrained("/tmp/adapter")
    api.upload_folder(folder_path="/tmp/adapter", repo_id=OUT_MODEL, delete_patterns="checkpoint/*")  # the finished adapter replaces the checkpoint
    print("FILES", sorted(os.listdir("/tmp/adapter")), flush=True)
    print("UPLOADED", OUT_MODEL, flush=True)
