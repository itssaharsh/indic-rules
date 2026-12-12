# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "transformers", "peft", "accelerate", "huggingface_hub"]
#
# [tool.uv]
# exclude-newer = "2026-12-09T11:30:00Z"  # the day the released adapter was trained with the same unpinned script
# ///
"""Runs eval/plain_lora.py, unchanged, on a machine that holds no Hugging Face token.

Only its storage calls on the repo named "local" are replaced: the training file is read from disk instead of the
private dataset, and nothing is uploaded (checkpoints stay in /tmp/run; the finished adapter is the script's own save
in /tmp/adapter). The model and tokenizer still download from the Hub as before.
The recipe, the rows it drops and every printed line are the script's own.
    uv run longform/train_aws.py eval/plain_lora.py train-v4-full-verified.jsonl
"""
import os, runpy, sys

import huggingface_hub

SCRIPT, LOCAL = sys.argv[1], os.path.abspath(sys.argv[2])


real_download = huggingface_hub.hf_hub_download


def download(*a, **k):  # only the training file is local; the model and tokenizer still come from the Hub
    return LOCAL if k.get("repo_id", a[0] if a else None) == "local" else real_download(*a, **k)


class LocalHub(huggingface_hub.HfApi):  # calls naming the repo "local" do nothing; any other repo is the real Hub
    def create_repo(self, repo_id, *a, **k):
        return None if repo_id == "local" else super().create_repo(repo_id, *a, **k)

    def list_repo_files(self, repo_id, *a, **k):
        return [] if repo_id == "local" else super().list_repo_files(repo_id, *a, **k)  # no checkpoint to resume from

    def upload_folder(self, *a, **k):
        return None if k.get("repo_id") == "local" else super().upload_folder(*a, **k)


huggingface_hub.hf_hub_download = download
huggingface_hub.HfApi = LocalHub
os.environ.update(REPO="local", FILE=LOCAL, OUT_MODEL="local")
sys.argv = [SCRIPT]
runpy.run_path(SCRIPT, run_name="__main__")  # its `from huggingface_hub import ...` picks up the two stand-ins above
