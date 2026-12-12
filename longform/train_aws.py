# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["torch", "transformers", "peft", "accelerate", "huggingface_hub"]
#
# [tool.uv]
# exclude-newer = "2026-12-09T11:30:00Z"  # the day the released adapter was trained with the same unpinned script
# ///
"""Runs eval/plain_lora.py, unchanged, on a machine that holds no Hugging Face token.

Only its storage calls are replaced: the training file is read from disk instead of the private dataset, and nothing
is uploaded (checkpoints stay in /tmp/run; the finished adapter is the script's own save in /tmp/adapter).
The recipe, the rows it drops and every printed line are the script's own.
    uv run longform/train_aws.py eval/plain_lora.py train-v4-full-verified.jsonl
"""
import os, runpy, sys

import huggingface_hub

SCRIPT, LOCAL = sys.argv[1], os.path.abspath(sys.argv[2])


class NoHub:
    def __init__(self, *a, **k): pass
    def create_repo(self, *a, **k): pass
    def list_repo_files(self, *a, **k): return []  # no checkpoint to resume from
    def upload_folder(self, *a, **k): pass


huggingface_hub.hf_hub_download = lambda repo, file, **k: LOCAL
huggingface_hub.HfApi = NoHub
os.environ.update(REPO="local", FILE=LOCAL, OUT_MODEL="local")
sys.argv = [SCRIPT]
runpy.run_path(SCRIPT, run_name="__main__")  # its `from huggingface_hub import ...` picks up the two stand-ins above
