# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["huggingface_hub"]
# ///
"""Copy every stored answer file (all arms, all three test sets) from the working dataset to the released one.
    SRC=<working dataset> OUT=<released dataset> uv run release/copy_outputs.py
"""
import glob, os

from huggingface_hub import HfApi, snapshot_download

SRC, OUT = os.environ["SRC"], os.environ["OUT"]
FOLDERS = ["indicifeval-baselines", "ifeval-hi", "indicifeval-ground"]
folder = snapshot_download(SRC, repo_type="dataset", allow_patterns=[f"{f}/*.jsonl" for f in FOLDERS])
api = HfApi()
api.create_repo(OUT, repo_type="dataset", private=True, exist_ok=True)  # made public by hand when the cards are ready
api.upload_folder(folder_path=folder, repo_id=OUT, repo_type="dataset", allow_patterns=[f"{f}/*.jsonl" for f in FOLDERS])
for f in FOLDERS:
    files = glob.glob(f"{folder}/{f}/*.jsonl")
    print(f"COPIED {f} files={len(files)} MB={sum(os.path.getsize(p) for p in files) / 1e6:.0f}", flush=True)
print("COPY END", flush=True)
