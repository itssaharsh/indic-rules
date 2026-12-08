# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["adaption>=0.9.0", "huggingface_hub", "zstandard"]
# ///
"""Train one arm with AutoScientist on rows that came out of Adaptive Data and the code filter.

ARM=verified keeps rows where every rule passed; ARM=unfiltered keeps every row. The rows go to Adaption as a raw
dataset (they are already adapted), AutoScientist trains a LoRA, and the adapter is stored in a Hugging Face repo.
Stops after printing the recommended hyperparameters unless RUN=1.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -s ADAPTION_API_KEY -e REPO=<dataset> -e NAME=pilot500-9lang \
        -e ARM=verified -e MODEL=Qwen/Qwen3.5-4B -e OUT_MODEL=<model repo> -e RUN=1 data/train.py
"""
import json, os, tarfile, time

from adaption import Adaption
from huggingface_hub import HfApi, hf_hub_download

REPO, NAME, ARM = os.environ["REPO"], os.environ["NAME"], os.environ.get("ARM", "verified")
MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-4B")
MAX_ITER = int(os.environ.get("MAX_ITER", "1"))
# overrides of AutoScientist's own recipe, as JSON, e.g. {"learning_rate": 1e-4, "n_epochs": 3}; empty = its recipe
HYPERPARAMS = json.loads(os.environ.get("HYPERPARAMS", "{}"))
assert ARM in ("verified", "unfiltered")

client = Adaption()
run_id, dataset_id = os.environ.get("RUN_ID"), os.environ.get("DATASET_ID")
if not run_id and not dataset_id:
    # NAME may list several verified files joined by "+"; OUT_NAME then names the merged training file
    rows = [json.loads(l) for n in NAME.split("+") for l in open(hf_hub_download(REPO, f"verified/{n}.jsonl", repo_type="dataset"), encoding="utf-8")]
    assert len({(r["id"], r["lang"]) for r in rows}) == len(rows), "a row appears twice"
    # Marathi is reported as an unseen language, so no training row may ask for an answer in Marathi either
    asked = lambda r: {x["kwargs"].get("language") for x in json.loads(r["rules"])}
    n_all = len(rows)
    rows = [r for r in rows if "mr" not in asked(r)]
    print(f"DROPPED rows that ask for a Marathi answer: {n_all - len(rows)}", flush=True)
    keep = [{"id": r["id"], "lang": r["lang"], "prompt": r["prompt"], "completion": r["enhanced_completion"]}
            for r in rows if r["enhanced_completion"] and (ARM == "unfiltered" or r["pass"])]
    assert ARM == "unfiltered" or len(keep) == sum(bool(r["pass"] and r["enhanced_completion"]) for r in rows)
    path = f"/tmp/train-{os.environ.get('OUT_NAME', NAME)}-{ARM}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in keep)
    HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"train/{os.path.basename(path)}", repo_id=REPO, repo_type="dataset")
    by_lang = {}
    for r in keep:
        by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
    print(f"TRAINSET arm={ARM} rows={len(keep)} of {len(rows)} by_lang={json.dumps(by_lang, sort_keys=True)}", flush=True)
    ds = client.datasets.upload_file(path, processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"})
    dataset_id = ds.dataset_id
    client.datasets.wait_for_completion(dataset_id, timeout=3600)
    print(f"DATASET {dataset_id}", flush=True)
if not run_id:
    if os.environ.get("RECOMMEND") == "1":  # off by default: the platform's launch limit seems to count every AutoScientist request
        rec = client.autoscientist.recommend_hyperparams(dataset_id=dataset_id, model=MODEL)
        print(f"RECOMMENDED model={rec.model} hyperparams={rec.hyperparams}", flush=True)
    if os.environ.get("RUN") != "1":
        raise SystemExit
    run_id = client.autoscientist.create(dataset_id=dataset_id, model=MODEL, training_method="instruction", max_iterations=MAX_ITER,
                                         augmentation_domain_rows=0, augmentation_general_rows=0,
                                         **({"hyperparams": HYPERPARAMS} if HYPERPARAMS else {}),
                                         idempotency_key=f"{NAME}-{ARM}-{MODEL}-it{MAX_ITER}-{os.environ.get('TAG', '')}").id
    print(f"RUN {run_id}", flush=True)
t0 = time.time()
while True:
    run = client.autoscientist.get(run_id)
    if run.status in ("succeeded", "failed", "cancelled"):
        break
    time.sleep(60)
print(f"DONE run={run.id} status={run.status} minutes_waited={(time.time() - t0) / 60:.0f} iterations={run.iterations_completed} "
      f"best_win_rate={run.best_win_rate} hyperparams={run.best_hyperparams} error={run.error}", flush=True)
if run.status != "succeeded" or not run.download_available:
    raise SystemExit(1)
with client.autoscientist.with_streaming_response.download(run.id) as response:
    response.stream_to_file("/tmp/adapter.tgz")
magic = open("/tmp/adapter.tgz", "rb").read(4)
print(f"ARCHIVE bytes={os.path.getsize('/tmp/adapter.tgz')} magic={magic.hex()}", flush=True)
if magic == bytes.fromhex("28b52ffd"):  # zstandard, which tarfile cannot read before Python 3.14
    import zstandard
    with open("/tmp/adapter.tgz", "rb") as f, open("/tmp/adapter.tar", "wb") as g:
        zstandard.ZstdDecompressor().copy_stream(f, g)
    os.replace("/tmp/adapter.tar", "/tmp/adapter.tgz")
with tarfile.open("/tmp/adapter.tgz") as a:
    a.extractall("/tmp/adapter")
files = [os.path.join(d, f) for d, _, fs in os.walk("/tmp/adapter") for f in fs]
print("FILES", [(os.path.relpath(f, "/tmp/adapter"), os.path.getsize(f)) for f in files][:30], flush=True)
root = os.path.dirname(next(f for f in files if f.endswith("adapter_config.json")))
out = os.environ["OUT_MODEL"]
api = HfApi()
api.create_repo(out, private=True, exist_ok=True)
api.upload_folder(folder_path=root, repo_id=out)
print(f"UPLOADED {out}", flush=True)
