# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["adaption>=0.9.0", "huggingface_hub"]
# ///
"""Send source prompts through Adaptive Data: translate into the target languages, completions written in-language.

Prints the credit estimate first and stops there unless RUN=1. Reads and writes a private Hugging Face dataset.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -s ADAPTION_API_KEY -e REPO=<dataset> -e SOURCE=source/source-1500.jsonl \
        -e LANGS="hi mr" -e RUN=1 data/adapt.py
"""
import json, os, tarfile, time, glob

from adaption import Adaption
from huggingface_hub import HfApi, hf_hub_download

REPO, SOURCE = os.environ["REPO"], os.environ["SOURCE"]
LANGS = os.environ.get("LANGS", "hi mr").split()
MAX_ROWS = int(os.environ.get("MAX_ROWS", "0"))
NAME = os.environ.get("NAME") or os.path.basename(SOURCE).replace(".jsonl", "") + "-" + "-".join(LANGS)

client = Adaption()
dataset_id = os.environ.get("DATASET_ID")
if not dataset_id:
    path = hf_hub_download(REPO, SOURCE, repo_type="dataset")
    if os.environ.get("SLICE"):  # "0:500" sends only those source rows, so later runs can send the rest
        lo, hi = map(int, os.environ["SLICE"].split(":"))
        lines = open(path, encoding="utf-8").readlines()[lo:hi]
        if os.environ.get("NO_RULES") == "1":  # control set: the same tasks with the rule sentences left out
            lines = [json.dumps({**r, "prompt": r["task"], "rules": "[]"}, ensure_ascii=False) + "\n" for r in map(json.loads, lines)]
        path = f"/tmp/{NAME}.jsonl"
        open(path, "w", encoding="utf-8").writelines(lines)
    dataset_id = client.datasets.upload_file(path).dataset_id
    while True:
        s = client.datasets.get_status(dataset_id)
        if s.status == "failed":
            raise RuntimeError(f"ingestion failed: {s.error_data}")
        if s.row_count is not None:
            break
        time.sleep(5)
    print(f"DATASET {dataset_id} rows={s.row_count}", flush=True)

spec = dict(
    column_mapping={"prompt": "prompt"},
    translate={"languages": LANGS, "sample_rate": 1.0},
    # the prompt carries the rule word for word, so it must not be rewritten
    recipe_specification={"recipes": {"deduplication": False, "prompt_rephrase": False, "reasoning_traces": False}},
)
if MAX_ROWS:
    spec["job_specification"] = {"max_rows": MAX_ROWS}
est = client.datasets.adapt(dataset_id, estimate=True, **spec)
print(f"ESTIMATE credits={est.estimated_credits_consumed} langs={LANGS} max_rows={MAX_ROWS or 'all'}", flush=True)
if os.environ.get("RUN") != "1":
    raise SystemExit

t0 = time.time()
if os.environ.get("DOWNLOAD_ONLY") != "1":  # set it with DATASET_ID to fetch a run that is already going, without paying twice
    print(f"ADAPT-STARTED run={client.datasets.adapt(dataset_id, **spec).run_id}", flush=True)
status = client.datasets.wait_for_completion(dataset_id, timeout=20 * 3600)
print(f"ADAPT status={status.status} minutes={(time.time() - t0) / 60:.0f}", flush=True)
os.makedirs("/tmp/adapted", exist_ok=True)
client.datasets.download(dataset_id, file_format="jsonl").write_to_file("/tmp/adapted/raw")
files = ["/tmp/adapted/raw"]
if tarfile.is_tarfile("/tmp/adapted/raw"):
    with tarfile.open("/tmp/adapted/raw") as a:
        a.extractall("/tmp/adapted/x")
    files = [f for f in glob.glob("/tmp/adapted/x/**", recursive=True) if os.path.isfile(f)]
rows = [json.loads(line) for f in sorted(files) for line in open(f, encoding="utf-8") if line.strip()]
out = f"/tmp/adapted/{NAME}.jsonl"
with open(out, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
print(f"ROWS n={len(rows)} columns={sorted(rows[0])}", flush=True)
print(f"IDS rows_with_source_id={sum(bool(r.get('id')) for r in rows)} distinct={len({r.get('id') for r in rows})}", flush=True)
for r in rows[:2] + rows[-2:]:
    print("ROW", json.dumps({k: (v[:160] if isinstance(v, str) else v) for k, v in r.items()}, ensure_ascii=False)[:1500], flush=True)
HfApi().upload_file(path_or_fileobj=out, path_in_repo=f"adapted/{NAME}.jsonl", repo_id=REPO, repo_type="dataset")
print(f"UPLOADED {REPO} adapted/{NAME}.jsonl dataset_id={dataset_id}", flush=True)
