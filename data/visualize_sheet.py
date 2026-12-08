# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["adaption>=0.9.0", "huggingface_hub"]
# ///
"""The rule checks as a table for Adaption's Visualize: one line per rule in a prompt, with what the checker said.

Reads verified files (written by verify_rows.py; NAME may join several with "+"), writes the table to REPO as
qa/<OUT_NAME>.csv and uploads it to Adaption as a plain dataset, so questions such as "which rule types do the answers
break most, by language" can be asked in the app and traced to rows.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -s ADAPTION_API_KEY -e REPO=<dataset> -e NAME=<verified file> -e OUT_NAME=rule-checks data/visualize_sheet.py
"""
import csv, json, os

from adaption import Adaption
from huggingface_hub import HfApi, hf_hub_download

REPO, NAME = os.environ["REPO"], os.environ["NAME"]
LANGUAGE = {"en": "English", "bn": "Bengali", "gu": "Gujarati", "hi": "Hindi", "ml": "Malayalam", "mr": "Marathi",
            "pa": "Punjabi", "ta": "Tamil", "te": "Telugu", "ur": "Urdu"}
path = f"/tmp/{os.environ.get('OUT_NAME', NAME)}.csv"
lines, results = 0, {}
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["row_id", "language", "rule_type", "rule_result", "row_kept", "rules_in_prompt", "answer_words", "prompt", "answer"])
    for name in NAME.split("+"):
        for line in open(hf_hub_download(REPO, f"verified/{name}.jsonl", repo_type="dataset"), encoding="utf-8"):
            r = json.loads(line)
            source, answer = json.loads(r["rules"]), r["enhanced_completion"] or ""
            assert len(source) == len(r["verdicts"]), r["id"]
            unread = json.loads(r["rules_checked"]) is None  # a word argument could not be found in the translated prompt
            for rule, ok in zip(source, r["verdicts"]):
                result = "arguments not read back" if unread else "kept" if ok else "broken"
                results[result] = results.get(result, 0) + 1
                w.writerow([r["id"], LANGUAGE[r["lang"]], rule["id"], result, "kept" if r["pass"] else "dropped",
                            len(source), len(answer.split()), r["prompt"], answer])
                lines += 1
assert lines and results.get("kept"), results
print(f"LINES {lines} {json.dumps(results, sort_keys=True)}", flush=True)
HfApi().upload_file(path_or_fileobj=path, path_in_repo=f"qa/{os.path.basename(path)}", repo_id=REPO, repo_type="dataset")
client = Adaption()
dataset_id = client.datasets.upload_file(path).dataset_id
client.datasets.wait_for_completion(dataset_id, timeout=3600)
print(f"DATASET {dataset_id}", flush=True)
