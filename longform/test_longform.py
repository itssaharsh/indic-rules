"""Checks of the version 4 scripts. From the repo root:
    uv run --exclude-newer 2026-12-07T15:30:00Z --python 3.12 --with pytest --with langdetect --with immutabledict \
        --with indic-nlp-library --with "nltk>=3.9.1" --with packaging --with absl-py --with huggingface_hub python -m pytest -q longform
"""
import importlib.util, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST = "length_constraints:nth_paragraph_first_word"


def test_verify_uses_the_natively_written_checker():  # verify.py's own asserts also run on import
    spec = importlib.util.spec_from_file_location("verify", os.path.join(HERE, "verify.py"))
    v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)
    rules = v.reread([{"id": FIRST, "kwargs": {"nth_paragraph": 1, "first_word": "rain"}, "quoted": ["first_word", 1]}],
                     'बारिश पर लिखें।\n\n"बारिश" शब्द से शुरू करें।')
    assert rules[0]["kwargs"]["first_word"] == "बारिश"
    assert v.verdicts("hi", rules, "बारिश आई।\n\nदूसरा।") == [True]
    assert v.verdicts("hi", rules, "बारिश: आई।\n\nदूसरा।") == [False]


def test_make_source_writes_the_test_form_of_the_first_word_rule():
    out = subprocess.run([sys.executable, os.path.join(HERE, "make_source.py"), "60"], capture_output=True, text=True, check=True).stdout
    rows = [json.loads(line) for line in out.splitlines()]
    assert len(rows) == 60 == len({r["prompt"] for r in rows})
    firsts = [(r, x) for r in rows for x in json.loads(r["rules"]) if x["id"] == FIRST]
    assert firsts
    for r, x in firsts:
        assert "num_paragraphs" not in x["kwargs"] and f'"{x["kwargs"]["first_word"]}"' in r["prompt"]
        assert r["task"].rstrip(".").endswith(x["kwargs"]["first_word"])  # the topic's own last word


def test_wrapper_swaps_only_the_local_repo(tmp_path):
    fake = tmp_path / "fake.py"
    fake.write_text("from huggingface_hub import HfApi, hf_hub_download\n"
                    "print(hf_hub_download('local', 'x', repo_type='dataset'))\n"
                    "print(HfApi().list_repo_files('local'), HfApi().upload_folder(folder_path='/nope', repo_id='local'))\n"
                    "print(hf_hub_download('Qwen/Qwen3.5-4B', 'config.json'))\n")
    rows = tmp_path / "rows.jsonl"
    rows.write_text("{}\n")
    out = subprocess.run([sys.executable, os.path.join(HERE, "train_aws.py"), str(fake), str(rows)],
                         capture_output=True, text=True, check=True).stdout.splitlines()
    assert out[0] == str(rows) and out[1] == "[] None"
    assert out[2].endswith("config.json") and "Qwen3.5-4B" in out[2]  # any other repo still comes from the Hub
