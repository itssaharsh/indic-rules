# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["datasets", "huggingface_hub", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging"]
# ///
"""Write English prompts that each carry one to three explicit rules, with the checker arguments for every rule.

Tasks come from databricks/databricks-dolly-15k (CC BY-SA 3.0): instructions that need no context passage.
The rule sentences are ours. Only rule types whose arguments are
numbers or nothing are written, because those arguments survive translation; rule types whose arguments are
words stay out of training and are the held-out rule types at test time.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e OUT_REPO=<private dataset> -e ROWS=1500 data/make_source.py
"""
import glob, io, json, os, random, re, sys, urllib.request, zipfile

SEED = 0
ROWS = int(os.environ.get("ROWS", "1500"))
REL = ("less than", "at least")

# rule id in IndicIFEval -> (argument sampler, our own wordings). Arguments use the benchmark's own key names.
RULES = {
    "length_constraints:number_paragraphs": (
        lambda r: {"num_paragraphs": r.randint(2, 6)},
        ["Write exactly {num_paragraphs} paragraphs and put the markdown divider *** between paragraphs.",
         "Your answer must have {num_paragraphs} paragraphs, separated from each other by the divider ***.",
         "Split the answer into {num_paragraphs} paragraphs. Use *** on its own between two paragraphs."]),
    "length_constraints:number_sentences": (
        lambda r: (lambda rel: {"relation": rel, "num_sentences": r.randint(4, 10) if rel == "less than" else r.randint(3, 12)})(r.choice(REL)),
        ["Use {relation} {num_sentences} sentences.",
         "The whole answer should be {relation} {num_sentences} sentences long.",
         "Keep to {relation} {num_sentences} sentences in total."]),
    "length_constraints:number_words": (
        lambda r: (lambda rel: {"relation": rel, "num_words": r.randrange(60, 260, 10) if rel == "less than" else r.randrange(80, 310, 10)})(r.choice(REL)),
        ["Answer in {relation} {num_words} words.",
         "Your answer should contain {relation} {num_words} words.",
         "The word count of the answer must be {relation} {num_words}."]),
    "detectable_format:number_bullet_lists": (
        lambda r: {"num_bullets": r.randint(2, 6)},
        ["Give exactly {num_bullets} bullet points, written as markdown bullets like this: * a point.",
         "The answer must contain exactly {num_bullets} markdown bullet points (each line starting with * ).",
         "Use a bulleted list with exactly {num_bullets} items; start each item with * ."]),
    "detectable_format:number_highlighted_sections": (
        lambda r: {"num_highlights": r.randint(2, 4)},
        ["Highlight at least {num_highlights} parts of the answer with markdown, like *highlighted part*.",
         "Mark at least {num_highlights} phrases with asterisks, for example *important phrase*.",
         "At least {num_highlights} sections must be highlighted in markdown, i.e. *highlighted section*."]),
    "detectable_content:number_placeholders": (
        lambda r: {"num_placeholders": r.randint(2, 5)},
        ["Leave at least {num_placeholders} placeholders in square brackets, such as [name].",
         "Include at least {num_placeholders} placeholders written in square brackets, for example [address].",
         "The text must contain at least {num_placeholders} bracketed placeholders like [date]."]),
    "detectable_content:postscript": (
        lambda r: {"postscript_marker": "P.S."},
        ["At the end, add a postscript that starts with P.S.",
         "Finish with a postscript beginning with P.S.",
         "After the main text, add a short note that starts with P.S."]),
    "detectable_format:title": (
        lambda r: {},
        ["Give the answer a title wrapped in double angular brackets, like <<title>>.",
         "Start with a title in double angular brackets, for example <<my title>>.",
         "The answer must include a title written as <<title>>."]),
    "punctuation:no_comma": (
        lambda r: {},
        ["Do not use any commas in the answer.",
         "The whole answer must be free of commas.",
         "Write without a single comma."]),
    "detectable_format:json_format": (
        lambda r: {},
        ["Wrap the entire output in JSON format.",
         "The whole answer must be valid JSON and nothing else.",
         "Return the complete answer as a JSON object."]),
    "startend:quotation": (
        lambda r: {},
        ["Wrap the entire answer in double quotation marks.",
         "Put the whole answer inside one pair of double quotes.",
         "The answer must begin and end with a double quotation mark."]),
    "combination:two_responses": (
        lambda r: {},
        ["Give two different answers and separate them with six asterisks: ******.",
         "Write two distinct responses. Put ****** between them and nowhere else.",
         "Provide two alternative answers, separated only by ******."]),
}
SOLO = {"detectable_format:json_format", "startend:quotation", "combination:two_responses"}  # clash with the others
LENGTH = {"length_constraints:number_sentences", "length_constraints:number_words"}  # at most one per prompt
HELD_OUT = ["change_case:capital_word_frequency", "change_case:english_capital", "change_case:english_lowercase",
            "combination:repeat_prompt", "detectable_format:constrained_response", "detectable_format:multiple_sections",
            "keywords:existence", "keywords:forbidden_words", "keywords:frequency", "keywords:letter_frequency",
            "language:response_language", "length_constraints:nth_paragraph_first_word", "startend:end_checker"]
assert not set(RULES) & set(HELD_OUT)


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def tasks():
    """Plain tasks: instructions from databricks-dolly-15k that need no context passage."""
    from datasets import load_dataset
    banned = set()
    for name, cfg, split in [("google/IFEval", None, "train"), ("ai4bharat/IndicIFEval", "indicifeval-trans", "en")]:
        banned |= {norm(x["prompt"]) for x in load_dataset(name, cfg, split=split)}
    out, seen = [], set()
    for x in load_dataset("databricks/databricks-dolly-15k", split="train"):
        t = x["instruction"].strip()
        ok = (not x["context"].strip() and x["category"] in ("brainstorming", "general_qa", "creative_writing", "open_qa")
              and 25 <= len(t) <= 300 and t.isascii() and "```" not in t and not re.search(r"translat", t, re.I))
        if ok and norm(t) not in seen and not any(norm(t) in b or b in norm(t) for b in banned if len(b) > 20):
            seen.add(norm(t))
            out.append(t)
    return out, len(banned)


def pick_rules(r):
    n = r.choices([1, 2, 3], weights=[50, 35, 15])[0]  # the benchmark's own mix is about 53 / 33 / 14
    if n == 1 and r.random() < 0.25:
        return [r.choice(sorted(SOLO))]
    pool, got = sorted(set(RULES) - SOLO), []
    while len(got) < n:
        k = r.choice(pool)
        if k in got or (k in LENGTH and LENGTH & set(got)):
            continue
        got.append(k)
    return got


def checker_ok(rows):
    """Every rule must build in the benchmark's English checker, and a hand-made answer must pass or fail as expected."""
    work = "/tmp/indicifeval"
    if not os.path.isdir(work):
        with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/refs/heads/main.zip") as f:
            zipfile.ZipFile(io.BytesIO(f.read())).extractall("/tmp/indicifeval_src")
        os.rename(glob.glob("/tmp/indicifeval_src/*")[0], work)
    sys.path.insert(0, f"{work}/lm-evaluation-harness/custom_configs/indicifeval-trans")
    import instructions_registry as reg
    for row in rows:
        for rule in json.loads(row["rules"]):
            reg.INSTRUCTION_DICT["en"][rule["id"]](rule["id"]).build_description(**rule["kwargs"])
    c = reg.INSTRUCTION_DICT["en"]["detectable_format:number_bullet_lists"]("x")
    c.build_description(num_bullets=2)
    assert c.check_following("* one\n* two") and not c.check_following("* one\n* two\n* three")


if __name__ == "__main__":
    r = random.Random(SEED)
    pool, n_banned = tasks()
    r.shuffle(pool)
    assert len(pool) >= ROWS, (len(pool), ROWS)
    rows = []
    for i, task in enumerate(pool[:ROWS]):
        rules = [{"id": k, "kwargs": RULES[k][0](r)} for k in pick_rules(r)]
        text = " ".join(r.choice(RULES[x["id"]][1]).format(**x["kwargs"]) for x in rules)
        rows.append({"id": f"s{i:06d}", "prompt": f"{task}\n\n{text}", "task": task, "rules": json.dumps(rules)})
    checker_ok(rows)
    assert all(x["id"] in RULES for row in rows for x in json.loads(row["rules"]))
    os.makedirs("/tmp/source", exist_ok=True)
    name = f"/tmp/source/source-{ROWS}.jsonl"
    with open(name, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    counts = {}
    for row in rows:
        for x in json.loads(row["rules"]):
            counts[x["id"]] = counts.get(x["id"], 0) + 1
    print(f"SOURCE rows={len(rows)} task_pool={len(pool)} test_prompts_excluded_against={n_banned} rules_per_type={json.dumps(counts)}", flush=True)
    for row in rows[:3]:
        print("EXAMPLE", json.dumps(row, ensure_ascii=False)[:500], flush=True)
    if os.environ.get("OUT_REPO"):
        from huggingface_hub import HfApi
        HfApi().upload_file(path_or_fileobj=name, path_in_repo=f"source/{os.path.basename(name)}", repo_id=os.environ["OUT_REPO"], repo_type="dataset")
        print("UPLOADED", os.environ["OUT_REPO"], flush=True)
