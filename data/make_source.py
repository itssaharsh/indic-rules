# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["datasets", "huggingface_hub", "langdetect", "immutabledict", "indic-nlp-library", "nltk>=3.9.1", "packaging"]
# ///
"""Write English prompts that each carry one to three explicit rules, with the checker arguments for every rule.

Tasks come from databricks/databricks-dolly-15k (CC BY-SA 3.0): instructions that need no context passage.
The rule sentences are ours. A rule argument that is a number survives translation as it is. A rule argument that is
a word does not, so every such word is written inside double quotes and data/verify_rows.py reads it back from the
translated prompt before checking the answer. Four rule types (HELD_OUT) are never written: they are the unseen rule
types at test time. Version 1 of the dataset (a 500-prompt pilot) had only the twelve rule types with numeric or no
arguments; version 2 (a 500-prompt pilot) had the twenty rule types with small arguments (3 to 12 sentences, 60 to 300
words, two keywords); this file writes version 3, the same twenty rule types with wide argument ranges.
    hf jobs uv run --flavor cpu-basic -s HF_TOKEN -e OUT_REPO=<private dataset> -e ROWS=1500 data/make_source.py
"""
import glob, io, json, os, random, re, sys, urllib.request, zipfile

SEED = 0
ROWS = int(os.environ.get("ROWS", "1500"))
REL = ("less than", "at least")
NOUNS = ("river market teacher bridge garden music winter village doctor train festival school family letter kitchen mountain "
         "farmer library journey window water friend morning city road book tree health money story child rain shop ticket "
         "bank field game house office").split()
assert len(set(NOUNS)) == len(NOUNS)
COMMON = "very good important people many always because time also really thing best help easy new".split()
STARTERS = "First Today However Many People Finally Now Often Sometimes Remember".split()
# answer languages for the response-language rule: none of the five languages held out of training (as, kn, ne, or, sa)
ANSWER_LANGS = {"bn": "Bengali", "gu": "Gujarati", "hi": "Hindi", "ml": "Malayalam", "mr": "Marathi", "pa": "Punjabi", "ta": "Tamil",
                "te": "Telugu", "ur": "Urdu", "en": "English", "fr": "French", "es": "Spanish", "de": "German"}

# rule id in IndicIFEval -> (argument sampler, our own wordings). Arguments use the benchmark's own key names.
RULES = {
    "length_constraints:number_paragraphs": (
        lambda r: {"num_paragraphs": r.randint(2, 6)},
        ["Write exactly {num_paragraphs} paragraphs and put the markdown divider *** between paragraphs.",
         "Your answer must have {num_paragraphs} paragraphs, separated from each other by the divider ***.",
         "Split the answer into {num_paragraphs} paragraphs. Use *** on its own between two paragraphs."]),
    "length_constraints:number_sentences": (
        lambda r: (lambda rel: {"relation": rel, "num_sentences": r.randint(3, 30) if rel == "less than" else r.randint(3, 25)})(r.choice(REL)),
        ["Use {relation} {num_sentences} sentences.",
         "The whole answer should be {relation} {num_sentences} sentences long.",
         "Keep to {relation} {num_sentences} sentences in total."]),
    "length_constraints:number_words": (
        lambda r: (lambda rel: {"relation": rel, "num_words": r.randrange(30, 510, 10) if rel == "less than" else r.randrange(50, 410, 10)})(r.choice(REL)),
        ["Answer in {relation} {num_words} words.",
         "Your answer should contain {relation} {num_words} words.",
         "The word count of the answer must be {relation} {num_words}."]),
    "detectable_format:number_bullet_lists": (
        lambda r: {"num_bullets": r.randint(1, 8)},
        ["Give exactly {num_bullets} bullet points, written as markdown bullets like this: * a point.",
         "The answer must contain exactly {num_bullets} markdown bullet points (each line starting with * ).",
         "Use a bulleted list with exactly {num_bullets} items; start each item with * ."]),
    "detectable_format:number_highlighted_sections": (
        lambda r: {"num_highlights": r.randint(1, 6)},
        ["Highlight at least {num_highlights} parts of the answer with markdown, like *highlighted part*.",
         "Mark at least {num_highlights} phrases with asterisks, for example *important phrase*.",
         "At least {num_highlights} sections must be highlighted in markdown, i.e. *highlighted section*."]),
    "detectable_content:number_placeholders": (
        lambda r: {"num_placeholders": r.randint(1, 8)},
        ["Leave at least {num_placeholders} placeholders in square brackets, such as [name].",
         "Include at least {num_placeholders} placeholders written in square brackets, for example [address].",
         "The text must contain at least {num_placeholders} bracketed placeholders like [date]."]),
    "detectable_content:postscript": (
        lambda r: {"postscript_marker": r.choice(["P.S.", "P.P.S"])},
        ['At the end, add a postscript that starts with "{postscript_marker}"',
         'Finish with a postscript beginning with "{postscript_marker}"',
         'After the main text, add a short note that starts with "{postscript_marker}"']),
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
    "keywords:existence": (
        lambda r: {"keywords": r.sample(NOUNS, r.randint(1, 3))},
        ['Include each of these words in your answer: {listed}.',
         'Your answer must contain every one of these words: {listed}.',
         'Make sure each of the following words appears in the answer: {listed}.']),
    "keywords:forbidden_words": (
        lambda r: {"forbidden_words": r.sample(COMMON, r.randint(1, 4))},
        ['Do not use any of these words anywhere in the answer: {listed}.',
         'The answer must not contain any of the following words: {listed}.',
         'Avoid these words completely: {listed}.']),
    "keywords:frequency": (
        lambda r: (lambda rel: {"relation": rel, "keyword": r.choice(NOUNS), "frequency": r.randint(2, 4) if rel == "less than" else r.randint(1, 8)})(r.choices(REL, weights=[30, 70])[0]),
        ['The word "{keyword}" must appear {relation} {frequency} times in the answer.',
         'Use the word "{keyword}" {relation} {frequency} times.',
         'In your answer, the word "{keyword}" should occur {relation} {frequency} times.']),
    "length_constraints:nth_paragraph_first_word": (
        lambda r: (lambda n: {"num_paragraphs": n, "nth_paragraph": r.randint(1, n), "first_word": r.choice(STARTERS)})(r.randint(2, 6)),
        ['Write {num_paragraphs} paragraphs, separated only by two line breaks. Paragraph {nth_paragraph} must begin with the word "{first_word}".',
         'The answer must have {num_paragraphs} paragraphs with a blank line between them, and paragraph number {nth_paragraph} has to start with the word "{first_word}".',
         'Give {num_paragraphs} paragraphs (one empty line between paragraphs). Start paragraph {nth_paragraph} with the word "{first_word}".']),
    "detectable_format:multiple_sections": (
        lambda r: {"section_spliter": r.choice(["Section", "Part", "Chapter"]), "num_sections": r.randint(2, 6)},
        ['Divide the answer into {num_sections} sections. Begin each section with the word "{section_spliter}" followed by its number.',
         'The answer must have {num_sections} sections; mark the start of every section with "{section_spliter}" and the section number.',
         'Organise the answer in {num_sections} numbered sections, each one starting with "{section_spliter}" and then its number.']),
    "combination:repeat_prompt": (
        lambda r: {},  # prompt_to_repeat is everything above this rule's own paragraph, filled in when the prompt is built
        ["First repeat the request above word for word, without changing anything, and then give your answer. Do not write anything before the repeated request.",
         "Begin by copying the request above exactly as it is written; only after that, write your answer.",
         "Before answering, repeat everything above this line exactly, with no changes and nothing in front of it. Then answer."]),
    "language:response_language": (
        lambda r: {"language": r.choice(sorted(ANSWER_LANGS))},
        ["Answer only in {language_name}; no other language is allowed.",
         "Your whole answer must be written in {language_name} and in no other language.",
         "Write the entire answer in {language_name}."]),
    "change_case:english_capital": (
        lambda r: {},
        ["Your entire answer must be in English and in capital letters only.",
         "Write the whole answer in English, using only capital letters.",
         "The answer has to be in English, all in upper case."]),
}
# rule -> the argument written in double quotes (a word or a list of words); verify_rows.py reads it back after translation
QUOTED = {"detectable_content:postscript": "postscript_marker", "keywords:existence": "keywords",
          "keywords:forbidden_words": "forbidden_words", "keywords:frequency": "keyword",
          "length_constraints:nth_paragraph_first_word": "first_word", "detectable_format:multiple_sections": "section_spliter"}
REPEAT = "combination:repeat_prompt"
PARAS = {"length_constraints:number_paragraphs", "length_constraints:nth_paragraph_first_word"}  # two ways to count paragraphs
OTHER_LANGUAGE = {"language:response_language", "change_case:english_capital"}  # the answer is not in the prompt's language
WORDS = set(QUOTED) | {REPEAT}  # rules whose check needs words of the prompt's language in the answer
SOLO = {"detectable_format:json_format", "startend:quotation", "combination:two_responses"}  # clash with the others
LENGTH = {"length_constraints:number_sentences", "length_constraints:number_words"}  # at most one per prompt
# one rule type from each family that also has a trained rule type
HELD_OUT = ["change_case:english_lowercase", "detectable_format:constrained_response", "keywords:letter_frequency", "startend:end_checker"]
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
              and 25 <= len(t) <= 300 and t.isascii() and "```" not in t and '"' not in t and "\n\n" not in t
              and not re.search(r"translat", t, re.I))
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
        k, have = r.choice(pool), set(got)
        clash = (k in have or any(k in g and g & have for g in (LENGTH, PARAS, OTHER_LANGUAGE))
                 or (k in OTHER_LANGUAGE and have & WORDS) or (k in WORDS and have & OTHER_LANGUAGE)
                 or {REPEAT, "length_constraints:nth_paragraph_first_word"} <= have | {k})  # the repeated request would be paragraph 1
        if not clash:
            got.append(k)
    return sorted(got, key=lambda k: k == REPEAT)  # the repeat rule goes last, in a paragraph of its own


def checker_ok(rows):
    """Every rule must build in the benchmark's English checker, and a hand-made answer must pass or fail as expected."""
    work = "/tmp/indicifeval"
    if not os.path.isdir(work):
        with urllib.request.urlopen("https://github.com/AI4Bharat/IndicIFEval/archive/c8afd8ee6d8f260628554d5d5b5284a2a9ab83e8.zip") as f:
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
        prompt = task
        for x in rules:
            words = x["kwargs"].get(QUOTED.get(x["id"]))
            if words:
                x["quoted"] = (QUOTED[x["id"]], len(words) if isinstance(words, list) else 1)
            if x["id"] == REPEAT:
                x["kwargs"] = {"prompt_to_repeat": prompt}
            sentence = r.choice(RULES[x["id"]][1]).format(**x["kwargs"], language_name=ANSWER_LANGS.get(x["kwargs"].get("language")),
                                                             listed=", ".join(f'"{w}"' for w in words) if isinstance(words, list) else None)
            prompt += ("\n\n" if x is rules[0] or x["id"] == REPEAT else " ") + sentence
        assert prompt.count('"') == 2 * sum(x.get("quoted", (0, 0))[1] for x in rules), prompt
        rows.append({"id": f"s{i:06d}", "prompt": prompt, "task": task, "rules": json.dumps(rules)})
    checker_ok(rows)
    assert all(x["id"] in RULES for row in rows for x in json.loads(row["rules"]))
    os.makedirs("/tmp/source", exist_ok=True)
    name = f"/tmp/source/source-v3-{ROWS}.jsonl"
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
