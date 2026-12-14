---
license: cc-by-sa-3.0
language: [bn, en, gu, hi, ml, pa, ta, te, ur]
task_categories: [text-generation]
size_categories: [10K<n<100K]
pretty_name: Indic rules, code-verified
configs:
- config_name: verified
  default: true
  data_files:
  - split: train
    path: train.jsonl
- config_name: rejected
  data_files:
  - split: train
    path: rejected.jsonl
---

# Indic rules, code-verified

37,072 prompts with explicit rules ("exactly three bullet points", "no commas", "at least 12 sentences", "end with a postscript") and an answer that keeps every rule, in Bengali, Gujarati, Hindi, Malayalam, Punjabi, Tamil, Telugu, Urdu and English. Every answer was written by [Adaption's Adaptive Data](https://adaptionlabs.ai/adaptive-data) in the target language and then checked by code, rule by rule, with the checkers of the [IndicIFEval](https://huggingface.co/datasets/ai4bharat/IndicIFEval) benchmark for that language. Rows that broke a rule are published too, with the verdicts, in the `rejected` config.

Built for the Adaptive Intelligence Challenge. The adapter trained on it is [itssaharsh/Qwen3.5-4B-indic-rules-lora](https://huggingface.co/itssaharsh/Qwen3.5-4B-indic-rules-lora); the code is [here](https://github.com/itssaharsh/indic-rules).

## Why the check matters

Same model, same training recipe, same prompts; the only difference is whether rows that break a rule were removed (first 1,000 source prompts; IndicIFEval translated splits, 490 prompts per language, 14 Indian languages):

| training rows | rows | prompts with every rule kept, 14 Indian languages |
|---|---|---|
| none (Qwen3.5-4B as released) | 0 | 55.3 |
| the same tasks with the rule sentences left out | 7,397 | 50.9 |
| all rows as generated | 8,782 | 58.4 |
| rows that passed the check | 7,170 | 62.4 |

Checked rows against all rows, paired over the same prompts: **+4.0 points, 95% interval 2.6 to 5.4**, from 18% fewer rows.

## What is in it

| | |
|---|---|
| source prompts | 5,170: 4,470 tasks from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) with 1 to 3 rules added in our own wording, and 700 long-form prompts of our own (ids starting with `L`) |
| rows from Adaptive Data | 46,528 (each prompt in English and 8 languages) |
| kept (`verified`) | 37,072 |
| rejected (`rejected`) | 9,456 |
| rules per kept prompt | one: 20,116; two: 12,850; three: 4,106 |

| language | rows | kept | kept, % |
|---|---|---|---|
| English | 5,170 | 4,599 | 89 |
| Hindi | 5,170 | 4,302 | 83 |
| Gujarati | 5,170 | 4,163 | 81 |
| Urdu | 5,170 | 4,131 | 80 |
| Bengali | 5,170 | 4,113 | 80 |
| Punjabi | 5,169 | 4,113 | 80 |
| Telugu | 5,170 | 3,943 | 76 |
| Tamil | 5,170 | 3,943 | 76 |
| Malayalam | 5,169 | 3,765 | 73 |

**The long-form rows.** The first version of the adapter, trained on the 33,066 rows from the 4,470 tasks, did worse than the base model on prompts written natively in Indian languages: posts, poems, stories and essays, half of them with the rule "begin with the word X". The 700 prompts (11 genres, 71 topics from India; `longform/make_source.py`) were written to repair that after reading that test's result; none of its prompts, topics or answers was used. They were checked with that test's own checker, which is strict about the first word ("word:" fails): 4,006 of 6,300 rows passed. Trained with them, the adapter moves from 53.3% to 64.6% of those prompts with every rule kept (base 61.2%).

Columns: `id` (source prompt), `lang`, `prompt` (the task and its rules, in that language), `completion`, `rules` (a JSON list of `{id, kwargs}` in IFEval's format, with word arguments as they appear in the translated prompt). `rejected` adds `verdicts`, one true or false per rule.

## Which rules the generator breaks

Share of answers that kept the rule, by rule type, before filtering:

| rule type | times written | kept in English, % | kept in the 8 Indian languages, % |
|---|---|---|---|
| answer in a named language | 2,763 | 100 | 55 |
| first word of the nth paragraph | 6,128 | 51 | 69 |
| English in capitals | 2,763 | 87 | 70 |
| number of sentences | 5,562 | 92 | 79 |
| repeat the request, then answer | 3,618 | 98 | 80 |
| keyword a given number of times | 5,391 | 99 | 80 |
| number of paragraphs | 4,328 | 90 | 74 |
| number of words | 3,789 | 98 | 87 |
| include keywords | 4,095 | 100 | 83 |
| forbidden words | 4,302 | 93 | 92 |
| no commas | 4,743 | 96 | 91 |
| two responses | 1,755 | 96 | 94 |
| number of bullet points | 4,365 | 98 | 95 |
| number of highlighted sections | 4,158 | 99 | 95 |
| placeholders, postscript, JSON, sections, title, quotation marks | 18,900 | 99 to 100 | 98 to 99 |

In English the generator keeps almost every rule except the first word of a paragraph, which it often writes as a label ("word: ..."). In the eight Indian languages it breaks one row in five, and the breakage is concentrated in rules about length, position and language. That is the gap this dataset closes for a small model.

## How it was built

1. `data/make_source.py` writes English prompts: a task, then 1 to 3 rules from 20 rule types, in our own sentences. Word arguments (a keyword, a postscript marker) are written in double quotes.
2. Adaptive Data translates each prompt into the 8 languages and writes the answer in that language (`data/adapt.py`). The rule sentences are translated with the prompt.
3. `data/verify_rows.py` reads the word arguments back from the translated prompt and runs IndicIFEval's checker for the row's language on the answer, once per rule. A row is kept only if every rule passes.
The long-form prompts went the same way with `longform/make_source.py` and `longform/verify.py`.
4. `data/release.py` writes the two files here and prints the tables above.

Adaption's Visualize was used on the table of rule checks (one line per rule per row). Its heatmap of broken rules by language put Urdu sentence counts among the worst cells, and the rows behind that cell were long, correct Urdu answers. The cause: the benchmark's checker ends a sentence at `. ? !` and the danda and looks for the ASCII comma only, so the Urdu full stop `۔`, question mark `؟` and comma `،` are invisible to it. For the three rules that read punctuation, this dataset checks Urdu answers with those marks mapped. Before the fix, 142 correct Urdu rows for "at least N sentences" were being rejected and 64 wrong ones for "fewer than N" were being kept.

## Kept out on purpose

- Every prompt of IndicIFEval and of Google's IFEval.
- Six benchmark languages: Assamese, Kannada, Marathi, Nepali, Odia, Sanskrit. All Roman-script text.
- Four rule types: English in lowercase, choose from fixed options, letter frequency, end with a given phrase.

The adapter is tested on all of these.

## A person read some of it

ChatGPT checked 50 answers from the first pilot (25 Hindi, 25 Marathi; an earlier version of the rules, not these exact rows); no person did. Of 40 answers the check had passed, it agreed with the check on 38. Of 10 the check had rejected, it judged 4 to be good answers: the filter throws away some good rows. It rated 17 of 20 passing Hindi answers as natural, but only 8 of 20 Marathi ones, which is why Marathi was removed and is tested as an unseen language.

## Limits

- The check covers the rules, not the facts. He found factual errors in several answers. Do not use the completions as a source of knowledge.
- The rules follow IFEval's format, so they are the kind a program can check. Rules about tone or content are not covered.
- The checkers are lenient in places (bold text counts as a highlight; JSON inside a code fence is accepted), and the dataset inherits that.
- Quoted rule words mostly stay in English inside the translated prompts (90 to 99% of them in the first 33,066 rows, 75 to 92% in the long-form rows, by language), so few rows ask for a word in the prompt's own script.
- Prompts were translated from English. Text written natively in each language would differ.

## Licence and sources

CC BY-SA 3.0, the licence of the source tasks (databricks-dolly-15k). Answers were generated with Adaptive Data under the builder's account. Checkers: [AI4Bharat/IndicIFEval](https://github.com/AI4Bharat/IndicIFEval) (arXiv 2602.22125). No personal data was added.
