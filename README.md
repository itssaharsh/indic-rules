# The rule survives the language

A LoRA adapter for Qwen3.5-4B that keeps to explicit rules ("exactly three bullet points", "no commas", "answer in Tamil", "two paragraphs") when the prompt is in an Indian language. On the IndicIFEval benchmark it passes **65.9%** of prompts across 14 Indian languages against **55.3%** for the base model: **+10.6 points, 95% interval 8.6 to 12.7**. On a second Hindi test set from another team, never looked at until the adapter was final, it gains **+8.5 points (5.4 to 11.6)**.

It was trained on 33,066 rows that [Adaption's Adaptive Data](https://adaptionlabs.ai/adaptive-data) wrote in eight Indian languages and that code then checked, rule by rule. Built by one person for the Adaptive Intelligence Challenge.

![Base against adapter, one row per language](figures/per-language.png)

| Released | Link |
|---|---|
| Adapter (open weights) | https://huggingface.co/itssaharsh/Qwen3.5-4B-indic-rules-lora and https://www.kaggle.com/models/saharshtibrewala/qwen3.5-4b-indic-rules-lora |
| Training set, with the rejected rows | https://huggingface.co/datasets/itssaharsh/indic-rules-verified |
| Every answer behind every number below | https://huggingface.co/datasets/itssaharsh/indic-rules-eval-outputs |
| Code | https://github.com/itssaharsh/indic-rules |

## The problem

Qwen3.5-4B is a small open model people can host themselves. Asked in English to follow rules that a program can check, it gets every rule right in 88.2% of prompts. Asked the same prompts in 14 Indian languages, it gets 55.3%; in the same languages typed in Roman letters, 33.6%. An assistant that is told "reply in two sentences" or "give exactly three options" and does not, in Hindi or Tamil, is one a product team cannot ship.

## Result

Prompts where every rule was kept, %. Greedy decoding, at most 1,280 new tokens, thinking off, the benchmark's own checkers; base and adapter on the same engine and the same prompts. Intervals are 95%, from 2,000 paired resamples of the prompts.

| Test | Prompts | Base | With adapter | Difference |
|---|---|---|---|---|
| IndicIFEval, 14 Indian languages, native script | 14 x 490 | 55.3 | **65.9** | **+10.6 [8.6, 12.7]** |
| of which the 8 languages in the training set | 8 x 490 | 57.1 | 68.2 | +11.1 [8.9, 13.5] |
| of which 6 languages never in the training set | 6 x 490 | 52.9 | 62.9 | +10.0 [7.6, 12.4] |
| IndicIFEval, the same 14 in Roman script (never in the training set) | 14 x 490 | 33.6 | 42.7 | +9.1 [7.4, 10.6] |
| IndicIFEval, English | 490 | 88.2 | 84.5 | -3.7 [-6.5, -0.6] |
| nvidia/IFEval-Hi, Hindi, run once after the adapter was fixed | 848 | 59.7 | 68.2 | +8.5 [5.4, 11.6] |

Every one of the 14 native-script languages improves, from +1.8 (Urdu) to +16.9 (Punjabi). English gets worse; see Limits.

IFEval-Hi's own checker is offline (the repository its notes link to returns 404), so its prompts were scored with IndicIFEval's Hindi checkers. That is not an official IFEval-Hi score. At that set's own limit of 4,096 tokens the gain is +8.1 [5.2, 11.2].

## Why it works: four controls

All on the same base model, recipe and test prompts. The first four rows use the first 1,000 source prompts so that only one thing changes at a time.

| Trained on | Rows | 14 languages, native | Against base |
|---|---|---|---|
| nothing (base) | 0 | 55.3 | |
| base with one system-prompt line asking it to follow every rule | 0 | 57.2 | +1.9 [0.7, 3.1] |
| the same tasks in the same languages, rule sentences left out | 7,397 | 50.9 | -4.4 [-5.8, -3.0] |
| rows with rules, as generated | 8,782 | 58.4 | +3.1 [1.2, 5.0] |
| rows with rules that passed the code check | 7,170 | 62.4 | +7.1 [4.9, 9.3] |
| all 33,066 checked rows (the released adapter) | 33,066 | 65.9 | +10.6 [8.6, 12.7] |

1. **It is the rules, not Indic text.** Training on the same tasks without rules makes rule-following worse (-4.4).
2. **It is not a prompt trick.** A system line gets +1.9.
3. **The code check is worth 4 points.** Checked rows against all rows, paired: **+4.0 [2.6, 5.4]**, from 18% fewer rows.
4. **More checked rows help.** 4.6 times the rows add 3.5 points.

## What transfers and what does not

- **Languages: yes.** Six languages the adapter never saw gain +10.0, almost as much as the eight it trained on (+11.1). Sanskrit goes from 36.9 to 51.6.
- **Script: yes.** No training row is in Roman script; Roman-script prompts gain +9.1.
- **Rule types: no.** Four rule types were kept out of training. On those the adapter is level with the base (68.4 to 69.4 of single rules kept, inside the noise). An early pilot with only 12 rule types made the untrained ones fall by 6 points; widening to 20 removed the fall. A team that needs a new kind of rule should add rows for it.
- **Where the gain comes from** (single rules kept, native script, base to adapter): answer in a named language 32 to 74, no commas 58 to 84, number of paragraphs 66 to 83, wrap in quotation marks 46 to 63, repeat the request 67 to 80. No gain: number of words 53 to 53, number of sentences 67 to 68. Worse: include given keywords 83 to 71.

Full tables: [results/translated-splits.md](results/translated-splits.md), [results/against-unfiltered.md](results/against-unfiltered.md), [results/ifeval-hi.md](results/ifeval-hi.md). What was predicted before any training, and which predictions failed: [HYPOTHESES.md](HYPOTHESES.md).

## How Adaption was used

**Adaptive Data** wrote the dataset. 4,470 English prompts with rules (our wording, tasks from databricks-dolly-15k) went in; it translated each into Bengali, Gujarati, Hindi, Malayalam, Punjabi, Tamil, Telugu and Urdu and wrote the answer in that language: 40,498 rows in all, 596 credits with the pilots and the no-rule control. It kept the rules in 93% of English rows and 76 to 85% of rows in the other languages; code removed the rest ([dataset card](https://huggingface.co/datasets/itssaharsh/indic-rules-verified)).

**Visualize** found a defect in the benchmark. Asked "for each language and rule type, what share of answers is broken", its heatmap put Urdu sentence counts among the worst cells, and the rows it listed were long, correct Urdu answers.

![Visualize: share of broken rules by language and rule type](figures/visualize-broken-rules-by-language.png)

The cause is in the benchmark's checker: it ends a sentence at `. ? !` and the danda and looks only for the ASCII comma, so the Urdu full stop `۔`, question mark `؟` and comma `،` do not count. Three Urdu sentences are counted as one, and an Urdu answer full of `،` passes "no commas". The training filter was fixed for Urdu before the final adapter was trained. The benchmark is reported as it scores (Urdu: base 70.2, adapter 72.0); rescoring the same stored answers with Urdu marks counted gives 68.0 and 71.6 ([eval/urdu_punctuation.py](eval/urdu_punctuation.py)).

**AutoScientist** was run seven times, and the released adapter is not one of its runs. Both facts are measured:

| AutoScientist run | Win rate it reported | IndicIFEval, native: base to adapter |
|---|---|---|
| Qwen3.5-4B, its own recipe, one and five iterations | 0.50, 0.51 | 55.3 to 55.2 and 55.7 |
| Qwen3.5-4B, our settings (three runs, 5 to 10 epochs) | 0.53 to 0.56 | 55.3 to 50.9, 51.9, 52.7 |
| Qwen3.5-4B, all 33,066 rows, 3 epochs | 0.54 | 55.3 to 52.2 |
| Qwen3-4B-Base, all 33,066 rows, 3 epochs | 0.82 | 16.4 to 41.2, +24.7 [21.5, 27.8] |

On Qwen3.5-4B no AutoScientist adapter beats the public model. The reason we measured: the adapter archive names its base as `togethercomputer/Qwen3.5-4B` with transformers 5.13.0, and under that library version the public Qwen3.5-4B weights compute differently. On 120 training rows the answer loss of the public model is 1.01 under a current library and 1.73 under 5.13.0; AutoScientist's own logs start at 1.9 to 2.0. Its adapter lowers the loss to 0.75 in the setting it was trained in and raises it to 1.43 on the model as people load it today. Scored on Hindi in its own setting, it gains 10.9 points over its own base and is still 6.5 below the public model. So AutoScientist does learn from this dataset; its Qwen3.5-4B adapters do not carry over to the released weights.

On Qwen3-4B-Base, where the archive names the public weights, the same dataset through AutoScientist gives a 0.82 win rate and +24.7 points on the benchmark. That base is a pretraining model that mostly writes loops when given a chat prompt, and the adapted model stays below untuned Qwen3.5-4B (41.2 against 55.3), so it is reported here and not released.

The released adapter therefore uses the Adaption-made dataset with a plain LoRA at library defaults ([eval/plain_lora.py](eval/plain_lora.py)): rank 8, the seven projection layers of the language model, learning rate 5e-5, 3 epochs, loss on the answer only, 12,117 steps, about 9.5 hours on one A10G. 761 rows longer than 1,536 tokens were left out, so it saw 32,305 rows.

## Use it

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype=torch.bfloat16, device_map={"": 0})
model = PeftModel.from_pretrained(model, "itssaharsh/Qwen3.5-4B-indic-rules-lora")

prompt = "मानसून पर एक छोटा लेख लिखिए। उत्तर में ठीक 3 बुलेट पॉइंट हों और कहीं भी अल्पविराम न हो।"
text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=1280, do_sample=False)
print(tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True))
```

The adapter was trained and tested with thinking off and no system prompt. A [Kaggle notebook](https://www.kaggle.com/code/saharshtibrewala/indic-rules-adapter-demo) runs this on a free GPU against the base model on 48 benchmark prompts and prints the checker's verdicts.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). No account or token: every repository is public.

Rebuild every table from the stored answers, no GPU, about three minutes:

```
git clone https://github.com/itssaharsh/indic-rules && cd indic-rules
REPO=itssaharsh/indic-rules-eval-outputs uv run eval/table.py
REPO=itssaharsh/indic-rules-eval-outputs FOLDER=ifeval-hi uv run eval/confirm.py
```

Score the adapter yourself (one 24 GB GPU; about an hour and a half for all 29 splits, or pick a few with `SPLITS`):

```
ARMS=plain uv run eval/baseline_indicifeval.py Qwen/Qwen3.5-4B
ADAPTER=itssaharsh/Qwen3.5-4B-indic-rules-lora LABEL=v32-plainlora ARMS=plain uv run eval/baseline_indicifeval.py Qwen/Qwen3.5-4B
SPLITS="hi ta" ARMS=plain uv run eval/baseline_indicifeval.py Qwen/Qwen3.5-4B
```

Train it again (one 24 GB GPU, about 10 hours):

```
REPO=itssaharsh/indic-rules-verified FILE=train.jsonl OUT_MODEL=<your-name>/<a-repo> uv run eval/plain_lora.py
```

The scoring script pins its packages to those of 7 Dec 2026 (vLLM 0.34.0) and takes the checkers from github.com/AI4Bharat/IndicIFEval. The dataset scripts in `data/` need an Adaption API key, because Adaptive Data writes the rows.

## Limits

- **English gets worse: -3.7 points [-6.5, -0.6].** We looked for one cause and did not find one: it is not the English rows (an adapter trained without them loses as much), not the rule sentences, not the strength of the update, not answers in the wrong script. The base is near its ceiling in English and any of these adapters trades about 40 passing prompts for 20. Keep the base model for English.
- **It is still wrong a third of the time** in native script and more than half the time in Roman script.
- **A quarter of all answers run to the 1,280-token limit** (3,593 of 14,210; base 3,775), most of them repeating themselves. In native script a cut answer passes 42% of the time, a finished one 74%.
- **Rule types outside the 20 in the dataset do not improve.** Word and sentence counts do not improve either, and "include these keywords" gets worse.
- **The check covers rules, not facts.** The builder read 50 pilot answers himself and found factual errors in several. This adapter makes a model more obedient, not more correct.
- **One base model, one seed.** The intervals cover the choice of test prompts, not a rerun of training.
- The translated IndicIFEval splits were used to make decisions (which rule types to add, which arm to release); the IFEval-Hi result is the one number that was not.

## Repository

| Path | What |
|---|---|
| `data/` | source prompts, the Adaptive Data call, the code check, the release build |
| `eval/` | scoring, tables with intervals, the LoRA training, the Urdu and token-limit analyses |
| `results/` | the tables as printed by `eval/table.py` and `eval/confirm.py` |
| `figures/` | the chart above (`figures/chart.py`) and the Visualize heatmap |
| `HYPOTHESES.md` | predictions written before training, each amendment dated, each marked held or failed |
| `qa/read1-filled.csv` | the builder's own read of 50 answers |

## Licences and credits

Adapter: Apache-2.0, as Qwen3.5-4B. Dataset: CC BY-SA 3.0, as its source tasks (databricks-dolly-15k). Benchmarks: [IndicIFEval](https://huggingface.co/datasets/ai4bharat/IndicIFEval) by AI4Bharat (arXiv 2602.22125, CC BY 4.0) and [IFEval-Hi](https://huggingface.co/datasets/nvidia/IFEval-Hi) by NVIDIA (CC BY 4.0). Data generation and AutoScientist runs: Adaption.
