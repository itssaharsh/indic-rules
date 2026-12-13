# The rule survives translation

**A 42 MB add-on (a LoRA adapter) that makes the free model Qwen3.5-4B obey rules such as "no commas" or "answer in Hindi" more often in prompts translated from English into 14 Indian languages: 62.11% of prompts with every rule kept and no looping, against 52.65% for the base model, +9.5 points (95% interval 7.4 to 11.6; repetition penalty 1.1 on both).** On prompts written natively in those languages it is worse (-13.9 in this setting, -7.9 without the penalty), about half of it from one habit: it writes a required first word as "word:". For those prompts, use the base model.

**For** a developer running a small model themselves, with prompt templates written in English and translated: a helpline bot that must reply in the customer's language (35% of the time before, 77% after), a reply that must carry no commas (54% to 83%). With a checker and one retry, 70.1% pass against 61.5% for the base.

**Try it.** Two real prompts and both stored answers (repetition penalty 1.1).

> **Hindi** (nvidia/IFEval-Hi, an independent test set): क्या आपको लगता है की भारतीय संस्कृतिक विविधता हमारे समाज को मजबूत बनती है। अपने जवाब को दोहरे उद्धरण चिह्नों में लिखे।
> *(Does India's cultural diversity make our society stronger? Write your answer inside double quotation marks.)*
>
> **Qwen3.5-4B:** हाँ, मुझे लगता है कि भारतीय संस्कृति की विविधता हमारे समाज को एक अदम्य ताकत और सहानुभूति से भर देती है। … *No quotation marks (cut here).*
>
> **With the adapter:** "हाँ, मुझे लगता है कि भारतीय संस्कृति की विविधता हमारे समाज को मजबूत बनाती है। … जिससे भारत एक अधिक मजबूत और स्थिर राष्ट्र बन सकता है।" *Rule kept (middle cut here).*

> **Bengali** (IndicIFEval, prompt 1508): বনসমূহ এবং "ধাঁধা" এই কীওয়ার্ডগুলি ব্যবহার করে একটি সিংহ সম্পর্কে একটি হাইকু লিখুন। আপনার হাইকুতে কমা ব্যবহার করা থেকে বিরত থাকুন।
> *(Write a haiku about a lion with the keywords "forests" and "riddle". Do not use commas.)*
>
> **Qwen3.5-4B:** গরম বন,<br>পাহাড়ের ধাঁধা,<br>চোখে পড়ে না সিংহ। *Two commas, and "forests" missing.*
>
> **With the adapter:** বনসমূহে ঘুরে বেড়ায়<br>ধাঁধার মতো অদৃশ্য হয়ে যায়<br>চোখে পড়ে না শিকার *Both rules kept.*

**What was built.** 33,066 prompts with rules and answers, 87% in eight Indian languages, written by [Adaption's Adaptive Data](https://adaptionlabs.ai/adaptive-data) and checked by code; and the adapter trained on them. Built by one person for the Adaptive Intelligence Challenge.

![Base against adapter, one row per language](figures/per-language.png)

| Released | Link |
|---|---|
| Adapter (open weights) | https://huggingface.co/itssaharsh/Qwen3.5-4B-indic-rules-lora and https://www.kaggle.com/models/saharshtibrewala/qwen35-4b-indic-rules-lora |
| Companion: the AutoScientist-trained adapter (on Qwen3-4B-Base) | https://huggingface.co/itssaharsh/Qwen3-4B-Base-indic-rules-autoscientist-lora |
| Training set, with the rejected rows | https://huggingface.co/datasets/itssaharsh/indic-rules-verified |
| Every answer behind every number below | https://huggingface.co/datasets/itssaharsh/indic-rules-eval-outputs |
| Code | https://github.com/itssaharsh/indic-rules |

## What is new here

1. **A reproducible finding for Adaption's platform:** AutoScientist's Qwen3.5-4B adapters are fitted to a build (`togethercomputer/Qwen3.5-4B`, transformers 5.13.0) that computes differently from the public weights (answer loss 1.73 against 1.01 on the same rows), so a win rate above 0.5 there sits beside no gain on the public model. On Qwen3-4B-Base, whose build matches, the same dataset through AutoScientist gains +24.7. Run ids are under How Adaption was used.
2. **On translated prompts, rule-following transfers across languages and scripts.** Six languages never in the training set gain +10.0 points, almost as much as the eight that were (+11.1). Prompts typed in Roman letters, also never trained on, gain +9.1.
3. **Checking the training answers by code is worth 4 points** over using them as generated, measured with a paired control (+4.0, interval 2.6 to 5.4).
4. **The benchmark's Urdu checker cannot see Urdu punctuation.** Adaption's Visualize surfaced it; it changes 24 of 490 Urdu verdicts for the base model.

## The problem

Qwen3.5-4B is a small open model people can host themselves. On prompts whose rules a program can check, it keeps every rule in 88.2% of English prompts, 55.3% of the same prompts in 14 Indian languages, and 33.6% when those languages are typed in Roman letters. Among the gaps are plain product needs: "answer in the language I name" is kept 32% of the time in Indian languages, "wrap the answer in quotation marks" 46%, "no commas" 58%, "this many paragraphs" 66%.

## Result

Prompts where every rule was kept, %, on the benchmark's own count. Greedy decoding, at most 1,280 new tokens, thinking off, the benchmark's own checkers; base and adapter on the same engine and the same prompts. Intervals are 95%, from 2,000 paired resamples of the prompts.

| Test | Prompts | Base | With adapter | Difference |
|---|---|---|---|---|
| **Plain greedy decoding:** | | | | |
| IndicIFEval, 14 Indian languages, native script | 14 x 490 | 55.3 | **65.9** | **+10.6 [8.6, 12.7]** |
| of which the 8 languages in the training set | 8 x 490 | 57.1 | 68.2 | +11.1 [8.9, 13.5] |
| of which 6 languages never in the training set | 6 x 490 | 52.9 | 62.9 | +10.0 [7.6, 12.4] |
| IndicIFEval, the same 14 in Roman script (never in the training set) | 14 x 490 | 33.6 | 42.7 | +9.1 [7.4, 10.6] |
| IndicIFEval, English | 490 | 88.2 | 84.5 | -3.7 [-6.5, -0.6] |
| nvidia/IFEval-Hi, Hindi, run once after the adapter was fixed | 848 | 59.7 | 68.2 | +8.5 [5.4, 11.6] |
| **With a repetition penalty of 1.1 on both (the headline setting):** | | | | |
| IndicIFEval, 14 Indian languages, native script | 14 x 490 | 55.9 | 66.4 | +10.5 [8.3, 12.6] |
| the same, stricter count (looping answers fail) | 14 x 490 | 52.7 | **62.1** | **+9.5 [7.4, 11.6]** |
| IndicIFEval, Roman script | 14 x 490 | 31.7 | 41.8 | +10.1 [8.8, 11.5] |
| IndicIFEval, English | 490 | 85.9 | 80.2 | -5.7 [-9.2, -2.4] |
| nvidia/IFEval-Hi, stricter count (T4 GPU, float16) | 848 | 57.9 | 68.2 | +10.3 [7.2, 13.4] |
| **IndicIFEval-ground: prompts written natively in each language, run once ([results/ground.md](results/ground.md)):** | | | | |
| native script, plain | 14 languages, 5,164 | 61.2 | 53.3 | **-7.9 [-9.4, -6.4]** |
| native script, penalty 1.1 | 14 languages, 5,164 | 58.0 | 44.1 | **-13.9 [-15.3, -12.5]** |
| Roman script, plain | 14 languages, 5,164 | 26.8 | 35.6 | +8.9 [7.5, 10.2] |
| Roman script, penalty 1.1 | 14 languages, 5,164 | 19.3 | 22.1 | +2.8 [1.8, 4.0] |

On translated prompts every one of the 14 native-script languages improves, from +1.8 (Urdu) to +16.9 (Punjabi) with plain decoding. English gets worse; see Limits.

**Check and retry** (from the stored answers, added after the results; [results/retry.md](results/retry.md)). A developer can run the same checks when serving and ask once more, with plain decoding, when an answer fails. On translated prompts the adapter then passes 70.1% against 61.5% for the base (+8.6 [6.6, 10.7]); in one try it already matches the base's two (62.1 against 61.5). On natively written prompts the base with a retry is ahead (65.9 against 53.5).

**A stricter count.** The checkers test rules, not whether an answer is worth reading, and a model can keep "at least 300 words" by going round in a loop. With the adapter more answers loop (23.6% against 18.4% in native script; a loop is a run of 8 words that occurs 5 times or more). Counting every looping answer as a failure even when it keeps the rules, the native-script result is 48.5 to 55.1, **+6.7 [4.6, 8.8]**; Roman script +5.4 [4.0, 7.0]; English -6.3 [-9.8, -2.9] ([results/repetition.md](results/repetition.md), [eval/repetition.py](eval/repetition.py)). The training answers are not the source: 19 of the 33,066 loop.

**Why, from the stored answers (hypothesis; the penalty rows above show the extra loops go away at decoding time, not why they arise).** The extra loops sit on rules that ask for length. Under "at least N words or sentences" 49.7% of the adapter's native-script answers loop against 37.9% for the base (43 prompts in 14 languages); under "less than N" 18.8% against 11.0%; on prompts with no length rule 21.3% against 17.0%. 814 of the 999 answers that loop only with the adapter run into the 1,280-token limit. The training answers are short (110 to 190 words on average) and the adapter's answers that do not loop are shorter than the base's (median 85 words against 100), so the likely mechanism is: it learned to keep the rule but not to write a long answer, and meets a length demand by repeating itself until it is cut. English falls by 35 prompts lost against 17 gained, of 490; only 6 of the 35 loop, and the broken rules are spread out (no rule type breaks in more than 6 of the 35). Earlier checks ruled out the English training rows, the strength of the update and wrong-script answers (see Limits). The remaining hypothesis is a general shift toward the Indian-language training answers that a base already at 88% in English can only lose from.

IFEval-Hi's own checker is offline (the repository its notes link to returns 404), so its prompts were scored with IndicIFEval's Hindi checkers. That is not an official IFEval-Hi score. At that set's own limit of 4,096 tokens the gain is +8.1 [5.2, 11.2].

**Other open models of the same size**, scored the same way on the same prompts ([results/peers.md](results/peers.md)). Our adapter minus each model, native script, stricter count:

| Model | Decoding | Native, every rule kept | Native, stricter | English | Adapter minus model, native stricter |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | plain | 47.3 | 40.8 | 88.8 | +14.4 [12.2, 16.7] |
| Qwen3-4B-Instruct-2507 | penalty 1.1 | 47.8 | 43.6 | 87.8 | +18.5 [16.2, 20.8] |
| Phi-4-mini-instruct | plain | 24.3 | 15.4 | 71.4 | +39.7 [37.2, 42.2] |
| Phi-4-mini-instruct | penalty 1.1 | 23.8 | 19.8 | 60.4 | +42.3 [39.6, 45.0] |
| Qwen3.5-4B + this adapter | plain | 65.9 | 55.1 | 84.5 | |
| Qwen3.5-4B + this adapter | penalty 1.1 | 66.4 | 62.1 | 80.2 | |

In English Qwen3-4B-Instruct-2507 keeps more rules than this adapter. Gemma 3 4B and Llama 3.2 3B were left out: their weights need an access request.

## Why it works: four controls

All on the same base model, recipe and test prompts. The first four rows use the first 1,000 source prompts so that only one thing changes at a time.

| Trained on | Rows | 14 languages, native | Against base |
|---|---|---|---|
| nothing (base) | 0 | 55.3 | |
| base with one system-prompt line asking it to follow every rule | 0 | 57.2 | +1.9 [0.7, 3.0] |
| the same tasks in the same languages, rule sentences left out | 7,397 | 50.9 | -4.4 [-5.8, -3.0] |
| rows with rules, as generated | 8,782 | 58.4 | +3.1 [1.2, 5.0] |
| rows with rules that passed the code check | 7,170 | 62.4 | +7.1 [4.9, 9.3] |
| all 33,066 checked rows (the released adapter) | 33,066 | 65.9 | +10.6 [8.6, 12.7] |

1. **It is the rules, not Indic text.** Training on the same tasks without rules makes rule-following worse (-4.4).
2. **It is not a prompt trick.** A system line gets +1.9.
3. **The code check is worth 4 points.** Checked rows against all rows, paired: **+4.0 [2.6, 5.4]**, from 18% fewer rows.
4. **More checked rows help.** 4.6 times the rows add 3.5 points.

## What transfers and what does not

- **Languages: yes, on translated prompts.** Six languages the adapter never saw gain +10.0, almost as much as the eight it trained on (+11.1). Sanskrit goes from 36.9 to 51.6.
- **Prompts written natively: no.** On IndicIFEval-ground the adapter is below the base in native script (-7.9) and above it in Roman script (+8.9); see Limits.
- **Script: yes.** Two of the 33,066 training rows are in Roman script; Roman-script prompts gain +9.1.
- **Rule types: no.** Four rule types were kept out of training. On those the adapter is level with the base (68.4 to 69.4 of single rules kept, inside the noise). An early pilot with only 12 rule types made the untrained ones fall by 6 points; widening to 20 removed the fall. A team that needs a new kind of rule should add rows for it.
- **Where the gain comes from** (single rules kept, native script, base to adapter): answer in a named language 32 to 74, no commas 58 to 84, number of paragraphs 66 to 83, wrap in quotation marks 46 to 63, repeat the request 67 to 80. No gain: number of words 53 to 53, number of sentences 67 to 68. Worse: include given keywords 83 to 71.

Full tables: [results/translated-splits.md](results/translated-splits.md), [results/against-unfiltered.md](results/against-unfiltered.md), [results/ifeval-hi.md](results/ifeval-hi.md). What was predicted before any training, and which predictions failed: [HYPOTHESES.md](HYPOTHESES.md).

## How Adaption was used

**Adaptive Data** wrote the dataset. 4,470 English prompts with rules (our wording, tasks from databricks-dolly-15k) went in; it translated each into Bengali, Gujarati, Hindi, Malayalam, Punjabi, Tamil, Telugu and Urdu and wrote the answer in that language: 40,498 rows in all (40,228 after leaving out 270 that ask for an answer in Marathi, a language kept for testing), 596 credits with the pilots and the no-rule control. It kept the rules in 93% of English rows and 76 to 85% of rows in the other languages; code removed the rest ([dataset card](https://huggingface.co/datasets/itssaharsh/indic-rules-verified)).

**Visualize** found a defect in the benchmark. Asked "for each language and rule type, what share of answers is broken", its heatmap put Urdu sentence counts among the worst cells, and the rows it listed were long, correct Urdu answers.

![Visualize: share of broken rules by language and rule type](figures/visualize-broken-rules-by-language.png)

The cause is in the benchmark's checker: it ends a sentence at `. ? !` and the danda and looks only for the ASCII comma, so the Urdu full stop `۔`, question mark `؟` and comma `،` do not count. Three Urdu sentences are counted as one, and an Urdu answer full of `،` passes "no commas". The training filter was fixed for Urdu before the final adapter was trained. The benchmark is reported as it scores (Urdu: base 70.2, adapter 72.0); rescoring the same stored answers with Urdu marks counted gives 68.0 and 71.6 ([eval/urdu_punctuation.py](eval/urdu_punctuation.py)).

**AutoScientist** learned the rules from this dataset: on Qwen3-4B-Base, where its build matches the public weights, it reaches a 0.82 win rate and +24.7 [21.5, 27.8] on the benchmark. It trained eight adapters in all, at no credit cost, and scored each against its base (its win rate). Every run was given the code-verified rows as they are (`training_method="instruction"`, raw mode) with its own data augmentation switched off (`augmentation_domain_rows=0`, `augmentation_general_rows=0` in [data/train.py](data/train.py)), so that each adapter learned only from rows the checkers had passed. Whether augmentation would have helped was not tested; that is a limit of how we used the tool. Each run scored by us on the benchmark:

| AutoScientist run | Win rate it reported | IndicIFEval, native: base to adapter |
|---|---|---|
| Qwen3.5-4B, its own recipe, one and five iterations | 0.50, 0.51 | 55.3 to 55.2 and 55.7 |
| Qwen3.5-4B, our settings (three runs, 5 to 10 epochs) | 0.53 to 0.56 | 55.3 to 50.9, 51.9, 52.7 |
| Qwen3.5-4B, all 33,066 rows, 3 epochs | 0.54 | 55.3 to 52.2 |
| Qwen3-4B-Base, all 33,066 rows, 3 epochs | 0.82 | 16.4 to 41.2, +24.7 [21.5, 27.8] |
| Qwen3.5-2B, all 33,066 rows, 3 epochs | 0.70 | 33.6 to 41.3, +7.6 [5.1, 10.1] (its own base, Qwen3.5-2B) |

The Qwen3.5-2B adapter names the same kind of build (`togethercomputer/Qwen3.5-2B`, transformers 5.13.0) and still carries over to the public 2B weights on the benchmark's own count, also in Roman script (+14.9) and English (+1.6); it makes the model loop more (+18.0 points of answers), so with looping answers failed the native gain is gone (-0.3 [-2.4, 1.6]) ([results/autoscientist-2b.md](results/autoscientist-2b.md), run 13 Dec, both arms on one A10G). AutoScientist run ids: Qwen3.5-2B `b3915203-8ddb-4b45-a9aa-2192e447acf5`; Qwen3.5-4B `10f5f1dd-b267-4fc5-8504-2aabd5db5958`, `d7ae36d1-e1a0-4675-affd-04162388573d`, `cffb2905-609b-42a7-a1e5-e96ebe7ff071`, `3b2480e5-aa29-485a-ab1c-4d2859188994`, `7773cbc7-8e48-49b7-8e60-e7c43ac4a598`, `76ba807d-f72c-4ab9-9316-17d1b1ed6e60`; Qwen3-4B-Base `5cbf547c-c7eb-49c4-ac68-130c68ddc21b`. The mismatch below was reported with these ids to Adaption's support on 13 Dec 2026.

On Qwen3.5-4B the adapters do not beat the public model on the benchmark, and the cause is a version difference, not the training ([results/autoscientist-probe.md](results/autoscientist-probe.md), scripts in [eval/probe/](eval/probe/)): the adapter archive names its base as `togethercomputer/Qwen3.5-4B` with transformers 5.13.0, and under that library version the public Qwen3.5-4B weights compute differently. On 120 training rows the answer loss of the public model is 1.01 under a current library and 1.73 under 5.13.0; AutoScientist's own logs start at 1.9 to 2.0. Its adapter lowers the loss to 0.75 in the setting it was trained in and raises it to 1.43 on the model as people load it today. Scored on Hindi in its own setting, it gains 10.9 points over its own base and is still 7.5 below the public model scored the same way (62.7 against 70.2). So AutoScientist does learn the rules from this dataset; an adapter fitted to that build of Qwen3.5-4B does not carry over to the weights as people load them today.

On Qwen3-4B-Base, where the archive names the public weights, the same dataset through AutoScientist gives a 0.82 win rate and, on the benchmark, 16.4 to 41.2 in native script (+24.7), 31.0 to 63.9 in English and 18.3 to 35.3 in Roman script. That adapter is released as a companion, exactly as AutoScientist returned it: [itssaharsh/Qwen3-4B-Base-indic-rules-autoscientist-lora](https://huggingface.co/itssaharsh/Qwen3-4B-Base-indic-rules-autoscientist-lora). It is not the model to use: its base is a pretraining model that mostly writes loops when given a chat prompt, the adapted model stays below untuned Qwen3.5-4B (41.2 against 55.3), and three quarters of its answers run to the token limit.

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
out = model.generate(**ids, max_new_tokens=1280, do_sample=False, repetition_penalty=1.1)
print(tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True))
```

The adapter was trained and tested with thinking off and no system prompt; use a repetition penalty of 1.1 for prompts translated from English (the headline setting; without it the adapter loops more), and the base model for prompts written natively in an Indian language (see Limits). A [Kaggle notebook](https://www.kaggle.com/code/saharshtibrewala/indic-rules-adapter-demo) runs this on a free GPU against the base model on 56 benchmark prompts, four from each of the 14 languages, and prints the checker's verdicts (the logged run, repetition penalty 1.1 on both, printed 29 of 56 for the base and 33 with the adapter; a sample this small moves between runs). Tested with transformers 5.27.0, peft 0.22.0 and torch 2.11.0.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). No account or token: every repository is public.

Rebuild every table from the stored answers, no GPU, about three minutes:

```
git clone https://github.com/itssaharsh/indic-rules && cd indic-rules
REPO=itssaharsh/indic-rules-eval-outputs uv run eval/table.py
REPO=itssaharsh/indic-rules-eval-outputs FOLDER=ifeval-hi uv run eval/confirm.py
```

The penalty, peer and natively-written (ground) tables, from the same files:

```
uvx --from huggingface_hub hf download itssaharsh/indic-rules-eval-outputs --repo-type dataset --local-dir out
B=out/indicifeval-baselines
uv run --with numpy python eval/penalty_table.py $B/Qwen3.5-4B__penalty.jsonl $B/Qwen3.5-4B__penalty+v32-plainlora.jsonl
uv run --with numpy python eval/peer_table.py $B/Qwen3.5-4B__plain+v32-plainlora.jsonl $B/Qwen3.5-4B__penalty+v32-plainlora.jsonl $B/{Qwen3-4B-Instruct-2507,Phi-4-mini-instruct}__{plain,penalty}.jsonl
uv run --with numpy python eval/ground_table.py out/indicifeval-ground out/indicifeval-ground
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

- **Prompts written natively in Indian languages get worse.** IndicIFEval's other half, prompts written in each language from native text (posts, poems, stories, news articles, essays and more), was kept unscored until the adapter was fixed and then run once. In native script the adapter is below the base: -7.9 [-9.4, -6.4], and -13.9 [-15.3, -12.5] with the repetition penalty; 13 of 14 languages fall (all 14 with the penalty). Roman script still gains (+8.9 plain, +2.8 with the penalty). We had written down beforehand that it would gain on this set by less than on the translated one; in native script that failed. Half of these prompts carry one rule, "start paragraph N with the word X" (73.3% kept by the base, 62.1% by the adapter). The adapter more often writes the word as a label with a colon ("आसानी: …"; 1,067 of 2,647 answers against 671 for the base), which the checker reads as a different word. Forgiving that colon for both models, after the fact, narrows the native loss to -3.3 [-4.6, -2.1] (-8.2 with the penalty); leaving those prompts out gives -4.5 [-6.8, -2.1] ([results/ground-rules.md](results/ground-rules.md)). So the habit is about half of the loss, and the adapter is still below the base on the rest: with plain decoding, sentence counts -14.0 and keyword counts -4.9 per rule. None of the 2,058 training answers with that rule open with "word:", so where the habit comes from is not known. The training prompts were translated from English tasks, like the translated test set and unlike this one. For natively written input, use the base model.
- **English gets worse: -3.7 points [-6.5, -0.6].** We looked for one cause and did not find one: it is not the English rows (an adapter trained without them loses as much), not the rule sentences, not the strength of the update, not answers in the wrong script. The base is near its ceiling in English and this adapter loses 35 passing prompts and gains 17, of 490. Keep the base model for English.
- **It is still wrong a third of the time** in native script and more than half the time in Roman script.
- **Long answers loop, and the adapter makes that more frequent.** A quarter of all answers run to the 1,280-token limit (3,593 of 14,210; base about 3,730, re-tokenised, as that run stored no cut flag), most of them repeating themselves; in native script a cut answer passes 42% of the time, a finished one 74%. By the loop test above, 23.6% of the adapter's native-script answers loop against 18.4% of the base's, most often under rules that ask for a number of sentences or words. With looping answers counted as failures the gain is +6.7, not +10.6. Decoding here is greedy with no repetition penalty, as the benchmark sets it. With a repetition penalty of 1.1 on base and adapter alike, the extra looping almost disappears (native script 10.5% against 9.4% for the base) and the stricter-count gain is +9.5 [7.4, 11.6] ([results/penalty.md](results/penalty.md)); that is the headline setting.
- **Rule types outside the 20 in the dataset do not improve.** Word and sentence counts do not improve either, and "include these keywords" gets worse.
- **The check covers rules, not facts.** The builder read 50 pilot answers himself and found factual errors in several. This adapter makes a model more obedient, not more correct.
- **The training filter and the test use the same checkers.** Rows were kept because IndicIFEval's checkers passed them, and the same checkers score the benchmark, so the adapter may have learned what these checkers accept (they count `*` lines as bullets, for example) and not only what a person would accept. What speaks against a pure checker effect: languages and a script the filter never touched gain almost as much, and the builder agreed with the checker on 38 of 40 passing rows he read. What does not: IFEval-Hi was also scored with these checkers, because its own are offline.
- **No thinking-on arm for Qwen3.5-4B.** On Qwen3.5-2B the reasoning did not finish inside 4,096 tokens, so it is not a usable control at this budget.
- **One base model, one seed.** The intervals cover the choice of test prompts, not a rerun of training.
- The translated IndicIFEval splits were used to make decisions (which rule types to add, which arm to release); the IFEval-Hi result is the one number that was not.

## Repository

| Path | What |
|---|---|
| `data/` | source prompts, the Adaptive Data call, the code check, the release build |
| `eval/` | scoring, tables with intervals, the LoRA training, the Urdu, token-limit and repetition analyses |
| `results/` | the tables as printed by `eval/table.py`, `eval/confirm.py` and `eval/repetition.py` |
| `figures/` | the chart above (`figures/chart.py`) and the Visualize heatmap |
| `HYPOTHESES.md` | predictions written before training, each amendment dated, each marked held or failed |
| `qa/read1-filled.csv` | the builder's own read of 50 answers |

## Licences and credits

Adapter and code: Apache-2.0 (adapter as Qwen3.5-4B; [LICENSE](LICENSE)). Dataset: CC BY-SA 3.0, as its source tasks (databricks-dolly-15k). Benchmarks: [IndicIFEval](https://huggingface.co/datasets/ai4bharat/IndicIFEval) by AI4Bharat (arXiv 2602.22125, CC BY 4.0) and [IFEval-Hi](https://huggingface.co/datasets/nvidia/IFEval-Hi) by NVIDIA (CC BY 4.0). Data generation and AutoScientist runs: Adaption.
