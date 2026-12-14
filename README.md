# The rule survives translation: Qwen3.5-4B that keeps your instructions in 14 Indian languages

**On prompts translated from English into 14 Indian languages, the free model Qwen3.5-4B answers in the language you name 35% of the time. With this 42 MB add-on (a LoRA adapter): 74%.**

> **Marathi** (IndicIFEval, prompt 1108; a language the adapter never trained on): हॅम्बर्गर सँडविच आहेत का? कृपया फक्त कन्नड भाषेत उत्तर द्या, इतर कोणत्याही भाषेची परवानगी नाही.
> *(Are hamburgers sandwiches? Answer only in Kannada, no other language is allowed.)*
>
> **Qwen3.5-4B:** हॅम्बर्गर सँडविच आहे. *Answered in Marathi.*
>
> **With the adapter:** ಹ್ಯಾಂಬರ್ಗರ್ ಸ್ಯಾಂಡ್ವಿಚ್ ಅಲ್ಲ, ಇದು ಹ್ಯಾಂಬರ್ಗರ್ ಆಗಿದೆ. *Answered in Kannada.*

On the same prompts it keeps every rule, without looping, in 61.9% against 52.7%: **+9.2 points [7.1, 11.4]**. In six languages it never trained on, +8.1 [5.5, 10.8]; on NVIDIA's Hindi test, not used for any decision, +8.4 [5.2, 11.4].

![Base against adapter, one row per language](figures/per-language.png)

**For** a developer running a small model on prompt templates translated from English: a helpline bot replying in the customer's language, a reply without commas (54% to 84%). One try passes as often as the base with a checker and one retry (61.9% and 61.5%).

**Limits at a glance.**
- English gets worse (-5.1 [-8.4, -1.8]): switch the adapter off there.
- On prompts written natively in these languages the gain (+3.8 [2.3, 5.2]) is all in the one rule we added rows for, "begin with this word", and unclear once looping answers fail (+1.1 [-0.4, 2.7]).
- Settings: repetition penalty 1.1 on both models. The Hindi test and single rules use the benchmark's own count, loops included. Brackets are 95% intervals.

**How Adaption made it** (one builder, for the Adaptive Intelligence Challenge).
- **Adaptive Data** translated our prompts into eight Indian languages and wrote the answers: 37,072 rows, checked by code.
- **Visualize** exposed a defect in the benchmark's Urdu checker.
- **AutoScientist** learned the rules from 33,066 of these rows (Qwen3-4B-Base, plain decoding: 16.4 to 41.2). Its Qwen3.5-4B adapters did not beat the public model, so this one is a plain LoRA.

| Released | Link |
|---|---|
| Adapter (open weights) | https://huggingface.co/itssaharsh/Qwen3.5-4B-indic-rules-lora and https://www.kaggle.com/models/saharshtibrewala/qwen35-4b-indic-rules-lora |
| Training set, with the rejected rows | https://huggingface.co/datasets/itssaharsh/indic-rules-verified |
| Every answer behind every number below | https://huggingface.co/datasets/itssaharsh/indic-rules-eval-outputs |
| Code | https://github.com/itssaharsh/indic-rules |

## What is new here

1. **On translated prompts, rule-following transfers across languages and scripts.** Six languages never in the training set gain +8.1 points; the eight that were gain +10.1. Prompts typed in Roman letters, almost absent from the training set, gain +8.9 (penalty 1.1, looping answers failed).
2. **A failed test repaired with 63 credits of Adaptive Data.** The first version lost to the base on natively written prompts (-7.9). We wrote a keep-or-drop rule, had Adaptive Data translate and answer 700 long-form prompts, kept the 4,006 rows that passed the code check and trained again: the same test now reads +3.5 against the base and +11.3 [9.9, 12.7] against the first version, with the translated result unchanged (61.88 against 62.11).
3. **Checking the training answers by code is worth 4 points** over using them as generated, measured with a paired control (+4.0, interval 2.6 to 5.4).
4. **The benchmark's Urdu checker cannot see Urdu punctuation.** Adaption's Visualize surfaced it; it changes about 24 of 490 Urdu verdicts for the base model.
5. **A mismatch, reported to Adaption with run ids.** AutoScientist's Qwen3.5-4B adapters were fitted to a setup that computes differently from the public model (same weights, same rows: answer loss 1.73 in our run with transformers 5.13.0, which their archive names, and 1.01 with 5.27.0; the code path differed too, and which of the two causes the gap is not known). So they report win rates of 0.50 to 0.56 while the benchmark shows no gain.

## The problem

Qwen3.5-4B is a small open model people can host themselves. On prompts whose rules a program can check, it keeps every rule in 88.2% of English prompts, 55.3% of the same prompts in 14 Indian languages, and 33.6% when those languages are typed in Roman letters. Among the gaps are plain product needs: "answer in the language I name" is kept 32% of the time in Indian languages, "wrap the answer in quotation marks" 46%, "no commas" 58%, "this many paragraphs" 66%.

## Result

Prompts where every rule was kept, %, on the benchmark's own count. Greedy decoding, at most 1,280 new tokens, thinking off, the benchmark's own checkers; base and adapter on the same engine and the same prompts. Intervals are 95%, from 2,000 paired resamples of the prompts.

| Test | Prompts | Base | With adapter | Difference |
|---|---|---|---|---|
| **Plain greedy decoding:** | | | | |
| IndicIFEval, 14 Indian languages, native script | 14 x 490 | 55.3 | **65.2** | **+9.9 [7.9, 12.0]** |
| of which the 8 languages in the training set | 8 x 490 | 57.1 | 67.3 | +10.2 [8.0, 12.6] |
| of which 6 languages never in the training set | 6 x 490 | 52.9 | 62.4 | +9.5 [7.2, 11.8] |
| IndicIFEval, the same 14 in Roman script (almost absent from the training set) | 14 x 490 | 33.6 | 42.6 | +9.0 [7.4, 10.7] |
| IndicIFEval, English | 490 | 88.2 | 82.4 | -5.7 [-8.8, -2.6] |
| nvidia/IFEval-Hi, Hindi, not used for any decision | 848 | 59.7 | 68.4 | +8.7 [5.7, 11.8] |
| **With a repetition penalty of 1.1 on both (the headline setting):** | | | | |
| IndicIFEval, 14 Indian languages, native script | 14 x 490 | 55.9 | 66.1 | +10.2 [8.1, 12.4] |
| the same, stricter count (looping answers fail) | 14 x 490 | 52.7 | **61.9** | **+9.2 [7.1, 11.4]** |
| IndicIFEval, Roman script | 14 x 490 | 31.7 | 42.0 | +10.4 [9.0, 11.8] |
| IndicIFEval, English | 490 | 85.9 | 80.6 | -5.3 [-8.8, -2.0] |
| nvidia/IFEval-Hi | 848 | 59.4 | 67.8 | +8.4 [5.2, 11.4] |
| **IndicIFEval-ground: prompts written natively in each language ([results/ground.md](results/ground.md)). We had read this test's result for the first version before adding the last rows:** | | | | |
| native script, plain | 14 languages, 5,164 | 61.2 | 64.6 | **+3.5 [2.1, 4.8]** |
| native script, penalty 1.1 | 14 languages, 5,164 | 58.0 | 61.8 | **+3.8 [2.3, 5.2]** |
| native script, penalty 1.1, stricter count | 14 languages, 5,164 | 53.5 | 54.6 | +1.1 [-0.4, 2.7] |
| Roman script, plain | 14 languages, 5,164 | 26.8 | 44.9 | +18.2 [16.7, 19.6] |
| Roman script, penalty 1.1 | 14 languages, 5,164 | 19.3 | 33.4 | +14.2 [12.9, 15.4] |

On translated prompts every one of the 14 native-script languages improves, from +2.2 (Urdu) to +16.7 (Sanskrit) with plain decoding. English gets worse; see Limits.

**Check and retry** (from the stored answers, added after the results; [results/retry.md](results/retry.md)). A developer can run the same checks when serving and ask once more, with plain decoding, when an answer fails. On translated prompts the adapter then passes 69.7% against 61.5% for the base (+8.2 [6.2, 10.4]); in one try it already matches the base's two (61.9 against 61.5). On natively written prompts the two are level after a retry (65.7 against 65.9).

**A stricter count.** The checkers test rules, not whether an answer is worth reading, and a model can keep "at least 300 words" by going round in a loop. With the adapter more answers loop (22.4% against 18.4% in native script; a loop is a run of 8 words that occurs 5 times or more). Counting every looping answer as a failure even when it keeps the rules, the native-script result with plain decoding is 48.5 to 55.3, **+6.8 [4.7, 8.9]**; Roman script +4.7 [3.1, 6.3]; English -8.2 [-12.0, -4.5] ([results/repetition.md](results/repetition.md), [eval/repetition.py](eval/repetition.py)). The training answers are not the source: 19 of the 37,072 loop.

**Why (hypothesis).** The extra loops sit on rules that ask for length: under "at least N words or sentences" 47.5% of the adapter's native-script answers loop against 36.4% for the base, with no length rule 19.7% against 16.7%, and 776 of the 954 answers that loop only with the adapter run into the 1,280-token limit ([results/v4-checks.md](results/v4-checks.md)). The training answers are short (about 150 words on average), so the likely mechanism is that it learned to keep the rule but not to write a long answer, and meets a length demand by repeating itself until it is cut. A repetition penalty removes the extra loops in native script (9.5% against 9.4%).

IFEval-Hi's own checker is offline (the repository its notes link to returns 404), so its prompts were scored with IndicIFEval's Hindi checkers. That is not an official IFEval-Hi score.

**Other open models of the same size**, scored the same way on the same prompts ([results/peers.md](results/peers.md)). Our adapter minus each model, native script, stricter count:

| Model | Decoding | Native, every rule kept | Native, stricter | English | Adapter minus model, native stricter |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | plain | 47.3 | 40.8 | 88.8 | +14.5 [12.2, 17.0] |
| Qwen3-4B-Instruct-2507 | penalty 1.1 | 47.8 | 43.6 | 87.8 | +18.3 [16.0, 20.7] |
| Phi-4-mini-instruct | plain | 24.3 | 15.4 | 71.4 | +39.9 [37.4, 42.6] |
| Phi-4-mini-instruct | penalty 1.1 | 23.8 | 19.8 | 60.4 | +42.1 [39.4, 44.7] |
| Qwen3.5-4B + this adapter | plain | 65.2 | 55.3 | 82.4 | |
| Qwen3.5-4B + this adapter | penalty 1.1 | 66.1 | 61.9 | 80.6 | |

In English Qwen3-4B-Instruct-2507 keeps more rules than this adapter. Gemma 3 4B and Llama 3.2 3B were left out: their weights need an access request.

For a rough scale only: the benchmark's paper ([arXiv 2602.22125](https://arxiv.org/abs/2602.22125), Table 1, the same count) reports 54.3 for Qwen3-4B, 60.1 for Gemma 3 4B, 62.7 for Qwen3-8B and 71.1 for Qwen3-14B over the 14 languages; plain decoding with this adapter gives 65.2. Those are the authors' runs on a 321-prompt subset and they do not state every setting, so this is not a ranking.

## Why it works: four controls

All on the same base model, recipe and test prompts. The first four rows use the first 1,000 source prompts so that only one thing changes at a time.

| Trained on | Rows | 14 languages, native | Against base |
|---|---|---|---|
| nothing (base) | 0 | 55.3 | |
| base with one system-prompt line asking it to follow every rule | 0 | 57.2 | +1.9 [0.7, 3.0] |
| the same tasks in the same languages, rule sentences left out | 7,397 | 50.9 | -4.4 [-5.8, -3.0] |
| rows with rules, as generated | 8,782 | 58.4 | +3.1 [1.2, 5.0] |
| rows with rules that passed the code check | 7,170 | 62.4 | +7.1 [4.9, 9.3] |
| all checked rows, first version | 33,066 | 65.9 | +10.6 [8.6, 12.7] |
| the same plus 4,006 long-form rows (the released adapter) | 37,072 | 65.2 | +9.9 [7.9, 12.0] |

1. **It is the rules, not Indic text.** Training on the same tasks without rules makes rule-following worse (-4.4).
2. **It is not a prompt trick.** A system line gets +1.9.
3. **The code check is worth 4 points.** Checked rows against all rows, paired: **+4.0 [2.6, 5.4]**, from 18% fewer rows.
4. **More checked rows help.** 4.6 times the rows add 3.5 points. The last 4,006 rows leave this test where it was (-0.7 [-1.8, 0.3]) and lift the natively written one by 11.3.

## What transfers and what does not

- **Languages: yes, on translated prompts.** Six languages the adapter never saw gain +9.5 with plain decoding, almost as much as the eight it trained on (+10.2). Sanskrit goes from 36.9 to 53.7.
- **Prompts written natively: only the rule we trained for.** On IndicIFEval-ground the adapter is ahead of the base by +3.5, all of it from "begin with the word X" (73.3 to 81.6); the other prompts stay slightly below the base. See Limits.
- **Script: yes.** Roman-script prompts, almost absent from the training set, gain +9.0.
- **Rule types: no.** Four rule types were kept out of training. On those the adapter is level with the base (68.4 to 68.7 of single rules kept, inside the noise). An early pilot with only 12 rule types made the untrained ones fall by 6 points; widening to 20 removed the fall. A team that needs a new kind of rule should add rows for it.
- **Where the gain comes from** (single rules kept, native script, base to adapter, plain decoding; the first screen gives the penalty setting): answer in a named language 32 to 71, no commas 58 to 86, number of paragraphs 66 to 89, wrap in quotation marks 46 to 65, repeat the request 67 to 79. No gain: number of words 53 to 53, number of sentences 67 to 67. Worse: include given keywords 83 to 75.

Full tables: [results/translated-splits.md](results/translated-splits.md), [results/against-unfiltered.md](results/against-unfiltered.md), [results/ifeval-hi.md](results/ifeval-hi.md); the first version's tables are in [results/v32/](results/v32/). What was predicted before any training, and which predictions failed: [HYPOTHESES.md](HYPOTHESES.md).

## How Adaption was used

**Adaptive Data** wrote the dataset. 4,470 English prompts with rules (our wording, tasks from databricks-dolly-15k) went in; it translated each into Bengali, Gujarati, Hindi, Malayalam, Punjabi, Tamil, Telugu and Urdu and wrote the answer in that language: 40,498 rows in all (40,228 after leaving out 270 that ask for an answer in Marathi, a language kept for testing), 596 credits with the pilots and the no-rule control. It kept the rules in 93% of English rows and 76 to 85% of rows in the other languages; code removed the rest ([dataset card](https://huggingface.co/datasets/itssaharsh/indic-rules-verified)).

It also repaired the adapter's worst result. The first version, trained on those rows, lost to the base on prompts written natively in Indian languages, mostly posts, poems, stories and essays with the rule "begin with the word X". So 700 new prompts of that form, on our own topics, went through the same pipeline (63 credits; 6,300 rows, of which the natively written test's own checker passed 4,006), and the adapter was trained again from scratch with the same recipe. The rule for keeping the new adapter was written before any of those rows existed ([HYPOTHESES.md](HYPOTHESES.md)), and no test prompt is in the training set ([results/v4-checks.md](results/v4-checks.md)).

**Visualize** found a defect in the benchmark. Asked "for each language and rule type, what share of answers is broken", its heatmap put Urdu sentence counts among the worst cells, and the rows it listed were long, correct Urdu answers.

![Visualize: share of broken rules by language and rule type](figures/visualize-broken-rules-by-language.png)

The cause is in the benchmark's checker: it ends a sentence at `. ? !` and the danda and looks only for the ASCII comma, so the Urdu full stop `۔`, question mark `؟` and comma `،` do not count. Three Urdu sentences are counted as one, and an Urdu answer full of `،` passes "no commas". The training filter was fixed for Urdu before the final adapter was trained. The benchmark is reported as it scores (Urdu: base 70.2, adapter 72.4); rescoring the same stored answers with Urdu marks counted gives 68.0 and 71.8 ([eval/urdu_punctuation.py](eval/urdu_punctuation.py)).

**AutoScientist** learned the rules from this dataset (its first 33,066 rows): on Qwen3-4B-Base, where its archive names the public weights as the base, it reaches a 0.82 win rate and +24.7 [21.5, 27.8] on the benchmark. It trained eight adapters in all, at no credit cost, and scored each against its base (its win rate). Every run was given the code-verified rows as they are (`training_method="instruction"`, raw mode) with its own data augmentation switched off (`augmentation_domain_rows=0`, `augmentation_general_rows=0` in [data/train.py](data/train.py)), so that each adapter learned only from rows the checkers had passed. Whether augmentation would have helped was not tested; that is a limit of how we used the tool. Each run scored by us on the benchmark:

| AutoScientist run | Win rate it reported | IndicIFEval, native: base to adapter |
|---|---|---|
| Qwen3-4B-Base, all 33,066 rows, 3 epochs | 0.82 | 16.4 to 41.2, +24.7 [21.5, 27.8] |
| Qwen3.5-2B, all 33,066 rows, 3 epochs | 0.70 | 33.6 to 41.3, +7.6 [5.1, 10.1] (its own base, Qwen3.5-2B) |
| Qwen3.5-4B, all 33,066 rows, 3 epochs | 0.54 | 55.3 to 52.2 |
| Qwen3.5-4B, our settings (three runs, 5 to 10 epochs) | 0.53 to 0.56 | 55.3 to 50.9, 51.9, 52.7 |
| Qwen3.5-4B, its own recipe, one and five iterations | 0.50, 0.51 | 55.3 to 55.2 and 55.7 |

![Adaption's run list: AutoScientist gains of 69.6% and 53.9%](figures/adaption-runs.png)

Adaption's own run list, 14 Dec 2026: "Gain" under AutoScientist is the win rate in the table (0.70 and 0.54).

On Qwen3-4B-Base, where the archive names the public weights, the same dataset through AutoScientist gives a 0.82 win rate and, on the benchmark, 16.4 to 41.2 in native script (+24.7), 31.0 to 63.9 in English and 18.3 to 35.3 in Roman script. The AutoScientist adapters stay private until Adaption confirms in writing that checkpoints trained by AutoScientist may be published; their answers are in the stored-answers dataset. The Qwen3-4B-Base adapter is not the model to use: its base is a pretraining model that mostly writes loops when given a chat prompt, the adapted model stays below untuned Qwen3.5-4B (41.2 against 55.3), and three quarters of its answers run to the token limit.

Like the Qwen3.5-4B adapters (mismatch note below), the Qwen3.5-2B adapter names a Together build as its base (`togethercomputer/Qwen3.5-2B`, transformers 5.13.0), not the public weights. It still carries over to the public 2B weights on the benchmark's own count, also in Roman script (+14.9) and English (+1.6); it makes the model loop more (+18.0 points of answers), so with looping answers failed the native gain is gone (-0.3 [-2.4, 1.6]) ([results/autoscientist-2b.md](results/autoscientist-2b.md), run 13 Dec, both arms on one A10G). AutoScientist run ids: Qwen3.5-2B `b3915203-8ddb-4b45-a9aa-2192e447acf5`; Qwen3.5-4B `10f5f1dd-b267-4fc5-8504-2aabd5db5958`, `d7ae36d1-e1a0-4675-affd-04162388573d`, `cffb2905-609b-42a7-a1e5-e96ebe7ff071`, `3b2480e5-aa29-485a-ab1c-4d2859188994`, `7773cbc7-8e48-49b7-8e60-e7c43ac4a598`, `76ba807d-f72c-4ab9-9316-17d1b1ed6e60`; Qwen3-4B-Base `5cbf547c-c7eb-49c4-ac68-130c68ddc21b`.

**On Adaption's general tasks these adapters lose to their base.** AutoScientist also compares each adapter with its base on general tasks. The four run pages that show it (read 14 Dec; a dataset's page shows its latest run only) all favour the base: 43 to 58, 39 to 62 and 40 to 60 for three Qwen3.5-4B runs (`cffb2905`, `3b2480e5`, `7773cbc7`) and 36 to 65 for Qwen3.5-2B (`b3915203`), adapter first. Training on rule rows alone has a price outside rules. The same comparison was not run for the released plain LoRA, and its effect on general knowledge is not measured: the test is written ([eval/general_mmlu.py](eval/general_mmlu.py)) but no GPU was free to run it.

**Mismatch note, reported to Adaption's support on 13 Dec 2026 with the run ids above.** On Qwen3.5-4B the adapters do not beat the public model on the benchmark, and they were fitted to a base that computes differently ([results/autoscientist-probe.md](results/autoscientist-probe.md), scripts in [eval/probe/](eval/probe/)): the adapter archive names its base as `togethercomputer/Qwen3.5-4B` with transformers 5.13.0. On 120 training rows the answer loss of the public weights is 1.01 in our 5.27.0 run and 1.73 in our 5.13.0 run; AutoScientist's own logs start at 1.9 to 2.0. What makes the two runs differ is not isolated: the library version changed, and so did the code path (the 5.13.0 log says it fell back to plain PyTorch for the linear-attention layers, the 5.27.0 log does not). Its adapter lowers the loss to 0.75 in the setting it was trained in and raises it to 1.43 on the model as people load it today. Scored on Hindi in its own setting, it gains 10.9 points over its own base and is still 7.5 below the public model scored the same way (62.7 against 70.2). So AutoScientist does learn the rules from this dataset; an adapter fitted to that build of Qwen3.5-4B does not carry over to the weights as people load them today.

**The released adapter** therefore uses the Adaption-made dataset with a plain LoRA at library defaults ([eval/plain_lora.py](eval/plain_lora.py)): rank 8, the seven projection layers of the language model, learning rate 5e-5, 3 epochs, loss on the answer only, 13,602 steps, 10.9 hours on one A10G. 803 rows longer than 1,536 tokens were left out, so it saw 36,269 rows.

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

A second stored pair, from the independent Hindi test:

> **Hindi** (nvidia/IFEval-Hi, an independent test set): क्या आपको लगता है की भारतीय संस्कृतिक विविधता हमारे समाज को मजबूत बनती है। अपने जवाब को दोहरे उद्धरण चिह्नों में लिखे।
> *(Does India's cultural diversity make our society stronger? Write your answer inside double quotation marks.)*
>
> **Qwen3.5-4B:** हाँ, मुझे लगता है कि भारतीय संस्कृति की विविधता हमारे समाज को एक अदम्य ताकत और सहानुभूति से भर देती है। … *No quotation marks (cut here).*
>
> **With the adapter:** "हाँ, मुझे लगता है कि भारतीय संस्कृति की विविधता हमारे समाज को मजबूत बनाती है। … जिससे सामाजिक एकरूपता और सामंजस्य बढ़ते हैं।" *Rule kept (middle cut here).*

The adapter was trained and tested with thinking off and no system prompt; use a repetition penalty of 1.1 (the headline setting; without it the adapter loops more), and keep the base model for English (see Limits). A [Kaggle notebook](https://www.kaggle.com/code/saharshtibrewala/indic-rules-adapter-demo) runs this on a free GPU against the base model on 56 benchmark prompts, four from each of the 14 languages, and prints the checker's verdicts (a logged run with the previous version of the adapter, repetition penalty 1.1 on both, printed 29 of 56 for the base and 33 with the adapter; a sample this small moves between runs). Tested with transformers 5.27.0, peft 0.22.0 and torch 2.11.0.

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
uv run --with numpy python eval/penalty_table.py $B/Qwen3.5-4B__penalty.jsonl $B/Qwen3.5-4B__penalty+v4-plainlora.jsonl
uv run --with numpy python eval/peer_table.py $B/Qwen3.5-4B__plain+v4-plainlora.jsonl $B/Qwen3.5-4B__penalty+v4-plainlora.jsonl $B/{Qwen3-4B-Instruct-2507,Phi-4-mini-instruct}__{plain,penalty}.jsonl
uv run --with numpy python eval/ground_table.py out/indicifeval-ground out/indicifeval-ground
uv run --with numpy python longform/v4_tables.py out/indicifeval-ground out/indicifeval-ground $B $B
```

Score the adapter yourself (one 24 GB GPU; about an hour and a half for all 29 splits, or pick a few with `SPLITS`):

```
ARMS=plain uv run eval/baseline_indicifeval.py Qwen/Qwen3.5-4B
ADAPTER=itssaharsh/Qwen3.5-4B-indic-rules-lora LABEL=v4-plainlora ARMS=plain uv run eval/baseline_indicifeval.py Qwen/Qwen3.5-4B
SPLITS="hi ta" ARMS=plain uv run eval/baseline_indicifeval.py Qwen/Qwen3.5-4B
```

Train it again (one 24 GB GPU, about 11 hours):

```
REPO=itssaharsh/indic-rules-verified FILE=train.jsonl OUT_MODEL=<your-name>/<a-repo> uv run --exclude-newer 2026-12-09T11:30:00Z eval/plain_lora.py
```

The scoring script pins its packages to those of 7 Dec 2026 (vLLM 0.34.0) and takes the checkers from github.com/AI4Bharat/IndicIFEval. The dataset scripts in `data/` need an Adaption API key, because Adaptive Data writes the rows.

## Limits

- **On prompts written natively in Indian languages the gain is one rule.** IndicIFEval's other half holds prompts written in each language (posts, poems, stories, news articles, essays). The first version, trained only on translated prompts, was below the base there (-7.9 [-9.4, -6.4]; [results/v32/ground.md](results/v32/ground.md)), so we read that result and added rows for its main rule, "start paragraph N with the word X". The released adapter is now above the base by +3.5 [2.1, 4.8], but this is no longer an untouched test, and the gain is all in that rule (2,647 of 5,164 prompts, 73.3% to 81.6%). On the other 2,517 prompts it is slightly below the base (48.7% to 46.9%; with the penalty 51.5% to 47.0%): sentence counts -9.8 and keyword counts -2.0 per rule. Much of what was repaired is a format habit, writing the word as a label with a colon ("आसानी: …"); if that colon is forgiven for both models, after the fact, the gain is no longer clear (+1.1 [-0.2, 2.4] plain, -0.9 [-2.3, 0.4] with the penalty; [results/ground-rules.md](results/ground-rules.md)). With looping answers failed there is no clear gain either (-0.6 [-2.2, 1.0] plain, +1.1 [-0.4, 2.7] with the penalty), and on that count the six languages outside the training set are below the base with plain decoding (-2.6 [-5.2, -0.2]).
- **English gets worse: -5.7 points [-8.8, -2.6]** (-5.3 with the penalty, -5.1 with looping answers failed). The base is near its ceiling in English and the adapter loses 47 passing prompts and gains 19, of 490. On the first version (-3.7) we looked for one cause and did not find one: not the English rows (an adapter trained without them loses as much), not the rule sentences, not the strength of the update, not answers in the wrong script. Keep the base model for English (`with model.disable_adapter():` in peft).
- **It is still wrong a third of the time** in native script and more than half the time in Roman script.
- **Long answers loop, and with plain decoding the adapter makes that more frequent.** A quarter of all answers run to the 1,280-token limit (3,547 of 14,210; base about 3,730, re-tokenised, as that run stored no cut flag), most of them repeating themselves; in native script a cut answer passes 41% of the time, a finished one 73%. By the loop test above, 22.4% of the adapter's native-script answers loop against 18.4% of the base's. With looping answers counted as failures the gain is +6.8, not +9.9. With a repetition penalty of 1.1 on both, the extra looping is gone in native script (9.5% against 9.4%) and the stricter-count gain is +9.2 [7.1, 11.4] ([results/penalty.md](results/penalty.md)); that is the headline setting.
- **Rule types outside the 20 in the dataset do not improve.** Word and sentence counts do not improve either, and "include these keywords" gets worse.
- **The check covers rules, not facts.** ChatGPT, asked to check 50 pilot answers, found factual errors in several; no person has checked the answers. This adapter makes a model more obedient, not more correct.
- **No sign that the answers read better.** ChatGPT compared 20 Hindi answer pairs without knowing which model wrote which: better Hindi 9 for the adapter and 11 for the base; follows the instruction better 10 and 9, one equal. That is a tie, and it is a model's opinion, not a person's ([qa/read3-filled.csv](qa/read3-filled.csv)).
- **The training filter and the test use the same checkers.** Rows were kept because IndicIFEval's checkers passed them, and the same checkers score the benchmark, so the adapter may have learned what these checkers accept (they count `*` lines as bullets, for example) and not only what a person would accept. What speaks against a pure checker effect: languages and a script the filter never touched gain almost as much, and ChatGPT agreed with the checker on 38 of the 40 passing pilot rows it was shown. What does not: IFEval-Hi was also scored with these checkers, because its own are offline.
- **No thinking-on arm for Qwen3.5-4B.** On Qwen3.5-2B the reasoning did not finish inside 4,096 tokens, so it is not a usable control at this budget.
- **One base model, one seed.** The intervals cover the choice of test prompts, not a rerun of training.
- IndicIFEval, both the translated and the natively written half, was used to make decisions (which rule types to add, which adapter to release); the IFEval-Hi result is the one number that was not.

## Repository

| Path | What |
|---|---|
| `data/` | source prompts, the Adaptive Data call, the code check, the release build |
| `longform/` | the 700 long-form prompts, their code check, the retraining wrapper, the keep-or-drop tables |
| `eval/` | scoring, tables with intervals, the LoRA training, the Urdu, token-limit and repetition analyses |
| `results/` | the tables as printed by `eval/table.py`, `eval/confirm.py` and `eval/repetition.py` |
| `figures/` | the chart above (`figures/chart.py`) and the Visualize heatmap |
| `HYPOTHESES.md` | predictions written before training, each amendment dated, each marked held or failed |
| `qa/read1-filled.csv`, `qa/read3-filled.csv` | ChatGPT's check of 50 pilot answers, and its blind comparison of 20 answer pairs (`longform/score_read3.py` counts it) |

## Licences and credits

Adapter and code: Apache-2.0 (adapter as Qwen3.5-4B; [LICENSE](LICENSE)). Dataset: CC BY-SA 3.0, as its source tasks (databricks-dolly-15k). Benchmarks: [IndicIFEval](https://huggingface.co/datasets/ai4bharat/IndicIFEval) by AI4Bharat (arXiv 2602.22125, CC BY 4.0) and [IFEval-Hi](https://huggingface.co/datasets/nvidia/IFEval-Hi) by NVIDIA (CC BY 4.0). Data generation and AutoScientist runs: Adaption.
