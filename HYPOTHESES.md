# Hypotheses, written before any training run

Note, 14 Dec 2026: `results/` now holds the tables of the released adapter (version 4, `v4-plainlora`). The tables this file cites for `v32-plainlora` before that date (`ground.md`, `ground-rules.md`, `penalty.md`, `penalty-subset.md`, `peers.md`, `retry.md`, `repetition.md`, `ifeval-hi.md`) are unchanged in `results/v32/`.

Committed on 7 Dec 2026, before any dataset was built or any adapter trained. The commit time of this file is the record.

## What is already measured (base models, our own runs, 7 Dec 2026)
IndicIFEval, translated subset, 29 splits of 490 prompts, greedy decoding, at most 1,280 new tokens, thinking off, the benchmark's own checkers, prompt-level loose accuracy.

| Model | Setting | English | 14 Indic languages, native script | Same 14, Roman script |
|---|---|---|---|---|
| Qwen3.5-2B | plain | 71.6 | 33.8 | 25.4 |
| Qwen3.5-2B | one system-prompt line | 76.1 | 36.4 | 29.1 |
| Qwen3.5-4B | plain | 88.2 | 55.3 | 33.6 |

Qwen3.5-2B with a repetition penalty of 1.1, on nine splits: 34.8 on six native-script languages, against 35.5 plain on the same six.

## Main model and metric
Qwen3.5-4B. Prompt-level loose accuracy, averaged over the 14 Indic languages in native script.

## Hypotheses
1. An adapter trained on rows that code has verified in the target language raises the native-script Indic average by at least 10 points over the base (55.3).
2. It beats an adapter trained on the same number of ordinary Indic rows with no rules by at least 5 points.
3. It beats an adapter trained on the same rows before the code filter.
4. On the five benchmark languages the data platform cannot write (Assamese, Kannada, Nepali, Odia, Sanskrit) it gains at least half of what it gains on the nine it can (Bengali, Gujarati, Hindi, Malayalam, Marathi, Punjabi, Tamil, Telugu, Urdu).
5. On the Roman-script splits and on rule types kept out of training it gains more than zero, with the 95% bootstrap interval above zero.
6. English accuracy does not fall by more than 2 points.

## What we will report whatever happens
Every arm in one table with a 95% bootstrap interval: base; base with a system-prompt line; base with a repetition penalty; base with thinking on; base with a 4,096-token limit; adapter on ordinary Indic rows; adapter on unfiltered rows; adapter on verified rows; the same rows through a plain default LoRA. Each hypothesis is marked held or failed. No arm is dropped after its result is seen.

## Held out of training
- Every prompt in ai4bharat/IndicIFEval (both subsets) and in google/IFEval.
- Languages: Assamese, Kannada, Nepali, Odia, Sanskrit. Script: all Roman-script text.
- Rule types: listed in the dataset card before the first training run, chosen without looking at per-type adapter results.

## Amendment 1, written 7 Dec 2026 about 19:15 UTC, before any version 2 adapter was trained

What the 500-prompt pilot (dataset version 1, twelve rule types) showed on Qwen3.5-4B, all 29 translated splits, 490 prompts each:

| arm | English | 14 native | 14 Roman | v1's 12 rule types (native, per rule) | the other rule types (native, per rule) |
|---|---|---|---|---|---|
| base | 88.2 | 55.3 | 33.6 | 67.0 | 61.9 and 68.4 |
| AutoScientist, one iteration (22 training steps) | 85.7 | 55.2 | 34.1 | 66.3 | 62.6 and 68.3 |
| plain LoRA, library defaults, 3 epochs | 83.9 | 57.3 | 38.6 | 75.4 | 55.5 and 63.0 |

- Hypothesis 1 (at least +10 on the native average) is not met by either pilot adapter: +2.0 [0.1, 3.8] for the plain LoRA, -0.1 for the one-iteration AutoScientist adapter.
- Hypothesis 5 fails on rule types as first written: rule types the training set never showed fall by about 6 points. Roman-script splits, also never shown, rise by 5.0 [3.6, 6.4].
- Hypothesis 6 fails for the plain LoRA: English falls by 4.3 [1.2, 7.3].

What changes because of this, decided before training anything on it:

1. Dataset version 2 writes 20 rule types instead of 12. Arguments that are words are written in double quotes in the English prompt and read back from the translated prompt before the answer is checked.
2. The held-out rule types become four, one from each family that also has a trained rule type: `change_case:english_lowercase`, `detectable_format:constrained_response`, `keywords:letter_frequency`, `startend:end_checker`. The earlier list of thirteen is withdrawn; the pilot's result on it is reported as above.
3. These decisions were made after reading scores on the translated test splits, so those splits are no longer an untouched test. Two sets nobody here has scored yet stay untouched until the final adapter is chosen, and are then run once: the natively written IndicIFEval subset (`indicifeval-ground`) and `nvidia/IFEval-Hi`. The final table reports both next to the translated splits.
4. Hypotheses 1 to 6 stand as written and are marked held or failed for the version 2 adapter; version 1 rows stay in the table.

## Amendment 2, written 7 Dec 2026 about 23:07 UTC, before any version 3 adapter was trained

Dataset version 2 pilot (500 prompts, 20 rule types, 4,072 verified rows), plain LoRA with library defaults, Qwen3.5-4B, all 29 translated splits, difference against the base with 95% intervals:

| | English | 14 native | 9 trained languages | 5 unseen languages | 14 Roman |
|---|---|---|---|---|---|
| version 2 pilot | -4.9 [-8.0, -2.0] | +7.7 [5.6, 9.7] | +8.6 [6.3, 10.9] | +5.9 [3.3, 8.5] | +7.2 [5.7, 8.7] |

Per rule on native-script splits (instruction level): the 12 rule types of version 1 go from 67.0 to 74.3, the 8 added in version 2 from 61.9 to 69.2, the 4 never trained from 68.4 to 69.3. English still falls (hypothesis 6 fails so far), and two trained rule types show no gain: word counts (53 to 53) and keyword frequency (70 to 59).

What changes because of this, decided before training anything on it:

1. Version 3 keeps the 20 rule types and the 4 held-out rule types and widens the argument ranges, because version 2 wrote only small arguments (3 to 12 sentences, 60 to 300 words, exactly two keywords, a keyword at most 5 times): sentences 3 to 30, words 30 to 500, 1 to 3 keywords, 1 to 4 forbidden words, keyword frequency up to 8 and "at least" in 70% of cases, 1 to 8 bullets and placeholders, 1 to 6 highlights, the markers "P.S." and "P.P.S". I chose these after reading the argument ranges in the benchmark's English split, which are those of the public English IFEval; this is one more use of the translated test splits, and the two untouched sets named in amendment 1 stay untouched.
2. Marathi rows: the builder read 50 pilot answers himself (`qa/read1-filled.csv`). [Correction, 14 Dec 2026: these 50 were checked with ChatGPT, not read by the builder.] Of the rows the checker passed, 17 of 20 Hindi and 8 of 20 Marathi answers read naturally. His call: keep Marathi rows only if they measurably help. The version 2 pilot adapter is therefore trained twice, with and without Marathi rows, and the full run starts without Marathi.

## Note, 8 Dec 2026 about 01:35 UTC, before any version 3 adapter was trained

Marathi comparison on the version 2 pilot (plain LoRA, same settings): with Marathi rows the native average is 63.0 and the Marathi split 71.4; without them 63.4 and 68.2 (base 55.3 and 59.4). No difference beyond noise, so by the builder's rule the final training set has no Marathi rows and Marathi is reported with the unseen languages (six: Assamese, Kannada, Marathi, Nepali, Odia, Sanskrit).

## Note, 8 Dec 2026 about 16:50 UTC, before the entry adapter was trained: the filter and Urdu punctuation (dataset version 3.1)

How it was found. The rule checks of version 3 (67,633 lines, one per rule in a prompt) went into Adaption's Visualize with the question "for each language and rule type, what share is broken". Its heatmap (`figures/visualize-broken-rules-by-language.png`, drawn from a 5,000-line sample; the same table over all lines comes from the filter's log) put Urdu sentence counts among the worst cells, and the rows it listed behind that cell were long, correct-looking Urdu answers. Reading the benchmark's checker on those rows gave the cause, which a test confirms: three Urdu sentences ending in the Urdu full stop "۔" are counted as one sentence, and the no-comma rule looks only for the ASCII comma, so the Urdu comma "،" passes it.

What that did to version 3. Of 184 Urdu "at least N sentences" rows, 10 were kept and 142 that a plain count of sentence ends finds correct were dropped; of 215 "fewer than N" rows, 193 were kept and 64 of those have N or more sentences by the same count. So the "verified" Urdu rows were wrong for this rule in both directions.

The change (version 3.1), made from the training rows and the checker's code, not from any benchmark score: for the three rules that read punctuation (sentence count, no comma, first word of a paragraph), an Urdu answer is checked with "۔ ؟ ،" mapped to ". ? ,". The language detector is now seeded, because unseeded it changed the verdict of a few rows per language between runs. Result: 33,192 rows kept of 40,498 (version 3: 33,089); Urdu 3,639 (was 3,534). The first-slice arms already trained (plain LoRA, AutoScientist recipes, unfiltered, no-rule) used the version 3 filter; they pick the recipe and compare the controls, and the entry adapter trains on version 3.1.

What it means for the benchmark's Urdu score, measured on answers we had already stored (`eval/urdu_punctuation.py`; the reported number stays the benchmark's own scoring): for the base Qwen3.5-4B, 70.2 as scored and 67.8 with the Urdu marks mapped; 24 of 490 verdicts change. The no-comma rule passes 63 of 64 prompts as scored and 43 of 64 when the Urdu comma counts; sentence counts pass 29 of 46 as scored and 35 of 46 mapped. For the version 2 pilot adapter (plain LoRA) the same two numbers are 69.0 and 68.8, so its apparent loss on Urdu (69.0 against 70.2) is a gain of 1.0 when Urdu punctuation is counted (68.8 against 67.8); neither difference has an interval yet.

## Corrections, 8 Dec 2026 about 20:45 UTC, after an independent review of the day's work (a second model, fresh context)

1. Marathi. The response-language rule could still ask for an answer in Marathi, so 270 rows of version 3 (126 of them verified) had Marathi answers, and every adapter trained so far saw some (24 in the first slice). Marathi was therefore not fully unseen in those runs. The training set for the entry adapter drops these rows (version 3.2: 33,066 rows); the first-slice arms are reported with this caveat.
2. Urdu, last sentence of the note above. "A gain of 1.0" is five prompts of 490 and has no interval; read it as "no loss on Urdu once Urdu punctuation counts", not as a gain. The two scoring passes of that rescoring did not share a seeded language detector, so one or two of the "verdicts that change" per arm are detector noise; the script now seeds it.
3. The base arm was scored before the package set was pinned (same engine version). It is rerun under the pin together with the final arms, and that rerun is the base every final difference is taken against.


## Note, 10 Dec 2026 about 02:40 UTC, before either untouched set was scored: the final adapter and how the two sets are run

The final adapter is `v32-plainlora`: Qwen3.5-4B with a plain LoRA (rank 8, 3 epochs, learning rate 5e-5) trained on the 33,066 code-verified rows of dataset version 3.2. It was chosen on the translated splits, where it is the best arm (native +10.6 [8.5, 12.8] over the base). The AutoScientist adapters were not chosen: on Qwen3.5-4B all of them score below the public base, and on Qwen3-4B-Base the adapted model stays below the untuned Qwen3.5-4B.

The two untouched sets are now run once each, base and this adapter, same engine, same package pin, greedy, thinking off:

1. `nvidia/IFEval-Hi` (848 Hindi prompts). Two arms each: at most 1,280 new tokens, the setting of every other number here, and 4,096, the limit that set's own notes name. The checker fork those notes point to returns 404, so answers are checked with IndicIFEval's Hindi checkers; this is not an official IFEval-Hi score and is never called one. Reported: prompt-level loose (our headline metric) and prompt-level strict (that set's headline), with a paired 95% interval for the difference.
2. `indicifeval-ground` (28 splits, natively written prompts), at most 1,280 new tokens.

Expectation, written before the run: the adapter is above the base on both sets, by less than on the translated splits, because the training prompts were translated from English tasks like the translated splits and unlike these two sets. Whatever comes out is reported next to the translated splits, and no setting is changed after the scores are seen.

## Results, 10 Dec 2026: `nvidia/IFEval-Hi`, run once as fixed in the note above

848 Hindi prompts from another team, never used for any choice here; IndicIFEval's Hindi checkers (not an official IFEval-Hi score); base and `v32-plainlora` on the same prompts (`results/ifeval-hi.md`, `eval/confirm.py`):

| limit on new tokens | metric | base | with the adapter | difference, 95% interval |
|---|---|---|---|---|
| 1,280 (our setting) | prompt-level loose | 59.7 | 68.2 | +8.5 [5.4, 11.6] |
| 1,280 | prompt-level strict | 54.7 | 64.3 | +9.6 [6.5, 12.6] |
| 4,096 (that set's own) | prompt-level loose | 61.6 | 69.7 | +8.1 [5.2, 11.2] |
| 4,096 | prompt-level strict | 56.8 | 65.7 | +8.8 [5.9, 11.9] |

The expectation was "above the base, by less than on the translated splits". Above the base: yes. By less: no for Hindi, where the translated split gained 4.3 and this set gains 8.5; against the 14-language average (+10.6) it is less.

## The six hypotheses, marked for the final adapter (translated splits; the base rerun under the package pin, 11 Dec on an A10G, gives English 88.2, native 55.3 and Roman 33.5 against the stored 88.2, 55.3 and 33.6, so no number below moves by more than 0.1)

1. At least +10 on the native-script average: **held at the point value**, +10.6 [8.6, 12.7]; the interval reaches below 10.
2. Beats an adapter trained on no-rule rows by at least 5: **held** at first-slice scale, 62.4 against 50.9.
3. Beats the same rows before the code filter: **held**, +4.0 [2.6, 5.4] at first-slice scale.
4. Unseen languages gain at least half of the trained ones: **held**, +10.0 [7.6, 12.4] on six unseen against +11.1 [8.9, 13.5] on eight trained (the split became 8 and 6 when Marathi was removed).
5. Roman-script splits and held-out rule types gain more than zero with the interval above zero: **held for Roman script**, +9.1 [7.4, 10.6]; **not shown for the four held-out rule types**, 68.4 to 69.4 at instruction level, inside the noise.
6. English does not fall by more than 2 points: **failed**, -3.7 [-6.5, -0.6].

## Note, 10 Dec 2026 about 05:15 UTC: a stricter count, added after the results (not a prediction)

Reading the demo notebook's output showed an adapter answer that kept a word-count rule by repeating itself. `eval/repetition.py` was written after that and run on the stored answers of the translated splits (`results/repetition.md`): 18.4% of the base's native-script answers and 23.6% of the adapter's contain a run of 8 words 5 times or more. With every such answer counted as a failure, native script goes from 48.5 to 55.1, +6.7 [4.6, 8.8]; Roman script +5.4 [4.0, 7.0]; English -6.3 [-9.8, -2.9]. The loop test and its threshold were taken unchanged from `eval/token_limit.py`, written on 8 Dec, and not tuned on this result. Both counts are reported. Next, not yet run: the same pair of arms with a repetition penalty of 1.1 (the scorer's `penalty` arm), to see whether a decoding setting removes the loops without losing the rules.

## Results, 12 Dec 2026: `indicifeval-ground`, run once as fixed above (A10G, 11 Dec 19:34 to 12 Dec 02:14 UTC)

Scored with the same scorer, at most 1,280 new tokens, thinking off; plain decoding (the setting fixed in advance) and, added before the run, a repetition penalty of 1.1 on both. The first launch failed on a missing `absl` package before any answer was scored; the rerun added the package and changed nothing else. Ground prompts differ by language, so groups are the mean over languages and intervals resample prompts within each language (`eval/ground_table.py`, `results/ground.md`).

| Decoding | Script | Base | Adapter | Difference |
|---|---|---|---|---|
| plain | native, 14 | 61.2 | 53.3 | -7.9 [-9.4, -6.4] |
| plain | Roman, 14 | 26.8 | 35.6 | +8.9 [7.5, 10.2] |
| penalty 1.1 | native, 14 | 58.0 | 44.1 | -13.9 [-15.3, -12.5] |
| penalty 1.1 | Roman, 14 | 19.3 | 22.1 | +2.8 [1.8, 4.0] |

The expectation was "above the base, by less than on the translated splits". Native script: **failed**, the adapter is below the base (13 of 14 languages fall with plain decoding, all 14 with the penalty). Roman script: **held** with plain decoding (+8.9 against +9.1 on the translated Roman splits). Read after the scores, not a prediction: half the ground prompts carry one rule, "start paragraph N with the word X"; there the adapter keeps 62.1% against 73.3% for the base, and it opens with the word followed by a colon in 556 of 2,647 answers against 302 for the base, which the checker reads as a different word. None of the 2,058 training answers with that rule open that way. No setting was changed after these scores were seen.


## Decision rule, 13 Dec 2026 about 03:00 IST (12 Dec 21:30 UTC), written before any new row is made: adapter version 4

The natively written test above has now been scored and read, so it is no longer untouched for anything trained after this point. What was read: its rule types, its genre tag names and the colon habit; none of its prompts, topics or answers go into training. Version 4 is the same recipe (`eval/plain_lora.py` unchanged: LoRA r 8, alpha 8, learning rate 5e-5, 3 epochs, answer-only loss, rows over 1,536 tokens dropped) trained from scratch on the 33,066 released rows plus new rows from `longform/make_source.py` (long-form genres; "begin with the word X" with a topic word and no paragraph count; sentence counts, keyword counts, forbidden words), translated and answered by Adaptive Data into the same 8 languages as version 3, and kept only if the natively written test's own checker passes them (`longform/verify.py`).

Version 4 replaces the current adapter (`v32-plainlora`) only if all three hold, scored on an A10G with the same scorer, token limit and settings as the current adapter:
1. Natively written test, plain decoding, native script, every rule kept: version 4 minus the current adapter above zero, with the 95% interval above zero (`eval/ground_table.py` with the current adapter in the base position).
2. Translated test, repetition penalty 1.1, native script, stricter count: version 4 at most 2.0 points below the current adapter's 62.11.
3. Translated test, repetition penalty 1.1, English: version 4 at most 2.0 points below the current adapter's 80.2.

Reported whatever the outcome: the six languages with no training rows (as, kn, mr, ne, or, sa) on the natively written test as the cleaner check, since the new rows use its rule forms; Roman script on both tests; IFEval-Hi. If any of the three fails, the current adapter stays the entry and version 4 is reported here as tried. Nothing in this rule changes after the first version 4 score is seen.

Amendment, 13 Dec about 08:35 UTC, before version 4 was trained or scored. (1) Mumbai had no A10G free from 07:33 UTC, so version 4 may be trained on an L40S (AWS g6e) with the same script, recipe and bf16; every score in the rule above is still taken on an A10G, as for the current adapter. (2) Found while checking the new rows: Adaptive Data leaves the quoted rule word in English inside the translated prompt in most rows (version 4: 75 to 92% by language; the 33,066 released rows: 90 to 99%), so most first-word rows ask for an English word, while the natively written test asks for a word in the prompt's own script. The rows were kept as they are; the rule above is unchanged. The checker kept 4,006 of the 6,300 new rows (64%), giving 37,072 training rows.

Amendment, 13 Dec about 10:25 UTC, before version 4 was trained or scored: with still no A10G or L40S free in Mumbai, version 4 may also be trained on an L4 (AWS g6, 24 GB, bf16) with the same script and recipe; every score in the rule above is still taken on an A10G.

Result, 14 Dec 2026 (trained 13 Dec 12:20 to 23:15 UTC, scored 23:15 to 05:40 UTC, one A10G; `results/v4-decision.md`, `results/v4-checks.md`). All three hold, so **version 4 replaces `v32-plainlora`**:
1. Natively written, plain, native script, every rule kept: 64.6 against 53.3, +11.3 [9.9, 12.7]. Met.
2. Translated, penalty 1.1, native script, stricter count: 61.88 against 62.11. Met.
3. Translated, penalty 1.1, English, every rule kept: 80.61 against 80.20. Met.

Against the base on the natively written test, native script: +3.5 [2.1, 4.8] plain, +3.8 [2.3, 5.2] with the penalty; on the stricter count no clear difference (-0.6 [-2.2, 1.0] and +1.1 [-0.4, 2.7]). The six languages with no training rows, the cleaner check: +3.2 [1.0, 5.5] plain, +2.7 [0.3, 5.1] penalty; stricter -2.6 [-5.2, -0.2] and -1.7 [-4.3, 0.9]. Found after the score: the gain over the base is all in the first-word rule the new rows were written for (2,647 of 5,164 prompts, 73.3 to 81.6 plain, 64.0 to 75.8 penalty); on the other 2,517 prompts version 4 is below the base (48.7 to 46.9 plain, 51.5 to 47.0 penalty). No test prompt is in the training file (0 of 10,328 equal; 47 of the 4,006 new rows share an 8-word stock opening with one).


## Prediction, 14 Dec 2026 about 07:30 UTC, written before the run: does the released adapter cost general knowledge?

Why now: Adaption's run pages, read today for the first time, show four AutoScientist adapters trained on these rows losing Adaption's own general-tasks comparison (36 to 43 against 58 to 65 for the base). The released plain LoRA was never measured outside rules. Test: `eval/general_mmlu.py` as committed with this note, sarvamai/mmlu-indic, 502 fixed questions (every 28th) in English and 10 Indian languages, base against base + `v4-plainlora`, most likely of A, B, C, D, one Kaggle T4 pair, once.

- Expected: the mean over the 10 Indian languages moves by less than 2 points either way.
- Read as a cost if the 95% interval of that mean lies wholly below zero, whatever its size; as "no cost found" only if the interval contains zero and its lower end is above -2; otherwise as undecided.
- Reported on the card whatever the outcome. It measures knowledge questions, not the quality of free answers, which is what Adaption's comparison judges, so it cannot cancel that result. It changes nothing about which adapter is the entry.

Amendment, 14 Dec about 08:55 UTC, before the general-knowledge run: Kaggle's queue had not started it, so it runs once on one A10G (AWS) instead of a T4 pair. Script, questions and reading rule unchanged.

## Reading rule, 14 Dec 2026 about 08:55 UTC, written before the run: why do the AutoScientist adapters for Qwen3.5-4B not carry over?

The card said "a version difference". The two logs behind it (answer loss 1.73 under transformers 5.13.0, 1.01 under 5.27.0) also differ in the code that ran: plain PyTorch in the first, the library's default fast code in the second. `eval/probe/version_or_path.sh` runs eight arms on one A10G with the same token ids.

- Arms 1 and 2 must repeat the first logs to within 0.05, or nothing is concluded.
- Cause named "the library version" only if 5.27.0 on plain PyTorch code (arm 3) is within 0.1 of arm 2 and arm 1 is not; arms 5 and 6 then say between which releases it changed.
- Cause named "the code path" only if arm 3 is within 0.1 of arm 1, or 5.13.0 with the fast code (arm 4) within 0.1 of arm 2.
- "Precision" only if the two float32 arms agree with each other to within 0.05 and one bfloat16 arm is more than 0.1 away from them; that arm is then the less accurate one.
- Anything else is reported as "cause not found".

Amendment, 14 Dec about 09:30 UTC, before either run started: no A10G has been free in Mumbai since 08:52 UTC, so both runs may also use an L4 (24 GB) or an L40S (48 GB), whichever machine comes first, both on the same one. Every comparison is between arms on that machine. All other rules stand, including that arms 1 and 2 must repeat the first logs to within 0.05. The GPU is named with the results.

Status, 14 Dec about 10:55 UTC, when the entry was finished: neither the general-knowledge test nor the eight arms had started, because no GPU was free on AWS or Kaggle. No result is claimed for either; the card says that general knowledge is not measured and that the cause of the mismatch is not known.
