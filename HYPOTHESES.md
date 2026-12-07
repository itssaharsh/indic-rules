# Hypotheses, written before any training run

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
