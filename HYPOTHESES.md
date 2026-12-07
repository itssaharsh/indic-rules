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
