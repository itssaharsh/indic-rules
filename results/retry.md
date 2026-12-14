Check and retry, added after the results (not a prediction). Pass = every rule kept and the answer does not loop. One try: repetition penalty 1.1. Two tries: plain greedy decoding again when the first answer fails. Native script, 14 languages. 95% intervals: translated, prompts resampled once across languages (eval/repetition.py); natively written, within each language (eval/ground_table.py).

| test | base, one try | base, two tries | adapter, one try | adapter, two tries | adapter minus base, two tries |
|---|---|---|---|---|---|
| IndicIFEval, translated | 52.7 | 61.5 | 61.9 | 69.7 | +8.2 [6.2, 10.4] |
| IndicIFEval-ground, written natively | 53.5 | 65.9 | 54.6 | 65.7 | -0.2 [-1.7, +1.3] |
