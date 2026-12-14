Repetition penalty 1.1 against plain decoding, Qwen3.5-4B base against base + adapter. Loop = a run of 8 words 5 times or more.
Stricter count = every rule kept and the answer does not loop. Plain IndicIFEval rows: stored A10G runs; penalty and IFEval-Hi rows: Kaggle T4, float16.

| arm | answers | base loops % | adapter loops % | every rule kept (benchmark count) | stricter count, difference [95%] |
|---|---|---|---|---|---|
| plain, native hi ta mr kn | 1960 | 15.6 | 22.7 | 60.1 to 68.6 (+8.5) | 53.9 to 58.6 (+4.7 [2.2, 7.1]) |
| penalty 1.1, native hi ta mr kn | 1960 | 7.4 | 9.1 | 60.3 to 70.3 (+10.0) | 57.4 to 66.2 (+8.8 [6.3, 11.2]) |
| plain, English | 490 | 2.0 | 6.7 | 88.2 to 84.5 (-3.7) | 86.5 to 80.2 (-6.3 [-9.8, -2.9]) |
| penalty 1.1, English | 490 | 0.8 | 0.4 | 85.7 to 80.6 (-5.1) | 84.9 to 80.4 (-4.5 [-8.2, -0.8]) |
| plain, IFEval-Hi (T4) | 848 | 11.1 | 12.3 | 57.8 to 67.7 (+9.9) | 51.8 to 60.8 (+9.1 [5.8, 12.5]) |
| penalty, IFEval-Hi (T4) | 848 | 3.5 | 1.5 | 60.3 to 69.1 (+8.8) | 57.9 to 68.2 (+10.3 [7.2, 13.4]) |
