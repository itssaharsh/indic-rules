Same scorer, prompts and settings for every model (A10G, greedy, at most 1,280 new tokens, thinking off). Native = the 14 native-script splits. Stricter = every rule kept and the answer does not loop. Last column: our adapter minus this model, with a 95% interval from 2000 paired resamples.
| model | decoding | native, every rule kept | native, stricter | English, every rule kept | adapter minus model, native stricter |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | plain | 47.3 | 40.8 | 88.8 | +14.5 [12.2, 17.0] |
| Qwen3-4B-Instruct-2507 | penalty | 47.8 | 43.6 | 87.8 | +18.3 [16.0, 20.7] |
| Phi-4-mini-instruct | plain | 24.3 | 15.4 | 71.4 | +39.9 [37.4, 42.6] |
| Phi-4-mini-instruct | penalty | 23.8 | 19.8 | 60.4 | +42.1 [39.4, 44.7] |
| Qwen3.5-4B + this adapter | plain | 65.2 | 55.3 | 82.4 | |
| Qwen3.5-4B + this adapter | penalty | 66.1 | 61.9 | 80.6 | |
