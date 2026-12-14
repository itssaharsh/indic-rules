ifeval-hi: prompt-level accuracy, base against adapter on the same prompts, 95% intervals from 2000 resamples:
| model | arm | group | splits | prompts | metric | base | adapter | difference |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | long+v32-plainlora | native | 1 | 848 | loose | 61.6 [58.4, 64.7] | 69.7 [66.6, 72.6] | 8.1 [5.2, 11.2] |
| Qwen3.5-4B | long+v32-plainlora | native | 1 | 848 | strict | 56.8 [53.4, 60.0] | 65.7 [62.5, 68.9] | 8.8 [5.9, 11.9] |
| Qwen3.5-4B | penalty+v4-plainlora | native | 1 | 848 | loose | 59.4 [56.0, 62.9] | 67.8 [64.5, 70.9] | 8.4 [5.2, 11.4] |
| Qwen3.5-4B | penalty+v4-plainlora | native | 1 | 848 | strict | 55.1 [51.8, 58.4] | 65.3 [62.1, 68.5] | 10.3 [7.1, 13.3] |
| Qwen3.5-4B | plain+v32-plainlora | native | 1 | 848 | loose | 59.7 [56.6, 63.0] | 68.2 [65.2, 71.2] | 8.5 [5.5, 11.6] |
| Qwen3.5-4B | plain+v32-plainlora | native | 1 | 848 | strict | 54.7 [51.4, 57.9] | 64.3 [61.1, 67.6] | 9.6 [6.6, 12.5] |
| Qwen3.5-4B | plain+v4-plainlora | native | 1 | 848 | loose | 59.7 [56.5, 63.0] | 68.4 [65.4, 71.6] | 8.7 [5.7, 11.8] |
| Qwen3.5-4B | plain+v4-plainlora | native | 1 | 848 | strict | 54.7 [51.5, 58.0] | 64.5 [61.4, 67.7] | 9.8 [6.7, 12.9] |
