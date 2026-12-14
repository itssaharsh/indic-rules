ifeval-hi: prompt-level accuracy, base against adapter on the same prompts, 95% intervals from 2000 resamples:
| model | arm | group | splits | prompts | metric | base | adapter | difference |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | long+v32-plainlora | native | 1 | 848 | loose | 61.6 [58.4, 64.7] | 69.7 [66.6, 72.6] | 8.1 [5.2, 11.2] |
| Qwen3.5-4B | long+v32-plainlora | native | 1 | 848 | strict | 56.8 [53.4, 60.0] | 65.7 [62.5, 68.9] | 8.8 [5.9, 11.9] |
| Qwen3.5-4B | plain+v32-plainlora | native | 1 | 848 | loose | 59.7 [56.2, 63.1] | 68.2 [65.1, 71.1] | 8.5 [5.4, 11.6] |
| Qwen3.5-4B | plain+v32-plainlora | native | 1 | 848 | strict | 54.7 [51.3, 58.1] | 64.3 [61.1, 67.3] | 9.6 [6.5, 12.6] |
