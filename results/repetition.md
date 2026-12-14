Looping answers and rules kept without looping, Qwen3.5-4B: base `plain` against `plain+v4-plainlora`, same prompts, 95% intervals from 2000 resamples.
| group | splits | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| en | 1 | answer loops | 2.0 | 6.5 | 4.5 [2.0, 6.7] |
| en | 1 | every rule kept and the answer does not loop | 86.5 | 78.4 | -8.2 [-12.0, -4.5] |
| native | 14 | answer loops | 18.4 | 22.4 | 4.0 [2.5, 5.4] |
| native | 14 | every rule kept and the answer does not loop | 48.5 | 55.3 | 6.8 [4.7, 8.9] |
| roman | 14 | answer loops | 23.1 | 31.2 | 8.1 [6.4, 9.6] |
| roman | 14 | every rule kept and the answer does not loop | 27.8 | 32.6 | 4.7 [3.1, 6.3] |
REPETITION END
