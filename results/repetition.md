Looping answers and rules kept without looping, Qwen3.5-4B: base `plain` against `plain+v32-plainlora`, same prompts, 95% intervals from 2000 resamples.
| group | splits | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| en | 1 | answer loops | 2.0 | 6.7 | 4.7 [2.4, 6.9] |
| en | 1 | every rule kept and the answer does not loop | 86.5 | 80.2 | -6.3 [-9.8, -2.9] |
| native | 14 | answer loops | 18.4 | 23.6 | 5.2 [3.8, 6.6] |
| native | 14 | every rule kept and the answer does not loop | 48.5 | 55.1 | 6.7 [4.6, 8.8] |
| roman | 14 | answer loops | 23.1 | 29.6 | 6.5 [4.9, 7.9] |
| roman | 14 | every rule kept and the answer does not loop | 27.8 | 33.2 | 5.4 [4.0, 7.0] |
