Repetition penalty 1.1 on base and adapter alike (A10G, greedy, 1,280 tokens, thinking off), same prompts, 95% intervals from 2000 paired resamples.
| group | splits | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| en | 1 | answer loops | 0.4 | 0.6 | 0.2 [-0.8, 1.0] |
| en | 1 | every rule kept | 85.9 | 80.6 | -5.3 [-8.8, -2.0] |
| en | 1 | every rule kept and the answer does not loop | 85.5 | 80.4 | -5.1 [-8.4, -1.8] |
| native | 14 | answer loops | 9.4 | 9.5 | 0.1 [-1.0, 1.1] |
| native | 14 | every rule kept | 55.9 | 66.1 | 10.2 [8.1, 12.4] |
| native | 14 | every rule kept and the answer does not loop | 52.7 | 61.9 | 9.2 [7.1, 11.4] |
| roman | 14 | answer loops | 9.4 | 12.3 | 2.9 [1.9, 4.0] |
| roman | 14 | every rule kept | 31.7 | 42.0 | 10.4 [9.0, 11.8] |
| roman | 14 | every rule kept and the answer does not loop | 29.4 | 38.4 | 8.9 [7.6, 10.3] |
| native, 8 trained | 8 | answer loops | 9.1 | 8.4 | -0.7 [-1.9, 0.5] |
| native, 8 trained | 8 | every rule kept | 57.6 | 68.2 | 10.6 [8.2, 13.0] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 54.2 | 64.3 | 10.1 [7.8, 12.4] |
| native, 6 unseen | 6 | answer loops | 9.8 | 10.9 | 1.1 [-0.4, 2.7] |
| native, 6 unseen | 6 | every rule kept | 53.7 | 63.4 | 9.7 [7.2, 12.3] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 50.5 | 58.6 | 8.1 [5.5, 10.8] |

Unrounded, native: stricter count base 52.65, adapter 61.88; every rule kept base 55.93, adapter 66.14.
