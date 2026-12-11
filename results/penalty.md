Repetition penalty 1.1 on base and adapter alike (A10G, greedy, 1,280 tokens, thinking off), same prompts, 95% intervals from 2000 paired resamples.
| group | splits | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| en | 1 | answer loops | 0.4 | 0.2 | -0.2 [-1.0, 0.4] |
| en | 1 | every rule kept | 85.9 | 80.2 | -5.7 [-9.2, -2.4] |
| en | 1 | every rule kept and the answer does not loop | 85.5 | 80.0 | -5.5 [-9.0, -2.0] |
| native | 14 | answer loops | 9.4 | 10.5 | 1.1 [0.1, 2.2] |
| native | 14 | every rule kept | 55.9 | 66.4 | 10.5 [8.3, 12.6] |
| native | 14 | every rule kept and the answer does not loop | 52.7 | 62.1 | 9.5 [7.4, 11.6] |
| roman | 14 | answer loops | 9.4 | 11.1 | 1.7 [0.7, 2.8] |
| roman | 14 | every rule kept | 31.7 | 41.8 | 10.1 [8.8, 11.5] |
| roman | 14 | every rule kept and the answer does not loop | 29.4 | 38.5 | 9.1 [7.7, 10.5] |
| native, 8 trained | 8 | answer loops | 9.1 | 9.3 | 0.3 [-0.9, 1.5] |
| native, 8 trained | 8 | every rule kept | 57.6 | 68.3 | 10.7 [8.4, 13.0] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 54.2 | 64.2 | 10.0 [7.8, 12.2] |
| native, 6 unseen | 6 | answer loops | 9.8 | 12.1 | 2.3 [0.6, 3.9] |
| native, 6 unseen | 6 | every rule kept | 53.7 | 63.8 | 10.1 [7.6, 12.7] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 50.5 | 59.3 | 8.8 [6.1, 11.3] |

Unrounded, native: stricter count base 52.65, adapter 62.11; every rule kept base 55.93, adapter 66.38.
