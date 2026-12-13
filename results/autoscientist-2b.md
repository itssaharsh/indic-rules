AutoScientist adapter (run b3915203-8ddb-4b45-a9aa-2192e447acf5: v3.2 rows, LoRA r 16, learning rate 1e-4, 3 epochs, win rate 0.6963) on the public Qwen/Qwen3.5-2B, plain decoding (greedy, at most 1,280 new tokens, thinking off), same prompts, 95% intervals from 2000 paired resamples.

| group | splits | measure, % of prompts | Qwen3.5-2B | with the adapter | difference |
|---|---|---|---|---|---|
| en | 1 | answer loops | 10.6 | 24.5 | 13.9 [10.2, 17.6] |
| en | 1 | every rule kept | 71.6 | 73.3 | 1.6 [-2.5, 5.9] |
| en | 1 | every rule kept and the answer does not loop | 66.1 | 59.8 | -6.3 [-11.0, -1.8] |
| native | 14 | answer loops | 44.4 | 62.4 | 18.0 [16.0, 20.1] |
| native | 14 | every rule kept | 33.6 | 41.3 | 7.6 [5.1, 10.1] |
| native | 14 | every rule kept and the answer does not loop | 20.9 | 20.5 | -0.3 [-2.4, 1.6] |
| roman | 14 | answer loops | 45.3 | 47.2 | 1.9 [-0.1, 3.9] |
| roman | 14 | every rule kept | 25.3 | 40.2 | 14.9 [12.7, 17.1] |
| roman | 14 | every rule kept and the answer does not loop | 15.1 | 24.6 | 9.5 [7.9, 11.3] |
| native, 8 trained | 8 | answer loops | 43.1 | 59.3 | 16.1 [13.8, 18.6] |
| native, 8 trained | 8 | every rule kept | 35.9 | 44.1 | 8.2 [5.3, 10.8] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 22.9 | 23.0 | 0.1 [-2.4, 2.3] |
| native, 6 unseen | 6 | answer loops | 46.1 | 66.6 | 20.5 [17.9, 23.0] |
| native, 6 unseen | 6 | every rule kept | 30.6 | 37.5 | 6.9 [4.1, 9.9] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 18.1 | 17.3 | -0.8 [-3.2, 1.5] |

Native script, every rule kept, adapter minus base by language: hi -2.7, ne -1.4, mr +1.4, ta +2.7, bn +3.5, ml +5.7, as +6.7, sa +8.6, te +10.0, or +12.9, kn +13.1, gu +13.9, pa +15.1, ur +17.1
