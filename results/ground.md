indicifeval-ground, run once: Qwen3.5-4B against Qwen3.5-4B + v4-plainlora (A10G, greedy, at most 1,280 new tokens, thinking off). Ground prompts differ by language, so groups are the mean over languages, and 95% intervals come from 2000 resamples of prompts within each language.

### plain decoding, 5164 prompts per script

| group | languages | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| native | 14 | answer loops | 18.7 | 24.3 | +5.6 [+4.3, +7.0] |
| native | 14 | every rule kept | 61.2 | 64.6 | +3.5 [+2.1, +4.8] |
| native | 14 | every rule kept and the answer does not loop | 51.1 | 50.4 | -0.6 [-2.2, +1.0] |
| native, 8 trained | 8 | answer loops | 15.4 | 18.8 | +3.4 [+1.9, +5.0] |
| native, 8 trained | 8 | every rule kept | 61.4 | 65.0 | +3.7 [+1.9, +5.4] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 53.1 | 54.0 | +0.9 [-1.2, +2.9] |
| native, 6 unseen | 6 | answer loops | 23.1 | 31.7 | +8.6 [+6.3, +10.9] |
| native, 6 unseen | 6 | every rule kept | 60.9 | 64.1 | +3.2 [+1.0, +5.5] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 48.4 | 45.7 | -2.6 [-5.2, -0.2] |
| Roman | 14 | answer loops | 38.3 | 52.3 | +13.9 [+12.3, +15.7] |
| Roman | 14 | every rule kept | 26.8 | 44.9 | +18.2 [+16.7, +19.6] |
| Roman | 14 | every rule kept and the answer does not loop | 17.7 | 22.9 | +5.3 [+3.9, +6.6] |
| Roman, 8 trained | 8 | answer loops | 35.9 | 52.0 | +16.1 [+14.1, +18.3] |
| Roman, 8 trained | 8 | every rule kept | 31.9 | 45.8 | +13.9 [+12.1, +15.6] |
| Roman, 8 trained | 8 | every rule kept and the answer does not loop | 21.6 | 24.1 | +2.5 [+0.7, +4.3] |
| Roman, 6 unseen | 6 | answer loops | 41.5 | 52.5 | +11.0 [+8.3, +13.7] |
| Roman, 6 unseen | 6 | every rule kept | 19.9 | 43.8 | +23.9 [+21.5, +26.4] |
| Roman, 6 unseen | 6 | every rule kept and the answer does not loop | 12.4 | 21.3 | +8.9 [+6.8, +11.1] |

Native script, every rule kept, adapter minus base by language: ml +0.3, ta +0.5, bn +0.5, ne +0.6, mr +1.1, or +2.2, kn +2.4, gu +4.0, hi +4.6, as +5.4, pa +5.7, ur +6.8, te +6.9, sa +7.4

### penalty decoding (repetition penalty 1.1 on both), 5164 prompts per script

| group | languages | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| native | 14 | answer loops | 9.5 | 12.6 | +3.2 [+2.0, +4.3] |
| native | 14 | every rule kept | 58.0 | 61.8 | +3.8 [+2.3, +5.2] |
| native | 14 | every rule kept and the answer does not loop | 53.5 | 54.6 | +1.1 [-0.4, +2.7] |
| native, 8 trained | 8 | answer loops | 8.5 | 9.8 | +1.3 [-0.0, +2.5] |
| native, 8 trained | 8 | every rule kept | 57.5 | 62.1 | +4.6 [+2.7, +6.4] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 53.2 | 56.5 | +3.3 [+1.3, +5.2] |
| native, 6 unseen | 6 | answer loops | 10.7 | 16.4 | +5.7 [+3.7, +7.6] |
| native, 6 unseen | 6 | every rule kept | 58.7 | 61.4 | +2.7 [+0.3, +5.1] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 53.8 | 52.1 | -1.7 [-4.3, +0.9] |
| Roman | 14 | answer loops | 18.3 | 24.6 | +6.4 [+5.0, +7.8] |
| Roman | 14 | every rule kept | 19.3 | 33.4 | +14.2 [+12.9, +15.4] |
| Roman | 14 | every rule kept and the answer does not loop | 16.0 | 26.4 | +10.3 [+9.1, +11.5] |
| Roman, 8 trained | 8 | answer loops | 16.1 | 21.7 | +5.6 [+3.8, +7.2] |
| Roman, 8 trained | 8 | every rule kept | 24.1 | 36.9 | +12.8 [+11.0, +14.4] |
| Roman, 8 trained | 8 | every rule kept and the answer does not loop | 20.7 | 30.9 | +10.1 [+8.4, +11.9] |
| Roman, 6 unseen | 6 | answer loops | 21.1 | 28.6 | +7.4 [+5.0, +9.9] |
| Roman, 6 unseen | 6 | every rule kept | 12.8 | 28.8 | +16.0 [+14.0, +18.0] |
| Roman, 6 unseen | 6 | every rule kept and the answer does not loop | 9.8 | 20.3 | +10.6 [+8.6, +12.4] |

Native script, every rule kept, adapter minus base by language: ml -2.6, as -0.4, ne +0.6, or +1.1, ta +2.6, ur +2.7, pa +3.7, sa +4.5, bn +4.6, mr +4.9, gu +5.0, kn +5.6, hi +6.3, te +14.1
