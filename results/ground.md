indicifeval-ground, run once: Qwen3.5-4B against Qwen3.5-4B + v32-plainlora (A10G, greedy, at most 1,280 new tokens, thinking off). Ground prompts differ by language, so groups are the mean over languages, and 95% intervals come from 2000 resamples of prompts within each language.

### plain decoding, 5164 prompts per script

| group | languages | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| native | 14 | answer loops | 18.7 | 27.6 | +8.9 [+7.5, +10.2] |
| native | 14 | every rule kept | 61.2 | 53.3 | -7.9 [-9.4, -6.4] |
| native | 14 | every rule kept and the answer does not loop | 51.1 | 41.0 | -10.1 [-11.7, -8.4] |
| native, 8 trained | 8 | answer loops | 15.4 | 22.0 | +6.5 [+5.0, +8.2] |
| native, 8 trained | 8 | every rule kept | 61.4 | 52.3 | -9.1 [-11.0, -7.1] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 53.1 | 43.1 | -10.0 [-12.1, -7.9] |
| native, 6 unseen | 6 | answer loops | 23.1 | 35.1 | +12.0 [+9.7, +14.3] |
| native, 6 unseen | 6 | every rule kept | 60.9 | 54.7 | -6.3 [-8.6, -4.0] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 48.4 | 38.2 | -10.2 [-12.8, -7.5] |
| Roman | 14 | answer loops | 38.3 | 50.6 | +12.3 [+10.6, +14.0] |
| Roman | 14 | every rule kept | 26.8 | 35.6 | +8.9 [+7.5, +10.2] |
| Roman | 14 | every rule kept and the answer does not loop | 17.7 | 20.0 | +2.4 [+1.1, +3.6] |
| Roman, 8 trained | 8 | answer loops | 35.9 | 49.3 | +13.4 [+11.1, +15.5] |
| Roman, 8 trained | 8 | every rule kept | 31.9 | 39.5 | +7.6 [+5.9, +9.3] |
| Roman, 8 trained | 8 | every rule kept and the answer does not loop | 21.6 | 22.9 | +1.3 [-0.3, +3.1] |
| Roman, 6 unseen | 6 | answer loops | 41.5 | 52.4 | +10.8 [+8.1, +13.4] |
| Roman, 6 unseen | 6 | every rule kept | 19.9 | 30.4 | +10.6 [+8.5, +12.5] |
| Roman, 6 unseen | 6 | every rule kept and the answer does not loop | 12.4 | 16.2 | +3.8 [+2.0, +5.6] |

Native script, every rule kept, adapter minus base by language: ml -13.0, mr -12.9, bn -11.0, te -10.4, gu -10.3, kn -9.7, hi -9.4, ur -8.3, ne -7.3, ta -7.0, or -6.8, pa -3.0, as -2.7, sa +1.8

### penalty decoding (repetition penalty 1.1 on both), 5164 prompts per script

| group | languages | measure, % of prompts | base | adapter | difference |
|---|---|---|---|---|---|
| native | 14 | answer loops | 9.5 | 15.0 | +5.5 [+4.4, +6.6] |
| native | 14 | every rule kept | 58.0 | 44.1 | -13.9 [-15.3, -12.5] |
| native | 14 | every rule kept and the answer does not loop | 53.5 | 38.8 | -14.7 [-16.2, -13.1] |
| native, 8 trained | 8 | answer loops | 8.5 | 12.0 | +3.5 [+2.2, +4.8] |
| native, 8 trained | 8 | every rule kept | 57.5 | 43.1 | -14.4 [-16.3, -12.6] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 53.2 | 39.0 | -14.2 [-16.2, -12.4] |
| native, 6 unseen | 6 | answer loops | 10.7 | 18.9 | +8.2 [+6.3, +10.2] |
| native, 6 unseen | 6 | every rule kept | 58.7 | 45.4 | -13.3 [-15.7, -10.9] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 53.8 | 38.6 | -15.3 [-17.8, -12.7] |
| Roman | 14 | answer loops | 18.3 | 22.5 | +4.2 [+2.7, +5.7] |
| Roman | 14 | every rule kept | 19.3 | 22.1 | +2.8 [+1.8, +4.0] |
| Roman | 14 | every rule kept and the answer does not loop | 16.0 | 18.1 | +2.0 [+1.0, +3.2] |
| Roman, 8 trained | 8 | answer loops | 16.1 | 20.3 | +4.2 [+2.4, +6.0] |
| Roman, 8 trained | 8 | every rule kept | 24.1 | 27.1 | +3.1 [+1.5, +4.7] |
| Roman, 8 trained | 8 | every rule kept and the answer does not loop | 20.7 | 22.9 | +2.2 [+0.7, +3.8] |
| Roman, 6 unseen | 6 | answer loops | 21.1 | 25.4 | +4.3 [+1.9, +6.7] |
| Roman, 6 unseen | 6 | every rule kept | 12.8 | 15.3 | +2.5 [+1.0, +4.1] |
| Roman, 6 unseen | 6 | every rule kept and the answer does not loop | 9.8 | 11.6 | +1.9 [+0.4, +3.3] |

Native script, every rule kept, adapter minus base by language: ur -20.5, ml -17.7, ta -17.0, ne -16.4, or -16.4, mr -16.0, gu -15.9, bn -13.7, as -13.6, pa -11.4, hi -10.7, kn -10.3, te -8.3, sa -7.1
