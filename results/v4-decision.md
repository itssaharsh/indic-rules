Adapter v4-plainlora (same recipe as v32-plainlora, 33,066 rows plus the long-form rows) on Qwen3.5-4B. A10G, greedy, at most 1,280 new tokens, thinking off.

## Natively written prompts (indicifeval-ground)

### plain decoding, v4-plainlora against base, 5164 prompts per script

| group | languages | measure, % of prompts | base | v4-plainlora | difference |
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

Native script, every rule kept, v4-plainlora minus base by language: ml +0.3, ta +0.5, bn +0.5, ne +0.6, mr +1.1, or +2.2, kn +2.4, gu +4.0, hi +4.6, as +5.4, pa +5.7, ur +6.8, te +6.9, sa +7.4

### plain decoding, v4-plainlora against v32-plainlora, 5164 prompts per script

| group | languages | measure, % of prompts | v32-plainlora | v4-plainlora | difference |
|---|---|---|---|---|---|
| native | 14 | answer loops | 27.6 | 24.3 | -3.2 [-4.6, -1.9] |
| native | 14 | every rule kept | 53.3 | 64.6 | +11.3 [+9.9, +12.7] |
| native | 14 | every rule kept and the answer does not loop | 41.0 | 50.4 | +9.5 [+8.0, +11.0] |
| native, 8 trained | 8 | answer loops | 22.0 | 18.8 | -3.1 [-4.6, -1.5] |
| native, 8 trained | 8 | every rule kept | 52.3 | 65.0 | +12.7 [+10.8, +14.6] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 43.1 | 54.0 | +10.9 [+9.0, +12.9] |
| native, 6 unseen | 6 | answer loops | 35.1 | 31.7 | -3.4 [-5.6, -1.1] |
| native, 6 unseen | 6 | every rule kept | 54.7 | 64.1 | +9.5 [+7.2, +11.7] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 38.2 | 45.7 | +7.5 [+5.2, +10.0] |
| Roman | 14 | answer loops | 50.6 | 52.3 | +1.6 [+0.0, +3.2] |
| Roman | 14 | every rule kept | 35.6 | 44.9 | +9.3 [+8.1, +10.5] |
| Roman | 14 | every rule kept and the answer does not loop | 20.0 | 22.9 | +2.9 [+1.7, +4.2] |
| Roman, 8 trained | 8 | answer loops | 49.3 | 52.0 | +2.7 [+0.8, +4.9] |
| Roman, 8 trained | 8 | every rule kept | 39.5 | 45.8 | +6.3 [+4.8, +7.8] |
| Roman, 8 trained | 8 | every rule kept and the answer does not loop | 22.9 | 24.1 | +1.2 [-0.3, +2.8] |
| Roman, 6 unseen | 6 | answer loops | 52.4 | 52.5 | +0.2 [-2.4, +2.8] |
| Roman, 6 unseen | 6 | every rule kept | 30.4 | 43.8 | +13.3 [+11.4, +15.3] |
| Roman, 6 unseen | 6 | every rule kept and the answer does not loop | 16.2 | 21.3 | +5.2 [+3.3, +7.0] |

Native script, every rule kept, v4-plainlora minus v32-plainlora by language: sa +5.7, ta +7.4, ne +7.9, as +8.2, pa +8.6, or +9.0, bn +11.5, kn +12.1, ml +13.3, mr +14.0, hi +14.0, gu +14.3, ur +15.1, te +17.3

### penalty decoding, v4-plainlora against base, 5164 prompts per script

| group | languages | measure, % of prompts | base | v4-plainlora | difference |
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

Native script, every rule kept, v4-plainlora minus base by language: ml -2.6, as -0.4, ne +0.6, or +1.1, ta +2.6, ur +2.7, pa +3.7, sa +4.5, bn +4.6, mr +4.9, gu +5.0, kn +5.6, hi +6.3, te +14.1

### penalty decoding, v4-plainlora against v32-plainlora, 5164 prompts per script

| group | languages | measure, % of prompts | v32-plainlora | v4-plainlora | difference |
|---|---|---|---|---|---|
| native | 14 | answer loops | 15.0 | 12.6 | -2.3 [-3.5, -1.2] |
| native | 14 | every rule kept | 44.1 | 61.8 | +17.7 [+16.2, +19.2] |
| native | 14 | every rule kept and the answer does not loop | 38.8 | 54.6 | +15.8 [+14.3, +17.4] |
| native, 8 trained | 8 | answer loops | 12.0 | 9.8 | -2.2 [-3.6, -1.0] |
| native, 8 trained | 8 | every rule kept | 43.1 | 62.1 | +19.0 [+17.1, +20.9] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 39.0 | 56.5 | +17.5 [+15.5, +19.5] |
| native, 6 unseen | 6 | answer loops | 18.9 | 16.4 | -2.5 [-4.4, -0.5] |
| native, 6 unseen | 6 | every rule kept | 45.4 | 61.4 | +16.0 [+13.6, +18.4] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 38.6 | 52.1 | +13.5 [+11.1, +16.0] |
| Roman | 14 | answer loops | 22.5 | 24.6 | +2.2 [+0.7, +3.7] |
| Roman | 14 | every rule kept | 22.1 | 33.4 | +11.3 [+10.0, +12.6] |
| Roman | 14 | every rule kept and the answer does not loop | 18.1 | 26.4 | +8.3 [+7.1, +9.5] |
| Roman, 8 trained | 8 | answer loops | 20.3 | 21.7 | +1.4 [-0.3, +3.2] |
| Roman, 8 trained | 8 | every rule kept | 27.1 | 36.9 | +9.7 [+8.0, +11.3] |
| Roman, 8 trained | 8 | every rule kept and the answer does not loop | 22.9 | 30.9 | +8.0 [+6.3, +9.6] |
| Roman, 6 unseen | 6 | answer loops | 25.4 | 28.6 | +3.2 [+0.8, +5.6] |
| Roman, 6 unseen | 6 | every rule kept | 15.3 | 28.8 | +13.5 [+11.6, +15.4] |
| Roman, 6 unseen | 6 | every rule kept and the answer does not loop | 11.6 | 20.3 | +8.7 [+7.1, +10.4] |

Native script, every rule kept, v4-plainlora minus v32-plainlora by language: sa +11.6, as +13.2, pa +15.1, ml +15.1, kn +15.9, ne +17.0, hi +17.1, or +17.5, bn +18.3, ta +19.5, mr +20.9, gu +21.0, te +22.4, ur +23.1

## Prompts translated from English (IndicIFEval, 29 splits), repetition penalty 1.1 on both

| group | splits | measure, % of prompts | base | v4-plainlora | difference |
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

| group | splits | measure, % of prompts | v32-plainlora | v4-plainlora | difference |
|---|---|---|---|---|---|
| en | 1 | answer loops | 0.2 | 0.6 | 0.4 [-0.4, 1.2] |
| en | 1 | every rule kept | 80.2 | 80.6 | 0.4 [-2.2, 3.1] |
| en | 1 | every rule kept and the answer does not loop | 80.0 | 80.4 | 0.4 [-2.2, 3.1] |
| native | 14 | answer loops | 10.5 | 9.5 | -1.0 [-1.9, -0.2] |
| native | 14 | every rule kept | 66.4 | 66.1 | -0.2 [-1.3, 0.9] |
| native | 14 | every rule kept and the answer does not loop | 62.1 | 61.9 | -0.2 [-1.4, 0.9] |
| roman | 14 | answer loops | 11.1 | 12.3 | 1.2 [0.2, 2.2] |
| roman | 14 | every rule kept | 41.8 | 42.0 | 0.2 [-0.7, 1.2] |
| roman | 14 | every rule kept and the answer does not loop | 38.5 | 38.4 | -0.1 [-1.1, 0.9] |
| native, 8 trained | 8 | answer loops | 9.3 | 8.4 | -0.9 [-2.0, 0.2] |
| native, 8 trained | 8 | every rule kept | 68.3 | 68.2 | -0.1 [-1.4, 1.3] |
| native, 8 trained | 8 | every rule kept and the answer does not loop | 64.2 | 64.3 | 0.1 [-1.3, 1.6] |
| native, 6 unseen | 6 | answer loops | 12.1 | 10.9 | -1.2 [-2.4, 0.1] |
| native, 6 unseen | 6 | every rule kept | 63.8 | 63.4 | -0.4 [-2.0, 1.1] |
| native, 6 unseen | 6 | every rule kept and the answer does not loop | 59.3 | 58.6 | -0.7 [-2.3, 1.0] |

## Keep-or-drop checks (HYPOTHESES.md, 13 Dec)

- 1. natively written, plain, native, every rule kept: v4-plainlora minus v32-plainlora +11.3 [+9.9, +12.7], interval above zero: **met**
- 2. translated, penalty, native, stricter count: v4-plainlora 61.88 against v32-plainlora 62.11, at most 2.0 below: **met**
- 3. translated, penalty, English, every rule kept: v4-plainlora 80.61 against v32-plainlora 80.20, at most 2.0 below: **met**

v4-plainlora REPLACES v32-plainlora.
