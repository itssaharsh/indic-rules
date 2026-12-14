indicifeval-ground, read after the scores (post hoc). Base Qwen3.5-4B against the adapter, the benchmark's own checkers re-run on the stored answers. Groups: mean over the 14 languages; 95% intervals from 2000 resamples of prompts within each language.

### plain decoding

Answers changed by forgiving the colon (prompts with the first-word rule, native script): base 671, adapter 588.

Rule kept, native script, instruction level:

| rule | instructions | base | adapter | difference |
|---|---|---|---|---|
| length_constraints:nth_paragraph_first_word | 2647 | 73.3 | 81.6 | +8.3 |
| keywords:frequency | 1793 | 38.1 | 36.1 | -2.0 |
| length_constraints:number_sentences | 356 | 74.7 | 64.9 | -9.8 |
| keywords:forbidden_words | 253 | 70.8 | 79.4 | +8.7 |
| length_constraints:number_paragraphs | 115 | 84.3 | 87.8 | +3.5 |

Prompts with every rule kept, base against adapter:

| variant | group | base | adapter | difference |
|---|---|---|---|---|
| as scored | native | 61.2 | 64.6 | +3.5 [+2.1, +4.8] |
| as scored | Roman | 26.8 | 44.9 | +18.2 [+16.7, +19.6] |
| word: forgiven | native | 66.2 | 67.2 | +1.1 [-0.2, +2.4] |
| word: forgiven | Roman | 28.9 | 47.8 | +18.9 [+17.5, +20.3] |
| without first-word prompts | native | 48.0 | 46.7 | -1.3 [-3.5, +1.0] |
| without first-word prompts | Roman | 21.0 | 23.5 | +2.5 [+0.7, +4.3] |

### penalty decoding (repetition penalty 1.1 on both)

Answers changed by forgiving the colon (prompts with the first-word rule, native script): base 953, adapter 763.

Rule kept, native script, instruction level:

| rule | instructions | base | adapter | difference |
|---|---|---|---|---|
| length_constraints:nth_paragraph_first_word | 2647 | 64.0 | 75.8 | +11.8 |
| keywords:frequency | 1793 | 43.3 | 38.1 | -5.1 |
| length_constraints:number_sentences | 356 | 70.2 | 56.7 | -13.5 |
| keywords:forbidden_words | 253 | 68.8 | 76.7 | +7.9 |
| length_constraints:number_paragraphs | 115 | 83.5 | 90.4 | +7.0 |

Prompts with every rule kept, base against adapter:

| variant | group | base | adapter | difference |
|---|---|---|---|---|
| as scored | native | 58.0 | 61.8 | +3.8 [+2.3, +5.2] |
| as scored | Roman | 19.3 | 33.4 | +14.2 [+12.9, +15.4] |
| word: forgiven | native | 67.8 | 66.9 | -0.9 [-2.3, +0.4] |
| word: forgiven | Roman | 21.8 | 37.9 | +16.1 [+14.8, +17.3] |
| without first-word prompts | native | 51.3 | 46.8 | -4.5 [-6.8, -2.2] |
| without first-word prompts | Roman | 18.9 | 22.2 | +3.3 [+1.8, +5.0] |
