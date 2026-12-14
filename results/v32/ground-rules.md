indicifeval-ground, read after the scores (post hoc). Base Qwen3.5-4B against the adapter, the benchmark's own checkers re-run on the stored answers. Groups: mean over the 14 languages; 95% intervals from 2000 resamples of prompts within each language.

### plain decoding

Answers changed by forgiving the colon (prompts with the first-word rule, native script): base 671, adapter 1067.

Rule kept, native script, instruction level:

| rule | instructions | base | adapter | difference |
|---|---|---|---|---|
| length_constraints:nth_paragraph_first_word | 2647 | 73.3 | 62.1 | -11.2 |
| keywords:frequency | 1793 | 38.1 | 33.2 | -4.9 |
| length_constraints:number_sentences | 356 | 74.7 | 60.7 | -14.0 |
| keywords:forbidden_words | 253 | 70.8 | 77.5 | +6.7 |
| length_constraints:number_paragraphs | 115 | 84.3 | 86.1 | +1.7 |

Prompts with every rule kept, base against adapter:

| variant | group | base | adapter | difference |
|---|---|---|---|---|
| as scored | native | 61.2 | 53.3 | -7.9 [-9.4, -6.4] |
| as scored | Roman | 26.8 | 35.6 | +8.9 [+7.5, +10.2] |
| word: forgiven | native | 66.2 | 62.8 | -3.3 [-4.6, -2.1] |
| word: forgiven | Roman | 28.9 | 40.6 | +11.7 [+10.4, +13.0] |
| without first-word prompts | native | 48.0 | 43.5 | -4.5 [-6.8, -2.1] |
| without first-word prompts | Roman | 21.0 | 22.7 | +1.8 [+0.0, +3.4] |

### penalty decoding (repetition penalty 1.1 on both)

Answers changed by forgiving the colon (prompts with the first-word rule, native script): base 953, adapter 1527.

Rule kept, native script, instruction level:

| rule | instructions | base | adapter | difference |
|---|---|---|---|---|
| length_constraints:nth_paragraph_first_word | 2647 | 64.0 | 41.6 | -22.4 |
| keywords:frequency | 1793 | 43.3 | 37.5 | -5.8 |
| length_constraints:number_sentences | 356 | 70.2 | 57.0 | -13.2 |
| keywords:forbidden_words | 253 | 68.8 | 75.5 | +6.7 |
| length_constraints:number_paragraphs | 115 | 83.5 | 91.3 | +7.8 |

Prompts with every rule kept, base against adapter:

| variant | group | base | adapter | difference |
|---|---|---|---|---|
| as scored | native | 58.0 | 44.1 | -13.9 [-15.3, -12.5] |
| as scored | Roman | 19.3 | 22.1 | +2.8 [+1.8, +4.0] |
| word: forgiven | native | 67.8 | 59.6 | -8.2 [-9.5, -6.8] |
| word: forgiven | Roman | 21.8 | 28.1 | +6.3 [+5.1, +7.5] |
| without first-word prompts | native | 51.3 | 46.3 | -5.1 [-7.3, -2.7] |
| without first-word prompts | Roman | 18.9 | 22.2 | +3.3 [+1.7, +5.0] |
