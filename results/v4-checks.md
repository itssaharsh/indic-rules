Test prompts: 10328. Training rows: 37072, of them new in version 4: 4006.

- new rows: 0 prompts equal to a test prompt; 47 of 4006 share a run of 8 words with one
    - 12 rows: एक कविता लिखें। आपकी कविता का पहला शब्द
    - 10 rows: ایک مختصر کہانی لکھیں۔ آپ کی کہانی کا
    - 9 rows: के बारे में एक समाचार लेख लिखें। आपके
    - 8 rows: سوشل میڈیا پوسٹ لکھیں۔ آپ کی پوسٹ کا
    - 7 rows: کے بارے میں ایک مختصر کہانی لکھیں۔ آپ
    - 7 rows: مختصر کہانی لکھیں۔ آپ کی کہانی کا پہلا
    - 7 rows: کہانی لکھیں۔ آپ کی کہانی کا پہلا لفظ
    - 7 rows: میں ایک مختصر کہانی لکھیں۔ آپ کی کہانی
- released rows: 0 prompts equal to a test prompt; 12 of 33066 share a run of 8 words with one
    - 6 rows: کے بارے میں ایک مختصر کہانی لکھیں جو
    - 6 rows: के बारे में एक छोटी कहानी लिखें जो
    - 3 rows: بارے میں ایک مختصر کہانی لکھیں جو ایک
    - 1 rows: बारे में एक छोटी कहानी लिखें जो एक

### plain decoding, native script, % kept, pooled over the 14 languages

| what | count | base | v32 | v4 | v4 minus base | v4 minus v32 |
|---|---|---|---|---|---|---|
| prompts: first_word | 2647 | 73.3 | 62.1 | 81.6 | +8.3 | +19.5 |
| prompts: other | 2517 | 48.7 | 43.9 | 46.9 | -1.8 | +2.9 |
| rule: length_constraints:nth_paragraph_first_word | 2647 | 73.3 | 62.1 | 81.6 | +8.3 | +19.5 |
| rule: keywords:frequency | 1793 | 38.1 | 33.2 | 36.1 | -2.0 | +2.9 |
| rule: length_constraints:number_sentences | 356 | 74.7 | 60.7 | 64.9 | -9.8 | +4.2 |
| rule: keywords:forbidden_words | 253 | 70.8 | 77.5 | 79.4 | +8.7 | +2.0 |
| rule: length_constraints:number_paragraphs | 115 | 84.3 | 86.1 | 87.8 | +3.5 | +1.7 |

### penalty decoding, native script, % kept, pooled over the 14 languages

| what | count | base | v32 | v4 | v4 minus base | v4 minus v32 |
|---|---|---|---|---|---|---|
| prompts: first_word | 2647 | 64.0 | 41.6 | 75.8 | +11.8 | +34.2 |
| prompts: other | 2517 | 51.5 | 46.5 | 47.0 | -4.4 | +0.5 |
| rule: length_constraints:nth_paragraph_first_word | 2647 | 64.0 | 41.6 | 75.8 | +11.8 | +34.2 |
| rule: keywords:frequency | 1793 | 43.3 | 37.5 | 38.1 | -5.1 | +0.7 |
| rule: length_constraints:number_sentences | 356 | 70.2 | 57.0 | 56.7 | -13.5 | -0.3 |
| rule: keywords:forbidden_words | 253 | 68.8 | 75.5 | 76.7 | +7.9 | +1.2 |
| rule: length_constraints:number_paragraphs | 115 | 83.5 | 91.3 | 90.4 | +7.0 | -0.9 |
