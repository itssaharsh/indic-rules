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

## Smaller numbers quoted in the card (translated test, native script; `longform/v4_facts.py`)

Loops, %: length rule -> (prompts, base, version 4). Rules: kept by the base -> by version 4, %.

```
plain {'at least': (728, 36.4, 47.5), 'none': (5642, 16.7, 19.7), 'less than': (490, 11.0, 16.5)}
 loops only with adapter 954 cut 776
english_capital 66->73; english_lowercase 63->65; repeat_prompt 67->79; two_responses 76->77; number_placeholders 67->74; postscript 63->62; constrained_response 96->92; json_format 79->82; multiple_sections 53->51; number_bullet_lists 75->84; number_highlighted_sections 85->89; title 88->95; existence 83->75; forbidden_words 63->74; frequency 70->69; letter_frequency 66->67; response_language 32->71; nth_paragraph_first_word 49->58; number_paragraphs 66->89; number_sentences 67->67; number_words 53->53; no_comma 58->86; end_checker 66->66; quotation 46->65;
penalty {'at least': (728, 21.7, 25.1), 'none': (5642, 8.2, 7.8), 'less than': (490, 4.5, 5.3)}
 loops only with adapter 458 cut 400
english_capital 63->74; english_lowercase 67->64; repeat_prompt 60->73; two_responses 74->85; number_placeholders 71->83; postscript 55->57; constrained_response 93->91; json_format 82->94; multiple_sections 51->48; number_bullet_lists 77->84; number_highlighted_sections 88->91; title 91->95; existence 81->74; forbidden_words 70->75; frequency 74->66; letter_frequency 62->60; response_language 35->74; nth_paragraph_first_word 44->58; number_paragraphs 70->89; number_sentences 65->69; number_words 55->54; no_comma 54->84; end_checker 75->68; quotation 47->72;
rows 37072 {'bn': 4113, 'te': 3943, 'en': 4599, 'hi': 4302, 'ur': 4131, 'ta': 3943, 'gu': 4163, 'pa': 4113, 'ml': 3765} Indian % 87.59441087613294 looping 19
mean words new 158.35371942086869 old 152.45883989596564
```
