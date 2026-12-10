# Why the AutoScientist adapters for Qwen3.5-4B score below the public model

Measured 8 and 9 Dec 2026 on Hugging Face Jobs (A10G). Adapter probed: the AutoScientist run with our settings on the first 1,000 source prompts (5 epochs, learning rate 2e-4). Its archive's `config.json` says `transformers_version 5.13.0` and its `adapter_config.json` names the base `togethercomputer/Qwen3.5-4B`.

## Loss on 120 training rows, public weights `Qwen/Qwen3.5-4B`, same tokens (`eval/probe/as_loss.py`, `eval/probe/as_loss_tf513.py`)

| transformers | model | loss on the answer | loss on all tokens |
|---|---|---|---|
| 5.27.0 | base | 1.010 | 1.239 |
| 5.27.0 | base + AutoScientist adapter | 1.428 | 1.697 |
| 5.13.0 | base | 1.725 | 2.112 |
| 5.13.0 | base + AutoScientist adapter | 0.749 | 0.986 |

The tokenizer and chat template in the archive give the same token ids as the public ones, and loading the public weights with the archive's config changes nothing (same losses), so the difference is in how the library version computes the model, not in the files. AutoScientist's own training logs for Qwen3.5-4B start at a loss of 1.9 to 2.0; our plain LoRA on the public model starts at 0.96.

Job logs, as printed:

```
VERSIONS transformers 5.13.0
LOSS public config | base | {'answer only': 1.725, 'all tokens': 2.112}
LOSS public config | base + adapter | {'answer only': 0.749, 'all tokens': 0.986}
VERSIONS transformers 5.27.0
LOSS public config | base | {'answer only': 1.01, 'all tokens': 1.239}
LOSS public config | base + adapter | {'answer only': 1.428, 'all tokens': 1.697}
LOSS archive config | base | {'answer only': 1.01, 'all tokens': 1.239}
LOSS archive config | base + adapter | {'answer only': 1.428, 'all tokens': 1.697}
```

## Benchmark, Hindi and English splits, plain transformers generation (`eval/probe/hindi_probe.py`)

| transformers | model | Hindi | English | answers cut at 1,280 tokens |
|---|---|---|---|---|
| 5.27.0 | base | 70.2 | 86.9 | 74 of 980 |
| 5.13.0 | base | 51.8 | 87.6 | 349 of 1,960 (four splits) |
| 5.13.0 | base + AutoScientist adapter | 62.7 | 82.2 | 213 of 980 |

```
RESULT tf5-27-0 hit_token_limit=74/980 hi=70.2 en=86.9
RESULT tf5-13-0 hit_token_limit=349/1960 hi=51.8 en=87.6 kn=41.8 hi_roman=51.2
RESULT tf5-13-0+v3a-as-lr2e-4-ep5 hit_token_limit=213/980 hi=62.7 en=82.2
```

Reading: in the setting it was trained in, the adapter gains 10.9 points in Hindi over its own base. That base is 18 points below what the same weights score under a current library, so the adapted model is still below the public one, and on the public one the adapter makes things worse.
