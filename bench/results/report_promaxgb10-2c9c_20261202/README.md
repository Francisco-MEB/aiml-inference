# GB10 Benchmark Results: Gemma 4 (NVFP4) and Kimi (W4A16)

7 December 2026 · jcarte25 · studies `gemma_nvfp4_promaxgb10-2c9c_20261202` and `kimi_w4a16_promaxgb10-2c9c_20261202`

## Summary

Gemma 4 26B-A4B is the best model to serve from one GB10: it holds 128 simultaneous chat or coding users at interactive speed and scores within a few points of the larger 31B.

- **Gemma study: complete, 0 failed requests.** All three models (12B, 26B-A4B, 31B) finished the speed sweep and the quality evals.
- **Gemma 4 31B is the most accurate** (MMLU-Pro 0.84, HumanEval 0.99) but generates about 10.7 tokens/s per user, right at the 10 tokens/s floor, so it supports only about 8 users.
- **Long prompts (about 2,900 tokens) are the bottleneck for every model.** Time to first token fails first, at 1 to 4 users.
- **Kimi study: incomplete.** Only Kimi-Dev 72B ran. It never meets the interactive bar (about 5.4 tokens/s even with one user). Moonlight 16B and Kimi-Linear 48B failed to start on vLLM.
- **AIME25 scores are wrong for Gemma.** All three show 0.0 because of an answer-extraction bug; a manual check finds 12 to 15 of 30 correct.

## Setup

Both studies ran on 2 December 2026 on one Dell Pro GB10 (promaxgb10-2c9c; Grace ARM CPU, Blackwell GPU, 122 GiB unified memory) under the club protocol aiml-bench/2.0.

|  | Gemma study | Kimi study |
| --- | --- | --- |
| Engine | vLLM 0.33.0 | vLLM 0.33.0 |
| Quantization | NVFP4 (Red Hat AI builds) | W4A16 (community builds from cyankiwi / Neural Magic) |
| Models | Gemma 4 12B (dense), 26B-A4B (MoE, 3.8B active), 31B (dense) | Moonlight 16B-A3B, Kimi-Linear 48B-A3B, Kimi-Dev 72B (dense, coding) |
| Thinking | Off | Off (these models have no reasoning mode) |

**Speed test.** Each request generates 256 tokens at temperature 0, with 1 to 128 simultaneous users. There are three prompt types: short chat (about 40 tokens in), coding (about 86 tokens) and long context (about 2,900 tokens).

**Capacity** is the most simultaneous users a model serves while meeting the *interactive* target: 95% of requests get their first token within 2 s, and the median user receives at least 10 tokens/s. "≥128" means it passed at the highest level tested.

**Quality** uses lm-eval with a 16k context: MMLU-Pro (100 questions per subject, 1,400 in all), GPQA Diamond, IFEval, GSM8K, HumanEval and AIME 2025.

## Gemma 4 results (NVFP4)

The 26B-A4B is a mixture-of-experts model that uses only 3.8B parameters per token, so it is both the fastest and the highest-capacity of the three.

![Per-user decode speed vs simultaneous users, short chat prompts](gemma_decode_vs_users.png)

*Source: `../gemma_nvfp4_promaxgb10-2c9c_20261202/combined/report/Summary.csv`, short_chat rows.*

### Capacity and throughput

| Model | Weights (GB) | Capacity: chat (users) | Capacity: coding (users) | Capacity: long context (users) | First token, long context, 1 user (s) | Total output at 128 chat users (tok/s) |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 10.3 | ≥128 | 64 | 2 | 0.55 | 1,418 |
| Gemma 4 26B-A4B | 16.4 | ≥128 | ≥128 | 4 | 0.39 | 1,516 |
| Gemma 4 31B | 23.3 | 8 | 8 | 1 | 1.30 | 457 |

With long prompts, waiting for the first token is what fails, not generation speed: at 16 users the 12B's 95th-percentile first-token time is 8.5 s.

### Quality

| Model | MMLU-Pro | GPQA Diamond | IFEval (strict, prompt) | GSM8K | HumanEval (pass@1) | AIME25 (manual check) |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma 4 12B | 0.72 | 0.57 | 0.88 | 0.85 | 0.95 | ~12/30 |
| Gemma 4 26B-A4B | 0.78 | 0.65 | 0.89 | 0.85 | 0.95 | ~13/30 |
| Gemma 4 31B | **0.84** | **0.71** | **0.92** | **0.87** | **0.99** | ~15/30 |

GPQA and GSM8K use the flexible-extract score; their strict-match scores are about 0 for every model in both studies because of answer formatting. The AIME25 column is a manual estimate: the official score is 0.0 (see Caveats).

## Kimi results (W4A16)

Only Kimi-Dev 72B ran, and it is too slow for interactive use on one GB10: about 5.4 tokens/s per user even with one user, so its capacity is 0 for every prompt type. Kimi K2 and K3 (about 1T parameters) fit on no club machine, so this study uses three smaller Moonshot models.

| Model | Status | Why |
| --- | --- | --- |
| Kimi-Dev 72B (dense, coding) | Ran: speed sweep up to 32 users, plus quality | |
| Moonlight 16B-A3B | Failed to start | vLLM looked for files missing from the local model cache and was not allowed to download them |
| Kimi-Linear 48B-A3B | Failed to start | The model's custom tokenizer code is incompatible with the installed transformers version (`ImportError: bytes_to_unicode`) |

The Kimi study does not pass `bench/harness/validate_results.py`: the six failed-start runs have empty request files.

### Kimi-Dev 72B speed

| Prompt type | Speed, 1 user (tok/s) | First token, 1 user (s) | First token at 32 users, p95 (s) | Total output at 32 users (tok/s) |
| --- | --- | --- | --- | --- |
| Short chat | 5.4 | 0.21 | 3.7 | 149 |
| Coding | 5.4 | 0.40 | 7.5 | 138 |
| Long context | 5.2 | 7.8 | not run past 4 users | 12 at 4 users |

Per-user speed stays flat at about 5 tokens/s up to 32 users, so the server shares well, but every user gets half the speed the interactive target needs.

### Kimi-Dev 72B quality

| MMLU-Pro | GPQA Diamond | IFEval (strict, prompt) | GSM8K | HumanEval (pass@1) | AIME25 |
| --- | --- | --- | --- | --- | --- |
| 0.67 | 0.50 | 0.33 | 0.85 | 0.86 | 0.23 (7/30) |

Kimi-Dev scores at or below Gemma 4 12B on every benchmark: it ties on GSM8K and trails Gemma's manually checked AIME score. It also has about 4 times the weights (44.5 GB) and runs at about a quarter of the speed.

## Caveats and known issues

- **AIME25 scores are unreliable in both studies.** The task's scorer only finds answers inside `\boxed{}`. Gemma never uses it, so its correct answers (for example 70, 16, 117) all scored 0. Kimi-Dev used it on 9 of 30 problems. The Gemma figures in this document come from checking the last number of each response; treat them as estimates until the scorer is fixed.
- **Kimi-Dev's IFEval score (0.33) is suspiciously low.** That may be a chat-template or formatting problem rather than the model's ability; check before quoting it.
- **The Kimi study uses community quantizations** (no vendor builds exist), a documented deviation from the protocol.
- **The Gemma models run at NVFP4 by choice**, although BF16 fits, so that all families on the Dells compare 4-bit against 4-bit.
- **Power figures are GPU-only** (nvidia-smi); unified memory and CPU are not included.

## Next steps

- [ ] Fix the AIME25 answer extraction and re-score from the saved samples (no rerun needed)
- [ ] Cache Moonlight 16B's missing files and rerun it
- [ ] Fix Kimi-Linear 48B's tokenizer incompatibility and rerun it
- [ ] Check Kimi-Dev's chat template, then re-check IFEval
- [ ] Run the same Gemma lineup on the Mac (MLX 4-bit) for the head-to-head comparison
