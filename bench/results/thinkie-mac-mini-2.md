# Mac Mini 2: Qwen and GLM studies (thinkie / Tyler)

**Status: speed results are complete and usable. Both studies still FAIL validation, because of
GPU out-of-memory errors: in the quality phase (no quality scores) and, for Qwen, at the
concurrency where each model's memory runs out.** These results are on the `thinkie` branch
instead of a `results/<study_id>` branch because they don't pass
`bench/harness/validate_results.py`.

| Study | Models | Server | Validation | Use |
|---|---|---|---|---|
| `qwen_4bit_CRC-KKXDGWPW19_20261130` | qwen3.5-9b, qwen3.8-27b, qwen3.6-35b-a3b | `mlx_lm_server.py` launcher | 7 failures (3 quality, 4 OOM speed levels), 3 warnings | **current** |
| `glm_4bit_CRC-KKXDGWPW19_20261201` | glm4-9b, glm4.7-flash | `mlx_lm_server.py` launcher | 2 failures (quality only), 2 warnings | **current** |
| `qwen_4bit_CRC-KKXDGWPW19_20261129` | same Qwen models | plain `mlx_lm.server` | 12 failures, 3 warnings | superseded |
| `glm_4bit_CRC-KKXDGWPW19_20261130` | same GLM models | plain `mlx_lm.server` | 4 failures, 2 warnings | superseded |

Machine: CRC-KKXDGWPW19, Mac Mini (Mac18,5, Apple M6, **32 GiB** unified memory), macOS 27.2.1.
Engine: MLX (mlx-lm 0.32.2, mlx 0.32.4), mlx-community 4-bit builds, thinking off, protocol
`aiml-bench/2.0`, `stop` mode. The current studies were rerun on 2026-11-30/12-01 after pulling
`main` (`a48df21`), which starts the server through `serving/mlx/mlx_lm_server.py` (listen backlog
raised from 5 to 128). The superseded studies ran before that and lost requests to connection
resets at 8+ users; they are kept for the record only.

## Takeaways

1. **The connection-reset fix worked.** Every `Connection reset by peer` / `Broken pipe` error is
   gone. GLM ran with zero speed errors up to 64 users (128 for glm4-9b short_chat), and
   qwen3.5-9b with zero errors up to 64.
2. **glm4-9b serves the most users on this machine:** 16 users on short_chat and coding at the
   interactive target, and a peak of 602 tok/s at 128 users with no errors.
3. **qwen3.6-35b-a3b is the fastest for one user (64.4 tok/s)** and handles 16 short_chat users,
   but runs out of GPU memory at 4 users on coding and long documents, and at 32 on short_chat.
4. **glm4.7-flash is the best all-round MoE:** 53.6 tok/s for one user, 16 coding users, and it
   never ran out of memory in the speed runs.
5. **qwen3.8-27b is too slow here:** 9.6 tok/s for one user, under the 10 tok/s interactive
   target, so its capacity is 0 on every workload.
6. **No model meets the interactive target on long documents** (p95 first token ≤ 2 s): prefilling
   the ~2,900-token prompt alone takes more than 2 s, even for one user.
7. **Quality is not measured** on this machine (see "Quality phase").

## Results (current studies)

Interactive target: p95 time to first token ≤ 2 s and median per-user decode ≥ 10 tok/s.
From each study's `combined/report/Models.csv` and `Capacity.csv`.

| Model | Type | 1-user decode (tok/s) | 1-user prefill (tok/s) | Users at target: chat / long doc / coding | Peak throughput |
|---|---|---|---|---|---|
| qwen3.5-9b | dense | 31.5 | 1,045 | 16 / 0 / 8 | 322 tok/s @ 64 (chat) |
| qwen3.8-27b | dense | 9.6 | 291 | 0 / 0 / 0 | 54 tok/s @ 16 (chat) |
| qwen3.6-35b-a3b | MoE, 3B active | 64.4 | 1,564 | 16 / 1 / 2 | 200 tok/s @ 16 (chat) |
| glm4-9b | dense | 27.7 | 930 | 16 / 0 / 16 | 602 tok/s @ 128 (chat) |
| glm4.7-flash | MoE, 30B / 3B active | 53.6 | 1,045 | 8 / 0 / 16 | 287 tok/s @ 64 (coding) |

What limited capacity (first level that missed the target):

| Model | short_chat | long_context_prefill | coding |
|---|---|---|---|
| qwen3.5-9b | decode speed at 32 | first token at 1 | first token at 16 |
| qwen3.8-27b | decode speed at 1 | first token + decode at 1 | decode speed at 1 |
| qwen3.6-35b-a3b | **out of memory** at 32 | first token at 2 | **out of memory** at 4 |
| glm4-9b | decode speed at 32 | first token at 1 | first token + decode at 32 |
| glm4.7-flash | decode speed at 16 | first token at 1 | decode speed at 32 |

Compared with the superseded runs, single-user speed is the same within noise (qwen3.5-9b rose
from 26.0 to 31.5 tok/s), but capacity and peak throughput are much higher, because the old
runs were cut short by connection resets at 8 to 16 users.

## Errors in the current studies

Every remaining speed error is the GPU running out of memory:

```
[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)
mlx_lm.server generation thread died
```

MLX has no request queue and no preallocated KV pool (unlike vLLM), so it starts every request at
once and allocates as it goes. After the first error the generation thread stays dead (mlx-lm
0.32.2, `_run_generate` in `server.py`), and every later request gets `HTTP 404 {"error":
"generation thread died"}`. That is why whole batches fail, not just the request that ran out.

| Model | Workload, users (errored requests) |
|---|---|
| qwen3.5-9b | short_chat 128 (384 of 384) |
| qwen3.8-27b | coding 4 (20), long_prefill 4 (16) |
| qwen3.6-35b-a3b | coding 4 (20), long_prefill 4 (12), short_chat 32 (64) |
| glm4-9b, glm4.7-flash | none |

These are this machine's memory limits, not measurement problems: a rerun gives the same result.
In `stop` mode each is the level where that workload stopped, so it doesn't change any capacity
figure, but the validator still counts it as a failure.

## Quality phase: all 5 models failed, out of memory

The protocol (section 7) runs lm-eval against a server with 32 slots, 32 concurrent requests and
up to 4,096 output tokens. On 32 GB the server runs out of GPU memory within a few minutes, and
lm-eval exits (`404 Not Found` / `Session is closed`) with no results. This happened in every
study, before and after the launcher fix. (The first Qwen study also hit a GPQA
`DatasetNotFoundError` before the gated dataset's terms were accepted; that is resolved.)

Quality for these builds is out of scope for this machine. A quality score belongs to the
repo@revision, not the machine (protocol section 7), so a run of the same mlx-community builds on a
larger Mac would cover them.

## Not covered

- GLM large model: glm4.5-air is 60 GB at 4-bit, too large for 32 GB. glm4.6v-flash has no MLX
  build in the catalog.
- Caveats for everything above: 4-bit only, thinking off, GPU-only power, one machine.
