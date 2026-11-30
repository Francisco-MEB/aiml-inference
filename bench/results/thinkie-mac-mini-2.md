# Mac Mini 2: Qwen and GLM studies (thinkie / Tyler)

**Status: both studies FAIL validation. Speed data is partly usable; there are no quality scores.**
These results are on the `thinkie` branch instead of a `results/<study_id>` branch because they
don't pass `bench/harness/validate_results.py`.

| Study | Models | Validation |
|---|---|---|
| `qwen_4bit_CRC-KKXDGWPW19_20261129` | qwen3.5-9b, qwen3.8-27b, qwen3.6-35b-a3b | 9 failures, 3 warnings |
| `glm_4bit_CRC-KKXDGWPW19_20261130` | glm4-9b, glm4.7-flash | 4 failures, 2 warnings |

Machine: CRC-KKXDGWPW19, Mac Mini (Mac18,5, Apple M6, **32 GiB** unified memory), macOS 27.2.1.
Engine: MLX (mlx-lm 0.32.2, mlx 0.32.4), mlx-community 4-bit builds, thinking off, protocol
`aiml-bench/2.0`, `stop` mode.

## Why it failed

**The Mac Mini runs out of GPU memory under concurrent load.** The MLX server logs show:

```
[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)
mlx_lm.server generation thread died
```

When the generation thread dies, the server stays up but answers every further request with
`HTTP 404 {"error": "generation thread died"}` (or the connection is reset). That causes both kinds
of failure:

1. **Quality phase: all 5 models failed.** The protocol (section 7) runs lm-eval against a server
   with 32 slots and 32 concurrent requests. On 32 GB this crashes within seconds, so lm-eval exits
   with 0 results. No model in either study has a quality score.
2. **Speed levels: request errors at the higher user counts.** The validator fails any run with an
   errored request. Errors appear at these levels:

   | Model | Levels with errors (errored requests) |
   |---|---|
   | qwen3.5-9b | short_chat 16 users (32), coding 8 users (3) |
   | qwen3.8-27b | coding 4 users (20), long_prefill 4 users (16), short_chat 8 users (5) |
   | qwen3.6-35b-a3b | coding 4 users (20), long_prefill 4 users (12), short_chat 8 users (4) |
   | glm4-9b | 8 users (2) |
   | glm4.7-flash | 8 users (7) |

Also: during the Qwen study, the HF account had not yet accepted the gated GPQA dataset terms, so
GPQA also failed with `DatasetNotFoundError`. That's fixed now (access confirmed before the GLM run).
The GLM quality failures are memory only.

## What the data means

**Usable:** every level that finished with zero errors. That includes single-user decode speed, time
to first token, prefill speed, and the scaling curve up to the crash point:

- GLM: both models clean at 1, 2 and 4 users on every workload.
- qwen3.5-9b: clean up to 4 users everywhere, 8 on short_chat.
- qwen3.8-27b and qwen3.6-35b-a3b: clean at 1 and 2 users everywhere, and at 4 on short_chat.

Single-user headline numbers (from `combined/report/Models.csv`):

| Model | Type | 1-user decode (tok/s) | Peak aggregate (tok/s @ users) |
|---|---|---|---|
| qwen3.5-9b | dense | 26.0 | 126.5 @ 16 (errored level) |
| qwen3.8-27b | dense | 9.6 | 36.7 @ 8 (errored level) |
| qwen3.6-35b-a3b | MoE, 3B active | 63.9 | 154.8 @ 8 (errored level) |
| glm4-9b | dense | 27.6 | 119.3 @ 8 (errored level) |
| glm4.7-flash | MoE, 3B active | 54.0 | 107.7 @ 8 (errored level) |

**Not reliable:**

- **The levels in the error table above.** Throughput there is partial (e.g. 0 tok/s for the Qwen
  27B / 35B-A3B coding runs at 4 users). These levels show where the machine breaks, not how fast
  the model is. The peak-throughput figures come from these errored levels, so treat them as rough.
- **Capacity ("users at the interactive target").** The out-of-memory crashes cut these short,
  not the model getting too slow. They describe this 32 GB machine's memory limit more than the
  models themselves.
- **Quality:** none measured.

## What would fix it

The protocol fixes these settings, so a member can't change them. The benchmarks lead would need to
decide one of the following:

- Allow lower quality concurrency (e.g. 4 to 8) on 32 GB machines. Our estimate at that concurrency:
  about 2 to 5 h per small or MoE model and 8 to 15 h for qwen3.8-27b.
- Or take the quality scores for these builds from another machine. A quality score belongs to the
  repo@revision, not the machine (protocol section 7), so a Mac Studio run of the same mlx-community
  builds would cover them.
- Or have the validator count out-of-memory errors at the stopping level as the capacity limit
  instead of a failure.

After that, rerun with `bench/run_protocol.sh --config bench/configs/<study_id>.json ...`.
Completed levels are kept.

## Not covered

- GLM large model: glm4.5-air is 60 GB at 4-bit, too large for 32 GB. glm4.6v-flash has no MLX
  build in the catalog.
- Caveats for everything above: 4-bit only, thinking off, GPU-only power, one machine.
