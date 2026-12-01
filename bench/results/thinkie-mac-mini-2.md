# Mac Mini 2: Qwen and GLM studies (thinkie / Tyler)

**Status: both studies FAIL validation. Speed data is partly usable; there are no quality scores.**
These results are on the `thinkie` branch instead of a `results/<study_id>` branch because they
don't pass `bench/harness/validate_results.py`.

| Study | Models | Validation |
|---|---|---|
| `qwen_4bit_CRC-KKXDGWPW19_20261129` | qwen3.5-9b, qwen3.8-27b, qwen3.6-35b-a3b | 12 failures, 3 warnings |
| `glm_4bit_CRC-KKXDGWPW19_20261130` | glm4-9b, glm4.7-flash | 4 failures, 2 warnings |

Machine: CRC-KKXDGWPW19, Mac Mini (Mac18,5, Apple M6, **32 GiB** unified memory), macOS 27.2.1.
Engine: MLX (mlx-lm 0.32.2, mlx 0.32.4), mlx-community 4-bit builds, thinking off, protocol
`aiml-bench/2.0`, `stop` mode. Both studies ran on plain `mlx_lm.server`, before the
`serving/mlx/mlx_lm_server.py` launcher reached `main` (`a48df21`).

## Takeaways

1. **GLM4.7-Flash is the best all-round pick on this machine so far:** 54 tok/s for one user, and
   it never ran out of memory in the speed runs. Its only errors (8 users) were connection resets
   (see below). This is speed and stability only: no model has a quality score.
2. **Qwen3.6-35B-A3B is the fastest for one user (63.9 tok/s)** but runs out of GPU memory at 4
   users on coding and long documents. Best only for single-user or short-chat use on 32 GB.
3. **MoE beats dense here.** Both MoE models (about 3B active) are about 2x the 9B dense models and
   about 6x qwen3.8-27b.
4. **Most speed-level errors were connection resets, not memory.** Every error at 8 and 16 users
   came from `mlx_lm.server`'s listen backlog of 5, which `main` now fixes. Real out-of-memory errors
   are limited to the two large Qwen models at 4 users and to every quality phase.
5. **Quality needs a decision from the benchmarks lead** (see "What would fix it").

## Why it failed

There are two separate causes. An earlier version of this writeup put every error down to memory;
that was wrong for the 8 and 16 user levels.

### 1. Connection resets at 8+ users (fixed on `main`, not yet rerun)

`mlx_lm.server` runs on Python's `ThreadingHTTPServer`, which lets only 5 new connections wait. When
a batch opens 8 or more at the same instant, macOS refuses the rest and the client gets
`Connection reset by peer`. The server itself keeps running. Mac Mini 1 found this on 2026-11-29
(`docs/overview.md`, technical debt register). `main` now starts the server through
`serving/mlx/mlx_lm_server.py`, which raises the backlog to 128 and changes no inference setting.

### 2. GPU out of memory (still open)

```
[METAL] Command buffer execution failed: Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)
mlx_lm.server generation thread died
```

This is the GPU running out of memory partway through a batch, not a system memory failure: the
server logs have no `malloc`, `bad_alloc`, `Resource limit` or killed-process errors. MLX has no
request queue and no preallocated KV pool (unlike vLLM), so it starts every request at once and
allocates as it goes. After the first error the generation thread stays dead (mlx-lm 0.32.2,
`_run_generate` in `server.py`), and every later request gets `HTTP 404 {"error": "generation
thread died"}`.

### Errored requests by cause (from each run's `requests.csv`)

| Model | Workload, users (errored requests) | Cause |
|---|---|---|
| qwen3.5-9b | short_chat 16 (32), coding 8 (3) | connection reset |
| qwen3.8-27b | short_chat 8 (5) | connection reset |
| qwen3.8-27b | coding 4 (20), long_prefill 4 (16) | out of memory |
| qwen3.6-35b-a3b | short_chat 8 (4) | connection reset |
| qwen3.6-35b-a3b | coding 4 (20), long_prefill 4 (12) | out of memory |
| glm4-9b | 8 (2) | connection reset |
| glm4.7-flash | 8 (4 reset + 3 broken pipe) | connection reset (broken pipes probably the same) |

### Quality phase: all 5 models failed, out of memory

The protocol (section 7) runs lm-eval against a server with 32 slots and 32 concurrent requests. On
32 GB the server runs out of GPU memory within about a minute, so lm-eval exits with 0 results.

- **GLM (2026-11-30):** out of memory, both models.
- **Qwen, first run (2026-11-30, 05:48–05:57Z):** out of memory, and GPQA also failed with
  `DatasetNotFoundError` because the HF account had not yet accepted the gated dataset's terms.
- **Qwen, quality-only rerun (2026-12-01, 01:36–01:39Z),** after the GPQA terms were accepted and
  access was confirmed: the GPQA error is gone, but all three models ran out of GPU memory again,
  0.9 to 1.3 min each (runs `20261201T013622Z`, `T013739Z`, `T013832Z`). This rerun accounts for the
  3 extra validation failures (9 to 12).

## What the data means

**Usable:** every level that finished with zero errors. That includes single-user decode speed, time
to first token, prefill speed, and the scaling curve up to the first error:

- GLM: both models clean at 1, 2 and 4 users on every workload.
- qwen3.5-9b: clean up to 4 users everywhere, 8 on short_chat.
- qwen3.8-27b and qwen3.6-35b-a3b: clean at 1 and 2 users everywhere, and at 4 on short_chat.

Where the first error was a connection reset (every model at 8 users, qwen3.5-9b at 16), these
limits come from the server's connection backlog, not the model or memory, and will probably rise
on a rerun with the new launcher.

| Model | Type | 1-user decode (tok/s) | Clean up to | First error |
|---|---|---|---|---|
| qwen3.5-9b | dense | 26.0 | 4 users (8 on chat) | connection reset |
| qwen3.8-27b | dense | 9.6 | 2 users (4 on chat) | out of memory at 4 |
| qwen3.6-35b-a3b | MoE, 3B active | 63.9 | 2 users (4 on chat) | out of memory at 4 |
| glm4-9b | dense | 27.6 | 4 users | connection reset |
| glm4.7-flash | MoE, 3B active | 54.0 | 4 users | connection reset |

Single-user numbers are from `combined/report/Models.csv`.

**Not reliable:**

- **Peak throughput.** Every model's peak (e.g. 154.8 tok/s @ 8 for qwen3.6-35b-a3b) comes from a
  level with errors, so it's left out of the table above.
- **Capacity ("users at the interactive target").** Cut short by connection resets or memory, not
  by the model getting too slow.
- **Quality:** none measured.

## What would fix it

**Connection resets:** merge `main` into this branch and rerun the levels that had resets. Completed
levels are kept.

**Out of memory:** the protocol fixes these settings, so a member can't change them. The benchmarks
lead would need to decide one of the following:

- Take the quality scores for these builds from another machine. A quality score belongs to the
  repo@revision, not the machine (protocol section 7), so a Mac Studio run of the same mlx-community
  builds would cover them. **Recommended:** no protocol change.
- Allow lower quality concurrency (e.g. 4 to 8) on 32 GB machines. Our estimate at that concurrency:
  about 2 to 5 h per small or MoE model and 8 to 15 h for qwen3.8-27b.
- Change how the Mac server runs (needs a protocol version bump, and the Mac speed numbers re-measured
  to stay comparable):
  - recover after an out-of-memory error instead of leaving the generation thread dead, so lm-eval's
    retries can succeed;
  - cap prefill memory with `--prefill-step-size` (default 2048; Qwen 9B crashed while prefilling
    32 prompts of about 1,600 tokens each) and the prompt cache with `--prompt-cache-bytes`
    (no limit by default);
  - raise the GPU's memory limit (`sudo sysctl iogpu.wired_limit_mb=...`; it is `0`, the macOS
    default, on this machine, and resets on reboot).
- Or have the validator count out-of-memory errors at the stopping level as the capacity limit
  instead of a failure.

## Not covered

- GLM large model: glm4.5-air is 60 GB at 4-bit, too large for 32 GB. glm4.6v-flash has no MLX
  build in the catalog.
- Caveats for everything above: 4-bit only, thinking off, GPU-only power, one machine.
