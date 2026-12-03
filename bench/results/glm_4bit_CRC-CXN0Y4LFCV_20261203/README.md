# glm_4bit_CRC-CXN0Y4LFCV_20261203

Member: Brandon Martinez (bmarti32). Machine: CRC-CXN0Y4LFCV (Mac17,14, Apple M5 Max, 128 GiB), MLX, 4bit (mlx-community).

- Calibration (levels 1, 2, 4), then `--mode stop --cap-hours 1 --no-quality`. Validation: 0 failures, 3 warnings.
- **Quality phase skipped** at the member's request (`--no-quality`). The config's `quality` section is unchanged. The 3 validator warnings are the missing quality results, one per model. No other study in `bench/results/` has measured these builds' quality. To add it later, run `bench/run_protocol.sh --config bench/configs/glm_4bit_CRC-CXN0Y4LFCV_20261203.json --quality-only`.
- `glm4-9b`, `glm4.7-flash` and `glm4.5-air` are benchmarked. `glm4.6v-flash` is left out because the catalog has no mlx build for it.
- In the Timing sheet, `glm4.5-air` at 1 user shows 17.3 min. That figure includes about 15 min of downloading the 60 GB weights during calibration, not just benchmarking.
