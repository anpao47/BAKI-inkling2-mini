# V12 Source & Build Provenance (`v12_kvfwht_copyelide_concatrms_gfx1201`)

- **Release ID:** `v12_kvfwht_copyelide_concatrms_gfx1201`
- **Promoted Date:** `2026-12-05`
- **Base Immutable V11 Commit:** `b5fc20d6f87ca8771a6a636a1ebc00d62d16dc95` (Build `12874`)
- **Final V12 Commit:** `25cbf7eff86d7247110ded6dab23f74e9ab8ce87` (Build `12878`)
- **Git Tree SHA:** `2972274e9f848b0a0ceb18aededc7cd7718c5cf9`
- **Build Host:** `neon-bonsai-lab` (Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc`, CMake `4.5.1`)
- **Transfer Bundle SHA-256 (`v12_25cbf7eff_final.tar.gz`):** `399cfa04b5bbf71c5c0e4277f48ed5540125d05c1b5d704fdbfcaf203a936eee`

## Commit Stack (`b5fc20d6f..25cbf7eff`, 4 commits, 5 files, +735 / -40)

1. `f5162c9f0` — `v12(12a)`: Fused `l2_clip + FWHT<128> + SET_ROWS` (K) and `rms_norm<128> + FWHT<64> + SET_ROWS` (V) for `Q8_0`, `Q4_0`, and `F16` KV cache types (`src/llama-graph.cpp`, `ggml/src/ggml-cuda/norm.{cu,cuh}`, `ggml/src/ggml-cuda/fusion.cu`). Zero shared memory, all-32-lane warp-parallel quantization with exact `quantize_f32_q8_0_block` / `quantize_f32_q4_0_block` tie-breaking, `12–24` VGPRs, `0 B` spill, `k_set_rows_quant` `96 -> 0` (`-96` dispatches/step in decode, `-104` in `pp1024`), `0.00000000` bit-exact (`GGML_CUDA_FWHT_SET_ROWS_DISABLE=1`).
2. `3c1875447` — `v12(12b)`: Zero-copy elision of contiguous `Q == 1` SWA `depth_mix` `CONT(VIEW(mm2))` nodes inside `ggml_cuda_planar_depth_mix_prepare` (`fusion.cu`, plus dropping `__restrict__` on `x`/`dst` in `rms_norm_mul_q8_1_f32` in `norm.cu` for safe exact in-place execution). Preserves the exact V11/12A graph and `gallocr` memory layout (`0.00 MiB` VRAM delta, `0 B` spill), eliding `63/79` `copyBuffer` calls in `pp5_d8192` and `59/79` in `pp1024` (`0.00000000` bit-exact, `GGML_CUDA_COPY_ELIDE_DISABLE=1`).
3. `bbbf70ce8` — `v12(12c)`: Fused `CONCAT(a, b, dim=1) -> RMS_NORM` (`concat_rms_norm_f32`, `14–16` VGPRs, `0 B` spill) for prefill loop control (`T > 8`), fusing all `96/96` `control()` `concat_cont + rms_norm_f32` pairs (`concat_cont` `101 -> 5` in `pp1024`, `-96` dispatches/pass, `~4.3 ms` GPU saved, `0.00000000` bit-exact, `GGML_CUDA_CONCAT_RMS_DISABLE=1`).
4. `25cbf7eff` — `v12(12d)`: Hardening fix for a latent V11 first-launch stream race in `loop_ctrl_get_barrier` (`inkling2.cu`), switching barrier zero-initialization from default-stream `cudaMemset` to `cudaMemsetAsync(..., stream)` so it strictly orders before the first `loop_ctrl_fused_f32` launch on `ggml-cuda`'s non-blocking compute stream.

## Empirically Evaluated & Reverted V12 Experiments

- **Phase 12B v1 (REVERTED):** Removing `ggml_cont` directly inside `src/models/inkling2.cpp:326` elided all `79/79` `copyBuffer` calls and freed `12–22 MiB` VRAM, but altered `gallocr` compute-buffer layout under DSpark, shifting 256-token trajectories at `d48k`/`d90k` and degrading `kld_vs_cpu` (`0.004034 -> 0.004721`). Replaced cleanly by Phase 12B v3 (`3c1875447`) inside `fusion.cu`, keeping `0.00000000` bit-exactness (`0.004034` KLD, identical 256-token output SHAs across all depths).
