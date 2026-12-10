# V17 Source & Build Provenance (`v17_dispatch_fusion_adapt_d5_gfx1201`)

- **Release ID:** `v17_dispatch_fusion_adapt_d5_gfx1201`
- **Promoted Date:** `2026-12-10`
- **Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit `ebbaef190` (`ui: merge near-duplicate components and hooks (#33983)`)
- **Previous Immutable V16 Commit:** `c8a71e247fc8642477870e7ee94617975180042f` (Build `224`, preserved untouched with round-trip tested `scripts/rollback_daily_to_v16.sh` and `run-model.v16.bak`)
- **Final Promoted V17 Commit (`17a-1..17a-4 + 17c-1`):** `e6716363ae8c12edce051f418d5fae57d2353054` (Build `229`, 5 commits above V16, `11 files changed, +1480 / -32`)
- **Git Tree SHA:** `c35ee47970c1ddaa336b6b51cdad60f8e96f01fa`
- **Build Host:** `neon-bonsai-lab` (`~/workspace/upstream-pr-staging/llama.cpp`, branch `v17-opt`, Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc` / `amdclang++`, CMake `4.5.1`, `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`)
- **Candidate Manifest (`candidate_bin_SHA256SUMS`):** `e79334226a3571fa8245b2c222e40ea0d2964feaec027757ddcc04a9279c9075` (`29/29 OK` staged under `inkling2-baki-starter-kit/candidates/cand19_v17_dispatch_fusion_adapt_d5_gfx1201/bin`)

## Track 1 Step 1A: HIP-Graph & Dispatch Histogram Audit

Live `rocprofv3` analysis of promoted V16 (`v16_live_d71k_kernel_trace.csv`, `28` target-verify + `29` DSpark-draft passes) confirmed:
- Both `target_verify` (`1,976` dispatches, `p50 = 3.40 µs`, `p90 = 3.56 µs`) and `dspark_draft` (`172` dispatches, `p50 = 3.36 µs`, `p90 = 3.52 µs`) already replay cleanly inside HIP graphs (`chunk=512` optimal; `--no-graphs` or `chunk=0` gave no gain).
- The `7.193 ms` target-verify host/CP gap (`24.3%` of wall time) is the `gfx1201` hardware CP inter-dispatch floor (`~3.40 µs × 1,976 ≈ 6.72 ms`), making **dispatch-count reduction** via bit-exact kernel fusion the direct lever.

## What Changed from Immutable V16 (`c8a71e247`) -> Promoted V17 (`e6716363a`)

1. **`17a-1` (`ed09e5e63`, `PR-15` candidate) — `SITU + Q8_1 (MMVQ)` and `UNARY_MUL(SIGMOID/SILU) + Q8_1` Intra-Pass Q8_1 Cache Fusion (`fusion.cu`, `inkling2.cu`, `inkling2.cuh`, `unary.cu`, `unary.cuh`, `+556 / -3`):**
   - Fuses `SITU` with downstream `MMVQ` `Q8_1` quantization (`situ_f32_vec4_q8_1_mmvq`, `43–48` VGPRs, `0 B` spill) and fuses gated `SIGMOID`/`SILU` multiply with downstream `Q8_1` quantization (`unary_mul_q8_1_f32`, `33–37` VGPRs, `0 B` spill) into `ggml_cuda_q8_1_cache`.
   - Measured live Inkling-2 reduction: **`-91` dispatches/verify-pass** (`48` `situ_f32_vec4_q8_1_mmvq` eliminating `48` `quantize_q8_1`, plus `48` `unary_mul_q8_1_f32<SIGMOID>` eliminating `39` `quantize_mmq_few_q8_1` + `4` `quantize_q8_1`).

2. **`17a-2` (`e28bd29e3`, `PR-16` candidate) — `moe_weighted_reduction + short_conv_f32` Fusion (`fusion.cu`, `inkling2.cu`, `inkling2.cuh`, `+211 / -1`):**
   - Fuses `MOE_WEIGHTED_REDUCTION` (`K=8` experts, `M=5/6`) directly into the `short_conv_f32` residual update (`short_conv_moe_f32<true, false, 5/6, 8>`, `79–90` VGPRs, `0 B` spill), cutting per-call GPU time from `9.04 µs` (unfused) to `2.85 µs` while preserving exact FP32 accumulation order.
   - Measured live Inkling-2 reduction: **`-48` dispatches/verify-pass** (`48/48` layers fused: `moe_weighted_reduction_f32_vec4 48 -> 0`, `short_conv_f32<false,true,false> 88 -> 40`).

3. **`17a-3` (`054879180`, `PR-17` candidate) — `loop_ctrl + RMS_NORM + MUL + Q8_1` Pre-Quantization Fusion (`fusion.cu`, `inkling2.cu`, `inkling2.cuh`, `+490 / -2`):**
   - Fuses `loop_ctrl_fused_f32` with downstream `RMS_NORM + MUL` (and `Q8_1` pre-quantization for `cache_kind ∈ {-1, 0, 2}` and `ds_layout ∈ {0, 1}`, `34–87` VGPRs across `M ∈ {1, 4, 5, 6}`, `0 B` spill) using coalesced `float4` loads after `__threadfence()`/`ACQUIRE` and exact LLVM `norm.cu` FMA reduction order (`__fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y))))`) for 100% bit-exactness across all `cache_kind`.
   - Measured live Inkling-2 reduction: **`-92` dispatches/verify-pass** (`92/96` `loop_ctrl_fused_f32` fused: `49` `cache_kind=0`, `24` `cache_kind=-1`, `19` `cache_kind=2`).

4. **`17a-4` (`319793ffd`, `PR-18` candidate) — `FWHT<64>` Fused Epilogue in `flash_attn_stream_k_fixup_uniform<128>` (`fattn-common.cuh`, `fattn.cu`, `fattn.cuh`, `fusion.cu`, `+171 / -13`):**
   - Adds a bit-exact in-register `FWHT<64>` epilogue (`apply_fwht` template parameter, `25` VGPRs, `0 B` spill) to `flash_attn_stream_k_fixup_uniform<128>` with clean fallback (`ov.fwht_applied == false`).
   - Live `rocprofv3` audit showed Inkling-2 places a `VIEW`/`PERMUTE` node between `FLASH_ATTN_EXT` and `FWHT<64>`, so the direct-child matcher cleanly fell back to `apply_fwht=false` (`0` dispatches removed on live Inkling-2, `0` overhead, leaving **`-51` additional dispatches (`~175 µs`)** as a clean V18 matcher follow-up).

5. **`17c-1` (`e6716363a`, `PR-19` candidate) — Opt-In Depth-Adaptive Speculative Drafting (`common/common.h`, `common/arg.cpp`, `common/speculative.cpp`, `+52 / -13`):**
   - Adds `--spec-draft-n-max-long N` (default `0`, disabled) and `--spec-draft-long-ctx-threshold TOKENS` (default `32768`), switching `n_max` from `4` (`M=5`, fast `15 <= 16` WMMA FA tile) below `32K` to `5` (`M=6`, amortizing KV bandwidth) at `n_past >= 32768`.
   - Sizes all three dependent allocations to `max(n_max, n_max_long)`: `common_speculative_n_max(...)`, `ctx_dft` `per_seq` output slots (`common/speculative.cpp`), and `common_params_speculative::need_n_rs_seq()` (`common/common.h` recurrent rollback slots). Bit-exact `D4` when unset (`0`) or below threshold, bit-exact `D5` at or above threshold.

## Track 2 Pure-GPU Compute Audit (Empirically Evaluated & Reverted)

- **`IQ4_NL` MoE (`mul_mat_vec_q_moe<(ggml_type)20, 8, false>`, `3.056 ms`, #2 kernel):**
  1. `17b-1` LDS expert-grouped dedup (`mul_mat_vec_q_moe_iq4_nl_grouped<4, 8>`, `81` VGPRs, `0 B` spill, `1506/1506` PASS, bit-exact): net-negative (`d8k 124.34` vs `125.28`, `diverse 90.28` vs `91.25`) due to serial dedup + warp imbalance + VGPR occupancy drop (`66 -> 81`). Reverted.
  2. `17b-1A` `mmq-few` WMMA routing at `M=5` (`get_mmvq_mmid_max_batch_rdna4=4`): broke `3/3` depth SHAs and regressed `diverse -6.3%` (`91.25 -> 85.51`). Reverted.
  3. `17b-1B/C` L2-locality grid swap `(nchannels_dst, nblocks_rows)` (+ optional 4-row prefetch `93` VGPRs): neutral (`d8k 124.72`, `d48k 87.76`, `d90k 73.44`). Reverted.
  - **Verdict:** Existing `mul_mat_vec_q_moe<IQ4_NL, 8, false>` (`66` VGPRs, `0 B` spill) + `17a-1` `SITU + Q8_1` is Pareto-optimal at `M=5`.
- **Verify FlashAttention (`flash_attn_ext_f16<128,128,5,3,Q8_0,Q4_0,bias=true>`, `3.888 ms`, #1 kernel):**
  - ELF audit confirmed **`254 / 256` VGPRs (`0 B` spill)**; `fattn-mma-f16.cuh:597` (`KQ_C[nbatch_fa/(np*16)]`) mathematically forces `nwarps <= 2` (`nthreads = 64`) when `nbatch_fa = 32` is held fixed for bit-exactness. Closed with architectural proof.

## Artifact Inventory in `v17_release/`

- `patches/0001-cuda-fuse-SITU-Q8_1-MMVQ-and-UNARY_MUL-SIGMOID-SILU-.patch` — `PR-15` (`ed09e5e63`)
- `patches/0002-cuda-fuse-moe_weighted_reduction-short_conv_f32-bit-.patch` — `PR-16` (`e28bd29e3`)
- `patches/0003-cuda-fuse-loop_ctrl-RMS_NORM-MUL-Q8_1-pre-quantizati.patch` — `PR-17` (`054879180`)
- `patches/0004-cuda-fuse-FWHT-64-into-flash_attn_stream_k_fixup_uni.patch` — `PR-18` (`319793ffd`)
- `patches/0005-speculative-add-opt-in-depth-adaptive-spec-draft-n-m.patch` — `PR-19` (`e6716363a`)
- `v17_rocprof_summary.json` — Live Target+DSpark `rocprofv3` comparison (`V16 d65k D4` vs `V17 d8k D4` and `V17 d65k D5`) with per-commit dispatch accounting
- `V17_SOURCE_AND_BUILD_PROVENANCE.md` — This provenance file
