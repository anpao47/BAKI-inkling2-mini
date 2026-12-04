# Upstream `ggml-org/llama.cpp` PR Preparation Guide (V6–V7 RDNA 4 & Inkling 2 Series)

**Prepared:** 2026-12-04  
**Upstream Reference Audited:** `df636cd876f25b5be76f37db0f40e37a42d5ca5b` (`origin/master`)  
**Hardware Validated On:** AMD Radeon RX 9070 (`gfx1201`, RDNA 4, 16 GiB VRAM, TheRock ROCm `10.3.0a20261126`)

This guide packages the four self-contained, verified kernel optimizations from our V6–V7 campaign into clean upstream PRs for `ggml-org/llama.cpp`, ordered from easiest (`git apply --check` already clean on `origin/master`) to highest impact.

---

## PR Matrix & `origin/master` (`df636cd87`) Applicability

| PR | Patch Source | Scope | `git apply --check` on `df636cd87` | Measured Impact (`gfx1201`) | Op Tests |
|---|---|---|---|---|---|
| **PR #1** | `v6_release/v6_phase6b2_prefill_vec4.patch` (`b64a0165f`) | `float4` vectorization for `cpy_f32` (incl. `ne00=1` strided gathers), `k_bin_bcast`, `situ_f32`, `moe_weighted_reduction_f32` | **CLEAN_ON_MASTER** | `-30.6%` `cpy_scalar`, `-30.5%` `op_add`, `-35.7%` `op_mul`, `-7.4%` `situ`, `+2.5%` cold 8K/16K PP, `-1.26%` wall, bit-exact | `CPY`, `ADD`, `SUB`, `MUL`, `DIV` 100% PASS |
| **PR #2** | `v6_release/v6_phase6c2_rdna4_mmvq_mmq.patch` (`c8989a86c`) | `IQ2_XS J=16` `#pragma unroll 2` (`256 VGPR / 16 B spill` → `152 VGPR / 0 B spill`) + RDNA 4 `MMVQ rpb=2` & MoE `rpb=4` | Minor context rebase on `mmq-vec-dot.cuh` & `mmvq.cu` (depends on V4 `IQ2_S/XS` threshold lines; trivial to drop BAKI env hook) | `0 B` spill on `IQ2_XS J=16`, `-0.7%` Hermes wall, `-2.5%` energy, `0 B` spill on `MMVQ` MoE `rpb=4` | `MUL_MAT`, `MUL_MAT_ID` 100% PASS |
| **PR #3** | `v7_release/v7_from_v6.patch` (`76518f9ab` + `cedc509c5`) | Inkling 2 bit-exact `loop_ctrl` apply fusions (`TANH->MUL->SUB`, `TANH->MUL->ADD`) + indexed-bias FlashAttention `table - sinks` load fold | Minor rebase on `inkling2.cu`, `fattn-common.cuh`, `fattn-mma-f16.cuh`, `fusion.cu` (apply after PR #1 `situ_f32_vec4`) | `-2.10%` 96K wall (`-2.22%` 64K), `-3.66%` energy, `+4.18%` cold 8K PP (`+5.02%` 64K), `+2.52%` 95K PP, `0 B` spill, 100% bit-exact | `FLASH_ATTN_EXT` (`4425/4425`) + all ops 100% PASS |
| **PR #4** | `notes/v7_experimental_phase7d_wmma_moe.patch` (`7065e5889`) | RDNA 4 WMMA `mmq-few.cu` for `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` with row-split `MUL_MAT_ID` (`constexpr bool ksplit = !has_ids`) | Trivial 1-line context rebase on `mmq-few.cu:33` (`mmq_few_unit_size`) | `-24.0%` on 5 MoE `gate_up` kernels (`-44.7%` `IQ2_S`, `-40.4%` `IQ2_XS`, `-14.3%` `IQ3_S`, `-12.8%` `IQ3_XXS`), `-7.60%` total `M=5` kernel time, `+5.52%` `pp5 @ d8192`, `104–128` VGPR, `0 B` spill | `MUL_MAT` (`2815/2815`) + `MUL_MAT_ID` (`1097/1097`) 100% PASS |

---

## Upstream Hygiene Checklist Before Opening Each PR

1. **Strip BAKI-only debugging env vars (or document clearly if upstream-friendly):**
   - PR #1 (`b64a0165f`): Zero BAKI-specific env vars — ready to open immediately on `origin/master`.
   - PR #2 (`c8989a86c`): Remove the BAKI-local `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2*` and `GGML_CUDA_MMVQ_MOE_RPB` env overrides (keep the clean `unroll 2` for `IQ2_XS J=16` and `rpb=2`/`rpb=4` RDNA 4 defaults).
   - PR #3 (`76518f9ab` + `cedc509c5`): Optionally strip `GGML_CUDA_INKLING2_FUSE_DISABLE` / `GGML_CUDA_FATTN_SINK_FUSE_DISABLE` (or keep if reviewers prefer ablation toggles); keep the `#if defined(__HIP_DEVICE_COMPILE__)` FMA-contraction guard and strict `ggml_cuda_tensors_overlap(table_raw, fa) || ggml_cuda_tensors_overlap(sinks_3d, fa)` safety checks.
   - PR #4 (`7065e5889`): Strip `GGML_CUDA_MMQ_FEW_IQ3_DISABLE` / `IQ2_XXS_DISABLE` / `IQ2_S_XS_DISABLE` / `WMMA_ID_DISABLE` env overrides; include `llama-bench` (`-p 5`, `-p 8`, `-p 16`, `-n 128`) and `gfx1201` `llvm-readelf --notes` VGPR/spill output in the PR body.
2. **Required Verification Commands per PR:**
   ```bash
   # Build on gfx1201 (and test CUDA compile if NVIDIA host available)
   cmake --build build --target llama-bench test-backend-ops -j3
   ./build/bin/test-backend-ops test -b ROCm0 -o <TOUCHED_OPS>
   # Verify 0 B register spill in gfx1201 ELF notes
   llvm-objcopy --dump-section=.hip_fatbin=/tmp/fat.bin <OBJ>
   clang-offload-bundler --type=o --targets=hip-amdgcn-amd-amdhsa--gfx1201 --input=/tmp/fat.bin --output=/tmp/dev.o --unbundle
   llvm-readelf --notes /tmp/dev.o | grep -E '\.name:|\.vgpr_count:|\.private_segment_fixed_size:'
   ```

---

## Ready-to-Use PR Summaries

### PR #1: `cuda: float4 vectorize cpy_f32 (incl. strided1), k_bin_bcast, situ_f32, and moe_weighted_reduction_f32`
- Adds 16-byte aligned `float4` fast paths for 1D/ND `k_bin_bcast` (`n_fuse <= 1`), `cpy_f32_vec4` + `cpy_f32_strided1_to_cont_vec4` (zero-division coalesced stores for `ne00=1` strided gathers), `situ_f32_vec4`, and `moe_weighted_reduction_f32_vec4`.
- Bit-exact FP32 parity; `test-backend-ops` (`CPY`, `ADD`, `SUB`, `MUL`, `DIV`) 100% PASS on `ROCm0` (`gfx1201`).
- Cuts elementwise/copy kernel time by `30–36%` on RX 9070 (`+2.5%` cold 8K/16K prefill on Inkling 2 Mini).

### PR #2: `cuda: eliminate IQ2_XS J=16 register spill and tune RDNA 4 MMVQ rows_per_block`
- Extends `#pragma unroll 2` to `IQ2_XS J=16` in `mmq-vec-dot.cuh`, eliminating register spill on `gfx1201` (`256 VGPR / 16 B spill` → `152–155 VGPR / 0 B spill`).
- Sets RDNA 4 `MMVQ` `rows_per_block = 2` for `ncols_dst = 2..8` and `mul_mat_vec_q_moe` `rows_per_block = 4` (`!has_fusion && nrows_x % 4 == 0`, `0 B` spill).
- `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID`) 100% PASS on `ROCm0`.

### PR #3: `cuda: fuse Inkling 2 prefill loop_ctrl apply ops and fold table-sinks into indexed-bias FlashAttention`
- Fuses prefill `TANH -> MUL -> SUB` (`loop_ctrl_forget_f32_vec4`, 19 VGPR, `0 B` spill) and `TANH -> MUL -> ADD` (`loop_ctrl_gain_f32_vec4`, 23 VGPR, `0 B` spill) in `inkling2.cu`/`fusion.cu` without changing model graph topology.
- Folds `table - sinks` (`GGML_OP_SUB` before `GGML_OP_FLASH_ATTN_EXT` with `indexed_bias`) directly into the FlashAttention indexed-bias load via hoisted per-query `query_sink_t` subtraction (`140/192` prefill passes eliminated safely where output does not alias inputs).
- 100% bit-exact FP32 parity (including HIP FMA-contraction guard); `test-backend-ops -o FLASH_ATTN_EXT` `4425/4425` PASS; `+4.2%–5.0%` cold 8K prefill and `-2.1%–2.2%` end-to-end 20-turn wall time on RX 9070.

### PR #4: `cuda: add RDNA 4 WMMA mmq-few support for IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S with row-split MUL_MAT_ID`
- Extends `mul_mat_q_few_wmma` and `quantize_mmq_few_id_q8_1` in `mmq-few.cu`/`quantize.cu` to support `MUL_MAT_ID` and the 5 IQ2/IQ3 quant types using compile-time row-split (`constexpr bool ksplit = !has_ids`, `0 B` LDS, eliminating `nunits=9` warp load imbalance and keeping all 5 kernels at `104–128` VGPRs with `0 B` spill on `gfx1201`).
- Cuts the 5 MoE `ffn_gate_up_exps` kernels by `-24.0%` (`6.898` → `5.243 ms/pass`, `-44.7%` on `IQ2_S`, `-40.4%` on `IQ2_XS`) and lifts `llama-bench pp5 @ d8192` by `+5.52%` (`168.05` → `177.32 tok/s`) on Inkling 2 Mini.
- `test-backend-ops` (`MUL_MAT` `2815/2815`, `MUL_MAT_ID` `1097/1097`) 100% PASS on `ROCm0`.

---

## Promoted V7 Live Operational Quick-Reference (BAKI)

Verified active on BAKI (2026-12-04):
- **Active Daily Profile Symlink:** `config/daily_hermes_default.env -> v7_profile_96k_b2048_ub1024_default.env` (`96K / b2048 / ub1024 / D4`, `K=q8_0, V=q4_0`, `1,962 MiB` free VRAM).
- **Available V7 Profiles (`config/v7_profile_*.env`):**
  - `v7_profile_96k_b2048_ub1024_default.env` (96K daily `q8_0/q4_0` — `21.91 s` live smoke)
  - `v7_profile_96k_b2048_ub1024_q8q8.env` (96K symmetric `q8_0/q8_0`)
  - `v7_profile_64k_b2048_ub1024_desktop.env` (64K desktop `f16/f16` — `21.81 s`, `1,559 MiB` free VRAM)
  - `v7_profile_128k_b2048_ub512_q8q8.env` (128K `ub512 q8_0/q8_0` — `3/3` 120K needles, `1,035 MiB` free VRAM)
  - `v7_profile_128k_b2048_ub1024_q8q4.env` (128K `ub1024 q8_0/q4_0` — `3/3` 120K needles, `1,064 MiB` free VRAM)
- **Hermes Inference UI Launcher:** `/home/asens/.local/share/hermes-inference-ui/run-model` points to `candidates/cand9_v7_loopctrl_sinkfa_gfx1201` and verifies `releases/v7_loopctrl_sinkfa_gfx1201/candidate_bin_SHA256SUMS` (`RUN_MODEL_VERIFY_EXACT_OK`; V6 backup at `run-model.v6.bak`).
- **Instant Rollback to Immutable V6:** `scripts/rollback_daily_to_v6.sh` (immutable V1–V6 releases untouched on disk).
- **Host Status:** `hermes-inference-model.service` remains `inactive` (untouched), live Hermes listener on `127.0.0.1:9119` untouched, GPU idle at `57.14 MiB` VRAM / `14.79 MiB` GTT, `:8091` closed.
