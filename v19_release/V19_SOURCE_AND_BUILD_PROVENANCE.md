# V19 Source & Build Provenance (`v19_rdna4_wmma_qkv_gfx1201`)

- **Release ID:** `v19_rdna4_wmma_qkv_gfx1201`
- **Promoted Date:** `2026-12-11`
- **Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit `ebbaef190` (`ui: merge near-duplicate components and hooks (#33983)`)
- **Previous Immutable V18 Commit:** `a92aedbf5fba5277a9a6131d750c92812eef5142` (Build `233`, preserved untouched with round-trip tested `scripts/rollback_daily_to_v18.sh` and `run-model.v18.bak`)
- **Final Promoted V19 Commit (`19b-1`, `19c-3a`, `19c-3b`, `19c-3d`):** `33f665bac4b74c317ab0f43b3f4b7c3c13069b8e` (Build `237`, 4 commits above V18, `4 files changed, +961 / -21`)
- **Git Tree SHA:** `0ed4ec21947d1118b3c931f2512341fe4ab04bac`
- **Build Host:** `neon-bonsai-lab` (`inkling-lab`, `~/workspace/upstream-pr-staging/llama.cpp`, branch `v19-opt`, Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc` / `amdclang++`, CMake `4.5.1`, `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`)
- **Candidate Manifest (`candidate_bin_SHA256SUMS`):** `a210c192289b946ad858e01930851fd41efeb1b92061b8989e3bf333a855c161` (`29/29 OK` staged under `inkling2-baki-starter-kit/candidates/cand21_v19_rdna4_wmma_qkv_gfx1201/bin`, `RUN_MODEL_VERIFY_EXACT_OK`)

## What Changed from Immutable V18 (`a92aedbf5`) -> Promoted V19 (`33f665bac`)

1. **`19b-1` (`934e27bbc`, `PR-24` candidate) — Fuse `Q(l2_clip+FWHT128) + K(l2_clip+FWHT128+SET_ROWS) + V(rms_norm+FWHT64+SET_ROWS)` (`ggml/src/ggml-cuda/{fusion.cu,norm.cu,norm.cuh}`):**
   - Merges the 3 independent per-layer Q/K/V post-projection norm+FWHT+KV-cache write kernels into a single unified grid launch `qkv_fwht_set_rows_f32<...>` (`17–25` VGPRs, `0 B` spill, `0 B` LDS), dispatching Q, K, and V blocks across `blockIdx.x` ranges with exact per-op FP32 accumulation order.
   - Measured live Inkling-2 reduction: **`-96` target-verify dispatches/pass** (`48/48` layers fused: `l2_clip_fwht128_f32` `48 -> 0`, `l2_clip_fwht128_set_rows_f32` `48 -> 0`, `rms_norm_fwht64_set_rows_f32` `48 -> 0`, replaced by `48` `qkv_fwht_set_rows_f32` at `1.88 µs/call` / `90.33 µs` total vs `234.87 µs` unfused, `-61.5%` GPU time + `-0.418 ms` host gap).

2. **`19c-3a` (`a5e8b1894`, `PR-25` candidate) — Prune Unused Half-Lane `Q4_K`/`Q5_K`/`Q6_K` Loads & Unpack in `mul_mat_q_few_wmma` on RDNA 4 (`ggml/src/ggml-cuda/mmq-few.cu`):**
   - On RDNA 4 (`MMQ_FEW_WMMA_NE == 2`, `16×16×16` Wave32 WMMA), each lane in the 32-lane wave only feeds half of the unpacked `Q4_K`/`Q5_K`/`Q6_K` rows to the WMMA operand fragment. Pruning the unused half-lane weight loads and unpack ALU eliminates 50% of global weight traffic and dequant instructions on dense `Q4_K`/`Q5_K`/`Q6_K` layers (`Q6_K` VGPRs `152 -> 122`, `Q4_K`/`Q5_K` SGPRs `48 -> 34`, `0 B` spill).
   - Live `rocprofv3` (`d8k D4`): `Q6_K` **`-8.65%`** (`1,764.9 -> 1,612.3 µs`), `Q5_K` **`-11.83%`** (`1,252.3 -> 1,104.1 µs`), `Q4_K` **`-13.03%`** (`437.1 -> 380.1 µs`).

3. **`19c-3b` (`1dfb3ac87`, `PR-26` candidate) — Bit-Exact `ncols == 1` Fast-Path for RDNA 4 MoE `IQ2`/`IQ3` `mul_mat_q_few_wmma` (`ggml/src/ggml-cuda/mmq-few.cu`):**
   - In a 128-expert MoE (`K=8`, verify batch `M=5/6`), ~85% of active `(expert, token)` groups have `ncols == 1`. Adds a wave-uniform scalar `if (ncols == 1)` branch outside the inner `iu` loop that loads/dequantizes only column 0's `d` scale and executes a 1-column epilogue (cutting 7/8 of `d` loads and FP scale/FMA work with zero EXEC-mask divergence and `0 B` spill).

4. **`19c-3d` (`33f665bac`, `PR-27` candidate) — Bit-Exact `ncols == 2` Fast-Path for RDNA 4 MoE `IQ2`/`IQ3` `mul_mat_q_few_wmma` (`ggml/src/ggml-cuda/mmq-few.cu`):**
   - Extends the wave-uniform scalar specialization to `if (ncols == 2)` covering the next ~13–18% of active MoE expert pairs (~98%+ total coverage alongside `ncols == 1`), `0 B` spill, bit-exact.
   - Combined `19c-3a + 19c-3b + 19c-3d` live `rocprofv3` (`d8k D4`): total `mul_mat_q_few_wmma` GPU time **`9.200 -> 7.681 ms` (`-16.51%`, `-1.519 ms`)** (`IQ2_S -26.59%`, `IQ2_XS -26.00%`, `IQ2_XXS -25.93%`, `IQ3_XXS -16.27%`, `IQ3_S -11.61%`).

## Track 2 Clean Negative Experiments (Tested & Reverted — NOT Shipped in V19)

- **`D6 @ >= 32K` (`SPEC_DRAFT_N_MAX_LONG=6`):** Regressed `d48k` (`85.70` vs `91.45 tok/s`, `-6.3%`) and `d90k` (`75.23` vs `81.55`, `-7.7%`) because `draft_mean_len = 2.53` rarely accepts draft slot 6 while paying higher verify cost. Kept `D5`.
- **`19a-1` Confidence-Gated DSpark (`--spec-draft-p-min` `{0.25, 0.40, 0.55}` with `greedy_nextn` + fused `argmax_top1_prob`):** Compiled cleanly (`0 B` spill, `13/19` VGPRs, `0.0` KLD). Although `p_min > 0` raised acceptance (`33.4% -> 60.8%`) and cut `diverse J/tok` (`-17.2%` to `1.9305`), it regressed `tok/s` by **`-5.6%` to `-20.4%`** across all workloads, added `+29.6 MiB` VRAM for `ggml_soft_max` (`min_free = 1,906 MiB`), and changed greedy SHAs when truncated batches crossed `M <= 4` (`mmvq_moe` vs `few_wmma_id`). Cleanly reverted.
- **`19c-1` LDS-Cached `IQ2`/`IQ3` LUTs in `mul_mat_q_few_wmma<has_ids=true>`:** Passed `1,506/1,506` `MUL_MAT_ID` and `0 B` spill, but regressed `d8k` (`124.45` vs `126.52`, `-1.6%`) due to 64-bit LDS bank conflicts + `__syncthreads()` vs RDNA 4's L0 vector cache. Cleanly reverted.
- **`19c-2a` `get_mmvq_mmid_max_batch_rdna4 = 6` for `IQ2`/`IQ3`:** Changed FP accumulation order vs `mul_mat_q_few_wmma`, breaking bit-exact greedy SHAs (Guardrail #5). Cleanly reverted.
- **`19c-3c` Per-Lane Zero-Column `y`-Load Elision inside `mmq_few_wmma_load_y`:** Per-lane divergence inside the load loop disrupted instruction scheduling (`d8k`: `125.3` vs `134.51`, `-6.8%`). Cleanly reverted.

## Live `rocprofv3` Dispatch & Compute Verification (`v19_rocprof_summary.json`)

| Metric (Steady-State Target-Verify Pass) | V16 (`c8a71e247`) | V17 (`e6716363a`) | V18 (`a92aedbf5`) | **V19 (`33f665bac`)** | **V19 vs V18** | **Cumulative vs V16** |
|---|---:|---:|---:|---:|---:|---:|
| Dispatches/Pass (`d=8K D4`) | `1,976` | `1,745` | `1,538` | **`1,442`** | **`-96` (`-6.24%`)** | **`-534` (`-27.02%`)** |
| `mul_mat_q_few_wmma` GPU Time (`d=8K D4`) | — | — | `9.200 ms` | **`7.681 ms`** | **`-1.519 ms` (`-16.51%`)** | — |
| `mul_mat_q_few_wmma` GPU Time (`d=65K D5`) | — | — | `9.684 ms` | **`8.150 ms`** | **`-1.534 ms` (`-15.84%`)** | — |
| Total GPU Busy Time (`d=8K D4`) | — | `19.218 ms` | `19.097 ms` | **`17.418 ms`** | **`-1.679 ms` (`-8.79%`)** | — |
| Total GPU Busy Time (`d=65K D5`) | — | `23.686 ms` | `23.620 ms` | **`21.928 ms`** | **`-1.692 ms` (`-7.16%`)** | — |
| Host/CP Gap (`d=8K D4`) | — | `6.375 ms` | `5.407 ms` | **`4.989 ms`** | **`-0.418 ms` (`-7.73%`)** | — |
| Host/CP Gap (`d=65K D5`) | `7.193 ms` | `6.447 ms` | `5.333 ms` | **`4.998 ms`** | **`-0.335 ms` (`-6.28%`)** | **`-2.195 ms` (`-30.52%`)** |
| Median Pass Wall (`d=8K D4`) | — | `25.583 ms` | `24.504 ms` | **`22.413 ms`** | **`-2.091 ms` (`-8.53%`)** | — |
| Median Pass Wall (`d=65K D5`) | — | `30.142 ms` | `28.945 ms` | **`26.925 ms`** | **`-2.020 ms` (`-6.98%`)** | — |
| Decode/Verify/Draft Max Scratch Bytes | `0 B` | `0 B` | `0 B` | **`0 B`** | **`0 B`** | **`0 B`** |

## Exported Patch Series (`v19_release/patches/`)

- `0001-cuda-fuse-Q-l2_clip-FWHT128-K-l2_clip-FWHT128-SET_RO.patch` (`934e27bbc`, `PR-24`)
- `0002-cuda-prune-unused-half-lane-Q4_K-Q5_K-Q6_K-loads-unp.patch` (`a5e8b1894`, `PR-25`)
- `0003-cuda-add-bit-exact-ncols-1-fast-path-for-RDNA4-MoE-I.patch` (`1dfb3ac87`, `PR-26`)
- `0004-cuda-add-bit-exact-ncols-2-fast-path-for-RDNA4-MoE-I.patch` (`33f665bac`, `PR-27`)

*(Patches are stored locally in `v19_release/patches/`; nothing has been pushed to any `llama.cpp` remote or public PR.)*

## Active Profiles & Rollback

- **Daily Symlink:** `inkling2-baki-starter-kit/config/daily_hermes_default.env -> v19_profile_96k_b2048_ub1024_default.env`
- **All 4 V19 Profiles:**
  - `v19_profile_96k_b2048_ub1024_default.env` (daily default, `96K`, `Q8_0/Q4_0`, adaptive `D4 -> D5 @ 32768`, `--reasoning-budget 4096`)
  - `v19_profile_128k_b2048_ub1024_q8q4.env` (`128K` fast, wired in `eval_server.sh long128k`)
  - `v19_profile_128k_b2048_ub512_q8q8.env` (`128K` high-precision `Q8_0/Q8_0`)
  - `v19_profile_64k_b2048_ub1024_desktop.env` (`64K` `f16/f16` desktop)
- **Rollback:** `inkling2-baki-starter-kit/scripts/rollback_daily_to_v18.sh` (round-trip tested back to immutable V18 `a92aedbf5` and forward to V19 `33f665bac`) + `~/.local/share/hermes-inference-ui/run-model.v18.bak`.
