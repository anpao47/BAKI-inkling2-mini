# V14 Source & Build Provenance (`v14_dspark_gqa_fattn_mmvq_gfx1201`)

- **Release ID:** `v14_dspark_gqa_fattn_mmvq_gfx1201`
- **Promoted Date:** `2026-12-09`
- **Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit `ebbaef190` (`ui: merge near-duplicate components and hooks (#33983)`)
- **Previous Immutable V13 Commit:** `0cedc1bbe7a4f6f2cc5ca62586e92323a223cc99` (Build `218`, preserved untouched with `scripts/rollback_daily_to_v13.sh`)
- **Intermediate Commit (`14b`):** `aac06714133b597762473a4b598d2e1859430145` (`PR-10` candidate)
- **Final Promoted V14 Commit (`14a-v4` + `14b`):** `e1e448dc79973a41fbbf7a224863f0afdb719562` (Build `220`)
- **Git Tree SHA:** `1281bc34250d8fe1b2ed408fa967c7418e5be7d1`
- **Build Host:** `neon-bonsai-lab` (`~/workspace/upstream-pr-staging/llama.cpp`, branch `v14-opt`, Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc` / `amdclang++`, CMake `4.5.1`, `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`)
- **Candidate Manifest (`candidate_bin_SHA256SUMS`):** `6067c355a432c3a4955a064d27756ce60b3e1b320a896699662965081b568f18` (`27/27 OK` staged under `inkling2-baki-starter-kit/candidates/cand16_v14_dspark_gqa_fattn_mmvq_gfx1201/bin`)

## What Changed from Immutable V13 (`0cedc1bbe`) → Promoted V14 (`e1e448dc7`)

Live target+DSpark `rocprofv3` kernel traces (`d=8K` and `d=71K`) on V13 exposed two complementary RDNA 4 bottlenecks unique to speculative decoding (`D4`, `M=5` verify + 4-step Markov/RNN DSpark draft):

1. **V14 Kernel Optimization 14b (`aac067141`, `PR-10` candidate) — RDNA 4 `small_k` 1-Warp 2-Row 0-LDS `mul_mat_vec_q`:**
   - **File:** `ggml/src/ggml-cuda/mmvq.cu` (`+41 / -20`).
   - **Root Cause:** `MMVQ_PARAMETERS_RDNA4` disabled the `small_k` path, causing DSpark's `markov_w2` projection (`Q8_0`, `K=256`, `N=200,058`, `55.2 MB`) to launch with `nwarps=8, rows_per_block=1` — leaving 7/8 warps idle behind 200K `__syncthreads()` barriers (`2.134–2.332 ms`, only `~106 GB/s` effective HBM bandwidth).
   - **Fix:** Added a compile-time `nwarps=1, rows_per_block=2` `small_k` specialization for RDNA 4 (`#if defined(GGML_USE_HIP)` + `GGML_CUDA_CC_IS_RDNA4(cc)`) when `ncols_dst == 1 && nwarps > 1 && nrows_x % 2 == 0 && blocks_per_row_x <= 2 * blocks_per_iter_1warp`, eliding `__shared__` LDS and `__syncthreads()` via `if constexpr (nwarps > 1)`.
   - **Verification:** **`0 B` spill, `0 B` LDS, `25` VGPRs**; `test-backend-ops -b ROCm0` `MUL_MAT 2877/2877` + `MUL_MAT_ID 1506/1506` PASS; cuts `markov_w2` **`~8.4×`** (`2.134 ms -> 0.254 ms` at `d=71K`; `2.332 ms -> 0.268 ms` at `d=8K`) and slashes DSpark draft wall time by **`-32.0%`** at `d=8K` (`6.275 -> 4.269 ms`) and **`-29.7%`** at `d=71K` (`6.481 -> 4.559 ms`).

2. **V14 Kernel Optimization 14a-v4 (`e1e448dc7`, `PR-9` candidate) — RDNA 4 `0 B`-Spill `ncols1=5, ncols2=3` Packed-16 WMMA FlashAttention (`Q8_0/Q4_0` & `Q8_0/Q8_0`):**
   - **Files:** `ggml/src/ggml-cuda/fattn-common.cuh`, `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `ggml/src/ggml-cuda/fattn.cu`, plus 2 new template instances `fattn-mma-f16-instance-q8_0-{q4_0,q8_0}-d128-ncols2_3.cu` (`5 files, +91 / -20`).
   - **Root Cause:** On Inkling 2 Mini (`gqa_ratio = 3`, DSpark `D4` verify batch `M = 5`), V13 rounded `ncols1 × ncols2 = 15` up to a `ncols = 32` (`ncols1=8, ncols2=4`) WMMA tile, wasting `53%` of every WMMA tile and spilling `8 B` at `256` VGPRs (`5.050 ms` across 48 target layers + `0.411 ms` across 3 draft layers at `d=71K`).
   - **Fix:** Packs `ncols1=5 × ncols2=3 = 15` tightly into a single 16-column WMMA tile `(64, 2, 32, 64, 64, 64, 1, true)` with exact bounds guards on lane/column 15, and adds `#pragma unroll 1` on `block_q4_0` / `#pragma unroll 2` on `block_q8_0` KV loads under `GGML_USE_HIP` in `fattn-common.cuh` to keep register pressure strictly below `256` VGPRs.
   - **Verification:** **`0 B` spill across `8/8` `<128,128,5,3>` kernels (`213–254` VGPRs)**; `FLASH_ATTN_EXT 4485/4485` PASS; direct `M=5` top-16 logprob check vs V13 `<8,4>` is **bit-exact (`0.000000e+00` max Δlp, `0.000000e+00` KL)** at both `d=8,641` and `d=64,801`; cuts live `d=71K` target FA **`-18.1%`** (`5.050 -> 4.138 ms`) and draft FA **`-22.4%`** (`0.411 -> 0.319 ms`), lifting `llama-bench pp5 d=65536` **`+3.14%`** (`159.20 -> 164.20 tok/s`).

## Empirically Evaluated & Rejected V14 Experiments

- **Candidate 14a-v1 (`Q_in_reg=true`, default unrolling) — REFINED TO `14a-v4`:** Fast (`4.144 ms` target FA at `d=71K`), but spilled `24 B` on `Q8_0/Q4_0, indexed_bias=true`. Adding `#pragma unroll 1/2` in `fattn-common.cuh` eliminated the spill completely (`0 B`) while matching speed (`4.138 ms`).
- **Candidate 14a-v2 (`Q_in_reg=false`, `0 B` spill) — REJECTED:** `14.2 KB` LDS reduced concurrent blocks (`280 -> 248`) and slowed target FA to `4.646 ms` (`+0.508 ms` slower than `14a-v4`).
- **Candidate 14a-v3 (`128` threads / `2` warps, `Q_in_reg=true`, `0 B` spill) — REJECTED:** Halved concurrent blocks (`136`) and doubled `__syncthreads()` barriers, slowing target FA to `5.515 ms` (`+1.377 ms` slower than `14a-v4`).

## Patch Inventory in `v14_release/`

- `v14_opt_14b_rdna4_mmvq_small_k.patch` — Standalone `PR-10` candidate (`aac067141`)
- `v14_opt_14a_rdna4_gqa3_wmma_fattn.patch` — `PR-9` candidate atop `PR-4a/PR-4c` (`e1e448dc7`)
- `v14_opt_from_v13.patch` — Combined V14 optimization diff over V13 (`0cedc1bbe..e1e448dc7`)
- `v14_from_upstream_ebbaef190.patch` — Full V14 stack diff over `origin/master` (`ebbaef190..e1e448dc7`)
- `v14_rocprof_summary.json` — Live target+DSpark `rocprofv3` comparison (`V13 0cedc1bbe` vs `V14 e1e448dc7` at `d=8K` & `d=71K`, plus rejected `14a-v1/v2/v3` traces)
