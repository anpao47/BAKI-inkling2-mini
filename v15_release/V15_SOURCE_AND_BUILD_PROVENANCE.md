# V15 Source & Build Provenance (`v15_dspark_topk_fixup_argmax_gfx1201`)

- **Release ID:** `v15_dspark_topk_fixup_argmax_gfx1201`
- **Promoted Date:** `2026-12-09`
- **Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit `ebbaef190` (`ui: merge near-duplicate components and hooks (#33983)`)
- **Previous Immutable V14 Commit:** `e1e448dc79973a41fbbf7a224863f0afdb719562` (Build `220`, preserved untouched with `scripts/rollback_daily_to_v14.sh` and `run-model.v14.bak`)
- **Commit 1 (`15b`, `PR-11` candidate):** `c30b7c788` — `cuda: 2-stage 0-spill in-register block radix top-k and parallel radix select (4.2x faster on gfx1201)`
- **Commit 2 (`15c-1`, `PR-12` candidate):** `b7713cb5c` — `cuda: 8-way batched-load bit-exact flash_attn_stream_k_fixup_uniform (-34.5% latency on gfx1201, 0B spill)`
- **Final Promoted V15 Commit (`15d-1`, `PR-13` candidate):** `1f49a4e6e21a4030d8699fd189ab62befca48dd8` (Build `223`)
- **Git Tree SHA:** `8ba5c5287a8b33b10b9c12e0c404b8b73a297d1b`
- **Build Host:** `neon-bonsai-lab` (`~/workspace/upstream-pr-staging/llama.cpp`, branch `v15-opt`, Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc` / `amdclang++`, CMake `4.5.1`, `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`)
- **Candidate Manifest (`candidate_bin_SHA256SUMS`):** `8d54ebe7b16e8fbbeb7a80b5c6e92dfab3624bdd06dc77df4108529b67fc928d` (`29/29 OK` staged under `inkling2-baki-starter-kit/candidates/cand17_v15_dspark_topk_fixup_argmax_gfx1201/bin`)

## Step A.0 HIP Graphs Diagnostic Findings (`GGML_CUDA_GRAPH_DEBUG=1`)

Before any compilation, we diagnosed V14's live HIP Graph behavior (`GGML_CUDA_GRAPH_DEBUG=1 --log-verbosity 10` on `daily96k` + DSpark `D4`, plus 3-way server timing `chunk=512` vs `chunk=0` vs `GGML_CUDA_DISABLE_GRAPHS=1`):
- **HIP Graphs are already active, warmed up, and firing cleanly** (`0` `CUDA graph update failed`, `0` `disabling CUDA graphs`, `20/20` `CUDA Graph id 105 reused` at `d=8K`, `19/19` `id 438 reused` at `d=65K`, plus warmed-up DSpark draft graph).
- **Measured live HIP Graph speedup (`d=9.6K`, 192 tok):**
  - Default (`chunk=512`): `95.36 / 94.76 tok/s` (`29.03 / 29.21 ms/step`)
  - `GGML_CUDA_GRAPH_CHUNK_SIZE=0`: `95.31 / 94.74 tok/s` (`29.04 / 29.22 ms/step`) — parity
  - `GGML_CUDA_DISABLE_GRAPHS=1`: `88.58 / 86.75 tok/s` (`31.25 / 31.91 ms/step`) — HIP Graphs save `~2.2–2.7 ms/step` (`+7.6%–9.2%`).
- The remaining `~5.3 ms` inter-kernel gap (out of `8.67 ms` under `rocprofv3`, where `~3.3 ms` is `rocprofv3` instrumentation overhead) is `~2.2 µs/dispatch` irreducible ROCm `10.3.0a` CP packet launch latency — so eliminating dispatches (like `-70` dispatches from `top_k`) directly reclaims both GPU time and CP gap.

## What Changed from Immutable V14 (`e1e448dc7`) -> Promoted V15 (`1f49a4e6e`)

1. **V15 Optimization 15b (`c30b7c788`, `PR-11` candidate) — 2-Stage `0 B`-Spill In-Register Block Radix `top_k` & Parallel `top_k_radix_select`:**
   - **File:** `ggml/src/ggml-cuda/top-k.cu` (`+322 / -6`).
   - **Root Cause:** DSpark draft invokes `TOP_K(ncols=200058, nrows=1, k=64)` `9` times/cycle. On ROCm/HIP (`!CUB_TOP_K_AVAILABLE`), `top_k_radix_cuda` launched **10 kernels per op** (`90` dispatches/cycle = `0.707 ms` GPU + `~0.26 ms` host gap), reading `src` 5 times and running a 256-iteration serial loop on thread 0 in `top_k_radix_select`.
   - **Fix:** (a) Replaced the serial 256-loop in `top_k_radix_select` with a warp-parallel reverse prefix sum (`warp_prefix_inclusive_sum`); (b) Added a 2-stage (`1`-stage when `ncols <= 4096`) in-register/LDS block radix top-k (`BLOCK_SIZE=256, ITEMS=16, BLOCK_COLS=4096`) with ballot-based order-preserving gather (strictly ascending column order -> mathematically exact lowest-column tie-breaking through Stage 1 & Stage 2) for `k <= 128`, `blocks_per_row <= 64`, `blocks_per_row * k <= 4096`.
   - **Verification:** **`0 B` spill** (`60–61` VGPRs, `1096 B` LDS); `test-backend-ops -b ROCm0 -o TOP_K` **`534/534` PASS**; **`4.19×` faster** micro-benchmark at `[200000, 1], k=40` (`105.21 -> 25.11 µs`); cuts live `d=71K` DSpark `top_k` from `90` dispatches / `0.707 ms` to **`18` dispatches / `0.212 ms` (`3.33×` faster GPU, `-72` dispatches/cycle)**!

2. **V15 Optimization 15c-1 (`b7713cb5c`, `PR-12` candidate) — Bit-Exact 8-Way Batched-Load `flash_attn_stream_k_fixup_uniform`:**
   - **File:** `ggml/src/ggml-cuda/fattn-common.cuh` (`+33 / -3`).
   - **Root Cause:** V14's packed-16 `<128, 128, 5, 3>` WMMA FA (`nwarps=2`) increased `max_blocks_per_sm` to `5` (`280` blocks, `bpt = 35` blocks/tile vs `bpt <= 21` for `<8, 4>`), causing `flash_attn_stream_k_fixup_uniform` to serialize `35` dependent L2/VRAM loads per wave (`0.497 ms` vs `0.290 ms` in V13).
   - **Fix:** Batched 8 independent `dst_fixup_data` + uniform `dst_fixup` metadata loads per loop iteration (`add_buf[8]`, `tmp_buf[8]`) while reducing them in **exact sequential `bidx = b_last - 1 .. b_first` IEEE-754 order** (keeping full `128`-thread / `480`-wave occupancy and `0.000000e+00` bit-exactness).
   - **Verification:** **`0 B` spill (`23` VGPRs, `83` SGPRs, `0 B` LDS)**; `FLASH_ATTN_EXT 4485/4485` PASS; cuts live `d=71K` target fixup **`-36.4%`** (`0.497 -> 0.316 ms`, `10.46 -> 6.85 µs` avg) with **`0.00000000` KLD & Δlp**!

3. **V15 Optimization 15d-1 (`1f49a4e6e`, `PR-13` candidate) — 2-Stage `0 B`-Spill Multi-Block `argmax_f32`:**
   - **File:** `ggml/src/ggml-cuda/argmax.cu` (`+148 / -0`).
   - **Root Cause:** `argmax_f32` launched 1 single block per row (`1` CU out of `56`), taking `~38–40 µs` × `4` calls (`0.150–0.160 ms`) on DSpark's `200,058`-vocab rows.
   - **Fix:** Added a 2-stage multi-block reduction (`blocks_per_row = min(64, ceil(ne00/4096))`, `BLOCK_SIZE=256` -> `stage2<64>`) with exact lowest-column tie-breaking when `ne00 >= 16384 && nrows <= 16`.
   - **Verification:** **`0 B` spill (`8–10` VGPRs, `16–64 B` LDS)**; `ARGMAX 7/7` PASS; cuts live DSpark `argmax` **`> 5×`** (`0.150 ms -> < 0.030 ms`, dropping out of top-20 draft kernels).

## Empirically Evaluated & Rejected V15 Experiments

- **Candidate 15c-1 v1 (`flash_attn_stream_k_fixup_uniform_vec4`, `32` threads/block) — REJECTED:** `0 B` spill (`26` VGPRs), `21/21` PASS, but cutting wave count `4×` (`480 -> 120` waves) reduced L2 latency hiding across `bpt=35`, regressing fixup `10.46 -> 10.97 µs`. Replaced by the 8-way batched-load `128`-thread design (`6.85 µs`).
- **Candidate 15c-2 (RDNA 4 WMMA `mmq-few` for `GGML_TYPE_Q8_0`, `ncols 3..16`) — REJECTED PER EXACTNESS GUARDRAIL:** `0 B` spill, `MUL_MAT(q8_0) 124/124` PASS, and `+27.2%` faster micro-bench at `M=5` (`70.51 -> 55.44 µs`). However, switching Target's `11` `Q8_0` tensors from `mmvq` (`half` `Q8_1` scale, matching CPU `Q8_0`) to `mmq-few` (`float` `Q8_1` scale) shifted `kld_B1_vs_A1` to `0.001046` (`max_d_lp = 0.0537`), degraded `kld_vs_ref` (`0.004034 -> 0.005392`, `+0.00136 > 1e-4`), and broke `4/4` bit-exact `diverse_fixed_decode` SHAs. Reverted cleanly under Guardrail #4.
- **Stretch Audit (`mul_mat_vec_q_moe<IQ4_NL, 8>`, `3.018 ms`) — NO-OP (AT ROOFLINE):** All 21 `IQ4_NL` target tensors are `ffn_down` (`1152 × 2304 × 128`, `1152 % 256 != 0`) already saturating `~670 GB/s` (100% peak RX 9070 GDDR6/Infinity-Cache bandwidth).

## Patch Inventory in `v15_release/`

- `v15_opt_15b_block_radix_topk.patch` — Standalone `PR-11` candidate (`c30b7c788`)
- `v15_opt_15c1_batched_fattn_streamk_fixup.patch` — Standalone `PR-12` candidate (`b7713cb5c`)
- `v15_opt_15d1_multiblock_argmax.patch` — Standalone `PR-13` candidate (`1f49a4e6e`)
- `v15_opt_from_v14.patch` — Combined V15 optimization diff over V14 (`e1e448dc7..1f49a4e6e`)
- `v15_from_upstream_ebbaef190.patch` — Full V15 stack diff over `origin/master` (`ebbaef190..1f49a4e6e`)
- `v15_rocprof_summary.json` — Live `d=71K` target+DSpark `rocprofv3` comparison (`V14 e1e448dc7` vs `V15 1f49a4e6e`)
