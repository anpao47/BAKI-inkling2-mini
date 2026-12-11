# V18 Source & Build Provenance (`v18_dispatch_wave2_gfx1201`)

- **Release ID:** `v18_dispatch_wave2_gfx1201`
- **Promoted Date:** `2026-12-10`
- **Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit `ebbaef190` (`ui: merge near-duplicate components and hooks (#33983)`)
- **Previous Immutable V17 Commit:** `e6716363ae8c12edce051f418d5fae57d2353054` (Build `229`, preserved untouched with round-trip tested `scripts/rollback_daily_to_v17.sh` and `run-model.v17.bak`)
- **Final Promoted V18 Commit (`18a-1..18a-4`):** `a92aedbf5fba5277a9a6131d750c92812eef5142` (Build `233`, 4 commits above V17, `3 files changed, +1181 / -56`)
- **Git Tree SHA:** `72ca9a02858f0b54da6a9f7e6dfb06fdc3845d41`
- **Build Host:** `neon-bonsai-lab` (`~/workspace/upstream-pr-staging/llama.cpp`, branch `v18-opt`, Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc` / `amdclang++`, CMake `4.5.1`, `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`)
- **Candidate Manifest (`candidate_bin_SHA256SUMS`):** `46ddb9cf0a9f883a8d93b8fcaaa2be02e2d1c55a583349429e8280aa4645409f` (`29/29 OK` staged under `inkling2-baki-starter-kit/candidates/cand20_v18_dispatch_wave2_gfx1201/bin`, `RUN_MODEL_VERIFY_EXACT_OK`)

## What Changed from Immutable V17 (`e6716363a`) -> Promoted V18 (`a92aedbf5`)

1. **`18a-1` (`e2aeabd2f`, `PR-20` candidate) — Fix `FLASH_ATTN_EXT -> FWHT<64>` Matcher (`ggml/src/ggml-cuda/fusion.cu`, `+83 / -55`):**
   - Fixes the `FLASH_ATTN_EXT -> FWHT<64>` graph-fusion matcher so it skips unrelated `ggml_cuda_is_view_or_noop` nodes interleaved between reshapes/permutes and safely allows `fwht->data` to alias freed `fa` input buffers (strictly safe because `flash_attn_stream_k_fixup_uniform` executes after `flash_attn_ext_f16` on the same HIP stream).
   - Unlocks the in-register `FWHT<64>` epilogue inside `flash_attn_stream_k_fixup_uniform<128, 8, 4, true>` (`25` VGPRs, `0 B` spill, `4.54 µs/call`).
   - Measured live Inkling-2 reduction: **`-48` target-verify dispatches + `-3` DSpark-draft dispatches** (`48/48` target attention layers fused; `3/3` DSpark attention layers fused).
   - *(Note on `18a-1b`: live graph audit showed the post-`FWHT<64>` `quantize_mmq_few_q8_1` actually quantizes `inputs[0]` for `wqkv_gate`, not `fwht` output, so `18a-1b` was cleanly omitted.)*

2. **`18a-3` (`f82bdeff4`, `PR-21` candidate) — Fuse `l2_clip_f32<K=16>` into `mul_mat_k16_f32` (`ggml/src/ggml-cuda/{fusion.cu,inkling2.cu,inkling2.cuh}`, `+246 / -0`):**
   - Adds `mul_mat_k16_l2_clip_f32<BN, has_w, has_f>` (`89–91` VGPRs, `0 B` spill, `3.01–3.11 µs/call`) fusing the `K=16` L2 norm clip + optional weight/bias directly into the `mul_mat_k16` epilogue.
   - Prevents LLVM `-ffp-contract=fast` from contracting `xi * xi + dpp(xi * xi)` into `v_fmac_f32_e32` via `asm volatile("" : "+v"(xi2));` so `warp_reduce_sum<16>` compiles to exact `v_add_f32_dpp`, preserving `0.00000000` KLD and 100% bit-exact SHAs.
   - Measured live Inkling-2 reduction: **`-48` target-verify dispatches** (`40` SWA + `8` full-attention layers fused).

3. **`18a-2` (`54f593e95`, `PR-22` candidate) — Fuse `Q=1 depth_mix + [VIEW->CONT] + RMS_NORM + MUL + Q8_1` (`ggml/src/ggml-cuda/{fusion.cu,inkling2.cu,inkling2.cuh}`, `+439 / -1`):**
   - Adds `depth_mix_rms_q8_f32<192, cache_kind, ds_layout>` (`48–53` VGPRs, `0 B` spill, `6.60–6.83 µs/call`, guarded to `T <= 16` decode/verify-only so `T=1024` prefill keeps full occupancy).
   - Preserves exact `norm.cu` FMA reduction order and exact `GGML_CUDA_Q8_CACHE_MMQ_FEW_WMMA` cache key (`mul->nb[1..3], 0`).
   - Measured live Inkling-2 reduction (after `18a-4` absorption of 16 `cache_kind=-1` sites): **`-68` target-verify dispatches** (`26` fused sites: `16` `cache_kind=0` + `6` `cache_kind=2` + `4` `cache_kind=-1`, eliminating `RMS_NORM+MUL`, `Q8_1` quantize, and `20` `VIEW->CONT` `cpy_f32_f32` dispatches).

4. **`18a-4` (`a92aedbf5`, `PR-23` candidate) — Fuse `short_conv(has_res=true, K=4, S=1, T<=16) + Q=1 depth_mix [+ RMS_NORM + MUL]` (`ggml/src/ggml-cuda/{fusion.cu,inkling2.cu,inkling2.cuh}`, `+413 / -0`):**
   - Adds `short_conv_depth_mix_f32<192, do_rms>` (`80–86` VGPRs, `0 B` spill, `7.09 µs` `do_rms=false`, `8.03 µs` `do_rms=true` vs `12.04 / 17.34 µs` unfused).
   - Measured live Inkling-2 reduction: **`-43` target-verify dispatches** (`16` `do_rms=true` sites removing `2` dispatches each = `-32`, plus `11` `do_rms=false` sites removing `1` each = `-11`).

## Track 2 Clean Negative Result (Tested & Reverted — NOT Shipped in V18)

- **`18b-1` (`ncols1=6, ncols2=3` `M=6` Verify FA Specialization for `Q8_0/Q4_0` & `Q8_0/Q8_0`):**
  - Compiled cleanly (`219–245` VGPRs, `0 B` spill), passed `FLASH_ATTN_EXT` `4485/4485`, `0.00000000` KLD, and bit-exact `D5` SHAs (`2a10c2afcb720673` & `d74bad7641b9be3c`).
  - Measured **`d48k: 91.58 vs 91.98 (-0.43%)`** and **`d90k: 81.63 vs 81.99 (-0.44%)`** — missed the `>= +1.0%` hard gate and was reverted cleanly (`git checkout -- ggml/`).
  - **Root cause:** `6 × 3 = 18 > 16` still requires 2 `16`-wide WMMA tiles (`ncols_pad=32`, `nwarps=4`, `np=2`, `nbatch_fa=64`) executed in parallel, so trimming active columns does not shorten the critical WMMA loop, while `/3`, `%3`, and `jc < 18` predicates inside the inner bias/mask loop add `~12 ms/256 tok`.

## Live `rocprofv3` Dispatch & Scratch Verification (`v18_rocprof_summary.json`)

| Metric (Steady-State Pass) | V16 (`c8a71e247`) | V17 (`e6716363a`) | **V18 (`a92aedbf5`)** | **V18 vs V17** | **Cumulative vs V16** |
|---|---:|---:|---:|---:|---:|
| Target-Verify Dispatches (`d=8K D4`) | `1,976` | `1,745` | **`1,538`** | **`-207` (`-11.86%`)** | **`-438` (`-22.17%`)** |
| Target-Verify Dispatches (`d=65K D5`) | `1,976` | `1,745` | **`1,538`** | **`-207` (`-11.86%`)** | **`-438` (`-22.17%`)** |
| Target-Verify Host/CP Gap (`d=8K D4`) | — | `6.375 ms` | **`5.410 ms`** | **`-0.965 ms` (`-15.14%`)** | — |
| Target-Verify Host/CP Gap (`d=65K D5`) | `7.193 ms` | `6.447 ms` | **`5.480 ms`** | **`-0.967 ms` (`-15.00%`)** | **`-1.713 ms` (`-23.81%`)** |
| Target-Verify Median Pass Wall (`d=8K D4`) | — | `25.583 ms` | **`24.508 ms`** | **`-1.075 ms` (`-4.20%`)** | — |
| Target-Verify Median Pass Wall (`d=65K D5`) | — | `30.142 ms` | **`29.120 ms`** | **`-1.022 ms` (`-3.39%`)** | — |
| DSpark-Draft Dispatches (`d=8K D4` / `d=65K D5`) | `172` / — | `172` / `194` | **`169` / `191`** | **`-3` / `-3`** | **`-3`** |
| Decode/Verify/Draft Max Scratch Bytes | `0 B` | `0 B` | **`0 B`** | **`0 B`** | **`0 B`** |

## Exported Patch Series (`v18_release/patches/`)

- `0001-cuda-fix-FLASH_ATTN_EXT-FWHT-64-matcher-skip-noop-vi.patch` (`e2aeabd2f`, `PR-20`)
- `0002-cuda-fuse-l2_clip_f32-K-16-into-mul_mat_k16_f32-0B-s.patch` (`f82bdeff4`, `PR-21`)
- `0003-cuda-fuse-Q-1-depth_mix-RMS_NORM-MUL-Q8_1-pre-quanti.patch` (`54f593e95`, `PR-22`)
- `0004-cuda-fuse-short_conv-has_res-true-depth_mix-RMS_NORM.patch` (`a92aedbf5`, `PR-23`)

*(Patches are stored locally in `v18_release/patches/`; nothing has been pushed to any `llama.cpp` remote or public PR.)*

## Active Profiles & Rollback

- **Daily Symlink:** `inkling2-baki-starter-kit/config/daily_hermes_default.env -> v18_profile_96k_b2048_ub1024_default.env`
- **All 4 V18 Profiles:**
  - `v18_profile_96k_b2048_ub1024_default.env` (daily default, `96K`, `Q8_0/Q4_0`, adaptive `D4 -> D5 @ 32768`, `--reasoning-budget 4096`)
  - `v18_profile_128k_b2048_ub1024_q8q4.env` (`128K` fast, wired in `eval_server.sh long128k`)
  - `v18_profile_128k_b2048_ub512_q8q8.env` (`128K` high-precision `Q8_0/Q8_0`)
  - `v18_profile_64k_b2048_ub1024_desktop.env` (`64K` `f16/f16` desktop)
- **Rollback:** `inkling2-baki-starter-kit/scripts/rollback_daily_to_v17.sh` (round-trip tested back to immutable V17 `e6716363a` and forward to V18 `a92aedbf5`) + `~/.local/share/hermes-inference-ui/run-model.v17.bak`.
