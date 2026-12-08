# V13 Source & Build Provenance (`v13_rebased_gqa_fattn_mmq0spill_gfx1201`)

- **Release ID:** `v13_rebased_gqa_fattn_mmq0spill_gfx1201`
- **Promoted Date:** `2026-12-08`
- **Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit `ebbaef190` (`ui: merge near-duplicate components and hooks (#33983)`)
- **Previous Immutable V12 Commit:** `25cbf7eff86d7247110ded6dab23f74e9ab8ce87` (Build `12878`, preserved untouched with `scripts/rollback_daily_to_v12.sh`)
- **V13-base Parity Commit:** `c0a38399b` (Build `216`)
- **Final Promoted V13 Commit:** `0cedc1bbe7a4f6f2cc5ca62586e92323a223cc99` (Build `218`)
- **Git Tree SHA:** `f807719430b060dd0afc3a5aa68aa290d04f76b3`
- **Build Host:** `neon-bonsai-lab` (Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc` / `amdclang++`, CMake `4.5.1`, `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`)
- **Transfer Bundle SHA-256:** `25ed751e995b51001c0a4ed959adc7e545b75ac990818fdb8a96b06cec1f8850`

## What Changed from Immutable V12 (`25cbf7eff`) → Promoted V13 (`0cedc1bbe`)

1. **Modern Upstream Rebase (`ebbaef190` + All 9 Clean PRs `PR-1..PR-6` incl. `PR-4c`):**
   - Rebased the entire V2–V12 BAKI kernel & runtime stack onto modern `ggml-org/llama.cpp` (`ebbaef190`), including `PR-4c` (`ea79dd051`, RDNA 4 WMMA `fattn_bias_indexed` + V10 `10c2` SWA native QKV FA), V10 `10a1` multi-plan `gallocr` cache + FA `sinks_3d` `alloc_dep`, V4 non-splitting prompt-end checkpointing (`LLAMA_SERVER_FAST_CHECKPOINT`), and restored all `planar_dm_resolve_ptr` / `planar_dm_is_elided` consumer hooks in `fusion.cu` (`c0a38399b`).
2. **Inkling Tool-Call JSON Argument Canonicalization Hardening (`b2e8bb707` + `c52b2792f`):**
   - Root-caused the lone Stage B1 BFCL Multi-Turn `HTTP 500` (`multi_turn_miss_func_80`) to next-turn prompt rendering in `common/chat.cpp` (`workaround::func_args_not_string`), where a truncated or malformed JSON `arguments` string from a prior assistant turn threw `std::runtime_error` inside `json::parse`.
   - Hardened `workaround::func_args_not_string` to normalize empty strings to `{}` and wrap malformed/truncated JSON or non-object JSON values in `{"_raw": ...}` with `LOG_WRN`, matching Inkling 2 Mini's Jinja template requirement that `args` be a mapping while letting the model self-correct on the next turn (`0` HTTP 500s). Added `test_inkling2_malformed_tool_args_fallback()` in `tests/test-chat.cpp` (`test-chat` 100% PASS).
3. **V13 Kernel Optimization 13a (`329e17723`, `PR-7` candidate) — RDNA 4 `MMQ J=32 #pragma unroll 1` 0-Spill Fix:**
   - Eliminated register spill in `mmq-vec-dot.cuh` for `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, and `Q2_0` at `J=32` on RDNA 4 (`0 B` spill, `MUL_MAT 2877/2877 PASS`), lifting `pp1024 d=0` from `2,862.1` to `2,951.7 tok/s` (`+2.05%` over immutable V12's `2,889.1 tok/s`).
4. **V13 Kernel Optimization 13c-v2 (`0cedc1bbe`, `PR-8` candidate) — RDNA 4 0-Spill GQA-Grouped Multi-Head `flash_attn_ext_vec`:**
   - Added compile-time unrolled `gqa_heads=true` GQA grouping (`ncols2 = 2/3/4`, `Q8_0/Q4_0` & `Q8_0/Q8_0`, `D=128`, `n_kv >= 2048`, `#if defined(GGML_USE_HIP)` + `GGML_CUDA_CC_IS_RDNA4(cc)` guarded) in `fattn-vec.cuh`, grouping all `gqa_ratio = 3` Inkling 2 Mini Q heads per KV head in a single CTA (cutting global KV HBM reads `3×`).
   - Eliminated dynamic array indexing in `sinks` and `dst_meta` so all `12/12` `gqa_heads=true` kernels compile with **`0 B` spill** (`120–252` VGPRs).
   - `FLASH_ATTN_EXT 4485/4485 PASS`; `rocprofv3 tg1_d65536`: `flash_attn_ext_vec` **`3.344 ms -> 1.970 ms` (`1.70×` faster, `-1.374 ms/step`)**, total GPU time `-10.75%`, lifting `llama-bench tg128 d=65536` from `59.88` to **`65.18 tok/s` (`+8.85%` / `+5.30 tok/s`)**!

## Empirically Evaluated & Reverted V13 Experiments

- **Candidate 13b (`IQ4_NL` `MUL_MAT_ID` in `mmq-few`, `mmvq` max batch `7 -> 4`) — REVERTED:** Passed `MUL_MAT_ID 1506/1506`, but regressed `pp5` by `-1.34%` to `-3.32%` (`d=0/8192/65536`) because `mul_mat_vec_q_moe<IQ4_NL, 8>` already beats `mmq-few` at `M=5`.
- **Candidate 13d (Cap RDNA 4 `indexed_bias` WMMA prefill at `ncols <= 32`) — REVERTED:** Regressed `pp1024` across all depths (`2,948 -> 2,885`, `2,397 -> 2,274`, `1,215 -> 1,059 tok/s`) due to doubled KV tile loads.
- **Candidate 13c v1 (`gqa_heads` for `F16/F16` + all `n_kv`) — REFINED TO 13c-v2:** `F16/F16` spilled `80–144 B` and `ncols=3` spilled `64 B` due to runtime array indexing; scoping to `Q8_0/Q4_0` & `Q8_0/Q8_0` (`n_kv >= 2048`) and compile-time unrolling achieved **`0 B` spill** and strict wins across every depth.

## Patch Inventory in `v13_release/`

- `pr4c_rdna4_wmma_indexed_bias_swa_qkv_fa.patch` — Standalone `PR-4c` atop `PR-4a` (`ea79dd051`)
- `v13_parser_hardening_malformed_tool_args.patch` — `common/chat.cpp` + `tests/test-chat.cpp` HTTP 500 fix
- `v13_opt_13a_mmq_j32_unroll1.patch` — `PR-7` candidate (`329e17723`)
- `v13_opt_13c_gqa_fattn_vec_0spill.patch` — `PR-8` candidate (`0cedc1bbe`)
- `v13_opt_from_v13_base.patch` — Combined Stage F optimization diff (`c0a38399b..0cedc1bbe`)
- `v13_from_upstream_ebbaef190.patch` — Full V13 stack diff over `origin/master` (`ebbaef190..0cedc1bbe`)
- `v13_rocprof_summary.json` — `rocprofv3` baseline (`v13-base`) and post-`13c-v2` (`0cedc1bbe`) traces
