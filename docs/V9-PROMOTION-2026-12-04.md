# V9 Promotion Report (`v9_depthmix_k16_iq_gfx1201`) — 2026-12-04

**Status:** Promoted Daily Hermes Reference on BAKI (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, ROCm `10.3.0a20261126`).  
**Commit:** `c54c96a0626092b4ae92f3331699c2228aab4eb3` (Tree: `bc64328a8397234eb07cff6a59bd1fadb48afced`), built in `neon-bonsai-lab` (`-j3`) directly on top of immutable V8 (`3af2dd7afdc9bd5be4909e54a30a0ea638b967f3`).  
**Preserved Frozen Releases:** V1, V2 (`ec3dac264`), V3 (`6117d0628`), V4 (`4cb56b200`), V5 (`ce524843e`), V6 (`c8989a86c`), V7 (`cedc509c5`), and V8 (`3af2dd7af`) remain untouched on disk with instant rollback scripts (`rollback_daily_to_v8.sh`, `rollback_daily_to_v7.sh`, `rollback_daily_to_v6.sh`, `rollback_daily_to_v5.sh`, `rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`).

---

## 1. What Changed from V8 → V9 (4 Bit-Exact Commits, `0 B` Spill, `0 MiB` VRAM Overhead)

1. **Phase 9B-1 (`5b264b816`) — Planar `depth_mix_f32` & Zero-Copy Strided `CONT` Elision (`+500 / -17`, 5 files):**
   - `ggml/src/ggml-cuda/{inkling2.cuh,inkling2.cu,fusion.cuh,fusion.cu,ggml-cuda.cu}` (zero edits to `src/models/inkling2.cpp`).
   - Added a bit-exact planar path in `depth_mix_f32` reading strided `[ne, B, T]` residual stacks directly without materializing contiguous intermediate copies, eliminating all `120` per-pass (`720 -> 0` per run) `cpy_f32_strided1_to_cont_vec4` launches (`7.49 ms/pass`).
   - `0 B` spill, `100%` `CONT`/`CONCAT`/`RMS_NORM` PASS, runtime escape hatch `GGML_CUDA_DEPTH_MIX_PLANAR_DISABLE=1`.
   - Isolated `ABBA --suite full` vs V8: 100% bit-exact (`1116` toks), `hermes_wall +0.61%`, `energy +1.09%`, `cold_8k +1.15%`, `cold_16k +1.25%`, `0 MiB` VRAM delta.

2. **Phase 9B-3 (`f16223468`) — RDNA 4 Specialized `K=16` FP32 GEMM for `attn_rel_bias * Rcur` (`+178 / -0`, 3 files):**
   - `ggml/src/ggml-cuda/{inkling2.cuh,inkling2.cu,ggml-cuda.cu}`.
   - Replaced generic FP32 GEMM dispatch on the `48`-call `K=16` relative-bias projection (`16.92 ms` prefill / `0.92 ms` decode) with a dedicated RDNA 4 `mul_mat_f32_k16_rdna4` kernel (`91`/`89` VGPRs, `512 B` LDS, `0 B` spill).
   - `2815/2815` `MUL_MAT` PASS; `2.08x` faster prefill, `7.7x` faster decode; runtime escape hatch `GGML_CUDA_MM_K16_DISABLE=1`.
   - Isolated `ABBA --suite full`: 100% bit-exact, `hermes_wall +1.98%`, `cold_8k +1.62%`, `short_decode +2.78%`, `nf96k_tg +2.38%`, `0 MiB` VRAM delta.

3. **Phase 9C-1 (`84e6c4889`) — `rows_per_block=8` for RDNA 4 `IQ4_NL` MoE `MMVQ` (`+8 / -0`, 1 file):**
   - `ggml/src/ggml-cuda/mmvq.cu`.
   - Enabled `rows_per_block=8` specifically for `IQ4_NL` `mul_mat_vec_q_moe` on RDNA 4 (`66` VGPRs, `0 B` spill; runtime override `GGML_CUDA_MMVQ_MOE_RPB=4|2`).
   - `1097/1097` `MUL_MAT_ID` PASS; `-8.25%` kernel time on `IQ4_NL` MoE decode (`d=8192`); isolated `ABBA --suite full`: 100% bit-exact, `hermes_decode +0.38%`, `nf96k_tg +0.38%`.

4. **Phase 9C-2 (`c54c96a06`) — Bit-Exact Fast `IQ2`/`IQ3` Sign Negation for HIP `MMQ`/`MMVQ` + `int2` `tile_y` Loads (`+125 / -30`, 3 files):**
   - `ggml/src/ggml-cuda/{vecdotq.cuh,mmq-load-tiles.cuh,mmq.cuh}`.
   - Replaced software-emulated HIP `__vcmpne4` + `__vsub4` + `unpack_ksigns` across all 5 `IQ2`/`IQ3` quantizers (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, whose grid tables contain strictly nonzero bytes in `[1..62]`) with a 4-op bit-exact helper `ggml_cuda_iq_negate_nonzero_u8x4`, plus `int2` vectorized `tile_y` loads in `mmq.cuh`.
   - `0 B` spill across all 21 `IQ*` `MMQ` kernels; `1097/1097` `MUL_MAT_ID` PASS.
   - `rocprofv3`: `ub=1024` `MMQ +4.20%` (`pp1024`: `2629.9 -> 2690.4 tok/s`; `IQ2_XXS +9.60%`, `IQ3_S +9.39%`, `IQ3_XXS +8.33%`, `IQ2_S +6.29%`, `IQ2_XS +4.86%`, `IQ4_NL +2.07%`), `ub=512` `MMQ +3.60%` (`2137.6 -> 2185.4 tok/s`), and `d=8192` `MMVQ` decode: **`IQ2_S +38.30%` (`4.57 -> 2.82 ms`), `IQ2_XS +29.09%` (`3.56 -> 2.53 ms`)**.
   - Isolated `ABBA --suite full`: 100% bit-exact, `hermes_wall +2.25%`, `energy +3.15%`, `cold_8k +1.62%`, `short_decode +3.41%`, `nf96k_tg +3.01%`, `0 MiB` VRAM delta.

---

## 2. Counterbalanced `ABBA` Results (V9 `c54c96a06` vs Immutable V8 `3af2dd7af`)

### A. Primary 96K Daily Hermes (`--suite full`, verified `build 12860 (3af2dd7af)` vs `build 12864 (c54c96a06)`, `K=q8_0, V=q4_0`)

| Metric | Frozen V3 (`b512/ub256`) | Immutable V7 (`q8_0/q4_0`) | Immutable V8 (`q8_0/q4_0`) | Promoted V9 Daily (`q8_0/q4_0`) | V9 vs V8 | V9 vs V3 |
|---|---:|---:|---:|---:|---:|---:|
| **Hermes 20-turn wall** | `30.69 s` | `22.001 s` | `21.739 s` | **`20.635 s`** *(live smoke: `20.616 s`)* | **-5.08%** | **-32.8%** |
| **Hermes ms/tok** | — | `19.715 ms` | `19.480 ms` | **`18.490 ms`** | **-5.08%** | — |
| **Hermes TTFT sum** | — | `14,581.9 ms` | `14,490.5 ms` | **`13,854.0 ms`** | **-4.39%** | — |
| **Hermes decode sum** | — | `7,416.2 ms` | `7,245.4 ms` | **`6,777.7 ms`** | **-6.45%** | — |
| **Hermes GPU energy** | `5,767 J` | `4,125.3 J` | `4,026.9 J` | **`3,763.4 J`** *(live smoke: `3,781.8 J`)* | **-6.54%** | **-34.7%** |
| **Cold 8K prefill** | `1,335 tok/s` | `2,142.4 tok/s` | `2,157.5 tok/s` | **`2,268.8 tok/s`** | **+5.16%** | **+69.9%** |
| **Cold 16K prefill** | `1,325 tok/s` | `2,068.8 tok/s` | `2,078.7 tok/s` | **`2,183.7 tok/s`** | **+5.05%** | **+64.8%** |
| **Warm append +512** | `673 ms` | `453.1 ms` | `449.6 ms` | **`432.5 ms`** | **-3.80%** | **-35.7%** |
| **Short decode 256** | — | `65.52 tok/s` | `66.08 tok/s` | **`70.84 tok/s`** | **+7.20%** | — |
| **Near-full 95K prefill** | `1,027 tok/s` | `1,289.5 tok/s` | `1,291.5 tok/s` | **`1,333.3 tok/s`** | **+3.23%** | **+29.8%** |
| **Near-full 95K decode** | — | `53.63 tok/s` | `67.16 tok/s` | **`71.15 tok/s`** | **+5.94%** | — |
| **Tokens / Tools / Draft len** | — | `1116` / `19/19` / `4.25` | `1116` / `19/19` / `4.25` | **`1116` / `19/19` / `4.25`** | **Bit-exact** | — |
| **Min free VRAM** | `~1,890 MiB` | `1,962.4 MiB` | `1,962.0 MiB` | **`1,962.4 MiB`** | `+0.35 MiB` | `>= 1,000 MiB` OK |
| **Attributable GTT delta** | `14.2 MiB` | `14.19 MiB` | `14.19 MiB` | **`14.19 MiB`** | `0.00 MiB` | `<= 128 MiB` OK |

*Arm-level consistency on 96K Hermes wall:* V8 `A1 = 21.643 s`, `A2 = 21.835 s` vs V9 `B1 = 20.597 s`, `B2 = 20.672 s`.

### B. Desktop 64K Profile (`--suite fast`, verified `3af2dd7af` vs `c54c96a06`, `f16/f16` KV)

- **Hermes 20-turn wall:** `21.955 -> 20.735 s` (**`-5.56%`**, bit-exact `1130` tokens / `4.285` draft_len; `A1 = 21.994 s, A2 = 21.916 s` vs `B1 = 20.716 s, B2 = 20.754 s`)
- **Hermes ms/tok:** `19.425 -> 18.350 ms/tok` (**`-5.53%`**)
- **Hermes decode sum:** `7,203.7 -> 6,676.2 ms` (**`-7.32%`**)
- **Hermes GPU energy:** `4,052.1 -> 3,812.2 J` (**`-5.92%`**)
- **Cold 8K / 16K prefill:** `2,169.6 -> 2,299.2 tok/s` (**`+5.97%`**) / `2,104.0 -> 2,220.3 tok/s` (**`+5.53%`**)
- **Warm append +512:** `465.31 -> 445.09 ms` (**`-4.35%`**)
- **Short decode 256:** `69.46 -> 75.42 tok/s` (**`+8.58%`**)
- **Min free VRAM:** **`1,559.74 MiB`** (`+0.28 MiB` vs V8, `>= 1,000 MiB` gate), `GTT delta = 14.19 MiB`

---

## 3. Correctness, Quality, Long-Context, & Soak Verification

- **`test-backend-ops` (`ROCm0`):** 100% PASS across all 6 touched ops: `CONT` (`91/91`), `CONCAT` (`252/252`), `RMS_NORM` (`121/121`), `MUL_MAT` (`2815/2815`), `MUL_MAT_ID` (`1097/1097`), `FLASH_ATTN_EXT` (`4425/4425`).
- **12-Task Executable Coding & Admin Suite:** **12/12 (100%: 6/6 coding, 6/6 admin)**, bit-exact token counts on all 12 tasks (`353, 1423, 769, 1453, 544, 326, 444, 453, 621, 1354, 430, 225`) and bit-exact draft acceptance (`5,981 / 9,638 = 0.62056`, `mean_len = 4.009`), `total_wall_sec` `95.274 -> 88.315 s` (**`-7.30%`**), `gpu_energy_j` `19,486.9 -> 17,972.8 J` (**`-7.77%`**), `1,946.25 MiB` min free VRAM, peak junction `81 °C`.
- **87.5K Multi-Depth Needles (96K Daily):** **3/3 exact hits** (10% `QUARTZ-4819` at **`1,522.4 tok/s`**, 50% `COBALT-7392` at **`1,511.4 tok/s`**, 90% `AMBER-6104` at **`1,506.3 tok/s`** — `+3.9–4.2%` vs V8 `1,446.2–1,465.1 tok/s`).
- **Mid-Stream Cancellation Recovery:** **3/3 (`RECOVERED_1..3`)**.
- **10-Cycle Continuous Hermes Soak:** **190/190** tool calls valid, **10/10** mock tests & `TASK_COMPLETE`, bit-exact draft acceptance (`9,761 / 12,642 = 0.77211`, `mean_len = 4.569`), **soak median wall `21.481 s`** (**`-5.50%`** vs V8 `22.731 s`), **mean energy `3,938.1 J`** (**`-7.05%`** vs V8 `4,236.9 J`), **`1,951.38 MiB` min free VRAM (0 VRAM leak — cycles 6–10 flat at `14,352.35–14,352.62 MiB`)**, `14.19 MiB` GTT delta, peak junction `83 °C`.
- **120K Multi-Depth Needles (128K Profiles):** **6/6 exact hits** (`120,074` tokens, `49/49` + `4/4` GPU residency):
  - `v9_profile_128k_b2048_ub512_q8q8.env`: **3/3** at **`1,271.5–1,282.3 tok/s`** prefill (`+3.5%` vs V8), **`58.42–63.01 tok/s`** decode (`+6.2%` vs V8), **`1,034.75 MiB`** min free VRAM, `14.19 MiB` GTT delta, peak junction `85 °C`.
  - `v9_profile_128k_b2048_ub1024_q8q4.env`: **3/3** at **`1,307.4–1,321.0 tok/s`** prefill (`+3.2%` vs V8), **`63.68–68.75 tok/s`** decode (`+7.2%` vs V8), **`1,063.62 MiB`** min free VRAM, `14.18 MiB` GTT delta, peak junction `85 °C`.
- **Live Promoted Smoke Test (`daily_hermes_default.env` -> `v9_profile_96k_b2048_ub1024_default.env`, zero overrides):** `build 12864 (c54c96a06)`, **`20.616 s`** (`-5.10%` vs V8 `21.724 s`), **`3,781.75 J`** (`-6.99%` vs V8 `4,065.78 J`), bit-exact `1116` tokens, `19/19` tools, `TASK_COMPLETE=True`, `draft_mean_len = 4.308`, `1,963.05 MiB` free VRAM, `14.19 MiB` GTT delta. `RUN_MODEL_VERIFY_EXACT_OK` verified on `/home/asens/.local/share/hermes-inference-ui/run-model` (V8 backed up to `run-model.v8.bak`).

---

## 4. Rejected & Archived Phase 9A / 9B / 9C Experiments (Do Not Repeat Without Root-Cause Fix)

- **Phase 9A-1 (SWA=1024 `M >= 5` Native QKV WMMA) — REJECTED & REVERTED:**
  - Failed the 5-seed `abba_multiseed.py` wall gate (`hermes_wall_s` mean `-0.55%`, median `-0.97%`, worse on 3/5 seeds due to FP16 rounding token drift).
- **Phase 9A-2 (Native `Q8_0/Q4_0` inside `flash_attn_tile`) — REJECTED & REVERTED:**
  - Eliminated `80` SWA dequant launches/pass (`-0.257 ms`), but `ncols2=1` caused `3x` redundant dequantization (`+0.174 ms`), shifting tokens `1116 -> 1167` and regressing `hermes_wall_s -3.68%` / `nf96k_tg -15.98%`.
- **Phase 9B-2 (Multi-Plan `ggml_gallocr` + Narrowed `add_alloc_dep`, archived at `notes/v9_9b2_multiplan_narrowed_alloc_deps.patch`) — EXCLUDED AFTER FAILING QUALITY GATE:**
  - Eliminated `sched_graph_realloc` (`0` reallocs), delivered `+11.0%` `nf96k_pp` / `+8.0%` `nf96k_tg`, preserved `1,945 MiB` free VRAM (96K) and `1,028.3 MiB` free VRAM (128K `ub512_q8q8`), and won 5/5 seeds in 5-seed `ABBA`.
  - **Failed Phase 9D Quality Gate (`11/12` vs V8 `12/12`; `code_2_csv_reconciler` failed):** Bisected to `9B-2`. Deterministic logprob diff between `9B-1` and `9B-2` measured `0.06–0.99` on `q8_0/q4_0`, `f16/q4_0`, `q8_0/q8_0`, and even `f16/f16` (no draft, starting at token 6).
  - **Key Root-Cause Discovery for V10:** Setting `GGML_CUDA_FA_INDEXED_BIAS_FALLBACK=1` (switching prefill from RDNA 4 `MMA_F16` to `TILE`) reduced the `9B-1` vs `9B-2` logprob diff to **`0.000000` across all tokens** on `f16/f16`, `f16/q4_0`, and `q8_0/q4_0` (no draft). This isolates a pre-existing compute-buffer-layout-sensitive bug in RDNA 4 `MMA_F16` (`indexed_bias`) exposed when `9B-2` changes compute buffer offsets. Excluded from V9 to guarantee 100% bit-exactness and `12/12` quality; archived in `notes/v9_9b2_multiplan_narrowed_alloc_deps.patch` for V10 root-cause debugging.
- **Phase 9C-2 Exploratory `MMQ` Variants — REJECTED & REVERTED:**
  - `I=128, nthreads=256` (`mmq-config-rdna4.cuh`): Regressed `-1.5%` at `J=64` and `-8.2%` at `J=32` because `48.1 KiB` LDS halves CU occupancy (`2 -> 1` CTA/CU) and halves CTA count across 56 CUs for sparse MoE.
  - LDS `iq*_grid` table caching (`1–2 KiB`): Hurt `J=16` (`-5%..-10%`) and `J=32` (`-1.4%..-2.7%`) due to barrier/bank-conflict overhead; outperformed across all `J` sizes by pure `ggml_cuda_iq_negate_nonzero_u8x4` + `int2` `tile_y` loads.
