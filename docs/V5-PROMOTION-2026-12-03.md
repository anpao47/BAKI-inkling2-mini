# V5 Promotion Report (`v5_t3_loopctrl_gfx1201`) — 2026-12-03

**Status:** Promoted Daily Hermes Reference on BAKI (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, ROCm `10.3.0a20261126`).  
**Commit:** `ce524843e84d4518491a6bd438092ad7121c2da3` (Tree: `de8e8b5d97b1c1ae583be1c62e4bd223ba3568ad`), built in `neon-bonsai-lab` (`-j3`) directly on top of immutable V4 (`4cb56b200`).  
**Preserved Frozen Releases:** V1, V2 (`ec3dac264`), V3 (`6117d0628`), and V4 (`4cb56b200`) remain untouched on disk with instant rollback scripts (`rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`).

---

## 1. What Changed from V4 → V5

1. **Tier 1 (`run-model` alignment):** Updated `/home/asens/.local/share/hermes-inference-ui/run-model` to the promoted binary, SHA-256 manifest verification (`RUN_MODEL_VERIFY_EXACT_OK`), and `-b 2048 -ub 1024` (preserving `model=inkling2-v3`, backups saved).
2. **Tier 2A (Operating Batch Tuning):** Raised `BATCH_SIZE` from `1024` → `2048` (`UBATCH_SIZE=1024`, `q8_0/q8_0`, `D4`). In counterbalanced `ABBA` on V4: `-1.87%` Hermes wall (`24.67 → 24.21 s`), `-2.54%` GPU energy (`4,617 → 4,500 J`), `+1.68% / +2.61%` cold 8K/16K prefill for only `36 MiB` VRAM (`1,493 MiB` free).
3. **Tier 3A (10 Upstream Inkling 2 / RDNA 4 / HIP / Server Cherry-Picks, `c6f0bc7e9`):**
   - `#33504` (`111f42974`): Fixes alias/overlap check so Inkling 2 `SHORT_CONV` fusion now matches in decode & speculative verification (`Ts <= 8`).
   - `#33507` (`994cc45e3`): Vectorizes Inkling 2 `depth_mix_f32` with `float4` and `192` threads/block tuned for `n=2304`.
   - `#33389` (`ff37ac728`): Flat 1D kernel for small-`ne0` non-contiguous `CONCAT`.
   - `#33187` (`019951ec4`): One thread per row for `soft_max` and `sum_rows` on short rows.
   - `#32520` (`5b1ba66b5`) & `#33427` (`386e41466`): `kv_rows` in vec FlashAttention + optimized f16 conversion.
   - `#33373` (`a14280f11`): Skip redundant token re-verification on checkpoint replay at temp 0.
   - `#33227` (`84250b88e`), `#33140` (`765002119`), `#33322` (`6fd26a7ea`): HIP VMM `CU_CHECK`, `k_get_rows`, and strided unary dst stride fixes.
   - Standalone `ABBA` vs V4 (`b2048`): `-2.26%` Hermes wall (`24.27 → 23.72 s`), `-5.62%` decode sum (`-4.66%` ms/tok), `-2.39%` energy, `0 MiB` VRAM overhead.
4. **Tier 3B (`rocprofv3`-Guided Custom `gfx1201` Kernel, `ce524843e`):**
   - `rocprofv3` on `M=5` verification showed `loop_ctrl_down_f32` (`2.36%`) + `loop_ctrl_up_f32` (`3.07%`) = `5.43%` of total GPU decode time, launching `T` blocks in `blockIdx.y` and re-reading `w_down`, `w_gain`, and `w_forget` `5×` per step (~1.13 GB/step) with scalar loads.
   - Rewrote both in `ggml/src/ggml-cuda/inkling2.cu` (`v5_custom_loop_ctrl.patch`) to process all `T <= 8` tokens in a single weight pass using `float4` (`block_size=192`) and `float2` loads, cutting `loop_ctrl` VRAM weight traffic by `~5×`.
5. **Tier 4 (128K Context Qualification):**
   - Qualified two 128K profiles with **> 1 GiB free VRAM** and **3/3 exact 120,075-token needle recall** (10%, 50%, 90%):
     - `v5_profile_128k_b2048_ub512_q8q8.env`: full `q8_0/q8_0` KV, `1,039 MiB` min free VRAM, `1,188–1,195 tok/s` 120K prefill, `41.9–48.3 tok/s` 120K decode, `25.96 s` Hermes.
     - `v5_profile_128k_b2048_ub1024_q8q4.env`: asymmetric `K=q8_0 / V=q4_0` KV, `1,067 MiB` min free VRAM, `1,223–1,228 tok/s` 120K prefill, `43.7–48.8 tok/s` 120K decode, `22.88 s` Hermes (`4,279 J`).

---

## 2. Counterbalanced `ABBA` Results (96K Daily Hermes)

Full counterbalanced `ABBA` (`--suite full`) comparing **V5 (`ce524843e`, `96K/b2048/ub1024/D4`)** vs promoted **V4 (`4cb56b200`, `96K/b1024/ub1024/D4`)**, plus cumulative gain vs untouched frozen **V3 (`6117d0628`, `96K/b512/ub256/D4`)**:

| Metric | Frozen V3 (`b512/ub256`) | Promoted V4 (`b1024/ub1024`) | Promoted V5 (`b2048/ub1024`) | V5 vs V4 | V5 vs V3 |
|---|---:|---:|---:|---:|---:|
| **Hermes 20-turn wall** | `30.69 s` | `24.81 s` | **`23.53 s`** *(live smoke: `23.51 s`)* | **-5.17%** | **-23.3%** |
| **Hermes decode sum** | — | `9,249 ms` | **`8,023 ms`** (`6.995 ms/tok`) | **-13.26%** (`-8.79%` ms/tok) | — |
| **Hermes GPU energy** | `5,767 J` | `4,655 J` | **`4,418 J`** *(live smoke: `4,383 J`)* | **-5.09%** | **-23.4%** |
| **Cold 8K prefill** | `1,335 tok/s` | `1,953 tok/s` | **`2,000 tok/s`** | **+2.39%** | **+49.8%** |
| **Cold 16K prefill** | `1,325 tok/s` | `1,876 tok/s` | **`1,939 tok/s`** | **+3.37%** | **+46.4%** |
| **Warm append +512** | `673 ms` | `478.5 ms` | **`473.9 ms`** | **-0.94%** | **-29.6%** |
| **Short decode 256** | — | `66.52 tok/s` | **`66.70 tok/s`** | **+0.27%** | — |
| **Near-full 95K prefill** | `1,027 tok/s` | `1,236.5 tok/s` | **`1,240.0 tok/s`** | **+0.29%** | **+20.7%** |
| **Min free VRAM** | `~1,890 MiB` | `1,528 MiB` | **`1,492 MiB`** | `-36 MiB` | `≥ 512 MiB` OK |
| **Attributable GTT delta** | `14.2 MiB` | `14.19 MiB` | **`14.19 MiB`** | `0.00 MiB` | `≤ 128 MiB` OK |

---

## 3. Quality, Long-Context, & Soak Verification

- **12-Task Executable Coding & Admin Suite (`max_tokens=2048`):** **12/12 (100%: 6/6 coding, 6/6 admin)** vs 11/12 on V4, **-9.8% wall time** (`91.47 s` vs `101.38 s`) and **-9.9% GPU energy** (`19,008 J` vs `21,106 J`).
- **87.5K Multi-Depth Needles (`96K` daily):** **3/3 exact hits** (10% `QUARTZ-4819`, 50% `COBALT-7392`, 90% `AMBER-6104`) at `1,269–1,272 tok/s`.
- **120K Multi-Depth Needles (`128K` profiles):** **6/6 exact hits** (`3/3` on `ub512 q8_0/q8_0` and `3/3` on `ub1024 q8_0/q4_0`).
- **Mid-Stream Cancellation Recovery:** **3/3 (`RECOVERED_1..3`)**.
- **10-Cycle Continuous Hermes Soak:** **190/190** tool calls valid, **10/10** mock tests & `TASK_COMPLETE`, median `24.57 s`, `draft_acceptance_ratio = 0.7825` (`mean_len = 4.533`), `1,517 MiB` min free VRAM, `14.19 MiB` GTT delta, peak junction `81 °C`, clean idle return (`57.14 MiB` VRAM, `14.78 MiB` GTT, `:8091` closed).

---

## 4. Ruled-Out Directions (Evidence-Backed)

- **Tier 2B (Adaptive Linear-Turn Checkpoint Skipping):** Ruled out — server traces showed every Hermes tool turn rewrites the prior assistant turn boundary and restores the previous `T - 4` checkpoint (~4.4 ms), confirming V4's prompt-end checkpointing is already optimal.
- **`FA MMA (128, 128, 64)` `nthreads=256, occ=1`:** Eliminated the `100 B` scratch spill (`256 → 238 VGPRs`) in ELF metadata, but halving block occupancy slowed `pp1024 @ d65536` by `-1.37%` (`1,105 → 1,090 tok/s`); reverted.
- **Lowering `IQ2_S`/`IQ2_XS` MMVQ crossover to `4` (`GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2=4`):** Faster on synthetic uniform `llama-bench` (`+1.6%`), but regressed real Hermes routing by `-4.29%` wall / `-11.68%` decode (`23.62 → 24.63 s`) because `MMQ<IQ2_XS, J=16>` still hits `256 VGPR / 16 B spill` and real routing is sparse; kept V3/V4's `IQ2_S=6 / IQ2_XS=5`.
- **`128K / b2048 / ub1024 (q8_0/q8_0)`:** Hit `500.9 MiB` free VRAM (below the `512 MiB` hard floor); replaced by qualified `128K ub512 (q8_0/q8_0)` (`1,039 MiB` free) and `128K ub1024 (q8_0/q4_0)` (`1,067 MiB` free).
