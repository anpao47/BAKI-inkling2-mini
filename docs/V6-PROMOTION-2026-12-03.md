# V6 Promotion Report (`v6_vec4_mmvq_gfx1201`) — 2026-12-03

**Status:** Promoted Daily Hermes Reference on BAKI (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, ROCm `10.3.0a20261126`).  
**Commit:** `c8989a86c01e94eca33fadbf235abea2c5f95c82` (Tree: `a5d08369e674a0a33d5af98aa9766bcc27992f95`), built in `neon-bonsai-lab` (`-j3`) directly on top of immutable V5 (`ce524843e84d4518491a6bd438092ad7121c2da3`).  
**Preserved Frozen Releases:** V1, V2 (`ec3dac264`), V3 (`6117d0628`), V4 (`4cb56b200`), and V5 (`ce524843e`) remain untouched on disk with instant rollback scripts (`rollback_daily_to_v5.sh`, `rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`).

---

## 1. What Changed from V5 → V6

1. **Phase 6A-2 (96K Daily Asymmetric KV `K=q8_0, V=q4_0`):**
   - Promoted `CACHE_TYPE_V=q4_0` and `SPEC_DRAFT_TYPE_V=q4_0` to `v6_profile_96k_b2048_ub1024_default.env` after passing all explicit gates: standalone `ABBA` `-2.15%` Hermes wall / `-1.83%` energy / `+16.61%` 95K decode / `+473 MiB` free VRAM (`1,965 MiB`), **12/12** coding+admin (`86.36` vs `85.28 tok/s`), **3/3** 87.5K needles (`1,388–1,405 tok/s`), **3/3** cancel recovery.
   - Full `q8_0/q8_0` 96K profile remains available at `config/v6_profile_96k_b2048_ub1024_q8q8.env`.
2. **Phase 6A-3 (64K Desktop `K=f16, V=f16` KV):**
   - Promoted `f16/f16` KV (target & draft) to `config/v6_profile_64k_b2048_ub1024_desktop.env` and `/home/asens/.local/share/hermes-inference-ui/run-model` (`RUN_MODEL_VERIFY_EXACT_OK`, V5 backed up to `run-model.v5.bak`, URI flags untouched), eliminating 96 calls/step of `dequantize_block_q8_0_f16`: standalone `-3.11%` wall / `-8.56%` decode sum / `-4.17%` energy (`1,562 MiB` free VRAM).
3. **Phase 6B-2 (`float4` Prefill Vectorization, commit `b64a0165f`):**
   - `ggml/src/ggml-cuda/cpy.cu`: Added `cpy_f32_strided1_to_cont_vec4` (zero-division coalesced `float4` stores for Inkling 2's `ne00=1` strided gathers in `messages`/`mixed` views) and `cpy_f32_vec4` (`fast_div_modulo` + `float4` for 16-byte-aligned 3D/4D `F32 -> F32` copies) — **`-30.6%`** on `cpy_scalar<float, float>` (`47.12 -> 32.71 ms`).
   - `ggml/src/ggml-cuda/binbcast.cu`: Added `k_bin_bcast_f32_vec4` (flat 1D & ND `float4` fast paths for `n_fuse <= 1`, supporting both `cne1[0] == ne0` and `cne1[0] == 1`) — **`-30.5%`** on `op_add` (`32.57 -> 22.63 ms`), **`-35.7%`** on `op_mul` (`19.15 -> 12.31 ms`), **`-44%`** on flat `op_sub`. (The remaining `48.70 ms` `op_sub` on `[1025, 24, 1024]` already runs at `596 GB/s`, 93% of RX 9070 GDDR6 peak.)
   - `ggml/src/ggml-cuda/inkling2.cu`: Added `situ_f32_vec4` (`float4`, `192`-thread block sizing, bit-exact `__fmul_rn` ordering) — **`-7.4%`** (`27.37 -> 25.34 ms`).
   - `ggml/src/ggml-cuda/moe-weighted-reduction.cu`: Added `moe_weighted_reduction_f32_vec4` (`float4`, `192`-thread block sizing) — **`-3.2%`** (`20.62 -> 19.96 ms`).
   - Standalone full `ABBA` vs V5: `-1.26%` Hermes wall, `-1.80%` energy, `+2.47% / +2.64%` cold 8K/16K prefill, `-2.23%` warm append, `+1.40%` 95K prefill, `0 MiB` VRAM cost, bit-identical outputs, `test-backend-ops` 5/5 PASS.
4. **Phase 6C-1 (Upstream `llama.cpp` Delta Audit):**
   - Audited `origin/master` (`d4adfb478..59b716523`, 9 new commits); none touched Inkling 2, RDNA 4, `fattn`, `mmq`, `mmvq`, or `tools/server`.
5. **Phase 6C-2 (RDNA 4 `MMQ` / `MMVQ` Tuning & Safety, commit `c8989a86c`):**
   - `ggml/src/ggml-cuda/mmq-vec-dot.cuh`: Extended `#pragma unroll 2` to `IQ2_XS J=16`, cutting ELF usage from `256 VGPR / 16 B spill` to **`152–155 VGPR / 0 B spill`**.
   - `ggml/src/ggml-cuda/mmvq.cu`:
     - Safely clamped `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2` (and per-type `IQ2_S` / `IQ2_XS` overrides) to the compile-time ceiling `get_mmvq_mmid_max_batch_rdna4(type)` (`6`/`5`); verified `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2=8` runs cleanly with zero fault.
     - Enabled `calc_rows_per_block = 2` for `MMVQ_PARAMETERS_RDNA4` when `ncols_dst = 2..8` (`-0.26%` Hermes wall, `-0.51%` decode sum, `-0.56%` energy).
     - Enabled `rows_per_block = 4` default for `mul_mat_vec_q_moe` on RDNA 4 when `!has_fusion && nrows_x % 4 == 0` (`49/119/120` VGPRs, `0 B` spill for `IQ4_NL/IQ2_S/IQ2_XS`; `-0.44%` Hermes wall, `-0.88%` decode sum, `-1.93%` energy, `+0.72%` short decode; fallback `GGML_CUDA_MMVQ_MOE_RPB=2`).
   - Verified `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID`) 100% PASS on `ROCm0`.

---

## 2. Counterbalanced `ABBA` Results (V6 vs Immutable V5)

### A. Primary 96K Daily Hermes (`--suite full`, verified `ce524843e` vs `c8989a86c`)

| Metric | Frozen V3 (`b512/ub256`) | Promoted V5 (`q8_0/q8_0`) | V6 Kernel-Only (`q8_0/q8_0`) | Promoted V6 Daily (`q8_0/q4_0`) | V6 Daily vs V5 | V6 Daily vs V3 |
|---|---:|---:|---:|---:|---:|---:|
| **Hermes 20-turn wall** | `30.69 s` | `23.55 s` | `23.16 s` (`-1.80%`) | **`22.54 s`** *(live smoke: `22.49 s`)* | **-4.32%** | **-26.6%** |
| **Hermes ms/tok** | — | `20.54 ms` | `20.19 ms` (`-1.82%`) | **`20.20 ms`** | **-1.66%** | — |
| **Hermes TTFT sum** | — | `15,515 ms` | `15,248 ms` (`-1.88%`) | **`15,060 ms`** | **-2.93%** | — |
| **Hermes decode sum** | — | `8,035 ms` | `7,910 ms` (`-1.66%`) | **`7,474 ms`** | **-6.98%** | — |
| **Hermes GPU energy** | `5,767 J` | `4,407 J` | `4,323 J` (`-2.64%`) | **`4,220 J`** *(live smoke: `4,205 J`)* | **-4.23%** | **-26.8%** |
| **Cold 8K prefill** | `1,335 tok/s` | `2,001 tok/s` | `2,044 tok/s` (`+2.62%`) | **`2,049 tok/s`** | **+2.45%** | **+53.5%** |
| **Cold 16K prefill** | `1,325 tok/s` | `1,935 tok/s` | `1,981 tok/s` (`+2.64%`) | **`1,980 tok/s`** | **+2.35%** | **+49.4%** |
| **Warm append +512** | `673 ms` | `479.6 ms` | `466.4 ms` (`-2.28%`) | **`462.4 ms`** | **-3.59%** | **-31.3%** |
| **Short decode 256** | — | `66.74 tok/s` | `67.67 tok/s` (`+1.64%`) | `65.08 tok/s` | `-2.49%` | — |
| **Near-full 95K prefill** | `1,027 tok/s` | `1,240.0 tok/s` | `1,253.1 tok/s` (`+1.33%`) | **`1,258.1 tok/s`** | **+1.46%** | **+22.5%** |
| **Near-full 95K decode** | — | `45.32 tok/s` | `45.64 tok/s` (`+0.75%`) | **`53.40 tok/s`** | **+17.82%** | — |
| **Min free VRAM** | `~1,890 MiB` | `1,491 MiB` | `1,491 MiB` | **`1,964 MiB`** | **+473 MiB** | `≥ 1,000 MiB` OK |
| **Attributable GTT delta** | `14.2 MiB` | `14.19 MiB` | `14.19 MiB` | **`14.19 MiB`** | `0.00 MiB` | `≤ 128 MiB` OK |

### B. Desktop 64K Profile (`--suite fast`, V6 `f16/f16` vs V5 `q8_0/q8_0`)

- **Hermes 20-turn wall:** `23.581 -> 22.419 s` (**-4.93%**)
- **Hermes decode sum:** `8,037 -> 7,220 ms` (**-10.17%**), **TTFT sum:** `-2.22%`
- **Hermes GPU energy:** `4,429 -> 4,190 J` (**-5.41%**)
- **Cold 8K / 16K prefill:** `+3.33%` (`2,059 tok/s`) / `+3.67%` (`2,001 tok/s`)
- **Short decode 256:** `+3.60%` (`66.62 -> 69.02 tok/s`)
- **Min free VRAM:** **`1,561 MiB`** (`≥ 1,000 MiB` gate), `GTT delta = 14.19 MiB`

---

## 3. Quality, Long-Context, & Soak Verification

- **12-Task Executable Coding & Admin Suite (`max_tokens=2048`):** **12/12 (100%: 6/6 coding, 6/6 admin)** at `87.46 tok/s` vs V5 `85.28 tok/s` (`+2.56%` throughput), `draft_acceptance_ratio = 0.6206` (vs V5 `0.6116`), `1,948 MiB` min free VRAM, peak junction `79 °C`.
- **87.5K Multi-Depth Needles (96K Daily):** **3/3 exact hits** (10% `QUARTZ-4819`, 50% `COBALT-7392`, 90% `AMBER-6104`) at **`1,409–1,424 tok/s`** (**+11.5%** vs V5's `1,269–1,272 tok/s`).
- **120K Multi-Depth Needles (128K Profiles):** **6/6 exact hits** (`120,074` tokens, 10% `COBALT-FALCON-7419`, 50% `AMBER-QUARTZ-3826`, 90% `VERDANT-ORBIT-9154`):
  - `v6_profile_128k_b2048_ub512_q8q8.env`: **3/3** at `1,213–1,222 tok/s` (`+2.0%` vs V5), `41.9–45.1 tok/s` decode, **`1,036 MiB`** free VRAM, `14.19 MiB` GTT delta, peak junction `84 °C`.
  - `v6_profile_128k_b2048_ub1024_q8q4.env`: **3/3** at `1,243–1,254 tok/s` (`+2.0%` vs V5), `45.5–49.2 tok/s` decode, **`1,065 MiB`** free VRAM, `14.18 MiB` GTT delta, peak junction `83 °C`.
- **Mid-Stream Cancellation Recovery:** **3/3 (`RECOVERED_1..3`)**.
- **10-Cycle Continuous Hermes Soak:** **190/190** tool calls valid, **10/10** mock tests & `TASK_COMPLETE`, median **`23.397 s`** (vs V5 `24.57 s`, `-4.8%`), mean energy `4,350 J`, `draft_acceptance_ratio = 0.7721` (`mean_len = 4.569`), `1,953 MiB` min free VRAM (0 VRAM leak), `14.19 MiB` GTT delta, peak junction `82 °C`.
- **Live Promoted Smoke Test (`daily_hermes_default.env`):** `build 12857 (c8989a86c)`, `49/49` + `4/4` GPU residency, **`22.487 s`**, **`4,205 J`**, `19/19` tools, `TASK_COMPLETE=True`, `draft_mean_len = 4.308`, `1,964 MiB` free VRAM, exact idle return (`57.14 MiB` VRAM, `14.79 MiB` GTT, `:8091` closed).

---

## 4. Ruled-Out / No-Go Directions (Phase 6A–6C)

- **Phase 6A-1 (Quantized DSpark Drafter Sweep `Q5_K_M` / `Q4_K_M` / `Q4_0` vs `Q8_0`):** All three failed the `>= +1.0%` Hermes wall keep gate (`Q5_K_M` `-3.94%` wall, `Q4_K_M` `-0.17%` wall / `+6.19%` short decode / `+170 MiB` free VRAM, `Q4_0` `-2.93%` wall); kept verified `dspark-Inkling-2-Mini-Q8_0.gguf`.
- **Phase 6B-1 (`FA MMA (128,128,64)` `occ=2` 0-spill variants):** Both regressed `llama-bench pp1024 @ d8192 / d65536` vs V5 (`1960 / 1089 tok/s`): Variant A (`Q_in_reg=false`) dropped `-8.1% / -17.2%` (`1802 / 902`), Variant B (`nbatch_fa=32`) dropped `-1.7% / -3.2%` (`1927 / 1055`). Stock RDNA 4 `FA MMA (128,128,64)` remains the unimodal optimum.
- **Phase 6C-2 (Separate `IQ2_XS=4` and `IQ2_S=4` Crossover Re-Test on 0-spill `MMQ<J=16>`):** Even after fixing `IQ2_XS J=16` to `0 B` spill, lowering either crossover to `4` still regressed real sparse Hermes routing (`IQ2_XS=4` alone: `-3.62%` wall / `-9.98%` decode sum; `IQ2_S=4` alone: `-1.45%` wall / `-3.57%` decode sum); kept `IQ2_S=6 / IQ2_XS=5`.
- **Phase 6C-3 (Optional `mmq-few.cu` `IQ3_S` WMMA):** Skipped as optional high-risk track after Phases 6A–6C-2 cleanly hit the V6 target (`22.54 s` daily / `22.42 s` desktop).
