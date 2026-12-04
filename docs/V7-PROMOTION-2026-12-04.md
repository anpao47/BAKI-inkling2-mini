# V7 Promotion Report (`v7_loopctrl_sinkfa_gfx1201`) — 2026-12-04

**Status:** Promoted Daily Hermes Reference on BAKI (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, ROCm `10.3.0a20261126`).  
**Commit:** `cedc509c56a1e6efe8440f1c66efef5c8fa61525` (Tree: `aa099e0d2da2e7a42203c23d127ccf12f165fb8c`), built in `neon-bonsai-lab` (`-j3`) directly on top of immutable V6 (`c8989a86c01e94eca33fadbf235abea2c5f95c82`).  
**Preserved Frozen Releases:** V1, V2 (`ec3dac264`), V3 (`6117d0628`), V4 (`4cb56b200`), V5 (`ce524843e`), and V6 (`c8989a86c`) remain untouched on disk with instant rollback scripts (`rollback_daily_to_v6.sh`, `rollback_daily_to_v5.sh`, `rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`).

---

## 1. What Changed from V6 → V7

1. **Phase 7C-1 (Bit-Exact Prefill `loop_ctrl` Apply Fusions, commit `76518f9ab`):**
   - Files: `ggml/src/ggml-cuda/{inkling2.cuh,inkling2.cu,fusion.cu}` (zero edits to `src/models/inkling2.cpp`; gated by `GGML_CUDA_INKLING2_FUSE_DISABLE=1`).
   - Added `loop_ctrl_forget_f32_vec4` (fuses `TANH -> MUL -> SUB`: `cur - tanh(f_raw) * cur`, 19 VGPR, `0 B` spill) and `loop_ctrl_gain_f32_vec4` (fuses `TANH -> MUL -> ADD`: `mid + tanh(g_raw) * msg`, 23 VGPR, `0 B` spill) directly in `fusion.cu`.
   - Uses `asm volatile("" : "+v"(p));` under `#if defined(__HIP_DEVICE_COMPILE__)` to prevent `amdclang++` from contracting `v_mul_f32` + `v_sub_f32`/`v_add_f32` into `v_fma_f32` (verified in `gfx1201` disassembly), guaranteeing 100% bit-exact FP32 parity with unfused V6 (`BIT_EXACT_GREEDY_PASS` and `BIT_EXACT_SAMPLED_PASS`).
   - Fusing the two adjacent 3-op halves (`16.84 ms` across 4 passes) beat a single combined 6-op kernel (`25.10 ms`) because `f_raw` and `g_raw` stay L2-hot immediately after their `MUL_MAT` projections, and keeping `inkling2.cpp` untouched preserved zero `sched_graph_realloc` overhead.
   - Standalone counterbalanced `ABBA --suite full` vs V6 (`c8989a86c`): `hermes_wall_s` `22.426 -> 22.334 s` (**-0.41%**), `hermes_ttft_sum_ms` **-0.69%**, `hermes_energy_j` **-0.28%**, `cold_8k_pp` **+1.04%**, `cold_16k_pp` **+1.01%**, `warm_append` **-0.55%**, `near_full_96k_pp` **+0.92%**, bit-exact `1116` tokens / `4.25` draft_len, `0 MiB` VRAM delta.

2. **Phase 7C-2 (Bit-Exact Indexed-Bias FlashAttention Sink Fold, commit `cedc509c5`):**
   - Files: `ggml/src/ggml-cuda/{fattn.cuh,fattn-common.cuh,fattn.cu,fattn-mma-f16.cuh,fusion.cu}` (zero edits to `common.cuh` or `src/models/inkling2.cpp`; gated by `GGML_CUDA_FATTN_SINK_FUSE_DISABLE=1` and `GGML_CUDA_INKLING2_FUSE_DISABLE=1`).
   - Folds the `table - sinks` broadcast subtraction (`k_bin_bcast<op_sub>`, `48.70 ms` and `202 MB` VRAM traffic per prefill pass) directly into indexed-bias FlashAttention lookup by hoisting per-query `query_sink_t` and subtracting it from `table_row_t[bin]` on load (plus `fattn_indexed_bias::add` for `fattn-tile`/`fattn-vec`), passed cleanly via a thread-local RAII override in `ggml_cuda_flash_attn_ext_fused_sinks`.
   - Eliminates `140/192` (`35/48` layers) safely where `fa` output does not alias `table_raw` or `sinks_3d`.
   - Verified `test-backend-ops -o FLASH_ATTN_EXT` **4425/4425 PASS** and `BIT_EXACT_7C2_SAMPLED_PASS`.
   - Standalone counterbalanced `ABBA --suite full` vs 7C-1 (`76518f9ab`): `hermes_wall_s` `22.286 -> 21.974 s` (**-1.40%**, breaking `< 22 s`), `hermes_ttft_sum_ms` **-1.91%**, `hermes_decode_sum_ms` **-0.38%**, `hermes_energy_j` `4,146.9 -> 4,073.8 J` (**-1.76%**), `cold_8k_pp` **+2.53%**, `cold_16k_pp` **+2.45%**, `warm_append` **-1.20%**, `short_decode` **+0.37%**, `near_full_96k_pp` **+1.19%**, `near_full_96k_tg` **+0.33%**, bit-exact `1116` tokens / `4.25` draft_len.

---

## 2. Counterbalanced `ABBA` Results (V7 vs Immutable V6)

### A. Primary 96K Daily Hermes (`--suite full`, verified `c8989a86c` vs `cedc509c5`, `K=q8_0, V=q4_0`)

| Metric | Frozen V3 (`b512/ub256`) | Promoted V5 (`q8_0/q8_0`) | Immutable V6 (`q8_0/q4_0`) | Promoted V7 Daily (`q8_0/q4_0`) | V7 vs V6 | V7 vs V3 |
|---|---:|---:|---:|---:|---:|---:|
| **Hermes 20-turn wall** | `30.69 s` | `23.55 s` | `22.465 s` | **`21.993 s`** *(live smoke: `21.911 s`)* | **-2.10%** | **-28.3%** |
| **Hermes ms/tok** | — | `20.54 ms` | `20.135 ms` | **`19.705 ms`** | **-2.14%** | — |
| **Hermes TTFT sum** | — | `15,515 ms` | `15,008.6 ms` | **`14,568.1 ms`** | **-2.93%** | — |
| **Hermes decode sum** | — | `8,035 ms` | `7,454.4 ms` | **`7,422.3 ms`** | **-0.43%** | — |
| **Hermes GPU energy** | `5,767 J` | `4,407 J` | `4,226.4 J` | **`4,071.8 J`** *(live smoke: `4,068.2 J`)* | **-3.66%** | **-29.4%** |
| **Cold 8K prefill** | `1,335 tok/s` | `2,001 tok/s` | `2,055.7 tok/s` | **`2,141.7 tok/s`** | **+4.18%** | **+60.4%** |
| **Cold 16K prefill** | `1,325 tok/s` | `1,935 tok/s` | `1,989.5 tok/s` | **`2,064.9 tok/s`** | **+3.79%** | **+55.8%** |
| **Warm append +512** | `673 ms` | `479.6 ms` | `460.6 ms` | **`451.7 ms`** | **-1.92%** | **-32.9%** |
| **Short decode 256** | — | `66.74 tok/s` | `65.27 tok/s` | **`65.53 tok/s`** | **+0.40%** | — |
| **Near-full 95K prefill** | `1,027 tok/s` | `1,240.0 tok/s` | `1,259.7 tok/s` | **`1,291.5 tok/s`** | **+2.52%** | **+25.8%** |
| **Near-full 95K decode** | — | `45.32 tok/s` | `53.49 tok/s` | **`53.78 tok/s`** | **+0.53%** | — |
| **Tokens / Tools / Draft len** | — | `1147` / `19/19` | `1116` / `19/19` / `4.25` | **`1116` / `19/19` / `4.25`** | **Bit-exact** | — |
| **Min free VRAM** | `~1,890 MiB` | `1,491 MiB` | `1,963.7 MiB` | **`1,962.4 MiB`** | `-1.3 MiB` | `>= 1,000 MiB` OK |
| **Attributable GTT delta** | `14.2 MiB` | `14.19 MiB` | `14.19 MiB` | **`14.19 MiB`** | `0.00 MiB` | `<= 128 MiB` OK |

### B. Desktop 64K Profile (`--suite fast`, verified `c8989a86c` vs `cedc509c5`, `f16/f16` KV)

- **Hermes 20-turn wall:** `22.306 -> 21.810 s` (**-2.22%**, bit-exact `1130` tokens / `4.285` draft_len)
- **Hermes TTFT sum:** `15,116.3 -> 14,656.8 ms` (**-3.04%**), **decode sum:** `7,187.0 -> 7,149.9 ms` (**-0.52%**)
- **Hermes GPU energy:** `4,152.5 -> 4,046.9 J` (**-2.54%**)
- **Cold 8K / 16K prefill:** **+5.02%** (`2,073.6 -> 2,177.6 tok/s`) / **+4.77%** (`2,016.3 -> 2,112.5 tok/s`)
- **Warm append +512:** **-2.54%** (`470.3 -> 458.4 ms`), **Short decode 256:** **+0.71%** (`69.30 -> 69.79 tok/s`)
- **Min free VRAM:** **`1,559.5 MiB`** (`>= 1,000 MiB` gate), `GTT delta = 14.19 MiB`

---

## 3. Correctness, Quality, Long-Context, & Soak Verification

- **`test-backend-ops` (`ROCm0`):** 100% PASS across all 8 touched ops: `CPY`, `ADD`, `SUB`, `MUL`, `DIV`, `FLASH_ATTN_EXT` (`4425/4425`), `MUL_MAT` (`2815/2815`), `MUL_MAT_ID` (`1097/1097`).
- **12-Task Executable Coding & Admin Suite:** **12/12 (100%: 6/6 coding, 6/6 admin)**, bit-exact token counts on 12/12 tasks and bit-exact draft acceptance (`5,981 / 9,638 = 0.62056`), faster on **12/12 tasks** (`96.041 -> 95.150 s`, `19,681.9 -> 19,573.1 J`, `1,946.2 MiB` min free VRAM, peak junction `79 °C`).
- **87.5K Multi-Depth Needles (96K Daily):** **3/3 exact hits** (10% `QUARTZ-4819` at `1,429.0 tok/s`, 50% `COBALT-7392` at `1,414.5 tok/s`, 90% `AMBER-6104` at `1,413.8 tok/s`).
- **Mid-Stream Cancellation Recovery:** **3/3 (`RECOVERED_1..3`)**.
- **10-Cycle Continuous Hermes Soak:** **190/190** tool calls valid, **10/10** mock tests & `TASK_COMPLETE`, median `23.405 s`, mean energy `4,356.4 J`, `draft_acceptance_ratio = 0.7721` (`mean_len = 4.569`), **`1,952.64 MiB` min free VRAM (0 VRAM leak — cycles 6–10 flat at `14,351.15–14,351.36 MiB`)**, `14.19 MiB` GTT delta, peak junction `82 °C`.
- **120K Multi-Depth Needles (128K Profiles):** **6/6 exact hits** (`120,074` tokens, `COBALT-FALCON-7419` / `AMBER-QUARTZ-3826` / `VERDANT-ORBIT-9154`):
  - `v7_profile_128k_b2048_ub512_q8q8.env`: **3/3** at **`1,234.8–1,241.4 tok/s`** (`+1.8%` vs V6), `42.4–45.7 tok/s` decode, **`1,034.75 MiB`** min free VRAM, `14.19 MiB` GTT delta, peak junction `84 °C`.
  - `v7_profile_128k_b2048_ub1024_q8q4.env`: **3/3** at **`1,269.3–1,279.0 tok/s`** (`+2.0%` vs V6), `45.8–49.5 tok/s` decode, **`1,063.56 MiB`** min free VRAM, `14.18 MiB` GTT delta, peak junction `83 °C`.
- **Live Promoted Smoke Test (`daily_hermes_default.env` -> `v7_profile_96k_b2048_ub1024_default.env`):** `build 12859 (cedc509c5)`, `49/49` + `4/4` GPU residency, **`21.911 s`**, **`4,068.15 J`**, `19/19` tools, `TASK_COMPLETE=True`, `draft_mean_len = 4.308`, `1,963.1 MiB` free VRAM, `RUN_MODEL_VERIFY_EXACT_OK` verified on `/home/asens/.local/share/hermes-inference-ui/run-model` (V6 backed up to `run-model.v6.bak`).

---

## 4. Phase 7A, 7B, 7C-3, & 7D Findings (Audits & Ruled-Out / Archived Directions)

- **Phase 7A (Zero-Code `96K K=f16, V=q4_0`) — REJECTED:**
  - Counterbalanced `ABBA --suite full` vs V6 (`K=q8_0, V=q4_0`): `short_decode` improved `+3.83%` (`65.77 -> 68.29 tok/s`) and `near_full_96k_tg` `+2.44%` (`53.72 -> 55.03 tok/s`), but `hermes_wall_s` regressed **`-3.30%`** (`22.404 -> 23.144 s`, `toks` `1116 -> 1157`), `hermes_energy_j` regressed **`-3.19%`** (`4,167.7 -> 4,300.6 J`), and `min_free_vram` dropped `-576 MiB` (`1,963.6 -> 1,387.3 MiB`). Active daily KV remains `K=q8_0, V=q4_0`.
- **Phase 7B (Post-V6 `M=5` Decode `rocprofv3` Audit & Upstream Sync):**
  - `origin/master` stayed at `59b716523f1ba73be12a9f0f51eb4c072b7fa523` (`0` new commits).
  - Clean 4-pass `M=5` `rocpd` breakdown on V6 (`-p 5 -n 0 -d 8192` / `d=65536`):
    - At `d=8192` (`23.029 ms/pass`): `mul_mat_vec_q_moe` `5.863 ms` (`25.5%`: `IQ4_NL` 45, `IQ2_S` 7, `IQ2_XS` 6, `IQ1_S` 3, `Q2_0` 3), `MMQ<J=16>` MoE `4.351 ms` (`18.9%`: **100% MoE `ffn_gate_up_exps`** — `IQ3_XXS` `1.830 ms`/14, `IQ3_S` `1.299 ms`/10, `IQ2_XXS` `1.223 ms`/8; zero dense `IQ3_S`/`IQ3_XXS` dispatches), `mul_mat_q_few_wmma` dense `2.985 ms` (`13.0%`), Inkling 2 custom `2.323 ms` (`10.1%`), FA `1.301 ms` (`5.7%`).
    - At `d=65536` (`32.150 ms/pass`): `flash_attn_ext_f16` `5.659 ms` (`17.6%`), `dequantize_block_q8_0/q4_0` `4.662 ms` (`14.5%`), `mul_mat_vec_q_moe` `5.849 ms` (`18.2%`), `MMQ<J=16>` MoE `4.356 ms` (`13.6%`).
- **Phase 7D (`mmq-few.cu` RDNA 4 WMMA for `IQ3_S`/`IQ3_XXS`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` + Row-Split `MUL_MAT_ID`) — ARCHIVED / NOT PROMOTED:**
  - Implemented row-split (`constexpr bool ksplit = !has_ids`, `0 B` LDS, zero `nunits=9` warp imbalance) RDNA 4 WMMA `MUL_MAT_ID` in `ggml/src/ggml-cuda/{quantize.cuh,quantize.cu,mmq-few.cu}` (`104–128` VGPRs, **`0 B` spill** across all 5 types; `test-backend-ops` `2815/2815 MUL_MAT` + `1097/1097 MUL_MAT_ID` PASS; greedy parity PASS).
  - Delivered dramatic `M=5` kernel and per-token speedups: 5 MoE `gate_up` kernels **`-24.0%`** (`6.898 -> 5.243 ms/pass`: `IQ2_S` `-44.7%`, `IQ2_XS` `-40.4%`, `IQ3_S` `-14.3%`, `IQ3_XXS` `-12.8%`, `IQ2_XXS` `-11.9%`), total `M=5` kernel time **`-7.60%`** (`23.029 -> 21.280 ms/pass`), `llama-bench pp5 @ d8192` **`+5.52%`** (`168.05 -> 177.32 tok/s`), `hermes_ms_per_tok` **`+3.99%`** (`temp=0.6`) / **`+2.46%`** (`temp=0.0`), 18 matched-token Hermes turns **`+2.48%`** `srv_predicted_ms`, and `short_decode_256` **`+12.09%`** (`65.84 -> 73.80 tok/s`).
  - **Why not kept in promoted V7:** Changing accumulation order from `MMQ`/`MMVQ` to WMMA introduced a benign FP32 rounding-order difference that shifted `temp=0.6` Turn 10/19 prose lengths (`1116 -> 1216` tokens, `+8.96%` tokens) and `near_full_96k` draft acceptance (`2.80 -> 2.54`), causing headline `ABBA --suite full` regressions (`hermes_wall_s` `-4.61%` at `22.94 s`, `hermes_energy_j` `-6.95%` at `4,337 J`, `near_full_96k_tg` `-9.59%` at `48.63 tok/s`). Per the strict zero-regression keep gate, the patch is archived cleanly at `notes/v7_experimental_phase7d_wmma_moe.patch` for future multi-seed / upstream evaluation.
- **Bonus Phase 7C-3 (`src/models/inkling2.cpp` `mix()` Uniform Topology at `n_tokens == 1`) — ARCHIVED / NOT PROMOTED:**
  - Discovered that `n_tokens == 1 ? query : ggml_repeat(...)` in `src/models/inkling2.cpp` drops 120 nodes whenever a single `tg=1` step runs, evicting the startup `1,283 MiB` `sched_reserve` buffer and triggering `64 + 161` subsequent `sched_graph_realloc` CPU stalls. Making `mix()` uniform eliminated all `225` reallocs and boosted `near_full_96k_pp` **`+10.07%`** (`1,297 -> 1,428 tok/s`, `-6.6 s`), but altered `galloc` buffer-reuse offsets for upstream `depth_mix` fusion (`toks` `1116 -> 1167`, `96K TG` `53.83 -> 45.44 tok/s`). Archived at `notes/v7_experimental_phase7c3_uniform_mix.patch` for future upstream `llama.cpp` scheduler/allocator follow-up.
