# V7 Source and Build Provenance (`v7_loopctrl_sinkfa_gfx1201`)

- **Release ID:** `v7_loopctrl_sinkfa_gfx1201`
- **Promoted Date:** 2026-12-04
- **Base V6 Commit:** `c8989a86c01e94eca33fadbf235abea2c5f95c82` (tree `a5d08369e674a0a33d5af98aa9766bcc27992f95`)
- **V7 Commit:** `cedc509c56a1e6efe8440f1c66efef5c8fa61525`
- **V7 Tree:** `aa099e0d2da2e7a42203c23d127ccf12f165fb8c`
- **Upstream Audit Head:** `59b716523f1ba73be12a9f0f51eb4c072b7fa523` (0 new upstream commits)
- **Build Host:** `neon-bonsai-lab` (`-j3` max, TheRock ROCm `10.3.0a20261126`, `AMDGPU_TARGETS=gfx1201`, `CMAKE_BUILD_TYPE=Release`)
- **Target Host / GPU:** BAKI, AMD Radeon RX 9070 (`gfx1201`, 16,304 MiB VRAM)

## Included V7 Commits (on top of immutable V6)

1. `76518f9ab` — **Phase 7C-1 (`loop_ctrl` apply fusions):** Fuses prefill `TANH -> MUL -> SUB` (`loop_ctrl_forget_f32_vec4`, 19 VGPR, 0 B spill) and `TANH -> MUL -> ADD` (`loop_ctrl_gain_f32_vec4`, 23 VGPR, 0 B spill) in `ggml/src/ggml-cuda/{inkling2.cuh,inkling2.cu,fusion.cu}` with HIP `asm volatile("" : "+v"(p));` preventing FMA contraction for 100% bit-exactness.
2. `cedc509c5` — **Phase 7C-2 (Indexed-Bias FlashAttention Sink Fold):** Folds `table - sinks` (`k_bin_bcast<op_sub>`) directly into the indexed-bias FlashAttention load in `ggml/src/ggml-cuda/{fattn.cuh,fattn-common.cuh,fattn.cu,fattn-mma-f16.cuh,fusion.cu}` via hoisted per-query `query_sink_t` subtraction on load (100% bit-exact; eliminates 140/192 broadcast subtract passes where output does not alias `table_raw`).

## Qualification Summary

- **test-backend-ops (ROCm0):** 100% PASS across `CPY`, `ADD`, `SUB`, `MUL`, `DIV`, `FLASH_ATTN_EXT` (4425/4425), `MUL_MAT` (2815/2815), `MUL_MAT_ID` (1097/1097).
- **96K Daily ABBA (--suite full, V6 vs V7):** `hermes_wall_s` `22.465 s -> 21.993 s` (**+2.10%**), `hermes_ttft_sum_ms` **+2.93%**, `hermes_energy_j` `4,226.4 -> 4,071.8 J` (**+3.66%**), `cold_8k_pp` **+4.18%**, `cold_16k_pp` **+3.79%**, `warm_append` **+1.92%**, `near_full_96k_pp` **+2.52%**, `near_full_96k_tg` **+0.53%**, bit-exact `1116` tokens / `4.25` draft_len, `1,962.35 MiB` min free VRAM, `14.19 MiB` GTT delta.
- **64K Desktop ABBA (--suite fast, V6 vs V7):** `hermes_wall_s` `22.306 s -> 21.810 s` (**+2.22%**), `hermes_energy_j` **+2.54%**, `cold_8k_pp` **+5.02%**, `cold_16k_pp` **+4.77%**, bit-exact `1130` tokens.
- **Quality Gate:** 12/12 PASS (6/6 coding, 6/6 admin), bit-exact `5,981/9,638` draft acceptance, faster on 12/12 tasks.
- **10-Cycle Soak Gate:** 3/3 87.5K needles PASS (`1,414-1,429 tok/s`), 3/3 cancellations PASS, 10/10 cycles complete, 190/190 tools valid, 0 VRAM leak (`1,952.64 MiB` min free VRAM, peak junction 82 C).
- **128K 120K-Needle Gate:** 6/6 PASS (`128k_ub512_q8q8`: 3/3, `1,034.75 MiB` min free VRAM; `128k_ub1024_q8q4`: 3/3, `1,063.56 MiB` min free VRAM).
