# V5 (`v5_t3_loopctrl_gfx1201`) Source & Build Provenance

- **Release ID:** `v5_t3_loopctrl_gfx1201`
- **Date:** 2026-12-03
- **Git Commit:** `ce524843e84d4518491a6bd438092ad7121c2da3`
- **Git Tree:** `de8e8b5d97b1c1ae583be1c62e4bd223ba3568ad`
- **Base Commit (V4):** `4cb56b2006739b2844fc28da1d2edd73d28c2352` (itself 2 files atop frozen V3 `6117d0628`)
- **Build Host:** `neon-bonsai-lab` (GYLF Multipass VM, `-j3`)
- **Toolchain:** Pinned TheRock ROCm `10.3.0a20261126` (`gfx1201`), CMake `4.5.1`, `GGML_CUDA_FA_ALL_QUANTS=ON`

## Changes Relative to V4 (`4cb56b200`)

1. **10 Upstream Inkling 2 / RDNA 4 / HIP / Server Cherry-Picks (`c6f0bc7e9`):**
   - `#33504` (`111f42974`): Fixes alias/overlap check so Inkling 2 `SHORT_CONV` fusion now matches in decode & speculative verification (`Ts <= 8`).
   - `#33507` (`994cc45e3`): Vectorizes Inkling 2 `depth_mix_f32` with `float4` and `192` threads/block tuned for `n=2304`.
   - `#33389` (`ff37ac728`): Flat 1D kernel for small-`ne0` non-contiguous `CONCAT`.
   - `#33187` (`019951ec4`): One thread per row for `soft_max` and `sum_rows` on short rows.
   - `#32520` (`5b1ba66b5`) & `#33427` (`386e41466`): `kv_rows` in vec FlashAttention and optimized f16 conversion.
   - `#33373` (`a14280f11`): Skip redundant token re-verification on checkpoint replay at temp 0.
   - `#33227` (`84250b88e`), `#33140` (`765002119`), `#33322` (`6fd26a7ea`): HIP VMM `CU_CHECK` macro, `k_get_rows` grid-stride, and strided unary dst stride fixes.
2. **Custom RDNA 4 Kernel Optimization (`ce524843e`, `v5_custom_loop_ctrl.patch`):**
   - Rewrote `loop_ctrl_down_f32` (`block_size=192`, `float4`) and `loop_ctrl_up_f32` (`float2`) in `ggml/src/ggml-cuda/inkling2.cu` to process all `T <= 8` tokens in a single pass per weight row, eliminating `T×` redundant VRAM reads of `w_down`, `w_gain`, and `w_forget` (~1.13 GB/step -> ~0.23 GB/step at `M=5`).
3. **Operating Profile Tuning:**
   - Promoted daily 96K profile raises `BATCH_SIZE` from `1024` to `2048` (`UBATCH_SIZE=1024`, `q8_0/q8_0`, `D4`), proven `-1.87%` wall / `-2.54%` energy in counterbalanced `ABBA` at only 36 MiB VRAM cost (`1,492 MiB` free).
   - Added two qualified 128K profiles (`ub512 q8_0/q8_0` at `1,039 MiB` free VRAM and `ub1024 q8_0/q4_0` at `1,067 MiB` free VRAM, both 3/3 exact 120K needle recall).
