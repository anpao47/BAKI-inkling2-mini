# V6 (`v6_vec4_mmvq_gfx1201`) Source & Build Provenance

- **Release ID:** `v6_vec4_mmvq_gfx1201`
- **Date:** 2026-12-03
- **Git Commit:** `c8989a86c01e94eca33fadbf235abea2c5f95c82`
- **Git Tree:** `a5d08369e674a0a33d5af98aa9766bcc27992f95`
- **Base Commit (V5):** `ce524843e84d4518491a6bd438092ad7121c2da3` (Tree `de8e8b5d97b1c1ae583be1c62e4bd223ba3568ad`)
- **Upstream Audit Head:** `origin/master` at `59b716523` (9 new commits since `d4adfb478`; none touched Inkling 2 / RDNA 4 / `ggml-cuda` kernels)
- **Build Host:** `neon-bonsai-lab` (`-j3` max)
- **Toolchain:** Pinned TheRock ROCm `10.3.0a20261126` (`gfx1201`), CMake `4.5.1`, `GGML_CUDA_FA_ALL_QUANTS=ON`

## Changes Relative to V5 (`ce524843e`)

1. **Phase 6B-2 — `float4` Prefill Vectorization (`b64a0165f`, `v6_phase6b2_prefill_vec4.patch`):**
   - `ggml/src/ggml-cuda/cpy.cu`: Added `cpy_f32_strided1_to_cont_vec4` (zero-division coalesced `float4` store for Inkling 2's `ne00=1` strided gathers in `messages`/`mixed` views) and `cpy_f32_vec4` (`fast_div_modulo` + `float4` for 16-byte-aligned 3D/4D `F32 -> F32` copies). Cut `cpy_scalar<float, float>` GPU time by **-30.6%** (`47.12 -> 32.71 ms`).
   - `ggml/src/ggml-cuda/binbcast.cu`: Added `k_bin_bcast_f32_vec4` (flat 1D and ND `float4` fast paths for `n_fuse <= 1`, supporting both matching `ne0` and `cne1[0] == 1` x-broadcast). Cut `k_bin_bcast<op_add>` by **-30.5%** (`32.57 -> 22.63 ms`), `k_bin_bcast<op_mul>` by **-35.7%** (`19.15 -> 12.31 ms`), and flat `op_sub` by **-44%**.
   - `ggml/src/ggml-cuda/inkling2.cu`: Added `situ_f32_vec4` (`float4`, `192`-thread block sizing, bit-exact `__fmul_rn` ordering). Cut `situ_f32` by **-7.4%** (`27.37 -> 25.34 ms`).
   - `ggml/src/ggml-cuda/moe-weighted-reduction.cu`: Added `moe_weighted_reduction_f32_vec4` (`float4`, `192`-thread block sizing, bit-exact ordering). Cut `moe_weighted_reduction_f32` by **-3.2%** (`20.62 -> 19.96 ms`).
   - Verified 100% pass on `test-backend-ops` (`CPY`, `ADD`, `SUB`, `MUL`, `DIV`) on `ROCm0`.
2. **Phase 6C-2 — RDNA 4 `MMQ` & `MMVQ` Tuning + Safety (`c8989a86c`, `v6_phase6c2_rdna4_mmvq_mmq.patch`):**
   - `ggml/src/ggml-cuda/mmq-vec-dot.cuh`: Extended `#pragma unroll 2` to `IQ2_XS J=16` (`256 VGPR / 16 B spill` -> **`152–155 VGPR / 0 B spill`** verified in unbundled `gfx1201` ELF notes).
   - `ggml/src/ggml-cuda/mmvq.cu`:
     - Clamped `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2` (and per-type `IQ2_S` / `IQ2_XS` overrides) to the compile-time ceiling `get_mmvq_mmid_max_batch_rdna4(type)` (`6`/`5`) so out-of-range overrides can never fault.
     - Enabled `calc_rows_per_block = 2` for `MMVQ_PARAMETERS_RDNA4` when `ncols_dst = 2..8` (`-0.26%` wall, `-0.51%` decode sum, `-0.56%` energy).
     - Enabled `rows_per_block = 4` default for `mul_mat_vec_q_moe` on RDNA 4 (`GGML_CUDA_CC_IS_RDNA4(cc) && !has_fusion && nrows_x % 4 == 0`; `49/119/120` VGPRs with `0 B` spill for `IQ4_NL/IQ2_S/IQ2_XS`; `-0.44%` wall, `-0.88%` decode sum, `-1.93%` energy, `+0.72%` short decode).
   - Verified 100% pass on `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID`) on `ROCm0`.
3. **Phase 6A — Qualified KV Operating Profiles:**
   - **Daily 96K (`v6_profile_96k_b2048_ub1024_default.env`):** Asymmetric `K=q8_0, V=q4_0` (target & DSpark draft) — qualified with **12/12** coding+admin (`87.46` vs `85.28 tok/s`), **3/3** 87.5K needles (`1,409–1,424 tok/s`), **3/3** cancel recovery, **190/190** 10-cycle soak, `+473 MiB` free VRAM (`1,964 MiB`), and `+17.8%` 95K decode.
   - **Desktop 64K (`v6_profile_64k_b2048_ub1024_desktop.env` & `run-model`):** `K=f16, V=f16` (target & draft) — `-4.93%` Hermes wall (`23.58 -> 22.42 s`), `-10.17%` decode sum, `-5.41%` energy, `+3.60%` short decode, `1,561 MiB` free VRAM.
   - **128K Profiles (`v6_profile_128k_b2048_ub512_q8q8.env`, `v6_profile_128k_b2048_ub1024_q8q4.env`):** Re-verified **6/6** exact 120,074-token multi-depth needles (`1,036 MiB` and `1,065 MiB` free VRAM, `+2.0%` faster prefill vs V5).
