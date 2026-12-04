# V8 Source and Build Provenance (`v8_native_qkv_fa_gfx1201`)

- **Release ID:** `v8_native_qkv_fa_gfx1201`
- **Promoted Date:** 2026-12-04
- **Base V7 Commit:** `cedc509c56a1e6efe8440f1c66efef5c8fa61525` (tree `aa099e0d2da2e7a42203c23d127ccf12f165fb8c`)
- **V8 Commit:** `3af2dd7afdc9bd5be4909e54a30a0ea638b967f3`
- **V8 Tree:** `f89aa94c84fc770e7d190dabf01c0a5924c865b6`
- **Upstream Audit Head:** `d293b7dad` (9 upstream commits since `59b716523` audited; batched CUDA `concat` `c59af87cb` regressed Inkling 2 prefill `-0.77%` on `gfx1201` and was rejected)
- **Build Host:** `neon-bonsai-lab` (`-j3` max, TheRock ROCm `10.3.0a20261126`, `AMDGPU_TARGETS=gfx1201`, `CMAKE_BUILD_TYPE=Release`)
- **Target Host / GPU:** BAKI, AMD Radeon RX 9070 (`gfx1201`, 16,304 MiB VRAM)

## Included V8 Commit (on top of immutable V7)

1. `3af2dd7af` — **Phase 8C (Native On-the-Fly `Q8_0`/`Q4_0` & `Q8_0`/`Q8_0` RDNA 4 WMMA FlashAttention Decode):** Specializes `flash_attn_load_tile_impl` in `ggml/src/ggml-cuda/fattn-common.cuh` with bit-exact `block_q8_0 -> half2` (16 threads/row, 2-byte aligned `char2`, exact `__hmul2`) and `block_q4_0 -> half2` (8 threads/row, 2-byte aligned `uchar2`, exact `d * nib + dm`) LDS tile loaders, adds block-scaled KV addressing in `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, instantiates `D=128` `(Q8_0, Q4_0)` and `(Q8_0, Q8_0)` across `ncols2 in {1,2,4,8}`, and dispatches natively on RDNA 4 (`gfx1201`) for decode & speculative verify (`Q->ne[1] <= 8`) with full Inkling 2 `indexed_bias` and V7 `query_sinks` support (`GGML_CUDA_FA_NATIVE_QKV_DISABLE=1` restores F16-dequant path). Eliminates `dequantize_block_q8_0` (`2.363 ms/pass`) and `dequantize_block_q4_0` (`2.299 ms/pass`) at `d=65536`, cutting global FlashAttention pass time from `10.321 ms` to `3.869 ms` (**2.67x faster**).

## Qualification Summary

- **test-backend-ops (ROCm0):** 100% PASS across all 9 touched ops: `CONCAT` (253/253), `CPY`, `ADD`, `SUB`, `MUL`, `DIV`, `FLASH_ATTN_EXT` (4425/4425), `MUL_MAT` (2815/2815), `MUL_MAT_ID` (1097/1097).
- **96K Daily ABBA (--suite full, V7 vs V8):** `hermes_wall_s` `22.001 s -> 21.808 s` (**-0.88%**), `hermes_ms_per_tok` `19.715 -> 19.540` (**-0.89%**), `hermes_decode_sum_ms` `7,416.2 -> 7,241.3 ms` (**-2.36%**), `hermes_energy_j` `4,125.3 -> 4,078.4 J` (**-1.14%**), `near_full_96k_tg` **`53.625 -> 66.645 tok/s` (+24.28%)**, `near_full_96k_pp` `1,289.46 -> 1,289.81 tok/s` (+0.03%), `warm_append` **-0.26%**, 100% bit-exact (`1116` tokens, `4.25` draft_len, `19/19` tools, identical `nf96k` output SHA-256), `1,962.03 MiB` min free VRAM, `14.19 MiB` GTT delta.
- **64K Desktop ABBA (--suite fast, f16/f16, V7 vs V8):** `hermes_wall_s` `21.830 s -> 21.833 s` (-0.01%), `hermes_energy_j` `4,050.7 -> 4,029.0 J` (+0.53%), `cold_8k_pp` +0.12%, `cold_16k_pp` +0.17%, bit-exact `1130` tokens / `4.285` draft_len, `1,559.5 MiB` free VRAM.
- **Quality Gate:** 12/12 PASS (6/6 coding, 6/6 admin), bit-exact `5,981/9,638` (`0.62056`, mean_len `4.009`) draft acceptance, `total_wall_sec` `95.321 -> 95.283 s`, `1,945.82 MiB` min free VRAM, peak junction 82 C.
- **10-Cycle Soak Gate:** 3/3 87.5K needles PASS (`1,446.2-1,465.1 tok/s`), 3/3 cancellations PASS (`RECOVERED_1..3`), 10/10 cycles complete, 190/190 tools valid, bit-exact `9,761/12,642` (`0.77211`) draft acceptance, soak median wall **`22.731 s`** (`-2.88%` vs V7 `23.405 s`), mean energy **`4,236.9 J`** (`-2.74%` vs V7 `4,356.4 J`), 0 VRAM leak (`1,951.02 MiB` min free VRAM, `14.19 MiB` GTT delta, peak junction 84 C).
- **128K 120K-Needle Gate:** 6/6 PASS (`120,074` tokens, `49/49` + `4/4` GPU residency): `128k_ub512_q8q8` 3/3 (`tg` **`55.17-59.30 tok/s`**, **+30.1%** vs V7 `42.4-45.7`, `1,034.41 MiB` min free VRAM, peak 85 C); `128k_ub1024_q8q4` 3/3 (`tg` **`59.70-63.76 tok/s`**, **+29.4%** vs V7 `45.8-49.5`, `1,063.27 MiB` min free VRAM, peak 86 C).
