# V11 Source & Build Provenance (`v11_q8cache_fusions_shortconv_gfx1201`)

- **Release ID:** `v11_q8cache_fusions_shortconv_gfx1201`
- **Promoted Date:** `2026-12-04`
- **Base Immutable V10 Commit:** `3f7f38f4827f1bd6bb7f1e82803c917f2c0ca052` (Build `12868`)
- **Final V11 Commit:** `b5fc20d6f87ca8771a6a636a1ebc00d62d16dc95` (Build `12874`)
- **Git Tree SHA:** `f6aee6c7be6c185c2202cee682f2ef33561f36bc`
- **Build Host:** `neon-bonsai-lab` (Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc`, CMake `4.5.1`)
- **Transfer Bundle SHA-256 (`v11_b5fc20d6f_final.tar.gz`):** `c05616fa0df7bb2c02643af12056499d8cff5366e982a6805d66021c88fc603d`

## Commit Stack (`3f7f38f48..b5fc20d6f`, 6 commits, 10 files, +1505 / -49)

1. `176a0293a` — `v11(11a1)`: Intra-pass `Q8_1` activation quantization cache for MMQ-few/MMVQ/MMQ (`0 B` spill, bit-exact, `GGML_CUDA_Q8_CACHE_DISABLE=1`).
2. `b44e9583e` — `v11(11a2)`: Fused `RMS_NORM + MUL + Q8_1` quantization into intra-pass `Q8_1` cache (`BS=1024`, `0 B` spill, bit-exact, `-169` dispatches/step vs V10, `GGML_CUDA_RMS_Q8_FUSE_DISABLE=1`).
3. `762383ffb` — `v11(11b1)`: Single-launch fused `loop_ctrl_down + up` kernel (`112` blocks across 56 CUs, `block_size=192`, `0 B` spill, `-96` dispatches/step, `GGML_CUDA_LOOP_CTRL_FUSE_DISABLE=1`).
4. `b6a3e463d` — `v11(11b2)`: Fused `l2_clip + FWHT<128>` (Q/K) and `rms_norm<128> + FWHT<64>` (V) (`14–21` VGPRs, `0 B` spill, `-144` dispatches/step, `GGML_CUDA_FWHT_FUSE_DISABLE=1`).
5. `b0734ebcb` — `v11(11b1+11b2)`: Strict sequential FMA in `l2_clip_fwht128_f32` (`0.00000000` bit-exact) + device-coherent atomic `gate[]` visibility in `loop_ctrl_fused_f32` (`kld_vs_cpu = 0.004034`, `8/8` top-1).
6. `b5fc20d6f` — `v11(11c2)`: Enable bit-exact `short_conv_f32` in `Ts > 8` prefill via `27.6 KB` pool `past` staging (`short_conv_copy_past_f32`, `8` VGPRs, `0 B` spill), `cur` staging for `Ts > 64`, `run=16` token-run tiling, and `strict_dyn=(run < Ts)` HIP no-FMA dynamic-tap matching (`-753` dispatches/pass in `pp1024`, `-25.0 ms/pass` wall, `0.00000000` bit-exact vs `b0734ebcb`, `GGML_CUDA_SHORT_CONV_PREFILL_DISABLE=1`).

## Empirically Evaluated & Reverted V11 Experiments

- **Phase 11A-3 (`2d1560de6`, REVERTED):** SWA Ring `ncols2=2` regressed real-text `ms/verify_step` (`+0.13..+0.52 ms`) and `tg` (`-5.6%..-12.3%`) due to Inkling 2 Mini's odd `gqa_ratio = 3`.
- **Phase 11B-3 (`86bdd41c8`, REVERTED):** `short_conv_moe_f32` (`18` blocks, scalar loads) + `unary_sigmoid_mul_q8_1_f32` (`8` blocks) were bit-exact (`0.00000000`) but regressed ABBA (`-0.40%..-0.53%`) due to low CU occupancy vs 56 CUs.
- **Phase 11C-1 (REVERTED):** Fused merged `ffn_gate_up_exps` + `SiTU` in `mul_mat_vec_q_moe` & RDNA 4 `mul_mat_q` (`R=4`, `0 B` spill, `0.00000000` bit-exact) was empirically net-negative on `pp5` (`RPB=4 -> 2` cost `+0.45 ms` to save `-0.08 ms`) and flat on `pp1024` (`2749.7` vs `2751.1 tok/s`).
- **Phase 11C-3 (SWEPT, KEPT `n_max=4`):** DSpark `SPEC_DRAFT_N_MAX ∈ {4, 5, 6}` confirmed `n_max=4` decisively optimal (`d8k_tg=90.47`, `warm_wall=17.347s`, `2.79 J/tok` vs `n_max=5`: `86.11`, `18.290s`, `2.99 J/tok`; `n_max=6`: `72.47`, `19.104s`, `3.33 J/tok`).
