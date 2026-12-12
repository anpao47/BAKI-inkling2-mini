# V20 Source & Build Provenance (`710d26606`, Build `242`, `gfx1201`)

- **Date:** 2026-12-11
- **Candidate / Release ID:** `cand22_v20_wave4_fusions_gfx1201` / `v20_wave4_fusions_gfx1201`
- **Base Commit (Immutable V19):** `33f665bac4b74c317ab0f43b3f4b7c3c13069b8e` (Build `237`)
- **Promoted V20 Commit (`v20-opt`):** `710d266063b553a2fea179f54909605e5cadd0cd` (Build `242`)
- **Upstream Base:** `ggml-org/llama.cpp` `origin/master` (`ebbaef190`)
- **Build Host:** `inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, built strictly with `-j3`)
- **Target GPU:** BAKI `card1` — AMD Radeon RX 9070 (`gfx1201`, RDNA 4, `16,304 MiB` VRAM, Wave32)
- **ROCm / Compiler Toolchain:** `rocm-10.3.0a20261126` (`hipcc` / LLVM, GNU 13.3.0 host)
- **Binary Manifest:** `29/29` verified in `inkling2-baki-starter-kit/releases/v20_wave4_fusions_gfx1201/candidate_bin_SHA256SUMS` (`RUN_MODEL_VERIFY_EXACT_OK`)

## V20 Commit Stack (`33f665bac..710d26606`, 5 Commits)

1. `aa9d3eba6` (`0001-cuda-fuse-K-V-short_conv-into-parallel-warp-per-head.patch`):
   - Fuses SWA `K`/`V` `short_conv(K=4, S=1, Ts<=8)` into parallel warp-per-(head,token) FIR `qkv_conv_fwht_set_rows_f32` (`norm.cuh`, `norm.cu`, `fusion.cuh`, `fusion.cu`, `ggml-cuda.cu`).
   - Eliminates `-80` dispatches/pass (`40` SWA layers × 2); `12/12` kernels `max_VGPR=67`, `0 B` LDS, `0 B` spill.
2. `0be57d49b` (`0002-ggml-cuda-fuse-attn_sink_proj-BF16-matvec-into-mul_m.patch`):
   - Fuses all `48/48` `attn_sink_proj` BF16 matvecs into multi-role `mul_mat_k16_l2_clip_sinks_f32` (`inkling2.cuh`, `inkling2.cu`, `fusion.cu`), preserving exact `warp_reduce_sum<16>` + `asm volatile` barrier + `__fadd_rn` bit-exactness.
   - Eliminates `-48` dispatches/pass; `32/32` kernels `max_VGPR=90`, `640 B` LDS, `0 B` spill.
3. `c899de0d9` (`0003-ggml-cuda-fuse-topk_moe-128-sigmoid-into-quantize_mm.patch`):
   - Fuses `topk_moe_cuda<128, has_bias>` (sigmoid routing, `n_tokens <= 8`) into `quantize_topk_moe_mmq_few_wmma_id_q8_1` (`quantize.cuh`, `quantize.cu`, `mmq-few.cuh`, `mmq-few.cu`, `fusion.cu`).
   - Eliminates `-41..43` `topk_moe_cuda` dispatches/pass; `4/4` kernels `max_VGPR=44`, `1,552 B` LDS, `0 B` spill.
4. `9c8709912` (`0004-ggml-cuda-fuse-standalone-FWHT-64-128-quantized-SET_.patch`):
   - Fuses standalone `FWHT(64/128) -> [RESHAPE/VIEW*] -> SET_ROWS(Q4_0/Q8_0/F16)` (`fwht.cuh`, `fwht.cu`, `fusion.cu`) across the DSpark draft KV cache writes.
   - Eliminates `-52..54` dispatches per DSpark/verify cycle; `6/6` kernels `max_VGPR=21`, `0 B` LDS, `0 B` spill.
5. `710d26606` (`0005-ggml-cuda-extend-qkv_conv_fwht_set_rows_f32-to-full-.patch`):
   - Extends `qkv_conv_fwht_set_rows_f32` to support head-wise dynamic taps (`k_dyn`, `v_dyn`) under `q_has_f == true` with zero overhead on SWA layers (`norm.cu`, `fusion.cu`), maintaining `max_VGPR=67`, `0 B` spill.

## Diagnostic & Negative Experiments (Cleanly Reverted, Not Shipped)

- **Track 1A (HIP Graph Audit):** Confirmed `GGML_HIP_GRAPHS=ON` is ALREADY active and replaying at steady state (`68/71` target-verify passes = `CUDA Graph id 107`, `65/71` DSpark passes = `CUDA Graph id 73`; disabling drops speed `-12.1%`). The `~3.44 µs` inter-dispatch gap in `rocprofv3` is RDNA 4's hardware CP barrier floor per linear graph node — proving dispatch fusion is the primary lever.
- **Track 1B (`IQ4_NL` MoE Attempt `20b-1`):** In-kernel LDS expert-grouped bit-exact `mul_mat_vec_q_moe_grouped_iq4_nl` (`0 B` spill, `VGPR=82`, `0.00000000` KLD) regressed `-5.5%` (`rpb=4` vs `8` + 2 waves/SIMD). Reverted cleanly.
- **Track 1B (`IQ4_NL` MoE Attempt `20b-2`):** RDNA 4 `mul_mat_q_few_wmma<IQ4_NL>` with half-lane pruning (`VGPR 196 -> 155`, `0 B` spill) yielded only `+0.27%..+2.48%` per-pass (`-0.04%` at `d48k`) because it lost `situ_f32_vec4_q8_1_mmvq` fusion and added `+45` quantize dispatches while breaking bit-exact SHAs. Reverted cleanly.

## Gate Verification Summary

| Gate | Status | Key Metrics |
|---|---|---|
| Gate 1 (ELF Audit) | **PASS** | `54/54` new/modified kernels `0 B` private spill, `0` VGPR/SGPR spill |
| Gate 2 (Unit/Op Tests) | **PASS** | `test-chat` All tests passed; `test-backend-ops` (`ROCm0`) `3/3` PASS across all 10 ops |
| Gate 3 (ABBA vs V19) | **PASS** | `d8k +2.26%` (`138.78`), `d48k +2.38%` (`98.90`), `d88k +2.55%` (`81.58`), `warm16k +2.89%` (`91.82`), `diverse +4.33%` (`100.39 tok/s`, `-4.33%` J/tok), `0.00000000` KLD, bit-exact SHAs, `min_free 1,934.1 MiB` |
| Gate 4A (`phase3_qualify`) | **PASS** | `12/12` PASS (won 12/12 tasks), wall `62.801 -> 61.144 s` (`-2.64%`), energy `13,101.5 -> 12,800.6 J` (`-2.30%`), `min_free 1,936.2 MiB` |
| Gate 4B (10-Cycle Soak) | **PASS** | `3/3` 87.5K needles, `3/3` cancels, `10/10` soak (`190/190` tools), median `18.091 s`, `min_free 1,927.4 MiB`, `0` VRAM leak (`57.14 -> 57.14 MiB`) |
| Gate 5 (`128K` x2 + `64K`) | **PASS** | `6/6` 120K needles (`min_free 1,021.2 / 1,039.8 MiB`), `64K` desktop `19/19` tools (`wall 20.143 s`, `min_free 1,531.7 MiB`) |
| Gate 6 (Promotion & `rocprofv3`) | **PASS** | `ROLLBACK_ROUNDTRIP_OK`, `RUN_MODEL_VERIFY_EXACT_OK`, Stage B2/B3 `overall_pass=true` (`min_free 1,938.5 MiB`), live `rocprofv3` `d8k 1,483 -> 1,307` (`-176` dispatches, `-9.56%` gap, `-3.06%` wall), `d65k 1,442 -> 1,307` (`-135` dispatches, `-9.36%` gap, `-2.33%` wall) |
