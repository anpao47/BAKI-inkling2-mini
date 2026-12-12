# Upstream `ggml-org/llama.cpp` PR Preparation Guide (V6–V12 RDNA 4 & Inkling 2 Series)

**Prepared:** 2026-12-07  
**Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit **`ebbaef190`** (`ui: merge near-duplicate components and hooks (#33983)`)  
**Staging Repository (`neon-bonsai-lab`):** `~/workspace/upstream-pr-staging/llama.cpp` (completely isolated from frozen `inkling2-baki-starter-kit` and immutable V1–V12 releases)  
**Hardware Validated On:** BAKI — `AMD Radeon RX 9070` (`gfx1201`, RDNA 4, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`, `-DGGML_CUDA_FA_ALL_QUANTS=ON`)  
**Public PR Status:** **PREPARED & VERIFIED LOCALLY — DO NOT OPEN PUBLIC PRs ON `ggml-org/llama.cpp` WITHOUT EXPLICIT USER SIGN-OFF.**

---

## 1. Executive Summary & Architecture of the Rebased Stack

All V6–V12 kernel optimizations have been cleanly rebased onto current upstream `ggml-org/llama.cpp` (`ebbaef190`), stripped of BAKI-local debugging env vars, audited for non-HIP NVIDIA CUDA `#ifdef` safety, built on `neon-bonsai-lab` (`-j3`, `GGML_CUDA_FA_ALL_QUANTS=ON`), ELF-verified for **`0 B` register spill** (`llvm-readelf --notes` on `gfx1201`), SHA-256-verified on transfer to BAKI (`9/9 OK`), and verified on BAKI RX 9070 across **`27,484 / 27,484` `test-backend-ops` assertions (`100.0%` PASS, `0` failures)** plus canonical `llama-bench` (`-fa 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q4_0 -t 6 -r 5`).

### Upstream Divergence Resolutions vs. Original V6–V12 Plan
Rebasing onto `ebbaef190` surfaced four clean upstream-alignment adjustments (superseding the preliminary table in [`docs/UPSTREAM-PR-PREP-V6-V7.md`](UPSTREAM-PR-PREP-V6-V7.md)):
1. **PR-0 folded into PR-5b (`cudaMemsetAsync` barrier stream fix):** `loop_ctrl_get_barrier` does not exist on `origin/master` (it was introduced in V11 `762383ffb`). Folding `v12_phase12d_barrier_stream_fix.patch` directly into **PR-5b** ensures `loop_ctrl_fused_f32` lands upstream without ever introducing the `cudaStreamNonBlocking` first-launch stream race.
2. **PR-4 split cleanly into standalone PR-4a + stacked PR-4b:** Upstream `fattn-mma-f16.cuh` does not yet carry V3's WMMA indexed-bias FlashAttention support (upstream `origin/master` routes `fattn_bias_indexed` to `fattn-tile.cuh`), whereas `v8_phase8c_native_qkv_fa.patch` applies standalone on `master` for standard `D=128` `Q8_0/Q4_0` and `Q8_0/Q8_0` KV decode. Splitting PR-4 into **PR-4a** (standalone native QKV FA decode) and **PR-4b** (stacked on PR-1, Inkling 2 `loop_ctrl` apply fusions + `fattn_bias_indexed` table-sinks fold) keeps both PRs atomic and immediately mergeable. *(Note: V3 WMMA indexed-bias FA + V10 `10c2` SWA native QKV FA can follow once upstream WMMA `bias_indexed` lands.)*
3. **V10 `10a2` (`PAD` K16 elision) moved into PR-5b:** `v10_phase10a2_pad_k16_elision.patch` depends directly on `mul_mat_k16_f32` (`v9_phase9b3_k16_rel_bias_gemm.patch`), so co-locating them in **PR-5b** keeps **PR-3** (`mmq-few` WMMA IQ2/IQ3) 100% architecture-generic and independent of Inkling 2.
4. **Rebased cleanly over recent upstream commits:** Preserved upstream `#33507` (`depth_mix` `float4`), `#33504` (`short_conv` state cell), `#33584` (`F8_E4M3` + 5-arg `ggml_cuda_should_use_mmq_few`), and `#33618` (`MUL_MAT_ID` `id == -1` skip with `dst` zeroing in `quantize_mmq_few_id_q8_1`).

---

## 2. Ordered PR Stack, ELF Verification & BAKI RX 9070 Benchmark Matrix

All 9 bundles were built with identical CMake flags (`-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`) and benchmarked on idle BAKI (`port_8091=CLOSED`, `57.14 MiB` VRAM) on `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`-ngl 999 -fa 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q4_0 -t 6 -r 5`).

| PR | Local Branch (`neon-bonsai-lab`) | Commit | Base | Diff (`files / + / -`) | `gfx1201` ELF VGPR / Spill | `test-backend-ops` (`ROCm0`) | `pp512 d=0` | `pp1024 d=0` | `tg128 d=0` | `pp1024 d=8192` | `tg128 d=8192` |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|
| **Base** | `upstream-master` | `ebbaef190` | `origin/master` | — | — | Reference | `1,783.4` | `2,056.3` | `60.71` | `1,529.8` | `58.77` |
| **PR-1** | `pr1-prefill-vec4` | `5428b7671` | **`master`** *(standalone)* | `4` / `+365` / `-2` | `6–41` / **`0 B`** (`24/24`) | `CPY 286/286`, `ADD 180/180`, `SUB 148/148`, `MUL 149/149`, `DIV 148/148` | `1,842.8` (**`+3.33%`**) | `2,130.5` (**`+3.61%`**) | `60.75` (`+0.07%`) | `1,570.7` (**`+2.67%`**) | `58.74` (`-0.05%`) |
| **PR-2** | `pr2-rdna4-mmvq-mmq-fastiq` | `8d6412c6a` | **`master`** *(standalone)* | `5` / `+201` / `-47` | `128` / **`0 B`** (`IQ2_S/XS J=16`) | `MUL_MAT 2877/2877`, `MUL_MAT_ID 1506/1506` | `1,808.3` (`+1.40%`) | `2,101.1` (**`+2.18%`**) | `61.89` (**`+1.94%`**) | `1,553.8` (`+1.57%`) | `59.81` (**`+1.77%`**) |
| **PR-3** | `pr3-rdna4-wmma-mmq-few` | `e56258c16` | **PR-2** *(stacked)* | `3` / `+491` / `-73` | `101–196` / **`0 B`** (`36/36`) | `MUL_MAT 2877/2877`, `MUL_MAT_ID 1506/1506` | `1,810.7` *(see `pp5/pp8` below)* | `2,098.1` | `61.88` | `1,555.5` | `59.78` |
| **PR-4a** | `pr4a-rdna4-native-qkv-fa` | `5be46f7df` | **`master`** *(standalone)* | `11` / `+302` / `-4` | `218–219` / **`0 B`** | `FLASH_ATTN_EXT 4485/4485` | `1,791.8` (`+0.47%`) | `2,060.2` (`+0.19%`) | `60.78` (`+0.12%`) | `1,538.0` (`+0.54%`) | `58.82` (`+0.09%`) |
| **PR-4b** | `pr4b-inkling2-loopctrl-sinkfa` | `eb617face` | **PR-1** *(stacked)* | `6` / `+290` / `-5` | `10–20` / **`0 B`** | `FLASH_ATTN_EXT 4485/4485`, `SUB 148/148`, `ADD 180/180`, `MUL 149/149` | `1,902.0` (**`+6.65%`** vs master) | `2,211.4` (**`+7.54%`** vs master) | `62.23` (**`+2.50%`** vs master) | `1,613.1` (**`+5.45%`** vs master) | `60.03` (**`+2.14%`** vs master) |
| **PR-4c** | `pr4c-rdna4-wmma-indexed-bias-swa-qkv-fa` | `ea79dd051` | **PR-4a** *(stacked)* | `2` / `+236` / `-36` | `237–256` / **`0 B`** *(decode/verify `Q8_0/Q4_0`, `Q8_0/Q8_0`, `D=64`)* | `FLASH_ATTN_EXT 4485/4485` | `1,914.1` (**`+7.33%`** vs master) | `2,346.5` (**`+14.11%`** vs master) | `61.14` (`+0.71%`) | `1,991.3` (**`+30.17%`** vs master) | `59.03` (`+0.44%`) |
| **PR-5a** | `pr5a-q8-cache-rmsnorm-mul` | `4ad398cd4` | **`master`** *(standalone)* | `8` / `+883` / `-20` | `17–31` / **`0 B`** (`10/10`) | `RMS_NORM 121/121`, `MUL_MAT 2877/2877`, `MUL_MAT_ID 1506/1506` | `1,797.9` (`+0.81%`) | `2,071.6` (`+0.74%`) | `63.09` (**`+3.92%`**) | `1,539.1` (`+0.61%`) | `61.02` (**`+3.83%`**) |
| **PR-5b** | `pr5b-inkling2-planar-k16-fused` | `63d0b80f7` | **PR-5a** *(stacked)* | `7` / `+1558` / `-79` | `14–91` / **`0 B`** | `MUL_MAT 2877/2877`, `RMS_NORM 121/121`, `L2_NORM 21/21`, `SSM_CONV 75/75` | `1,965.9` (**`+10.24%`** vs master) | `2,270.9` (**`+10.44%`** vs master) | `68.74` (**`+13.23%`** vs master) | `1,652.4` (**`+8.01%`** vs master) | `66.33` (**`+12.86%`** vs master) |
| **PR-6** | `pr6-v12-kvfwht-copyelide-concatrms` | `6bb5881e5` | **PR-5b** *(stacked)* | `4` / `+762` / `-41` | `12–24` / **`0 B`** (`20/20`) | `SET_ROWS 212/212`, `RMS_NORM 121/121`, `L2_NORM 21/21`, `CONCAT 253/253` | `1,998.5` (**`+12.06%`** vs master) | `2,315.8` (**`+12.62%`** vs master) | `71.05` (**`+17.03%`** vs master) | `1,672.8` (**`+9.35%`** vs master) | `68.43` (**`+16.44%`** vs master) |

### PR-3 Targeted Speculative-Batch (`mmq-few`, `ncols = 2..16`) Verification (`PR-2` vs `PR-3` on `ebbaef190`)
Because `mmq-few` activates on small batches (`ncols = 2..16`, such as speculative verification or multi-slot decode) rather than `pp512` (`mmq`) or `tg128` (`mmvq`), we verified PR-3 directly on `pp5` and `pp8` (`-d 0,8192 -r 5`):

| Test (`q8_0/q4_0`, `-fa 1`) | PR-2 (`8d6412c6a`) | **PR-3 (`e56258c16`)** | Gain (`PR-3` vs `PR-2`) |
|---|---:|---:|---:|
| `pp5 d=0` | `180.08 ± 4.26 tok/s` | **`194.11 ± 4.46 tok/s`** | **`+7.79%`** |
| `pp8 d=0` | `244.69 ± 6.54 tok/s` | **`262.51 ± 2.84 tok/s`** | **`+7.28%`** |
| `pp5 d=8192` | `168.78 ± 19.31 tok/s` | **`178.13 ± 21.63 tok/s`** | **`+5.54%`** |
| `pp8 d=8192` | `249.40 ± 16.67 tok/s` | **`266.33 ± 16.87 tok/s`** | **`+6.79%`** |

*(Note on PR-4a on Inkling 2 Mini vs. standard GQA models: On `origin/master`, Inkling 2 Mini's attention layers use `fattn_bias_indexed` which routes to `fattn-tile.cuh` until WMMA indexed-bias FA is upstreamed; PR-4a's `FLASH_ATTN_EXT` test suite (`4485/4485`) covers all `Q8_0/Q4_0` and `Q8_0/Q8_0` WMMA paths directly, and standard `D=128` GQA models (`Qwen3`/`Llama`/`Mistral`) hit PR-4a on every decode layer.)*

---

## 3. Recommended Submission Order & Ready-to-Use PR Descriptions

Four PRs are **immediately standalone on `origin/master`** (`PR-1`, `PR-2`, `PR-4a`, `PR-5a`) and can be opened in parallel without waiting on stack merges; the remaining four stack cleanly on top (`PR-3` on `PR-2`, `PR-4b` on `PR-1`, `PR-5b` on `PR-5a`, `PR-6` on `PR-5b`).

### PR-1 (Standalone on `master`): `cuda: float4 vectorize cpy_f32 (incl. strided1), k_bin_bcast, situ_f32, and moe_weighted_reduction_f32`
- **Branch:** `pr1-prefill-vec4` (`5428b7671`) | **Files:** `binbcast.cu`, `cpy.cu`, `inkling2.cu`, `moe-weighted-reduction.cu`
- **Summary:** Adds 16-byte aligned `float4` vectorized fast paths for 1D/ND `k_bin_bcast` (`n_fuse <= 1`), `cpy_f32_vec4` + zero-division coalesced `cpy_f32_strided1_to_cont_vec4`, `situ_f32_vec4`, and `moe_weighted_reduction_f32_vec4`.
- **Verification:** `24/24` new kernels `6–41` VGPR / `0 B` spill on `gfx1201`; `test-backend-ops` (`CPY`, `ADD`, `SUB`, `MUL`, `DIV`) `100%` PASS (`911/911`); **`+3.61%` `pp1024 d=0`** and **`+2.67%` `pp1024 d=8192`** on RX 9070. Zero custom env vars.

### PR-2 (Standalone on `master`): `cuda: RDNA 4 IQ2_S/IQ2_XS J=16 0-spill unroll2, MMVQ rpb=2/4/8, and fast HIP IQ2/IQ3 sign negation`
- **Branch:** `pr2-rdna4-mmvq-mmq-fastiq` (`8d6412c6a`) | **Files:** `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `mmq.cuh`, `mmvq.cu`, `vecdotq.cuh`
- **Summary:** Eliminates register spill on RDNA 4 `IQ2_XS`/`IQ2_S J=16` (`128` VGPR / `0 B` spill via `#pragma unroll 2`), tunes RDNA 4 `MMVQ` `rows_per_block` (`2`/`4`/`8`, including `IQ4_NL`), and replaces branchy/xor sign negation in HIP `IQ2`/`IQ3` `vecdotq` with fast `int2` sign-negation helpers (`#if defined(GGML_USE_HIP)` guarded). All BAKI-local env vars stripped.
- **Verification:** `test-backend-ops` `MUL_MAT` (`2877/2877`) + `MUL_MAT_ID` (`1506/1506`) `100%` PASS; **`+2.18%` `pp1024 d=0`**, **`+1.94%` `tg128 d=0`**, **`+1.77%` `tg128 d=8192`** on RX 9070.

### PR-3 (Stacked on PR-2): `cuda: RDNA 4 WMMA mmq-few for IQ3_S/IQ3_XXS/IQ2_XXS/IQ2_XS/IQ2_S with row-split MUL_MAT_ID`
- **Branch:** `pr3-rdna4-wmma-mmq-few` (`e56258c16`) | **Files:** `mmq-few.cu`, `quantize.cu`, `quantize.cuh`
- **Summary:** Adds RDNA 4 WMMA `mmq-few` support for `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, and `IQ2_S` with compile-time row-split `MUL_MAT_ID` (`0 B` LDS), cleanly preserving upstream `#33584` (`F8_E4M3` / `NVFP4`) and `#33618` (`id == -1` `dst` zeroing). All BAKI-local env vars stripped.
- **Verification:** `36/36` `mul_mat_q_few_wmma` kernels `101–196` VGPR / `0 B` spill on `gfx1201`; `test-backend-ops` `MUL_MAT` (`2877/2877`) + `MUL_MAT_ID` (`1506/1506`) `100%` PASS; **`+7.79%` `pp5 d=0`**, **`+7.28%` `pp8 d=0`**, **`+5.54%` `pp5 d=8192`**, **`+6.79%` `pp8 d=8192`** over PR-2.

### PR-4a (Standalone on `master`): `cuda: native on-the-fly Q8_0/Q4_0 and Q8_0/Q8_0 RDNA 4 WMMA FlashAttention decode`
- **Branch:** `pr4a-rdna4-native-qkv-fa` (`5be46f7df`) | **Files:** `fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, 8 `template-instances/fattn-mma-f16-instance-q8_0-{q4_0,q8_0}-d128-ncols2_*.cu`
- **Summary:** Adds native on-the-fly dequantizing `Q8_0/Q4_0` and `Q8_0/Q8_0` `D=128` RDNA 4 WMMA FlashAttention decode instances (`ncols1=8, ncols2=1,2,4,8`), gated strictly under `#if defined(GGML_USE_HIP)` + `amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc)`. BAKI env var stripped.
- **Verification:** `218–219` VGPR / `0 B` spill on `gfx1201`; `test-backend-ops -o FLASH_ATTN_EXT` **`4485/4485` PASS**.

### PR-4b (Stacked on PR-1): `cuda: fuse Inkling 2 prefill loop_ctrl apply ops and fold table-sinks into indexed-bias FlashAttention`
- **Branch:** `pr4b-inkling2-loopctrl-sinkfa` (`eb617face`) | **Files:** `fattn-common.cuh`, `fattn.cu`, `fattn.cuh`, `fusion.cu`, `inkling2.cu`, `inkling2.cuh`
- **Summary:** Fuses Inkling 2 prefill `TANH->MUL->SUB` (`loop_ctrl_forget_f32_vec4`) and `TANH->MUL->ADD` (`loop_ctrl_gain_f32_vec4`) and folds `GGML_OP_SUB(table, sinks)` directly into upstream `fattn_bias_indexed` (`ggml_flash_attn_ext_bias_is_indexed`) FlashAttention with alias/overlap safety checks and bit-exact HIP FMA guards.
- **Verification:** `10–20` VGPR / `0 B` spill; `test-backend-ops` `FLASH_ATTN_EXT` (`4485/4485`) + `SUB`/`ADD`/`MUL` (`477/477`) `100%` PASS; **`+3.80%` `pp1024 d=0`** and **`+2.44%` `tg128 d=0`** over PR-1 (**`+7.54%` `pp1024 d=0`** over `master`).

### PR-4c (Stacked on PR-4a): `cuda: RDNA 4 WMMA indexed-bias FlashAttention and SWA native QKV decode`
- **Branch:** `pr4c-rdna4-wmma-indexed-bias-swa-qkv-fa` (`ea79dd051`) | **Files:** `fattn-mma-f16.cuh`, `fattn.cu`
- **Summary:** Ports V3's RDNA 4 WMMA `fattn_bias_indexed` (`indexed_bias=true` template specialization with hoisted per-thread `table_row_t` on AMD WMMA/MFMA and shared `tile_bias_idx`) and V10 `10c2`'s SWA=1024 native `Q8_0/Q4_0` & `Q8_0/Q8_0` (`ncols2=2`, `M=5..8`, `n_kv=512..2048`) WMMA FA dispatch cleanly onto upstream's `ggml_flash_attn_ext_bias_is_indexed` API, strictly `#if defined(GGML_USE_HIP)` + `amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc)` guarded with zero BAKI env vars.
- **Verification:** `0 B` spill across all dispatched RDNA 4 decode/verify native QKV (`Q8_0/Q4_0` `253–256` VGPR, `Q8_0/Q8_0` `237–252` VGPR) and `D=64` (`182–239` VGPR) `indexed_bias` kernels; `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` **`4485/4485` PASS**; **`+13.90%` `pp1024 d=0`** (`2,060.2 -> 2,346.5 tok/s`) and **`+29.47%` `pp1024 d=8192`** (`1,538.0 -> 1,991.3 tok/s`) over PR-4a (`pp1024 d=65536 = 1,091.3 tok/s`, `tg128 d=65536 = 52.07 tok/s`).

### PR-5a (Standalone on `master`): `cuda: intra-pass Q8_1 activation quantization cache and fused RMS_NORM+MUL+Q8_1`
- **Branch:** `pr5a-q8-cache-rmsnorm-mul` (`4ad398cd4`) | **Files:** `fusion.cu`, `fusion.cuh`, `ggml-cuda.cu`, `mmq-few.cu`, `mmq.cu`, `mmvq.cu`, `norm.cu`, `norm.cuh`
- **Summary:** Introduces an intra-pass `Q8_1` quantized activation cache eliminating redundant `quantize_row_q8_1` dispatches across shared-input `MUL_MAT`/`MUL_MAT_ID` projections (`Q/K/V`, `gate/up`, MoE experts) plus fused `RMS_NORM+MUL+Q8_1` (including the V12 12b non-`__restrict__` alias fix on `rms_norm_mul_q8_1_f32`). Updated cleanly for upstream's 5-arg `ggml_cuda_should_use_mmq_few`.
- **Verification:** `10/10` new kernels `17–31` VGPR / `0 B` spill; `test-backend-ops` `RMS_NORM` (`121/121`) + `MUL_MAT` (`2877/2877`) + `MUL_MAT_ID` (`1506/1506`) `100%` PASS; **`+3.92%` `tg128 d=0`** and **`+3.83%` `tg128 d=8192`** standalone over `master`.

### PR-5b (Stacked on PR-5a): `cuda: Inkling 2 planar depth_mix, K16 rel-bias GEMM + PAD elision, fused loop_ctrl (with async barrier init), FWHT norm fusions, and short_conv prefill`
- **Branch:** `pr5b-inkling2-planar-k16-fused` (`63d0b80f7`) | **Files:** `fusion.cu`, `fusion.cuh`, `ggml-cuda.cu`, `inkling2.cu`, `inkling2.cuh`, `norm.cu`, `norm.cuh`
- **Summary:** Adds Inkling 2 planar `depth_mix` fast path, `K=16` relative-bias GEMM + `PAD` K16 elision, fused `loop_ctrl` (**with V12 12d `cudaMemsetAsync(..., stream)` barrier-init stream-race fix folded in**), fused `RMS_NORM`/`L2_NORM` + `FWHT` kernels, and fused `short_conv` prefill (`#if defined(GGML_USE_HIP)` + `GGML_CUDA_CC_IS_RDNA4(cc)` guarded where RDNA4-specific). *(Integration note discovered during V13 rebase (`c0a38399b`): when combined with PR-4b `loop_ctrl_apply_half` and PR-6 `Q=1` `CONT` elision, ensure all fusion consumers — `loop_ctrl_apply_half`, `multi-(add|mul)`, `RMS_NORM+MUL+ADD`, `RMS_NORM+SCALE` — route pointers through `planar_dm_resolve_ptr` / `planar_dm_is_elided`.)*
- **Verification:** All new kernels `14–91` VGPR / `0 B` spill; `test-backend-ops` `MUL_MAT` (`2877/2877`) + `RMS_NORM` (`121/121`) + `L2_NORM` (`21/21`) + `SSM_CONV` (`75/75`) `100%` PASS; **`+9.62%` `pp1024 d=0`** and **`+8.96%` `tg128 d=0`** over PR-5a (**`+10.44%` `pp1024`** / **`+13.23%` `tg128`** vs `master`).

### PR-6 (Stacked on PR-5b): `cuda: fuse KV l2_clip/rms_norm+FWHT+SET_ROWS (Q8_0/Q4_0/F16), elide Q=1 depth_mix CONT, and fuse prefill CONCAT+RMS_NORM`
- **Branch:** `pr6-v12-kvfwht-copyelide-concatrms` (`6bb5881e5`) | **Files:** `fusion.cu`, `norm.cu`, `norm.cuh`, `src/llama-graph.cpp`
- **Summary:** Fuses KV `l2_clip`/`rms_norm + FWHT + SET_ROWS` directly into `Q8_0`/`Q4_0`/`F16` KV cache rows, elides `Q=1` `depth_mix` `CONT` copies, and fuses prefill `CONCAT + RMS_NORM` (cutting `-157` decode dispatches/step and `-259` prefill dispatches/pass on Inkling 2 Mini).
- **Verification:** `20/20` new kernels `12–24` VGPR / `0 B` spill; `test-backend-ops` `SET_ROWS` (`212/212`) + `RMS_NORM` (`121/121`) + `L2_NORM` (`21/21`) + `CONCAT` (`253/253`) `100%` PASS; **`+1.98%` `pp1024 d=0`** and **`+3.36%` `tg128 d=0`** over PR-5b (**`+12.62%` `pp1024`** / **`+17.03%` `tg128`** vs `master`).

### PR-7 (Standalone on `master` / V13 13a): `cuda: RDNA 4 MMQ J=32 #pragma unroll 1 spill fix for IQ4_NL/IQ3_S/IQ3_XXS/IQ2_XXS/Q2_0`
- **Commit (on `v13-opt`):** `329e17723` (`v13_release/v13_opt_13a_mmq_j32_unroll1.patch`) | **Files:** `ggml/src/ggml-cuda/mmq-vec-dot.cuh`
- **Summary:** Adds `#pragma unroll 1` on RDNA 4 `MMQ J=32` inner loops for `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, and `Q2_0` (`#if defined(GGML_USE_HIP)` + RDNA 4 guarded), eliminating register spills during prefill.
- **Verification:** `0 B` spill on `gfx1201`; `test-backend-ops -b ROCm0 -o MUL_MAT` **`2877/2877` PASS**; **`+3.13%` `pp1024 d=0`** over `V13-base` (`2,862.1 -> 2,951.7 tok/s`).

### PR-8 (Standalone on `master` / V13 13c-v2): `cuda: RDNA 4 0-spill GQA-grouped multi-head flash_attn_ext_vec (Q8_0/Q4_0 & Q8_0/Q8_0, ncols2=2/3/4, n_kv>=2048)`
- **Commit (on `v13-opt`):** `0cedc1bbe` (`v13_release/v13_opt_13c_gqa_fattn_vec_0spill.patch`) | **Files:** `ggml/src/ggml-cuda/fattn-vec.cuh`, `ggml/src/ggml-cuda/fattn.cu`
- **Summary:** Adds compile-time unrolled `gqa_heads=true` multi-head GQA grouping (`ncols2 = 2/3/4`, `D=128`, `Q8_0/Q4_0` & `Q8_0/Q8_0`, `n_kv >= 2048`, `#if defined(GGML_USE_HIP)` + `GGML_CUDA_CC_IS_RDNA4(cc)` guarded) to `flash_attn_ext_vec`, reading shared KV cache once per KV head instead of once per Q head while eliminating dynamic array indexing in `sinks` and `dst_meta` for `0 B` register spill.
- **Verification:** `12/12` `gqa_heads=true` kernels `120–252` VGPR / **`0 B` spill** on `gfx1201`; `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` **`4485/4485` PASS**; `rocprofv3 tg1_d65536`: `flash_attn_ext_vec` **`3.344 -> 1.970 ms` (`1.70×` faster)**; **`+8.85%` `tg128 d=65536`** (`59.88 -> 65.18 tok/s`).

### PR-Chat (Standalone Bugfix on `master` / V13): `chat: gracefully handle malformed/truncated tool-call arguments JSON instead of HTTP 500`
- **Commits (on `v13-opt`):** `b2e8bb707` + `c52b2792f` (`v13_release/v13_parser_hardening_malformed_tool_args.patch`) | **Files:** `common/chat.cpp`, `tests/test-chat.cpp`
- **Summary:** Hardens `workaround::func_args_not_string` so empty, truncated, or non-object JSON tool-call arguments from prior assistant turns normalize safely (`{}` or `{"_raw": ...}`) with `LOG_WRN` instead of throwing an uncaught `std::runtime_error` (`HTTP 500`) on `/v1/chat/completions`, plus unit test `test_inkling2_malformed_tool_args_fallback()`.
- **Verification:** Full `test-chat` `100%` PASS; live HTTP smoke `5/5` PASS (`HTTP 200` on malformed/truncated tool arguments).

### PR-9 (Stacked on PR-4a/PR-4c / V14 14a-v4): `cuda: RDNA 4 0-spill ncols1=5 ncols2=3 packed-16 WMMA FlashAttention (Q8_0/Q4_0 & Q8_0/Q8_0)`
- **Commit (on `v14-opt`):** `e1e448dc7` (`v14_release/v14_opt_14a_rdna4_gqa3_wmma_fattn.patch`) | **Files (5, `+91 / -20`):** `fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn.cu`, plus 2 `template-instances/fattn-mma-f16-instance-q8_0-{q4_0,q8_0}-d128-ncols2_3.cu`
- **Summary:** Packs `ncols1=5 × ncols2=3 = 15` into a single 16-column RDNA 4 WMMA tile `(64,2,32,64,64,64,1,true)` with bounds guards on lane/col 15 and `#pragma unroll 1/2` on `block_q4_0/q8_0` KV loads (`#if defined(GGML_USE_HIP)` + RDNA 4 guarded), avoiding the `ncols=32` (`8,4`) 53%-padding + `8 B`-spill path for `gqa_ratio = 3` speculative verify batches (`M = 5`).
- **Verification:** `8/8` `<128,128,5,3>` kernels `213–254` VGPR / **`0 B` spill** on `gfx1201`; `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` **`4485/4485` PASS**; direct `M=5` top-16 logprobs **bit-exact (`0.000000e+00` Δlp / KL)** vs `<8,4>` at `d=8.6K` and `d=64.8K`; live `rocprofv3 d=71K` target FA **`5.050 -> 4.138 ms` (`-18.1%`)**, draft FA **`0.411 -> 0.319 ms` (`-22.4%`)**, `llama-bench pp5 d=65536` **`+3.14%`** (`159.20 -> 164.20 tok/s`).

### PR-10 (Standalone on `master` / V14 14b): `cuda: RDNA 4 small_k 1-warp 2-row 0-LDS mul_mat_vec_q`
- **Commit (on `v14-opt`):** `aac067141` (`v14_release/v14_opt_14b_rdna4_mmvq_small_k.patch`) | **Files (1, `+41 / -20`):** `ggml/src/ggml-cuda/mmvq.cu`
- **Summary:** Adds a 1-warp, 2-row, `0 B`-LDS `small_k` specialization for RDNA 4 (`#if defined(GGML_USE_HIP)` + `GGML_CUDA_CC_IS_RDNA4(cc)`) when `ncols_dst == 1 && nwarps > 1 && nrows_x % 2 == 0 && blocks_per_row_x <= 2 * blocks_per_iter_1warp`, eliding `__shared__` and `__syncthreads()` via `if constexpr (nwarps > 1)`. Fixes severe underutilization on small-`K` large-`N` `Q8_0` projections such as DSpark `markov_w2` (`256 × 200,058`).
- **Verification:** **`0 B` spill, `0 B` LDS, `25` VGPRs** on `gfx1201`; `test-backend-ops -b ROCm0` `MUL_MAT 2877/2877` + `MUL_MAT_ID 1506/1506` PASS; cuts live `markov_w2` **`~8.4×`** (`2.134 -> 0.254 ms` at `d=71K`; `2.332 -> 0.268 ms` at `d=8K`) and live DSpark draft wall time by **`-32.0%`** (`6.275 -> 4.269 ms` at `d=8K`) / **`-29.7%`** (`6.481 -> 4.559 ms` at `d=71K`).

### PR-11 (Standalone on `master` / V15 15b): `cuda: 2-stage 0-spill in-register block radix top-k and parallel radix select`
- **Commit (on `v15-opt`):** `c30b7c788` (`v15_release/v15_opt_15b_block_radix_topk.patch`) | **Files (1, `+322 / -6`):** `ggml/src/ggml-cuda/top-k.cu`
- **Summary:** Replaces the 256-iteration single-thread serial scan in `top_k_radix_select` with a warp-parallel reverse prefix sum (`warp_prefix_inclusive_sum`), and adds a 2-stage (`1`-stage for `ncols <= 4096`) in-register/LDS block radix top-k (`BLOCK_SIZE=256, ITEMS=16, BLOCK_COLS=4096`) with ballot-based ascending-column gather (guaranteeing mathematically exact lowest-column tie-breaking) for `k <= 128`, `blocks_per_row <= 64`, `blocks_per_row * k <= 4096` when CUB `DeviceTopK` is unavailable (HIP/ROCm).
- **Verification:** **`0 B` spill** (`60–61` VGPRs, `1096 B` LDS) on `gfx1201`; `test-backend-ops -b ROCm0 -o TOP_K` **`534/534` PASS**; **`4.19×` faster** at `[200000, 1], k=40` (`105.21 -> 25.11 µs`); cuts live `d=71K` DSpark `top_k` from `90` dispatches / `0.707 ms` to **`18` dispatches / `0.212 ms`** (`3.33×` faster GPU, `-72` dispatches/cycle).

### PR-12 (Standalone on `master` / V15 15c-1): `cuda: 8-way batched-load bit-exact flash_attn_stream_k_fixup_uniform`
- **Commit (on `v15-opt`):** `b7713cb5c` (`v15_release/v15_opt_15c1_batched_fattn_streamk_fixup.patch`) | **Files (1, `+33 / -3`):** `ggml/src/ggml-cuda/fattn-common.cuh`
- **Summary:** Batches 8 independent partial-result (`dst_fixup_data`) and uniform metadata (`dst_fixup`) loads per iteration inside `flash_attn_stream_k_fixup_uniform` to hide L2/VRAM latency across high `blocks_per_tile` (`bpt = 35`) while reducing in exact sequential IEEE-754 order (`0.000000e+00` bit-exact).
- **Verification:** **`0 B` spill** (`23` VGPRs, `83` SGPRs, `0 B` LDS) on `gfx1201`; `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` **`4485/4485` PASS**; cuts live `d=71K` `<128,5,3>` stream-K fixup **`-36.4%`** (`0.497 -> 0.316 ms`) with `0.00000000` KLD & Δlp.

### PR-13 (Standalone on `master` / V15 15d-1): `cuda: 2-stage 0-spill multi-block argmax_f32 for large vocab reductions`
- **Commit (on `v15-opt`):** `1f49a4e6e` (`v15_release/v15_opt_15d1_multiblock_argmax.patch`) | **Files (1, `+148 / -0`):** `ggml/src/ggml-cuda/argmax.cu`
- **Summary:** Adds a 2-stage multi-block `argmax_f32` (`blocks_per_row = min(64, ceil(ne00/4096))`, `BLOCK_SIZE=256` -> `stage2<64>`) with exact lowest-column tie-breaking when `ne00 >= 16384 && nrows <= 16`, parallelizing single/few-row large-vocab argmax across up to 64 CUs instead of 1 CU.
- **Verification:** **`0 B` spill** (`8–10` VGPRs, `16–64 B` LDS) on `gfx1201`; `test-backend-ops -b ROCm0 -o ARGMAX` **`7/7` PASS**; cuts live DSpark vocab-200K `argmax` **`> 5×`** (`0.150 ms -> < 0.030 ms`).

#### PR-14 (`16a-1+16b-2` — V16 Promoted): DSpark Greedy Fast Path (Prune Anchor Row `lm_head`, Bypass Unused `draw()` & `n_blocks=1` Copies, Greedy Backend Sampler)
- **Commit (on `v16-opt`):** `c8a71e247` (`v16_release/patches/0001-dspark-greedy-fast-path.patch`) | **Files (2, `+83 / -33`):** `common/speculative.cpp`, `src/models/dspark.cpp`
- **Summary:** When DSpark runs in default greedy mode (`!params.probabilistic`, `!sample_from_anchor && !has_conf && n_blocks == 1`), prunes unused anchor row `0` before `lm_head`, bypasses the unused probabilistic `draw()` subgraph (`-4× top_k(64)`, `-4× argsort`, `-16× get_rows`, `-16× concat_cont`, `-4× pad_f32`), elides redundant `ggml_cont` copies on already-contiguous `n_blocks == 1` views, attaches `llama_sampler_init_greedy()` to backend sampling, and reads `llama_get_sampled_token_ith()` directly (avoiding `set_logits()` GPU->CPU logit copy). Probabilistic drafting (`n_outputs == n_tokens`) remains 100% unchanged.
- **Verification:** `test-chat` `100%` PASS; `0.00000000` KLD & `4/4` bit-exact `diverse_fixed_decode` SHAs; cuts live DSpark dispatches **`-47.6%`** (`328 -> 172`), `top_k` `18 -> 0`, `copyBuffer` `48 -> 14`, live DSpark draft wall **`-26.4%`** (`3.666 -> 2.698 ms` in `rocprofv3`; **`-20.7%`** `3.185 -> 2.527 ms/draft` across `1,120` matched ABBA calls), lifting end-to-end `diverse_fixed_decode` **`+4.78%`** (`84.60 -> 88.64 tok/s`).

#### PR-15 (`17a-1` — V17 Promoted): Fuse `SITU + Q8_1 (MMVQ)` and `UNARY_MUL(SIGMOID/SILU) + Q8_1` into Intra-Pass `Q8_1` Cache
- **Commit (on `v17-opt`):** `ed09e5e63` (`v17_release/patches/0001-cuda-fuse-SITU-Q8_1-MMVQ-and-UNARY_MUL-SIGMOID-SILU-.patch`) | **Files (5, `+556 / -3`):** `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/inkling2.cuh`, `ggml/src/ggml-cuda/unary.cu`, `ggml/src/ggml-cuda/unary.cuh`
- **Summary:** Eliminates standalone `quantize_q8_1` / `quantize_mmq_few_q8_1` dispatches after `SITU` and gated `SIGMOID`/`SILU` multiplies by fusing `Q8_1` quantization directly into `situ_f32_vec4_q8_1_mmvq` and `unary_mul_q8_1_f32` and publishing results into `ggml_cuda_q8_1_cache`.
- **Verification:** **`0 B` spill** (`33–48` VGPRs) on `gfx1201`; `test-backend-ops -b ROCm0` `SIGMOID`/`SILU`/`MUL` `100%` PASS; `0.00000000` KLD & `4/4` bit-exact SHAs; removes **`-91` dispatches/verify-pass** in live `rocprofv3` (`48` `SITU` + `43` `UNARY_MUL<SIGMOID>`).

#### PR-16 (`17a-2` — V17 Promoted): Fuse `moe_weighted_reduction` into `short_conv_f32`
- **Commit (on `v17-opt`):** `e28bd29e3` (`v17_release/patches/0002-cuda-fuse-moe_weighted_reduction-short_conv_f32-bit-.patch`) | **Files (3, `+211 / -1`):** `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/inkling2.cuh`
- **Summary:** Fuses `MOE_WEIGHTED_REDUCTION` (`K=8` experts, `M=5/6`) directly into the `short_conv_f32` residual update (`short_conv_moe_f32`) with exact FP32 accumulation order, cutting per-call GPU time from `9.04 µs` (unfused) to `2.85 µs`.
- **Verification:** **`0 B` spill** (`39–90` VGPRs) on `gfx1201`; `0.00000000` KLD & `4/4` bit-exact SHAs; removes **`-48` dispatches/verify-pass** (`48/48` layers fused in live `rocprofv3`).

#### PR-17 (`17a-3` — V17 Promoted): Fuse `loop_ctrl + RMS_NORM + MUL + Q8_1` Pre-Quantization
- **Commit (on `v17-opt`):** `054879180` (`v17_release/patches/0003-cuda-fuse-loop_ctrl-RMS_NORM-MUL-Q8_1-pre-quantizati.patch`) | **Files (3, `+490 / -2`):** `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/inkling2.cuh`
- **Summary:** Fuses `loop_ctrl_fused_f32` with downstream `RMS_NORM + MUL` and `Q8_1` pre-quantization (`cache_kind ∈ {-1, 0, 2}`, `ds_layout ∈ {0, 1}`, `M ∈ {1, 4, 5, 6}`) using coalesced `float4` loads after `__threadfence()`/`ACQUIRE` and exact `norm.cu` FMA reduction order (`__fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y))))`).
- **Verification:** **`0 B` spill** (`34–87` VGPRs across `16` kernels) on `gfx1201`; `RMS_NORM` `100%` PASS; `0.00000000` KLD & `4/4` bit-exact SHAs; removes **`-92` dispatches/verify-pass** (`92/96` fused in live `rocprofv3`).

#### PR-18 (`17a-4` — V17 Promoted): Fuse `FWHT<64>` Epilogue into `flash_attn_stream_k_fixup_uniform<128>`
- **Commit (on `v17-opt`):** `319793ffd` (`v17_release/patches/0004-cuda-fuse-FWHT-64-into-flash_attn_stream_k_fixup_uni.patch`) | **Files (4, `+171 / -13`):** `ggml/src/ggml-cuda/fattn-common.cuh`, `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/fattn.cuh`, `ggml/src/ggml-cuda/fusion.cu`
- **Summary:** Adds a bit-exact in-register `FWHT<64>` epilogue (`apply_fwht` template argument) into `flash_attn_stream_k_fixup_uniform<128>` with automatic fallback via `ov.fwht_applied`. (Note: live Inkling-2 graphs insert a `VIEW`/`PERMUTE` node between `FLASH_ATTN_EXT` and `FWHT<64>`, so a small follow-up matcher strip will unlock the remaining `-51` dispatches.)
- **Verification:** **`0 B` spill** (`23–25` VGPRs) on `gfx1201`; `FLASH_ATTN_EXT` **`4485/4485` PASS**; `0.00000000` KLD & `4/4` bit-exact SHAs.

#### PR-19 (`17c-1` — V17 Promoted): Opt-In Depth-Adaptive Speculative Drafting (`--spec-draft-n-max-long` / `--spec-draft-long-ctx-threshold`)
- **Commit (on `v17-opt`):** `e6716363a` (`v17_release/patches/0005-speculative-add-opt-in-depth-adaptive-spec-draft-n-m.patch`) | **Files (3, `+52 / -13`):** `common/arg.cpp`, `common/common.h`, `common/speculative.cpp`
- **Summary:** Adds opt-in `--spec-draft-n-max-long N` (default `0`, disabled) and `--spec-draft-long-ctx-threshold TOKENS` (default `32768`) so speculative drafting can switch from `n_max=4` (`M=5`, fitting one 16-wide WMMA tile for `gqa_ratio=3`) below `32K` to `n_max=5` (`M=6`) at `>= 32K` where KV-cache bandwidth dominates, while sizing `common_speculative_n_max()`, `ctx_dft` `per_seq` outputs, and `need_n_rs_seq()` recurrent rollback slots to `max(n_max, n_max_long)`.
- **Verification:** `test-chat` `100%` PASS; zero behavioral change when unset (`0`); bit-exact `D4` below `32K` and bit-exact `D5` at `>= 32K`; counterbalanced V17 ABBA lifts `d=8K +1.94%`, `d=48K +4.74%`, **`d=90K +11.80%`**, `warm_agent_16k +2.35%`, and `diverse_fixed_decode +3.84%` (`J/tok -4.35%`).

#### PR-20 (`18a-1` — V18 Promoted): Fix `FLASH_ATTN_EXT -> FWHT<64>` Matcher (Noop-View Skipping + Safe Post-FA Buffer Reuse)
- **Commit (on `v18-opt`):** `e2aeabd2f` (`v18_release/patches/0001-cuda-fix-FLASH_ATTN_EXT-FWHT-64-matcher-skip-noop-vi.patch`) | **Files (1, `+83 / -55`):** `ggml/src/ggml-cuda/fusion.cu`
- **Summary:** Fixes the `FLASH_ATTN_EXT -> FWHT<64>` graph-fusion matcher to skip unrelated `ggml_cuda_is_view_or_noop` nodes between reshapes/permutes and safely permit `fwht->data` to reuse freed `fa` input buffers (safe because `flash_attn_stream_k_fixup_uniform` executes strictly after `flash_attn_ext_f16` on the same HIP stream), unlocking the in-register `FWHT<64>` epilogue across all attention layers.
- **Verification:** **`0 B` spill** (`25` VGPRs) on `gfx1201`; `FLASH_ATTN_EXT` `4485/4485` PASS; `0.00000000` KLD & bit-exact SHAs; removes **`-48` target-verify + `-3` DSpark-draft dispatches/pass** (`48/48` target + `3/3` DSpark fused in live `rocprofv3`).

#### PR-21 (`18a-3` — V18 Promoted): Fuse `l2_clip_f32<K=16>` into `mul_mat_k16_f32`
- **Commit (on `v18-opt`):** `f82bdeff4` (`v18_release/patches/0002-cuda-fuse-l2_clip_f32-K-16-into-mul_mat_k16_f32-0B-s.patch`) | **Files (3, `+246 / -0`):** `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/inkling2.cuh`
- **Summary:** Adds `mul_mat_k16_l2_clip_f32<BN, has_w, has_f>` fusing `K=16` L2 norm clipping + optional weight/bias directly into `mul_mat_k16_f32`. Uses an inline `asm volatile("" : "+v"(xi2));` barrier before `warp_reduce_sum<16>` so LLVM `-ffp-contract=fast` emits exact `v_add_f32_dpp` (preventing `v_fmac_f32_e32` 1-ULP contraction drift).
- **Verification:** **`0 B` spill** (`89–91` VGPRs across 8 instantiations) on `gfx1201`; `L2_NORM` `100%` PASS; `0.00000000` KLD & bit-exact SHAs; removes **`-48` target-verify dispatches/pass** (`40` SWA + `8` full-attn fused at `3.01–3.11 µs/call` in live `rocprofv3`).

#### PR-22 (`18a-2` — V18 Promoted): Fuse `Q=1 depth_mix + [VIEW->CONT] + RMS_NORM + MUL + Q8_1` Pre-Quantization
- **Commit (on `v18-opt`):** `54f593e95` (`v18_release/patches/0003-cuda-fuse-Q-1-depth_mix-RMS_NORM-MUL-Q8_1-pre-quanti.patch`) | **Files (3, `+439 / -1`):** `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/inkling2.cuh`
- **Summary:** Adds `depth_mix_rms_q8_f32<192, cache_kind, ds_layout>` (guarded to `T <= 16` decode/verify-only so `T=1024` prefill keeps full occupancy), folding `Q=1 depth_mix`, optional `VIEW->CONT`, `RMS_NORM`, `MUL`, and intra-pass `Q8_1` cache pre-quantization with exact `norm.cu` FMA reduction order and exact `GGML_CUDA_Q8_CACHE_MMQ_FEW_WMMA` cache key (`mul->nb[1..3], 0`).
- **Verification:** **`0 B` spill** (`48–53` VGPRs) on `gfx1201`; `RMS_NORM` / `MUL` `100%` PASS; `0.00000000` KLD & bit-exact SHAs; removes **`-68` target-verify dispatches/pass** (`26` fused sites + `20` `CONT` elisions in live `rocprofv3`).

#### PR-23 (`18a-4` — V18 Promoted): Fuse `short_conv(has_res=true, K=4, S=1, T<=16) + Q=1 depth_mix [+ RMS_NORM + MUL]`
- **Commit (on `v18-opt`):** `a92aedbf5` (`v18_release/patches/0004-cuda-fuse-short_conv-has_res-true-depth_mix-RMS_NORM.patch`) | **Files (3, `+413 / -0`):** `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/inkling2.cuh`
- **Summary:** Adds `short_conv_depth_mix_f32<192, do_rms>` fusing `short_conv(has_res=true)` with downstream `Q=1 depth_mix` (and optional `RMS_NORM + MUL`), cutting per-call GPU time to `7.09 µs` (`do_rms=false`) and `8.03 µs` (`do_rms=true`) vs `12.04 / 17.34 µs` unfused.
- **Verification:** **`0 B` spill** (`80–86` VGPRs) on `gfx1201`; `SSM_CONV` / `RMS_NORM` `100%` PASS; `0.00000000` KLD & bit-exact SHAs; removes **`-43` target-verify dispatches/pass** (`16` `do_rms=true` + `11` `do_rms=false`). Full V18 Wave 2 reduces target-verify dispatches **`1,745 -> 1,538` (`-207`, `-11.86%`; cumulative `-438` vs V16 `-22.17%`)**, lifting `d=8K +1.70%`, `d=48K +1.72%`, `d=90K +1.13%`, `warm_agent_16k +1.79%`, `diverse +1.68%` (`-1.12%` J/tok), and Gate 4A 12-task wall **`-2.34%`** (`-2.30%` energy).

#### PR-24 (`19b-1` — V19 Promoted): Fuse `Q(l2_clip+FWHT128) + K(l2_clip+FWHT128+SET_ROWS) + V(rms_norm+FWHT64+SET_ROWS)`
- **Commit (on `v19-opt`):** `934e27bbc` (`v19_release/patches/0001-cuda-fuse-Q-l2_clip-FWHT128-K-l2_clip-FWHT128-SET_RO.patch`) | **Files (3):** `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/norm.cu`, `ggml/src/ggml-cuda/norm.cuh`
- **Summary:** Merges the 3 independent per-layer Q/K/V post-projection norm+FWHT+KV-cache write kernels into a single unified grid launch `qkv_fwht_set_rows_f32<...>` with exact per-op FP32 accumulation order.
- **Verification:** **`0 B` spill** (`17–25` VGPRs, `0 B` LDS) on `gfx1201`; `SET_ROWS` `212/212`, `RMS_NORM` `121/121`, `L2_NORM` `21/21` PASS; `0.00000000` KLD & bit-exact SHAs; removes **`-96` target-verify dispatches/pass** (`1,538 -> 1,442`, `48/48` layers fused, Q/K/V GPU time `234.87 -> 90.33 µs` `-61.5%`).

#### PR-25 (`19c-3a` — V19 Promoted): Prune Unused Half-Lane `Q4_K`/`Q5_K`/`Q6_K` Loads & Unpack in `mul_mat_q_few_wmma` on RDNA 4
- **Commit (on `v19-opt`):** `a5e8b1894` (`v19_release/patches/0002-cuda-prune-unused-half-lane-Q4_K-Q5_K-Q6_K-loads-unp.patch`) | **Files (1):** `ggml/src/ggml-cuda/mmq-few.cu`
- **Summary:** On RDNA 4 (`MMQ_FEW_WMMA_NE == 2`, Wave32 `16×16×16` WMMA), prunes the unused half-lane weight loads and unpack instructions in `Q4_K`/`Q5_K`/`Q6_K` `mul_mat_q_few_wmma`, cutting 50% of weight loads/unpack ALU and lowering `Q6_K` VGPRs from `152 -> 122` (`Q4_K`/`Q5_K` SGPRs `48 -> 34`).
- **Verification:** **`0 B` spill** on `gfx1201`; `MUL_MAT` `2,877/2,877` PASS; `0.00000000` KLD & bit-exact SHAs; live `rocprofv3` `Q6_K -8.65%`, `Q5_K -11.83%`, `Q4_K -13.03%`.

#### PR-26 (`19c-3b` — V19 Promoted): Bit-Exact `ncols == 1` Fast-Path for RDNA 4 MoE `IQ2`/`IQ3` `mul_mat_q_few_wmma`
- **Commit (on `v19-opt`):** `1dfb3ac87` (`v19_release/patches/0003-cuda-add-bit-exact-ncols-1-fast-path-for-RDNA4-MoE-I.patch`) | **Files (1):** `ggml/src/ggml-cuda/mmq-few.cu`
- **Summary:** Adds a wave-uniform scalar `if (ncols == 1)` specialization outside the inner `iu` loop for RDNA 4 MoE `IQ2`/`IQ3` `mul_mat_q_few_wmma` (~85% of active 128-expert pairs), cutting 7/8 of `d` loads and FP scale/FMA epilogue with zero EXEC-mask divergence.
- **Verification:** **`0 B` spill** on `gfx1201`; `MUL_MAT_ID` `1,506/1,506` PASS; `0.00000000` KLD & bit-exact SHAs.

#### PR-27 (`19c-3d` — V19 Promoted): Bit-Exact `ncols == 2` Fast-Path for RDNA 4 MoE `IQ2`/`IQ3` `mul_mat_q_few_wmma`
- **Commit (on `v19-opt`):** `33f665bac` (`v19_release/patches/0004-cuda-add-bit-exact-ncols-2-fast-path-for-RDNA4-MoE-I.patch`) | **Files (1):** `ggml/src/ggml-cuda/mmq-few.cu`
- **Summary:** Extends the wave-uniform scalar specialization to `if (ncols == 2)` covering the next ~13–18% of active 128-expert MoE pairs.
- **Verification:** **`0 B` spill** on `gfx1201`; `MUL_MAT_ID` `1,506/1,506` PASS; `0.00000000` KLD & bit-exact SHAs. Full V19 (`PR-24..PR-27`) cuts `mul_mat_q_few_wmma` GPU time **`-16.51%` (`9.200 -> 7.681 ms`)** (`IQ2_S -26.59%`, `IQ2_XS -26.00%`, `IQ2_XXS -25.93%`, `IQ3_XXS -16.27%`) and dispatches **`1,538 -> 1,442` (`-96`)**, lifting counterbalanced ABBA **`d=8K +7.41%` (`135.74 tok/s`)**, **`d=48K +5.21%` (`96.40 tok/s`)**, **`d=90K +5.84%` (`86.30 tok/s`)**, **`warm_agent_16k +6.27%`** (`-4.65%` energy), **`diverse +4.37%`** (`-3.21%` J/tok), and Gate 4A wall **`-4.20%`** (`-5.01%` energy).

#### PR-28 (`20c-1` + `20c-1b` — V20 Promoted): Fuse K/V `short_conv(K=4, S=1, Ts<=8)` into Parallel Warp-Per-Head `qkv_conv_fwht_set_rows_f32`
- **Commits (on `v20-opt`):** `aa9d3eba6`, `710d26606` (`v20_release/patches/0001-*.patch`, `0005-*.patch`) | **Files (5):** `ggml/src/ggml-cuda/norm.cuh`, `ggml/src/ggml-cuda/norm.cu`, `ggml/src/ggml-cuda/fusion.cuh`, `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/ggml-cuda.cu`
- **Summary:** Defers clean K/V `short_conv(K=4, S=1, Ts<=8)` (both static SWA and head-wise dynamic Full-Attention taps) with channel-span disjointness checks and fuses them directly into parallel warp-per-(head,token) `qkv_conv_fwht_set_rows_f32`, eliminating `-80` SWA dispatches/pass plus dynamic Full-Attention coverage.
- **Verification:** **`0 B` spill** (`12/12` kernels, `max_VGPR=67`, `0 B` LDS) on `gfx1201`; `SET_ROWS`, `RMS_NORM`, `L2_NORM`, `CONCAT` `100%` PASS; `0.00000000` KLD & bit-exact SHAs; `40.0` fused calls/pass (`0.112 ms`) in live `rocprofv3`.

#### PR-29 (`20c-2` — V20 Promoted): Fuse `attn_sink_proj` BF16 Matvec into Multi-Role `mul_mat_k16_l2_clip_sinks_f32`
- **Commit (on `v20-opt`):** `0be57d49b` (`v20_release/patches/0002-*.patch`) | **Files (3):** `ggml/src/ggml-cuda/inkling2.cuh`, `ggml/src/ggml-cuda/inkling2.cu`, `ggml/src/ggml-cuda/fusion.cu`
- **Summary:** Chains all `48/48` `attn_sink_proj` (`BF16 × F32`, `ncols <= 8`) matvecs into `mul_mat_k16_l2_clip_sinks_f32` using extra Y-grid blocks (overlapping the 24 sink rows on idle CUs) with exact `warp_reduce_sum<16>` + `asm volatile` + `__fadd_rn` bit-exactness.
- **Verification:** **`0 B` spill** (`32/32` kernels, `max_VGPR=90`, `640 B` LDS) on `gfx1201`; `MUL_MAT`, `L2_NORM` `100%` PASS; `0.00000000` KLD & bit-exact SHAs; eliminates `-48` dispatches/pass (`48.0/pass`, `0.224 ms` in live `rocprofv3`).

#### PR-30 (`20c-3` — V20 Promoted): Fuse `topk_moe(128, sigmoid)` into `quantize_topk_moe_mmq_few_wmma_id_q8_1`
- **Commit (on `v20-opt`):** `c899de0d9` (`v20_release/patches/0003-*.patch`) | **Files (5):** `ggml/src/ggml-cuda/quantize.cuh`, `ggml/src/ggml-cuda/quantize.cu`, `ggml/src/ggml-cuda/mmq-few.cuh`, `ggml/src/ggml-cuda/mmq-few.cu`, `ggml/src/ggml-cuda/fusion.cu`
- **Summary:** Computes bit-exact `topk_moe_cuda<128, has_bias>` (1 warp/token for `n_tokens <= 8`, block `(0,0)` writes global `ids`/`weights`, LDS `s_ids` feeds expert grouping directly) at the top of `quantize_topk_moe_mmq_few_wmma_id_q8_1` (`256` threads/block).
- **Verification:** **`0 B` spill** (`4/4` kernels, `max_VGPR=44`, `1,552 B` LDS) on `gfx1201`; `MUL_MAT_ID`, `SOFT_MAX`, `ARGSORT`, `GET_ROWS` `100%` PASS; `0.00000000` KLD & bit-exact SHAs; eliminates `-41..43` `topk_moe_cuda` dispatches/pass (`43.3/pass`, `0.286 ms` in live `rocprofv3`).

#### PR-31 (`20c-4` — V20 Promoted): Fuse Standalone `FWHT(64/128)` + Quantized `SET_ROWS(Q4_0/Q8_0/F16)`
- **Commit (on `v20-opt`):** `9c8709912` (`v20_release/patches/0004-*.patch`) | **Files (3):** `ggml/src/ggml-cuda/fwht.cuh`, `ggml/src/ggml-cuda/fwht.cu`, `ggml/src/ggml-cuda/fusion.cu`
- **Summary:** Fuses standalone `FWHT(64/128) -> [RESHAPE/VIEW*] -> SET_ROWS(Q4_0/Q8_0/F16)` into `fwht_set_rows_f32<N, dst_type>`, eliminating standalone `fwht_cuda` + `k_set_rows_quant` pairs across DSpark draft KV cache writes.
- **Verification:** **`0 B` spill** (`6/6` kernels, `max_VGPR=21`, `0 B` LDS) on `gfx1201`; `MUL_MAT`, `SET_ROWS` `100%` PASS; `0.00000000` KLD & bit-exact SHAs. Full V20 (`PR-28..PR-31`) cuts live `rocprofv3` dispatches **`1,483 -> 1,307` (`-176`)** at `d=8K` (`-9.56%` CP gap, `-3.06%` wall) and **`1,442 -> 1,307` (`-135`)** at `d=65K` (`-9.36%` gap, `-2.33%` wall), lifting counterbalanced ABBA **`d=8K +2.26%` (`138.78 tok/s`)**, **`d=48K +2.38%` (`98.90 tok/s`)**, **`d=88K +2.55%` (`81.58 tok/s`)**, **`warm_agent_16k +2.89%`** (`-1.54%` energy), **`diverse +4.33%` (`100.39 tok/s`, `-4.33%` J/tok)**, and Gate 4A 12-task wall **`-2.64%`** (`-2.30%` energy).

---

## 4. Hygiene & Sign-Off Checklist Before Pushing Upstream

- [x] Rebased cleanly on `ggml-org/llama.cpp` `origin/master` (`ebbaef190`) in isolated staging clone (`neon-bonsai-lab:~/workspace/upstream-pr-staging/llama.cpp`).
- [x] Zero `BAKI` / `LLAMA_BAKI` / temporary debug env vars in any PR branch (only optional `GGML_CUDA_INKLING2_FUSE_DISABLE` debug toggle in PR-5b/PR-6 — can be stripped in 1 minute if reviewers prefer).
- [x] All HIP / RDNA 4 / WMMA paths guarded under `#if defined(GGML_USE_HIP)`, `#if defined(AMD_WMMA_AVAILABLE)`, and/or `GGML_CUDA_CC_IS_RDNA4(cc)`.
- [x] `0 B` register spill verified via `llvm-readelf --notes` (`gfx1201`) on all new/modified kernels across all PRs (`PR-1..PR-31`).
- [x] `100%` `test-backend-ops` (`27,484/27,484` on `PR-1..PR-6`, plus full re-verification on `PR-7..PR-31`) & `test-chat` PASS + canonical `llama-bench` and live `rocprofv3` before/after measured on BAKI RX 9070.
- [ ] **Awaiting explicit user sign-off** before pushing branches to a GitHub fork or opening public PRs against `ggml-org/llama.cpp`.
