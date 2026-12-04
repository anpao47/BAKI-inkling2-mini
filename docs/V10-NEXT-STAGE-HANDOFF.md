# V10 Next-Stage Optimization Handoff — BAKI Inkling 2 Mini (`gfx1201`)

**Created:** 2026-12-04  
**Baseline to Beat:** Promoted **V9 (`v9_depthmix_k16_iq_gfx1201`, commit `c54c96a0626092b4ae92f3331699c2228aab4eb3`, tree `bc64328a8397234eb07cff6a59bd1fadb48afced`)**  
**Goal:** Push **Inkling 2 Mini** (`ISTA-DASLab GSQ-RCO IQ3_S` + `DSpark Q8_0` drafter) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM) below **`~19.5 s`** on 96K Hermes 20-turn wall (down from `30.69 s` in V3 → `21.74 s` in V8 → `20.64 s` in V9) and lift steady-state decode above **`80+ tok/s`** by attacking the **exact post-V9 bottlenecks** exposed in V9's clean `rocprofv3` audit — while introducing the **refreshed V10 fixed-token & KLD benchmark harness** so valid non-bit-exact wins are no longer masked by single-seed stochastic length drift.

---

## 1. Refreshed V10 Benchmark & KLD Harness (`v10_bench_harness.py`)

### Why We Refreshed the Benchmark Suite After V9
1. **Stochastic length-drift noise:** The legacy 20-turn Hermes fixture (`temperature=0.6`, ~1,116 tokens) blocked valid non-bit-exact optimizations (e.g., Phase 7D WMMA MoE `-24%` MoE kernels / `+13.3%` `short_decode`; Phase 9A-1 SWA WMMA `+5.3%` `short_decode`) because small FP16 rounding differences shifted output length by `±2–5%`.
2. **Workload balance:** 67% of the legacy 20-turn fixture is shallow TTFT (`< 16K`), whereas real Hermes coding/agent sessions run warm `16K–64K` prefixes with medium appends (`+1.5K`) and substantial multi-hundred-token decodes (as reflected in the 12-task quality suite, which improved `-7.30%` in V9 vs `-5.08%` on 20-turn wall).
3. **Fast logprob/KLD separation of rounding vs. bugs:** Phase 9B-2's `0.41` logprob shift (which broke `code_2_csv_reconciler`) showed we need a fast teacher-forced top-16 logprob / KL-divergence gate to immediately distinguish harmless FP16 rounding (`KL < 1e-3`, `max |Δlp| < 5e-3`) from real compute-buffer/layout bugs (`|Δlp| > 0.05`).

### Harness Locations & Usage
- **BAKI script:** `/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/bin/v10_bench_harness.py` (sanitized copy tracked in `scripts/v10_bench_harness.py`)
- **Cached CPU ground-truth probes (8 teacher-forced probes, `-ngl 0 --device none -ctk f16 -ctv f16 -fa off`):** `/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/cache/cpu_gt_probes.json`
- **Legacy harnesses (`abba_runner.py`, `phase3_qualify.py`) remain untouched** and continue to serve as final promotion gates (`12/12` coding+admin, `3/3` 87.5K needles, `10`-cycle soak, `6/6` 120K needles).

```bash
# Counterbalanced ABBA screening with fixed-token matrix + warm agent loop + KLD vs CPU & Arm A:
python3 /home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/bin/v10_bench_harness.py \
  --mode abba \
  --base-env /home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/config/daily_hermes_default.env \
  --base-dir /home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit \
  --ref-probes /home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/cache/cpu_gt_probes.json \
  --override-b "SERVER_BIN=<cand_bin>/llama-server" \
  --override-b "SERVER_LD_LIBRARY_PATH=<cand_bin>:/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/lib" \
  --label "<exp_name>" \
  --out-dir "/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/runs/<exp_name>"
```

### Promoted V9 (`c54c96a06`) Baseline on Refreshed V10 Harness
Verified `build 12864 (c54c96a06)`, `min_free_vram = 1,962.23 MiB`, `gtt_delta = 14.19 MiB`, peak junction `79 °C`:

| Benchmark Section | Promoted V9 (`c54c96a06`) Baseline |
|---|---|
| **`fixed_d8k`** (`8,225` → fixed `256` tok, DSpark) | `pp = 2,211.25 tok/s`, `tg = 77.88 tok/s` (`12.79 ms/tok`), `E = 1,368.7 J` (`sha=be0e299637369fa3`) |
| **`fixed_d48k`** (`49,193` → fixed `256` tok, DSpark) | `pp = 1,683.40 tok/s`, `tg = 70.52 tok/s` (`14.12 ms/tok`), `E = 6,418.5 J` (`sha=608b024481d6a1fc`) |
| **`fixed_d90k`** (`92,201` → fixed `256` tok, DSpark) | `pp = 1,336.05 tok/s`, `tg = 72.30 tok/s` (`13.78 ms/tok`), `E = 13,548.8 J` (`sha=8e3cf23d90759e70`) |
| **`warm_agent_16k`** (`16,414` cached + `4× (+1.5K → 256)`) | `prime_pp = 2,097.0 tok/s`, **`wall = 19.341 s`**, `mean_ttft = 1,021.2 ms`, **`mean_tg = 66.22 tok/s`** (`15.06 ms/tok`), `E = 3,855.6 J` (`3.765 J/tok`) |
| **`diverse_fixed_decode`** (`4 × 192 = 768` fixed tok) | **`agg_tg = 72.78 tok/s`** (`13.74 ms/tok`), `E = 2,256.7 J` (`2.939 J/tok`) |
| **`kld_vs_cpu_ref`** (`8` teacher-forced probes, top-16) | **`8/8` (100%) top-1 exact**, `mean |Δlp| = 0.0250` (`max = 0.1422`), `mean KL = 0.00492` (`max = 0.02935`) |
| **Untimed `llama-bench`** (`q8_0/q4_0`, `ub=1024`, `-r 3`) | `pp1024 = 2,688.9`, `tg128 = 65.87`, `pp1024@d8K = 2,230.1`, `tg128@d8K = 63.43`, `pp1024@d64K = 1,166.8`, `tg128@d64K = 53.80`, `pp5@d8K = 168.78`, `pp5@d64K = 148.94 tok/s` |

---

## 2. Clean V9 `rocprofv3` Kernel Profile (Captured 2026-12-04 on `c54c96a06`)

Raw SQLite traces and parsed summary saved on BAKI at `/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/v9_rocprof_baseline/v9_rocprof_summary.json`.

### A. Steady-State Prefill (`pp1024 @ d=0`: `367.37 ms` GPU / `383.50 ms` wall, `95.8%` GPU util, `4,561` dispatches)
*Down from V8's `388.16 ms` GPU / `404.03 ms` wall / `4,708` dispatches (`-20.79 ms` GPU, `-147` dispatches).*

| Bucket | Time (`ms`) | Share | Calls | Top Kernels (`vgpr / lds / spill`) |
|---|---:|---:|---:|---|
| **`MMQ_IQ_MoE`** (`J=64`) | `146.74` | `39.94%` | `111` | `IQ4_NL` `42.58 ms` (45), `IQ3_XXS` `26.62 ms` (14), `IQ3_S` `19.69 ms` (10), `IQ2_S` `18.15 ms` (7), `IQ2_XXS` `15.72 ms` (8), `IQ2_XS` `15.05 ms` (6), `IQ1_S` `6.55 ms` (3) — **all `0 B` spill** |
| **`Elementwise_Glue`** | `67.13` | `18.27%` | `3,032` | `mm_ids_helper<8>` `6.99 ms` (96), `concat_cont` `6.36 ms` (101), `k_bin_bcast<add>` `5.91 ms` (344), `quantize_mmq_q8_1` `5.85 ms` (214), `concat_non_cont` `5.73 ms` (192) |
| **`MMQ_KQuant_Dense`** (`J=128`) | `55.30` | `15.05%` | `193` | `Q6_K` `41.26 ms` (119, `vgpr=216, lds=57,856 B` → **1 CTA/CU!**), `Q5_K` `8.44 ms` (44, `lds=57,856 B`), `Q4_K` `5.60 ms` (30) |
| **`Inkling2_Custom`** | `36.60` | `9.96%` | `456` | `situ_f32_vec4` `8.45 ms` (48), `mul_mat_k16_f32<32>` `8.42 ms` (48, down from `16.92 ms`!), `moe_weighted_reduction` `6.65 ms` (48), `depth_mix_f32` `5.73 ms` (88) + planar (32) |
| **`FlashAttention`** | `33.16` | `9.03%` | `48` | **`flash_attn_ext_f16<128,128,16,4>` (`33.16 ms`, `vgpr=256, lds=24,064 B, spill=124 B`!!)** |
| **`rocBLAS_GEMM`** | `20.89` | `5.69%` | `592` | `MT128x256x8` `7.02 ms` (192), `MT64x64x16` `6.03 ms` (96), `MT256x128x8` `4.58 ms` (48) |

### B. Steady-State Decode/Verify (`pp5 @ d=8192`: `20.41 ms` GPU / `30.23 ms` wall, **`67.5%` GPU util**, `2,598` dispatches; untimed wall `29.62 ms` → **`9.21 ms` host/launch bubble!**)
*Down from V8's `22.35 ms` GPU / `2,760` dispatches (`-1.95 ms` GPU, `-162` dispatches).*

### C. Long-Context Decode/Verify (`pp5 @ d=65536`: `24.07 ms` GPU / `34.83 ms` wall, **`69.1%` GPU util**, `2,599` dispatches; untimed wall `33.57 ms` → **`9.50 ms` host/launch bubble!**)

| Bucket | `d=8192` (`ms` / `%`) | `d=65536` (`ms` / `%`) | Calls | Top Kernels (`d=8192` / `d=65536`, `vgpr / spill`) |
|---|---:|---:|---:|---|
| **Host/Launch Bubble (CPU)** | **`~9.21 ms` (`31%` wall!)** | **`~9.50 ms` (`28%` wall!)** | `2,599` | Uncaptured `2,599` kernel launches/step (HIP Graph capture/replay not active on `pp5`!) |
| **`MMVQ_MoE`** | `4.86` (`23.8%`) | `4.95` (`20.6%`) | `64` | `IQ4_NL<rpb=8>` `2.72 ms` (45, `72/0`), `IQ2_S` `0.88 ms` (7, down from `1.41 ms`!), `IQ2_XS` `0.80 ms` (6, down from `1.10 ms`!), `IQ1_S` `0.24 ms` (3) |
| **`MMQ_IQ_MoE`** (`J=16`) | `4.15` (`20.3%`) | `4.17` (`17.3%`) | `32` | **`IQ3_XXS` `1.65 ms` (14), `IQ3_S` `1.26 ms` (10), `IQ2_XXS` `1.23 ms` (8)** — falling through to `J=16` instead of `MMVQ`! |
| **`FlashAttention`** | `1.50` (`7.4%`) | `4.76` (`19.8%`) | `88` | Global V8 native `Q8_0/Q4_0` WMMA (`0.62 → 3.83 ms`, 8, `spill=8 B`); 40 SWA `flash_attn_tile` (`0.79 → 0.84 ms`, `spill=32 B`) + 40 combine |
| **`Elementwise_Glue`** | `3.59` (`17.6%`) | `3.72` (`15.5%`) | `1,638` | `mul_mat_f<bf16>` `0.42 ms` (64), `rms_norm` `0.28 ms` (154), `quantize_mmq_few` `0.27 ms`, `short_conv` `0.47 ms` (176) |
| **`MMQ_Few_WMMA_Dense`** | `2.98` (`14.6%`) | `3.07` (`12.8%`) | `193` | `Q6_K` `1.80 ms` (119), `Q5_K` `0.70 ms` (44), `Q4_K` `0.48 ms` (30) — all `0 B` spill |
| **`Inkling2_Custom`** | `1.86` (`9.1%`) | `1.91` (`7.9%`) | `456` | `loop_ctrl_up` `0.50 ms` (96), `depth_mix` `0.62 ms` (120), `loop_ctrl_down` `0.39 ms` (96) |
| **`MMVQ_Dense`** | `1.18` (`5.8%`) | `1.20` (`5.0%`) | `48` | `output` `Q5_K` `0.73 ms` (1), `Q8_0` `0.28 ms` (29) |
| **`KV_Dequant`** (40 SWA) | `0.28` (`1.4%`) | `0.29` (`1.2%`) | `80` | `dequantize_block_q8_0` `0.15 ms` (40) + `q4_0` `0.13 ms` (40) |

---

## 3. Prioritized V10 Optimization Roadmap (Strict Order `10A → 10B → 10C → 10D`)

### Phase 10A — Two High-Impact Structural Breakthroughs (100% Bit-Exact Potential)
1. **10A-1: Diagnose & Fix RDNA 4 `MMA_F16` (`indexed_bias`) Compute-Buffer Layout Sensitivity → Unlock `9B-2` (`0` Reallocs, `+11%` 95K Prefill / `+8%` 95K Decode):**
   - We already isolated in Phase 9D that `notes/v9_9b2_multiplan_narrowed_alloc_deps.patch` (`0` reallocs, `1,945 MiB` free 96K / `1,028 MiB` free 128K `ub512_q8q8`) drops to **`0.000000` logprob diff** vs V9 when `GGML_CUDA_FA_INDEXED_BIAS_FALLBACK=1` is set.
   - Audit `fattn-mma-f16.cuh` (`indexed_bias` tile/padding/stride loads) and `fusion.cu` (`add_alloc_dep` / aliasing hazards for `FA` inputs). Fix the root bug, verify `0.000000` diff on `v10_bench_harness.py` probes AND `12/12` coding+admin, then re-apply `9B-2`.
2. **10A-2: Audit & Unlock HIP Graph Replay on Decode/Verify (`~9.2–9.5 ms/step` = `28–31%` Host Launch Bubble!):**
   - Run `GGML_CUDA_GRAPH_DEBUG=1` on `llama-server` (DSpark decode) and `llama-bench pp5` to see exactly why `ggml_cuda_graph` (`GGML_HIP_GRAPHS=ON` is already compiled in!) fails to capture or re-captures every verify step (e.g., `cgraph->nodes[0]` key, `node_props` changes on KV/pos/DSpark variable draft length `1..5`, or `mul_mat_id_needs_sync`).
   - Supporting a small LRU of HIP graph keys/shapes for `n_tokens in {1..5}` (with `hipGraphExecKernelNodeSetParams` or device-side position/KV-len updates) could recover **`5–8 ms/step`** — a potential **`+20–30%` bit-exact decode speedup (`71 → 85–95+ tok/s`)**!

### Phase 10B — Bit-Exact Decode & Prefill Kernel Wins
1. **10B-1: Add/Enable `MMVQ` Batch=`1..5` for `IQ3_XXS`, `IQ3_S`, `IQ2_XXS` (`4.15 ms`, `20.3%` of GPU Decode):**
   - Currently these 3 MoE types fall through to `MMQ<J=16>` (wasting `11/16` columns!). Combine with V9's `ggml_cuda_iq_negate_nonzero_u8x4` fast sign negation. Expected: `-1.0 to -1.5 ms/step` bit-exact decode win.
2. **10B-2: Eliminate `124 B` VGPR Spill in Prefill `flash_attn_ext_f16<128,128,16,4>` (`33.16 ms`, `9.03%` of `pp1024`):**
   - `v9_rocprof_summary.json` revealed `vgpr=256, scratch_size=124 B` on the prefill WMMA FlashAttention kernel (`indexed_bias=true`). Reducing register pressure (`__launch_bounds__` / splitting `indexed_bias` scalar preload / hoisting loop invariants) to `0 B` spill could cut `33.16 ms` substantially while remaining bit-exact.
3. **10B-3: `MMQ<Q6_K, J=128>` (`41.26 ms`, `11.23%` of `pp1024`, `lds=57,856 B` = 1 CTA/CU) & `MMQ<IQ4_NL, J=64>` (`42.58 ms`):**
   - Inspect why `Q6_K J=128` consumes `57.8 KiB` LDS (forcing 1 CTA/CU on 64 KiB RDNA 4 LDS); evaluate smaller LDS tile / `J=64` or `Q6_K` WMMA prefill if LDS drops below `32 KiB` (doubling CU occupancy to `2` CTAs/CU!).

### Phase 10C — Non-Bit-Exact High-Reward Re-Evaluation (Using Refreshed V10 Fixed-Token + KLD Gates)
1. **10C-1: Re-evaluate Phase 7D RDNA 4 WMMA MoE (`notes/v7_experimental_phase7d_wmma_moe.patch`)** with `v10_bench_harness.py` (`--mode abba` + CPU KLD gate + `12/12` coding+admin): verify KLD vs CPU (`mean KL < 0.005`), measure true fixed-token `d8k`/`d48k`/`d90k`/`warm_agent_16k`/`diverse_fixed_decode` speedups without length-drift bias.
2. **10C-2: Re-evaluate 40 SWA=1024 Native QKV FlashAttention (`9A-1` WMMA or `ncols2=4` tiled QKV)** using the same KLD + fixed-token gate (`-160` launches/step + `-0.4 ms` GPU).

### Phase 10D — Qualification, Promotion & Sync
- Gate every kept optimization on `v10_bench_harness.py --mode abba` (clean net win on fixed-token `ms/tok`, `J/tok`, `warm_agent_16k`, and `kld_vs_ref`), followed by full legacy qualification (`test-backend-ops`, 96K `ABBA --suite full`, 64K desktop `ABBA`, `12/12` quality, `10`-cycle soak, `6/6` 120K needles, `min_free_vram >= 1,000 MiB` on 96K/128K).
