# V12 Next-Stage Optimization Handoff — KV `FWHT + SET_ROWS` Fusion & `copyBuffer` Elision (2026-12-05)

**Starting Baseline (Promoted & Immutable V11):**
- **Release:** `v11_q8cache_fusions_shortconv_gfx1201`
- **Commit:** `b5fc20d6f87ca8771a6a636a1ebc00d62d16dc95` (Build `12874`, Tree `f6aee6c7be6c185c2202cee682f2ef33561f36bc`)
- **Daily Profile (`config/daily_hermes_default.env`):** `v11_profile_96k_b2048_ub1024_default.env` (`96K / b2048 / ub1024 / K=q8_0 / V=q4_0 / DSpark Q8_0 n_max=4`)
- **Target Hardware:** BAKI (`AMD Radeon RX 9070`, `gfx1201`, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM, ROCm `10.3.0a20261126`)
- **Build Host:** `neon-bonsai-lab` (`ssh inkling-lab`, `-j3` max, worktree `~/workspace/inkling2-optimization/wt-phase2-exp`, build dir `~/workspace/inkling2-optimization/build-phase2-exp-gfx1201`)

---

## 1. Post-V11 `rocprofv3` Baseline & Honest Upside Budget

From [`v11_release/v11_rocprof_summary.json`](../v11_release/v11_rocprof_summary.json) and SQLite trace inspection of the single timed pass:

| Regime | Dispatches | GPU Time | Wall Time | CP / Host Gap | GPU Util |
|---|---:|---:|---:|---:|---:|
| **`pp1024`** | `3,448` (`-1,052` vs V10) | `347.316 ms` | `359.686 ms` | `12.370 ms` | `96.6%` |
| **`pp5_d8192`** | `1,989` (`-437` vs V10) | `20.367 ms` | `27.409 ms` | `7.042 ms` (`~3.54 µs/disp`) | `74.3%` |
| **`pp5_d65536`** | `1,990` (`-437` vs V10) | `23.653 ms` | `30.734 ms` | `7.080 ms` (`~3.56 µs/disp`) | `77.0%` |

### Exact Target Breakdown (Verified Directly From V11 `rocprofv3` SQLite Traces)

1. **Target 1 (`Phase 12A`) — KV `FWHT + Quantized SET_ROWS` Fusion (`-94..96` dispatches/step):**
   - `pp5_d8192`: `94` `k_set_rows_quant` calls = **`0.294 ms` GPU + `~0.33 ms` CP gap ≈ `0.62 ms/step`** (`~2.3%` of `27.41 ms` wall):
     - `47×` `k_set_rows_quant<Q8_0>` (`0.093 ms`) immediately after `rms_norm_fwht64_f32` (quantizing `K` from `l2_clip_fwht128_f32`).
     - `47×` `k_set_rows_quant<Q4_0>` (`0.200 ms`) immediately after `K`'s `SET_ROWS` (quantizing `V` from `rms_norm_fwht64_f32`).
   - `pp1024`: `96` `k_set_rows_quant` calls = **`1.152 ms` GPU + `~0.34 ms` CP gap ≈ `1.5 ms/pass`** (`45–48×` Q8_0 `0.347 ms` + `47–48×` Q4_0 `0.805 ms`).
   - Also eliminates F32 write + F32 read of intermediate `Kcur` and `Vcur` tensors when `SET_ROWS` is the sole consumer.

2. **Target 2 (`Phase 12B`) — `__amd_rocclr_copyBuffer` Elision / Folding (`80` calls/step in `pp5_d8192`, `232` calls/pass in `pp1024`):**
   - Verified call-site contexts from the single-pass `pp5_d8192` and `pp1024` traces:
     - **Site 2a (`40` calls in `pp5` = `0.044 ms` GPU + `~0.14 ms` CP; `40` calls in `pp1024` = `1.147 ms` GPU):** `short_conv_f32<false, false, false> -> [copyBuffer] -> loop_ctrl_fused_f32` (in `pp5`) / `-> concat_cont` (in `pp1024`). Originates from `cpy.cu:521` contiguous D2D `cudaMemcpyAsync`.
     - **Site 2b (`39` calls in `pp5` = `0.051 ms` GPU + `~0.14 ms` CP; `39` calls in `pp1024` = `0.420 ms` GPU):** `depth_mix_f32<192, 4, false> -> [copyBuffer] -> depth_mix_f32 / rms_norm_mul_q8_1_f32`. Originates from `cpy.cu:521` contiguous D2D `cudaMemcpyAsync`.
     - **Site 2c (`104` calls in `pp1024` ONLY = `0.837 ms` GPU + `~0.37 ms` CP):** `short_conv_copy_past_f32 -> [copyBuffer] -> short_conv_f32` (`88 + 16 = 104` calls) — Phase `11C-2`'s `stage_cur` `cudaMemcpyAsync` (`fusion.cu:3069`) triggered when `gallocr` aliases `dst->data == cur->data` for `Ts > 64`.
     - *(Remaining `48` calls in `pp1024` = `0.068 ms` are tiny `k_get_rows_float -> [copyBuffer]` copies; `1` call = `0.003 ms` is final `softcap_f32 -> [copyBuffer]` logits copy.)*
   - Total `12B` ceiling: **`-79` dispatches/step (`~0.38 ms/step`, `~1.4%` off `pp5_d8192`)** and **`-183` dispatches/pass (`~2.4–3.0 ms/pass` off `pp1024`)**.

3. **Combined Realistic V12 Ceiling:**
   - Decode (`pp5_d8192`): **`-173` dispatches/step (`1,989 -> ~1,816`)**, **`~0.9–1.1 ms/step` (`~3.3–4.0%` wall reduction, `27.41 -> ~26.3–26.5 ms/step`)**, pushing `d8k` decode toward `~92–94 tok/s` and `warm_agent_16k` wall toward `~16.9–17.1 s`.
   - Prefill (`pp1024`): **`-279` dispatches/pass (`3,448 -> ~3,169`)**, **`~3.5–4.5 ms/pass` (`359.7 -> ~355 ms`)**, or up to `~8–9 ms/pass` if `12C` also folds the `101` `concat_cont` (`6.43 ms`) calls safely within VRAM limits.

---

## 2. Hard Guardrails & Critical Constraints

- **Build & git strictly on `neon-bonsai-lab` (`ssh inkling-lab`, `-j3` max):**
  - Create a new branch `v12-exp` from immutable V11 `b5fc20d6f87ca8771a6a636a1ebc00d62d16dc95` in `~/workspace/inkling2-optimization/wt-phase2-exp`.
  - Use inline commit identity `git -c user.name=neonlab -c user.email=neonlab@local commit`.
  - Always transfer compressed `.tar.gz` bundles (`llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`) to `/home/asens/.gemini/antigravity/scratch/inkling2-v12-staging/bins/` and verify SHA-256 before running.
- **Single GPU job at a time on BAKI.** Never modify immutable V1–V11 releases, `~/.ssh/config`, `~/.ssh/known_hosts`, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
- **CRITICAL 128K VRAM HEADROOM GUARDRAIL (`>= 1,000 MiB` free):**
  - On V11, the two 128K profiles sit at **`1,024.91 MiB` (`q8q8`)** and **`1,043.41 MiB` (`q8q4`)** free VRAM — only **`24.9 MiB` and `43.4 MiB`** above the hard `1,000 MiB` floor!
  - Therefore, **NO V12 optimization may increase peak VRAM by `> 10 MiB`** (and ideally `<= 0 MiB`). In particular, **never** add broad `ggml_cgraph_add_alloc_dep` edges that prevent buffer reuse across layers without immediately checking 128K `min_free_vram_mib`!
- **Register spill & 1-ULP discipline:**
  - Every new/modified kernel MUST have **`0 B` private scratch spill** (`llvm-readobj --notes` `.private_segment_fixed_size: 0`).
  - Inkling 2 Mini amplifies 1-ULP FP32 differences across 48 MoE router layers: match exact upstream FP32 rounding (`fmaf`, `__fmul_rn`, `d_inv = 127.0f / amax`, and `set-rows.cu`'s exact `quantize_f32_q8_0_block` / `quantize_f32_q4_0_block`) to maintain **`0.00000000` bit-exactness** vs V11 (`kld_vs_cpu <= 0.004034`, `8/8` top-1).
  - Never ship low-occupancy (`< 56` blocks on RX 9070) fused kernels; gate every kept step on **`v10_bench_harness.py --mode abba`** vs V11 (`b5fc20d6f`) + cached CPU KLD ref (`/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/cache/cpu_gt_probes.json`) and real-text `ms/verify_step`.
- **Do NOT repeat empirically rejected V9–V11 experiments:**
  - SWA Ring `ncols2=2` (`11A-3`, odd `gqa_ratio = 3`).
  - Low-occupancy `short_conv_moe_f32` / `unary_sigmoid_mul_q8_1_f32` (`11B-3`).
  - Fused merged `ffn_gate_up_exps + SiTU` in `mmvq_moe` / RDNA 4 `mul_mat_q` (`11C-1`).
  - DSpark `SPEC_DRAFT_N_MAX > 4` (`11C-3`, `n_max=4` decisively optimal).
  - `IQ2_XXS`/`IQ3_S`/`IQ3_XXS` `MMVQ` batch `1..5` (`10B-1`), zero-spill prefill FA tile halving (`10B-2`), `MMQ<Q6_K>` 2-CTA cap / MoE `J=32/128` (`10B-3`).

---

## 3. Phased Execution Plan (`12A -> 12B -> 12C -> 12D`)

### Phase 12A — Fused KV `FWHT + Quantized SET_ROWS` (`-94..96` Dispatches/Step)

**Goal:** Eliminate all `96` per-layer `k_set_rows_quant` dispatches and F32 `K`/`V` intermediate round-trips across both decode (`pp5`) and prefill (`pp1024`), for `Q8_0`, `Q4_0`, and `F16` KV cache types.

1. **Step 12A-0 (Graph Inspection — 5 min, no GPU run):**
   - Inspect `ggml/src/ggml-cuda/fusion.cu` (where `ggml_cuda_try_fuse_l2_clip_fwht128` and `ggml_cuda_try_fuse_rms_norm_fwht64` live, plus upstream `ggml_cuda_should_fuse_rope_set_rows` at lines `314–340` & `1079–1120`) and `ggml/src/ggml-cuda/set-rows.cu` (`k_set_rows_quant`, `quantize_f32_q8_0_block`, `quantize_f32_q4_0_block`).
   - Confirm exact node sequence in Inkling 2 (`src/models/inkling2.cpp:359-390`):
     - `K`: `L2_CLIP -> [FWHT<128>] -> VIEW(reshape to [1024, T]) -> SET_ROWS(k_cache, row_ids)`
     - `V`: `RMS_NORM(128) -> [FWHT<64>] -> VIEW(reshape to [1024, T]) -> SET_ROWS(v_cache, row_ids)`
   - Verify whether `Kcur` / `Vcur` have **any** consumer other than `SET_ROWS` (check `ggml_node_get_use_count`!). If `SET_ROWS` is the sole consumer, the F32 output buffer never needs to be written at all (and `gallocr` peak VRAM stays `<=` V11!).
   - Note: `Q` (`l2_clip_fwht128_f32`) does NOT go into `SET_ROWS` (it feeds `FLASH_ATTN_EXT` directly), so `Q` continues using existing `l2_clip_fwht128_f32`.

2. **Step 12A-1 (Kernel Implementation — `norm.cu`, `norm.cuh`, `fusion.cu`):**
   - Implement two fused kernels (with escape hatch `GGML_CUDA_FWHT_SET_ROWS_DISABLE=1`):
     - **`l2_clip_fwht128_set_rows<dst_t>`** (`dst_t ∈ {block_q8_0, half}` — covers `96K q8_0/q4_0`, `96K/128K q8_0/q8_0`, and `64K f16/f16`!):
       - Grid: `(n_head_kv = 8, n_tokens = T, 1)` (or `(n_head_kv * n_tokens)` — for `T=5`, `40` blocks; for `T=1024`, `8,192` blocks!).
       - Block: `32` threads (1 wave per head, identical to `l2_clip_fwht128_f32`, `~24 VGPRs`, `0 B` spill!).
       - Step 1: Run the **exact** strict-FMA `l2_clip + FWHT<128>` from `b0734ebcb` into 4 registers per thread (`reg[0..3]`).
       - Step 2: Store the 128 floats into a tiny `512 B` `__shared__ float smem[128]` (zero bank conflicts via `smem[tid * 4 + j]` or contiguous lane mapping; verify exact FWHT<128> output indexing!).
       - Step 3: Look up `row_idx = row_ids[t]` (handling `I64` row indices and `row_ids` broadcast stride identically to `k_set_rows_quant`!).
       - Step 4: Four threads (`tid < 4`) — or all 32 threads cooperatively (8 threads per 32-element block, using warp shuffle reduction of `amax` across 8 lanes -> zero serial loop!) — quantize the `4` contiguous 32-element blocks (`[0..31], [32..63], [64..95], [96..127]`) using the **exact** rounding of `quantize_f32_q8_0_block` / `__float2half` and store directly to `dst + row_idx * nb1 + head * (4 * sizeof(dst_t))`!
       - **Exactness check:** Match `quantize_f32_q8_0_block` in `set-rows.cu` line-for-line (`amax`, `d = amax / 127.0f`, `id = d ? 1.0f / d : 0.0f`, `roundf(x * id)`). Verify **`0.00000000`** on all 8 probes!
     - **`rms_norm_fwht64_set_rows<dst_t>`** (`dst_t ∈ {block_q4_0, block_q8_0, half}`):
       - Grid: `(n_head_kv = 8, n_tokens = T, 1)`, Block: `32` threads (1 wave per 128-element head = two 64-element FWHT halves = `4` contiguous 32-element quant blocks!).
       - Step 1: Run exact `rms_norm<128> + 2× FWHT<64>` into `512 B` `__shared__ float smem[128]`.
       - Step 2: Quantize the `4` contiguous 32-element blocks using exact `quantize_f32_q4_0_block` / `quantize_f32_q8_0_block` / `__float2half` and scatter to `dst + row_idx * nb1 + head * (4 * sizeof(dst_t))`.
   - **Important detail on `n_head_kv = 8, T = 5` (`40` blocks vs 56 CUs):**
     - Wait: `40` blocks is already what `l2_clip_fwht128_f32` (for K) and `rms_norm_fwht64_f32` (for V) launch today (`8 * 5 = 40` blocks), AND `k_set_rows_quant` ALSO launches only `T = 5` blocks (or `40` blocks)! So fusing them **cannot** reduce block count below V11 — it strictly removes `96` full kernel launches + `96` CP barriers + intermediate F32 traffic!
     - Even better (optional sub-check if `K` and `V` are adjacent in graph): check whether `47` layers hit (why `47` instead of `48` in `pp5_d8192`? Probably layer 0 or last layer differs slightly — check in Step 12A-0 so all `48/48` layers fuse!).

3. **Step 12A-2 (Gate for Phase 12A):**
   - `llvm-readobj --notes`: **`0 B` spill** on all `l2_clip_fwht128_set_rows` and `rms_norm_fwht64_set_rows` instantiations.
   - `test-backend-ops -b ROCm0 -o RMS_NORM -o L2_NORM -o SET_ROWS`: **100% PASS**.
   - 8-probe exactness (`GGML_CUDA_FWHT_SET_ROWS_DISABLE=1` vs `=0`): target **`0.00000000`** (`kld_vs_cpu <= 0.004034`, `8/8` top-1).
   - `rocprofv3` on `pp5_d8192` and `pp1024`: confirm `k_set_rows_quant` drops `94 -> 0` (or `96 -> 0`), total dispatches drop `-94..-96`, and `pp5_d8192` wall improves.
   - `v10_bench_harness.py --mode abba` vs V11 (`b5fc20d6f`) + 64K desktop (`f16/f16` KV) spot check + 128K `q8q8` (`q8_0/q8_0`) VRAM spot check (`min_free_vram >= 1,000 MiB`).
   - Commit cleanly on `v12-exp` only if clear net win!

---

### Phase 12B — `__amd_rocclr_copyBuffer` Audit & Elision (`-79` Dispatches/Step in `pp5`, `-183` in `pp1024`)

**Goal:** Identify the exact graph ops behind the `79` `cpy.cu:521` calls in `pp5_d8192` (`40` after `short_conv_f32` + `39` after `depth_mix_f32`) and the `104` `stage_cur` copies in `pp1024`, then elide or fold every one that wins ABBA without eating 128K VRAM headroom.

1. **Step 12B-0 (5-Minute Diagnostic Audit — MUST DO FIRST):**
   - Add a temporary env-gated `GGML_CUDA_COPY_AUDIT=1` print inside `cpy.cu:521` (and `ggml-cuda.cu` `GGML_OP_CPY` / `GGML_OP_CONT`) logging `node_idx, op, dst->name, src0->name, ne[0..3], nbytes, prev_op, next_op` on a single `pp5_d8192` and `pp1024` pass (`llama-bench -r 1`, `GGML_CUDA_DISABLE_GRAPHS=1`).
   - Classify all `79` calls in `pp5`:
     - **Hypothesis for Site 2a (`40×` `short_conv_f32 -> [copyBuffer] -> loop_ctrl_fused_f32`):** Likely `GGML_OP_CPY` or `GGML_OP_CONT` copying `attn_out` / `ffn_out` or populating `mix_stack` (`blocks.push_back(inpSA)` / `mix_stack` contiguous copy in `src/models/inkling2.cpp:176-195`).
     - **Hypothesis for Site 2b (`39×` `depth_mix_f32 -> [copyBuffer] -> depth_mix_f32 / rms_norm_mul_q8_1_f32`):** Likely `planar_dm` copying a `depth_mix` output into a contiguous slot or `GGML_OP_CONT` / `GGML_OP_CPY` when `depth_mix` feeds a second consumer.

2. **Step 12B-1 (Zero-Copy Pointer Forwarding or Dual-Writeback Fusion):**
   - **If a `copyBuffer` is a pure contiguous `CONT`/`CPY` whose source is NOT mutated before all consumers finish** (same pattern as V9's `planar_dm_resolve_ptr`!):
     - Zero-copy elide it in `fusion.cu` (forward consumers directly to `src0->data`), saving **both** the dispatch (`~3.5 µs` CP gap) **and** the DRAM copy (`0 B` extra VRAM, `0.00000000` bit-exact!).
   - **If `src0` IS overwritten in-place later (so a second copy in `dst` is genuinely required):**
     - Fuse a **dual-store write-back** (`dst1[idx] = val; if (dst2) dst2[idx] = val;`) directly into `short_conv_f32` (for Site 2a, `40` calls) and/or `depth_mix_f32` (for Site 2b, `39` calls)!
     - Writing the same register value to two addresses costs almost zero extra time (no second read of `src0` from DRAM, zero extra kernel launch, `0 B` spill, `0.00000000` bit-exact!).
   - Add escape hatch `GGML_CUDA_COPY_ELIDE_DISABLE=1`.

3. **Step 12B-2 (Site 2c — `pp1024` `104×` `stage_cur` `copyBuffer` = `0.837 ms`):**
   - Check why `cur->data == dst->data` happened `104` times in `pp1024` (`fusion.cu:3069`):
     - **WARNING:** Do **NOT** blindly add `ggml_cgraph_add_alloc_dep(cur, dst)` — on `128K` profiles (`1,024.9 MiB` free VRAM), preventing `cur`/`dst` buffer reuse could add `9.4–18.8 MiB` peak VRAM.
     - Test only if (a) `cur_scratch` in `ctx.pool()` ALREADY reserves a `9.4 MB` pool buffer anyway (meaning a single reusable `cur_scratch` vs `alloc_dep` has **net-zero** peak VRAM delta — verify empirically on `128k_ub512_q8q8`!), OR (b) skip Site 2c if it costs `> 5 MiB` VRAM for `< 1 ms/pass`.

4. **Step 12B-3 (Gate for Phase 12B):**
   - `0 B` spill, `test-backend-ops -b ROCm0 -o CPY -o CONT -o CONCAT`, **`0.00000000` bit-exactness** on 8 probes, `rocprofv3` confirms `copyBuffer` drops from `80 -> ~1` in `pp5_d8192` (and `232 -> <50` in `pp1024`), `v10_bench_harness.py --mode abba` vs `12A` checkpoint, AND **immediate 128K VRAM check** (`min_free_vram >= 1,000 MiB` on `128k_ub512_q8q8`).

---

### Phase 12C (Optional / Conditional) — `pp1024` `concat_cont` (`101` Calls, `6.43 ms`)

- **Only pursue if `12A + 12B` are clean wins and `128K` free VRAM stays `>= 1,020 MiB`.**
- In `pp1024`, `concat_cont<unsigned int, 1>` runs `101` times (`6.427 ms` GPU, `#16` kernel) building `mix_stack` (`src/models/inkling2.cpp:176-195`).
- Check why V9's planar `depth_mix` (`planar_dm_prepare`) didn't elide those `101` `concat_cont` calls during `pp1024` (`Ts = 1024`) — if it's simply a `Ts` threshold or view-stride guard, extending planar `depth_mix` to `Ts = 1024` could shave **`~5–6 ms/pass`** off `pp1024` with **0 MiB extra VRAM** and **`0.00000000` bit-exactness**!
- Gate strictly on `pp1024` + `v10_bench_harness.py --mode abba` + `128K` VRAM `>= 1,000 MiB`.

---

### Phase 12D — Go/No-Go Decision, Full Qualification, & Promotion (or Clean Pivot to URI Benchmark Suite)

1. **Go/No-Go Stop Rule (Before Running Full 12D Qualification):**
   - Compare final `v12-exp` HEAD against immutable V11 (`b5fc20d6f`) via `v10_bench_harness.py --mode abba`:
     - **PROMOTE V12** if: `kld_vs_cpu` `8/8` top-1 & `mean_kl < 0.005`, `0 B` spill, `min_free_vram >= 1,000 MiB` across all 5 profiles (including both 128K profiles), AND clear net win (`>= 1.0%` faster `warm_agent_16k` wall or `>= 0.5 ms/step` faster `pp5_d8192` + no regressions on prefill/decode/energy).
     - **DO NOT PROMOTE** if combined gain is `< 1.0%` / noise or breaches 128K `1,000 MiB` free VRAM — document findings cleanly, keep promoted V11 (`b5fc20d6f`), and pivot immediately to running the standard URI / Bonsai 2.5 benchmark suite against V11.

2. **Full Qualification Matrix (Required if Go):**
   - Clean non-dirty final build on `neon-bonsai-lab` (`-j3`): `llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`, SHA-256 verified transfer.
   - `test-backend-ops -b ROCm0 -o CONT -o CONCAT -o CPY -o SET_ROWS -o RMS_NORM -o L2_NORM -o PAD -o MUL_MAT -o MUL_MAT_ID -o FLASH_ATTN_EXT` (`100%` PASS).
   - `v10_bench_harness.py --mode abba` vs immutable V11 (`b5fc20d6f`) + cached CPU KLD ref (`8/8`, `mean_kl < 0.005`, `min_free_vram >= 1,000 MiB`, `gtt_delta <= 128 MiB`).
   - Legacy 96K full (`abba_runner.py --suite full`) & 64K desktop (`abba_runner.py --suite fast`) ABBA vs V11.
   - `phase3_qualify.py --mode quality` (`12/12` PASS).
   - `phase3_qualify.py --mode soak --cycles 10` (`3/3` 87.5K needles, `3/3` cancels, `10/10` cycles, `190/190` tools, `0` VRAM leak).
   - `run_128k_needles_120k.py` (`6/6` 120K needles across both 128K profiles, **`min_free_vram >= 1,000 MiB`**).
   - Post-V12 `rocprofv3` kernel audit (`pp1024`, `pp5_d8192`, `pp5_d65536`) -> `v12_rocprof_summary.json`.

3. **Promotion & Sync Checklist (Required if Go):**
   - Install to `candidates/cand14_v12_<slug>_gfx1201/bin/`.
   - Freeze immutable `releases/v12_<slug>_gfx1201/` (`chmod 444`, preserving V1–V11 untouched) with `git format-patch` patches from `b5fc20d6f..HEAD`, provenance, metadata, `v12_rocprof_summary.json`, `candidate_bin_SHA256SUMS`, and `SHA256SUMS`.
   - Create all 5 `config/v12_profile_*.env` files, repoint `config/daily_hermes_default.env`, create executable `scripts/rollback_daily_to_v11.sh`.
   - Back up `/home/asens/.local/share/hermes-inference-ui/run-model` -> `run-model.v11.bak`, update `run-model` (`bash -n` clean), verify **`RUN_MODEL_VERIFY_EXACT_OK`**, and run live zero-override smoke test on `daily_hermes_default.env`.
   - Sync sanitized docs (`docs/V12-PROMOTION-<date>.md`, updated `README.md`, `v12_release/` — zero binaries/GGUFs/raw logs/credentials) to `BAKI-inkling2-mini-repo` and push to `origin/main` via `~/.ssh/id_ed25519_baki_inkling2_github` (without modifying `~/.ssh/known_hosts` or `~/.ssh/config`).
   - Clean `/tmp` on BAKI and `neon-bonsai-lab`, and verify BAKI GPU idle return (`~57 MiB` VRAM, port `8091` closed, live Hermes `:9119` untouched).

---

## 4. Quick-Start References

- **Starter Kit Root:** `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit`
- **Immutable V11 Binaries:** `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/candidates/cand13_v11_q8cache_fusions_shortconv_gfx1201/bin/`
- **Immutable V11 Release & Provenance:** `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/releases/v11_q8cache_fusions_shortconv_gfx1201/`
- **Primary Benchmark Harness & CPU GT Ref:**
  - `/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/bin/v10_bench_harness.py`
  - `/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/cache/cpu_gt_probes.json`
- **Fast 8-Probe Exactness Helper:** `/home/asens/.gemini/antigravity/scratch/inkling2-v11-staging/scripts/check_probes.py`
- **Legacy ABBA / Quality / Soak / 128K Needles:**
  - `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/abba_runner.py`
  - `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/phase3_qualify.py`
  - `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/run_128k_needles_120k.py`
- **Post-V11 `rocprofv3` Summary & SQLite Traces:**
  - [`v11_release/v11_rocprof_summary.json`](../v11_release/v11_rocprof_summary.json)
  - `/home/asens/.gemini/antigravity/scratch/inkling2-v11-staging/results/11d_final_b5fc20d6f/v11_rocprof/`
