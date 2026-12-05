# V11 Next-Stage Optimization Handoff — BAKI Inkling 2 Mini (`gfx1201`)

**Created:** 2026-12-04  
**Baseline to Beat:** Promoted **V10 (`v10_multiplan_wmma_swa_gfx1201`, commit `3f7f38f4827f1bd6bb7f1e82803c917f2c0ca052`, build `12868`, tree `0c55b103ee7a9071e9b024f549b94327a6bf1a24`)**  
**Goal:** Push **Inkling 2 Mini** (`ISTA-DASLab GSQ-RCO IQ3_S` + `DSpark Q8_0` drafter) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, ROCm `10.3.0a20261126`) below **`26.0 ms/step`** on `pp5_d8192` (down from V9 `30.23 ms` → V10 `28.82 ms`), push `warm_agent_16k` wall below **`17.0 s`** (down from V9 `19.30 s` → V10 `18.13 s`), lift steady-state decode toward **`90–95+ tok/s`**, and shave **`15–25 ms/pass`** off `pp1024` prefill — by attacking the **exact post-V10 dispatch wall (`9.41 ms/step` = 32.7% of wall across `2,426` dispatches)** and top remaining kernel hotspots exposed by V10's `rocprofv3` audit.

---

## 1. Host Topology, Build Discipline, & Safety Invariants

- **Build / Source / Git VM:** `neon-bonsai-lab` (`ssh inkling-lab`, user `neonlab`, 6 vCPUs, 7.7 GiB RAM, 0 swap — **ALWAYS cap builds to `-j3` max**).
  - Worktree: `~/workspace/inkling2-optimization/wt-phase2-exp` (create branch `v11-exp` directly from V10 `3f7f38f4827f1bd6bb7f1e82803c917f2c0ca052`).
  - Build dir: `~/workspace/inkling2-optimization/build-phase2-exp-gfx1201`.
  - Git commits require inline identity: `git -c user.name=neonlab -c user.email=neonlab@local commit ...`.
- **GPU Test Host:** `BAKI` (local host; **single GPU job at a time**).
  - Transfer artifacts via `.tar.gz` + SHA-256 verification into `/home/asens/.gemini/antigravity/scratch/inkling2-v11-staging/bins/`.
  - Reuse the V10 refreshed benchmark harness (`/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/bin/v10_bench_harness.py`) and cached CPU ground-truth probes (`/home/asens/.gemini/antigravity/scratch/inkling2-v10-staging/cache/cpu_gt_probes.json`).
- **Hard Guardrails (Never Violate):**
  - Never modify immutable V1–V10 releases, archived Campaign 9 STOP records, BAKI OS/drivers/clocks, `~/.ssh/config`, `~/.ssh/known_hosts`, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
  - Enforce `min_free_vram >= 512 MiB` (prefer **`>= 1,000 MiB`** on 96K daily, 64K desktop, and both 128K profiles), `gtt_delta <= 128 MiB`, 100% GPU residency (`49/49` + `4/4`), junction `< 101 °C`, and verify `common_params_print_info: build` hashes in `A1`/`B1` `llama_server.log`.
  - Never gate on synthetic `llama-bench pp5` alone (dummy tokens have artificially high MoE expert collision); always verify real-text `ms/verify_step`, `v10_bench_harness.py --mode abba`, `kld_vs_ref`, and `12/12` quality.

---

## 2. Promoted V10 (`3f7f38f48`) Baseline & Post-V10 `rocprofv3` Profile

### A. Promoted V10 Baseline Numbers (2026-12-04)

| Suite / Metric | Promoted V10 (`3f7f38f48`) | Delta vs V9 (`c54c96a06`) |
|---|---|---|
| **`fixed_d8k`** (`p=8225`, `n=256`, DSpark) | `pp = 2,211.9 tok/s`, **`tg = 85.18 tok/s`** (`11.69 ms/tok`), `E = 1,284.9 J` | `pp +0.34%`, **`tg +9.48%`**, `E -6.53%` |
| **`fixed_d48k`** (`p=49193`, `n=256`, DSpark) | **`pp = 1,797.0 tok/s`**, **`tg = 90.52 tok/s`** (`11.00 ms/tok`), `E = 6,160.1 J` | **`pp +6.78%`**, **`tg +28.58%`**, `E -4.68%` |
| **`fixed_d90k`** (`p=92201`, `n=256`, DSpark) | **`pp = 1,469.3 tok/s`**, **`tg = 74.59 tok/s`** (`13.35 ms/tok`), `E = 13,199.9 J` | **`pp +9.83%`**, **`tg +2.94%`**, `E -2.57%` |
| **`warm_agent_16k`** (`16K` + `4× (+1.5K→256)`) | **`wall = 18.130 s`**, **`mean_tg = 71.90 tok/s`**, `E = 3,607.9 J` | **`wall -6.07%`**, **`tg +8.40%`**, `E -5.31%` |
| **`kld_vs_cpu_ref`** (`8` probes, top-16) | **`8/8` top-1 exact**, `mean_kl = 0.004843`, `max_kl = 0.027353` | Closer to CPU ref than V9 (`0.004920`) |
| **Legacy 96K Daily (`--suite full`)** | **`17.635 ms/tok`**, `short_decode = 77.52 tok/s`, `nf96k_pp = 1,466.5 tok/s` | **`-4.42%` ms/tok**, `+9.21%` short_tg, `+9.93%` nf96k_pp |
| **12-Task Quality / 10-Cycle Soak** | **`12/12`** (`83.23 s`, `E = 16,743 J`) / **`190/190` tools**, `0` leak (`1,951.5 MiB` free) | **`-5.65%` quality wall**, `+3.8 MiB` free VRAM |
| **128K 120K Needles (`q8q8` / `q8q4`)** | **`6/6`**: `65.9–73.6 tok/s` (`1,034.4 MiB` free) / `65.4–75.3 tok/s` (`1,067.3 MiB` free) | `+13–17%` / `+6–10%` decode vs V9 |

### B. Post-V10 `rocprofv3` Hotspots ([`v10_release/v10_rocprof_summary.json`](../v10_release/v10_rocprof_summary.json))

#### 1. Steady-State Decode/Verify (`pp5 @ d=8192`: **`2,426` dispatches** | `19.406 ms` GPU | `28.818 ms` wall | **`9.411 ms` CP barrier gap = 32.7% wall**)
*Long-context `pp5 @ d=65536`: `2,427` dispatches | `21.814 ms` GPU | `31.874 ms` wall | `10.060 ms` gap.*

| Kernel Family | Dispatches/step | GPU (`ms`) | Est. CP Barrier (`ms` @ `3.4 µs`) | Combined Wall Impact | V11 Action |
|---|---:|---:|---:|---:|---|
| `quantize_mmq_few_q8_1` + `quantize_q8_1` | **`305`** (`193 + 112`) | `0.438` | **`1.037`** | **`1.475 ms`** | **11A-1** (dedup shared `src1`) + **11A-2** (`rms_norm` fuse) |
| `rms_norm_f32` | **`154`** | `0.276` | **`0.524`** | **`0.800 ms`** | **11A-2** (fuse into `Q8_1` quantizer) |
| `loop_ctrl_down_f32` + `loop_ctrl_up_f32` | **`192`** (`96 + 96`) | `0.885` | **`0.653`** | **`1.538 ms`** | **11B-1** (fuse `down + act + up` in LDS/regs) |
| `fwht_cuda<128>` + `fwht_cuda<64>` + `l2_clip_f32` | **`272`** (`96 + 96 + 80`) | `0.365` | **`0.925`** | **`1.290 ms`** | **11B-2** (batch Q+K FWHT / fold `l2_clip`) |
| `short_conv_f32<false,false>` + `<false,true>` | **`176`** (`88 + 88`) | `0.459` | **`0.598`** | **`1.057 ms`** | **11B-3** (fuse paired/adjacent conv steps) |
| `mul_mat_vec_q_moe<IQ4_NL, 8>` | `45` | **`2.728`** | `0.153` | **`2.881 ms`** | **11C-1** (fused `gate + up + act` for `IQ4_NL`) |
| `mul_mat_q_few_wmma` (dense + IQ3/IQ2_XXS MoE) | `225` | **`6.180`** | `0.765` | `6.945 ms` | Keep (`0 B` spill); check QKV shared `src1_q` |
| `flash_attn_ext_f16<128,128,8,4>` + `fixup` | `48 + 48` | `1.715 → 4.745` | `0.326` | `2.04–5.07 ms` | **11A-3** (audit why `llama-bench d8192` hit `n2=4` vs `n2=2`) |
| `__amd_rocclr_copyBuffer` | `87` | `0.114` | `0.296` | `0.410 ms` | Audit elidable copies in `ggml-cuda.cu` |

#### 2. Steady-State Prefill (`pp1024 @ d=0`: **`4,500` dispatches** | `365.236 ms` GPU | `384.705 ms` wall | `94.9%` GPU util)

| Prefill Hotspot | Calls | GPU (`ms`) | Share | V11 Action |
|---|---:|---:|---:|---|
| `mul_mat_q<IQ4_NL, 64>` + `situ_f32_vec4` | `45 + 48` | `42.84 + 8.46 = 51.30` | `14.0%` | **11C-1** (fused `IQ4_NL` gate+up+SiTU) |
| `concat_cont` + `concat_non_cont` + `cpy_scalar` | `101 + 192 + 256` | `6.39 + 5.74 + 3.43 = 15.56` | `4.3%` | **11C-2** (zero-copy planar / elided glue) |
| `quantize_mmq_q8_1` | `336` | `8.20` | `2.2%` | **11A-1** (dedup `Q/K/V` & `gate/up` quant) |
| `rms_norm_f32` (both variants) | `262` | `6.98` | `1.9%` | **11A-2** (fuse `rms_norm + quantize_q8_1`) |
| `k_bin_bcast_f32_vec4` + `scale_f32` | `408 + 195` | `6.27 + 3.52 = 9.79` | `2.7%` | Opportunistic epilogue fusion |

---

## 3. Prioritized V11 Optimization Roadmap (Strict Order `11A → 11B → 11C → 11D`)

### Phase 11A — Bit-Exact Quantization & Dispatch Compression (Highest ROI / Lowest Risk)

1. **11A-1: Intra-Pass `Q8_1` Activation Quantization Deduplication (`-140..180` dispatches/step, `~0.7–1.0 ms/step` decode, `~3.5–4.5 ms/pass` prefill, 100% bit-exact):**
   - Inspect `ggml_cuda_mul_mat_q_few`, `ggml_cuda_mul_mat_vec_q`, and `ggml_cuda_mul_mat_q` in `ggml/src/ggml-cuda/{mmq-few.cu,mmvq.cu,mmq.cu,ggml-cuda.cu}`.
   - Within a single graph evaluation (`ggml_backend_cuda_graph_compute`), multiple `MUL_MAT` / `MUL_MAT_ID` ops read the **exact same `src1` tensor** (`Q/K/V` from the same `RMS_NORM` output; `gate/up` from the same `RMS_NORM` output) and re-run `quantize_mmq_few_q8_1` / `quantize_q8_1` / `quantize_mmq_q8_1` identically 2–3 times.
   - Maintain a lightweight, graph-pass-scoped cache keyed on `(src1->data, src1->type, ne10, ne11, ne12, ne13, nb11, nb12, nb13, layout, target_kind)` invalidated whenever any prior node writes into `src1->data` (pointer/buffer-range aliasing check, **cleared at end of graph pass**, **HIP-graph safe** with fixed pool slots or pre-pass planner!).
   - Gate: `0 B` VRAM increase (reuses compute pool), `0.000000` bit-exact logprob diff vs V10, `test-backend-ops -o MUL_MAT -o MUL_MAT_ID`, runtime escape hatch `GGML_CUDA_Q8_CACHE_DISABLE=1`, and `v10_bench_harness.py --mode abba`.

2. **11A-2: Fused `RMS_NORM + Q8_1` Quantization (`-100..150` dispatches/step, `~0.6–0.9 ms/step` decode, `~2.5–3.5 ms/pass` prefill):**
   - Identify `RMS_NORM` (`+ MUL` weight) -> `MUL_MAT` / `MUL_MAT_ID` patterns in `fusion.cu` / `ggml-cuda.cu` where the `RMS_NORM` output is consumed ONLY by quantized matmuls (or write both FP32 + `Q8_1` in a single fused kernel when consumed by non-quantized ops too!).
   - Writing both normalized FP32 (only if needed) and `Q8_1` (`mmq_few` / `mmvq` / `mmq` layout) in one pass eliminates `~100–154` `rms_norm_f32` + `quantize_*` dispatches/step and cuts intermediate global memory traffic.
   - Gate: `0 B` spill, `test-backend-ops -o RMS_NORM -o MUL_MAT -o MUL_MAT_ID`, `kld_vs_ref` (`8/8`, `mean_kl < 0.005`), `12/12` quality, runtime escape hatch `GGML_CUDA_RMS_Q8_FUSE_DISABLE=1`, and `v10_bench_harness.py --mode abba`.

3. **11A-3: Audit SWA Ring `n_kv` Threshold in `fattn.cu` (`10C-2` Follow-Up):**
   - In post-V10 `rocprofv3` on `llama-bench pp5 @ d8192`, all 48 FA calls dispatched to `<128, 128, 8, 4>` rather than `ncols2=2` on the 40 SWA layers (likely because `llama-bench` allocates a larger padded SWA KV ring `n_kv > 2048`).
   - Check actual `K->ne[1]` values on SWA layers in both `llama-server` (`-c 98304`, `-c 131072`) and `llama-bench`. If SWA rings exceed `2048` due to padding (e.g., `2048 + ub`), refine the `10C-2` `ncols2=2` gate cleanly and verify whether `n2=2` vs `n2=4` wins at that exact `n_kv`.

### Phase 11B — Inkling 2 Mini Custom Micro-Kernel Fusions (`~640` Dispatches / `~3.9 ms/step` Pool)

1. **11B-1: Fused `loop_ctrl_down + act + loop_ctrl_up` (`192 -> 96` dispatches/step, `1.54 ms/step` target):**
   - Inspect `loop_ctrl_down_f32<192, 4, 5>` (`96` calls, `0.390 ms` GPU + `0.326 ms` CP) and `loop_ctrl_up_f32<5, 2>` (`96` calls, `0.495 ms` GPU + `0.326 ms` CP) in `ggml/src/ggml-cuda/inkling2.cu` and `fusion.cu`.
   - Because the loop-control hidden/bottleneck state is tiny, evaluate fusing the down-projection, nonlinearity, and up-projection (plus adjacent elementwise glue) into one LDS/register-resident kernel for decode `M <= 8`.
   - Gate: `0 B` spill, bit-exact (or `KL < 1e-4`), runtime escape hatch `GGML_CUDA_LOOP_CTRL_FUSE_DISABLE=1`, `v10_bench_harness.py --mode abba`.

2. **11B-2: Batched/Fused `fwht_cuda<128>` + `fwht_cuda<64>` + `l2_clip_f32` (`272` dispatches/step, `1.29 ms/step` target):**
   - Audit `fwht_cuda<128>` (`96`), `fwht_cuda<64>` (`96`), and `l2_clip_f32` (`80`) in `inkling2.cu` / `fusion.cu` / `src/models/inkling2.cpp` (prefer backend-only `fusion.cu` matching without touching `inkling2.cpp`).
   - Fuse adjacent `l2_clip + fwht` or batch paired independent `fwht` launches (e.g., Q + K transforms or dual-branch transforms) into a single grid dispatch (`-80..176` dispatches/step).
   - Gate: `0 B` spill, bit-exact, escape hatch `GGML_CUDA_FWHT_FUSE_DISABLE=1`, `v10_bench_harness.py --mode abba`.

3. **11B-3: Audit & Fuse Paired `short_conv_f32` (`176` dispatches/step, `1.06 ms/step` target):**
   - Inspect the `88` `short_conv_f32<false, false>` + `88` `short_conv_f32<false, true>` launches in `ggml/src/ggml-cuda/ssm-conv.cu` / `inkling2.cu` / `fusion.cu`. Check whether adjacent conv + gate/silu/residual ops can be fused to cut `88+` dispatches/step with `0 B` spill.

### Phase 11C — Compute Hotspots, Prefill Glue, & Speculative Runtime Re-Tuning

1. **11C-1: Fused `gate + up + SiTU` for `IQ4_NL` MoE (`2.73 ms` #1 Decode Kernel; `42.84 + 8.46 = 51.30 ms` #1 Prefill Target):**
   - `mul_mat_vec_q_moe<IQ4_NL, 8>` (`45` calls, `2.73 ms`) is the #1 decode kernel on `pp5_d8192`, and `mul_mat_q<IQ4_NL, 64>` (`42.84 ms`) + `situ_f32_vec4` (`8.46 ms`) dominate `pp1024`.
   - Evaluate adding `IQ4_NL` fused gate+up+activation support to `mul_mat_vec_q_moe` (decode) and/or `mul_mat_q` (`ggml_cuda_mmq_fusion_supported`, prefill), cutting activation loads in half and eliminating intermediate F32 buffers and `15–48` `situ_f32_vec4` dispatches.
   - Gate: `0 B` spill, `test-backend-ops -o MUL_MAT_ID`, `12/12` quality, `v10_bench_harness.py --mode abba`.

2. **11C-2: Eliminate Remaining Prefill `concat_cont` / `concat_non_cont` / `cpy_scalar` Glue (`15.56 ms` / `549` Calls on `pp1024`):**
   - Audit which Inkling 2 Mini ops produce the `101` `concat_cont` (`6.39 ms`), `192` `concat_non_cont` (`5.74 ms`), and `256` `cpy_scalar` (`3.43 ms`) launches during `pp1024` (and `87` `__amd_rocclr_copyBuffer` during `pp5`). Extend V9's planar zero-copy read pattern where safe and bit-exact.

3. **11C-3: Re-Sweep DSpark Speculative Parameters on V11 (`--spec-draft-n-max`, `--draft-p-min`):**
   - Now that target verify latency is ~20% lower than V4 (when `n_max=4` was picked), sweep `n_max ∈ {4, 5, 6}` and `--draft-p-min` on `v10_bench_harness.py --mode abba` (checking `warm_agent_16k`, `d8k/d48k/d90k`, `diverse_fixed_decode`, and `min_free_vram >= 1,000 MiB`). Keep only if clear net win on wall and `J/tok`.

### Phase 11D — Full Qualification, Promotion, & Sanitized GitHub Sync

1. Build clean final V11 release bundle (`llama-server`, `llama-bench`, `llama-completion`, `test-backend-ops`, `lib*.so*`) at `-j3` on `neon-bonsai-lab`, transfer `.tar.gz` + SHA-256 verify.
2. Run full qualification against immutable **V10 (`3f7f38f48`)**:
   - `test-backend-ops` (`ROCm0`) 100% PASS on all touched ops.
   - `v10_bench_harness.py --mode abba` vs V10 (`3f7f38f48`) + CPU KLD ref (`8/8` top-1, `mean_kl < 0.005`).
   - Legacy 96K Daily `abba_runner.py --suite full` & 64K Desktop `abba_runner.py --suite fast` vs V10.
   - `phase3_qualify.py --mode quality` (**12/12 PASS**).
   - `phase3_qualify.py --mode soak --cycles 10` (**3/3** 87.5K needles, **3/3** cancels, **10/10** cycles, **190/190** tools, `0` VRAM leak).
   - `run_128k_needles_120k.py` on both 128K profiles (**6/6** hits, `min_free_vram >= 1,000 MiB`).
   - Post-V11 `rocprofv3` kernel audit (`pp1024`, `pp5_d8192`, `pp5_d65536`).
3. Promote V11 on BAKI:
   - Install binaries to `candidates/cand13_v11_<slug>_gfx1201/bin/`.
   - Freeze immutable `releases/v11_<slug>_gfx1201/` (`chmod 444`, preserving V1–V10 untouched).
   - Create `v11_profile_*.env`, repoint `config/daily_hermes_default.env`, add `scripts/rollback_daily_to_v10.sh`.
   - Back up `/home/asens/.local/share/hermes-inference-ui/run-model` to `run-model.v10.bak`, update to V11, verify `RUN_MODEL_VERIFY_EXACT_OK`, and run live promoted smoke test with zero overrides.
4. Sync sanitized docs, patches, provenance, and `v11_rocprof_summary.json` to `BAKI-inkling2-mini-repo` (strictly NO binaries, GGUFs, raw logs, or credentials), push to `origin/main` via `id_ed25519_baki_inkling2_github`, clean up `/tmp`, and verify BAKI GPU idle return (`~57 MiB` VRAM, port `8091` closed).

---

## 4. Do Not Repeat (Empirically Rejected in V9–V10)

- **Do NOT re-enable `depth_mix` `add_alloc_dep` (`DM_DEP`):** Switches Layer 36 & final `depth_mix` from unfused fallback to fused `depth_mix_f32` (`2e-6` 1-ULP FP32 difference flipping a `Q8_1` midpoint), breaking `code_2_csv_reconciler`.
- **Do NOT tune `GGML_CUDA_GRAPH_OPT=1` / `GGML_CUDA_GRAPH_CHUNK_SIZE=0`:** HIP Graphs already replay at ~99% (`239/242` calls) on steady-state DSpark; those flags regressed `-0.2%` to `-0.4%`. The `9.4 ms` gap is hardware CP dispatch latency (~3.4 µs/dispatch) — cut **dispatch count**, not graph capture flags.
- **Do NOT enable `MMVQ` batch `1..5` for `IQ3_S`/`IQ3_XXS`/`IQ2_XXS`:** `IQ3_S`/`IQ3_XXS` regressed `+6%` vs `MMQ`, and all three are cleanly superseded by V10's `10C-1` WMMA `mmq-few` (`-21%` to `-27%`).
- **Do NOT enable `mmq-few` WMMA `MUL_MAT_ID` for `IQ2_S`/`IQ2_XS`:** Beats `MMVQ` only on synthetic dummy-token `llama-bench pp5`; regresses real-text DSpark where low expert collision favors `MMVQ` (no wasted 8-col WMMA padding or `quantize_mmq_few_id` dispatch).
- **Do NOT change prefill `flash_attn_ext_f16<128,128,16,4>` to `nbatch_fa=32` or `nthreads=256 (np=2)`:** All zero-spill configs regressed `d49152` prefill `-2.15%` to `-9.9%` because extra softmax rescalings / K/V traffic cost more than the L0-cached `124 B` scratch spill.
- **Do NOT cap `Q6_K MMQ` to `J=64` or force MoE `MMQ` to `J=32`/`128`:** Regressed `pp1024` `-0.6%` to `-6.8%`; upstream RDNA 4 `mmq-config-rdna4.cuh` tile widths are already Pareto-optimal.
- **Do NOT cap `stream_k` `bpt` on SWA=1024 native QKV FA (`10C-2`):** RX 9070's 56 CUs need full stream-K parallelism; capping `bpt=1..8` regressed `-0.5%` to `-14.5%`.
