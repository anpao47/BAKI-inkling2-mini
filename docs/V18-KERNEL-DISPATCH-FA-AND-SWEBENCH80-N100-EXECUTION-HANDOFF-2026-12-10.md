# V18 Execution Handoff Package: Kernel Dispatch Compression (`17a-4` + `depth_mix` + `l2_clip`), `M=6` Verify FA, & `SWE-bench 80%+` on `n = 100` (2026-12-10)

**Starting Baseline (Verified `origin/main` `f24c2c8`, Clean & Idle):**
- **Promoted Daily Runtime:** Immutable **V17 (`cand19_v17_dispatch_fusion_adapt_d5_gfx1201`, commit `e6716363ae8c12edce051f418d5fae57d2353054`, Build `229`, stacked on V16 `c8a71e247` / V15 `1f49a4e6e` / `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024`, `K=q8_0/V=q4_0`, adaptive `D4 -> D5 @ 32768`, `--reasoning-budget 4096`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm TheRock `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V17-PROMOTION-2026-12-10.md`](V17-PROMOTION-2026-12-10.md) & [`v17_release/V17_SOURCE_AND_BUILD_PROVENANCE.md`](../v17_release/V17_SOURCE_AND_BUILD_PROVENANCE.md).
  - Live target+DSpark `rocprofv3` baseline (`d=8K D4` & `d=65K D5`): [`v17_release/v17_rocprof_summary.json`](../v17_release/v17_rocprof_summary.json).
  - Instant V16 rollback verified: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v16.sh` + `~/.local/share/hermes-inference-ui/run-model.v16.bak`.
  - **V17 ABBA Reference (`daily96k`):** `d8k = 124.48 tok/s` (`+1.94%`, exact `D4` SHA `5288e284debf5e28`), `d48k = 89.87 tok/s` (`+4.74%`, exact `D5` SHA `2a10c2afcb720673`), `d90k = 80.36 tok/s` (`+11.80%`, exact `D5` SHA `d74bad7641b9be3c`), `warm_agent_16k = 82.91 tok/s` (`16.041 s`, `+2.35%`), `diverse_fixed_decode = 91.49 tok/s` (`2.410 J/tok`, `+3.84%`, `4/4` bit-exact SHAs), `8/8` `0.00000000` KLD, `12/12` Gate 4A (`66.594 s`, `13,989.9 J`), `10/10` Gate 4B soak (`18.999 s` med, steady `14,371–14,378 MiB`), `6/6` 120K needles, `3/3` Stage B2 + Stage B3 live Hermes smokes PASS.
- **Track 4 `SWE-bench Verified` `n = 100` Baseline & Live Hermes Plugin (`v0.4.0`):**
  - Report & summary: [`docs/V17-SWEBENCH80-N100-AND-HERMES-ESCALATION-2026-12-10.md`](V17-SWEBENCH80-N100-AND-HERMES-ESCALATION-2026-12-10.md) & [`v17_release/v17_track4_swebench_summary.json`](../v17_release/v17_track4_swebench_summary.json).
  - **Combined `n = 100` (`m50` + strictly disjoint `holdout50`, 100% gold-verified, zero leakage):**
    - Pass 1 (`S1-v2`, `minimal`, `40/16/26`): **`64 / 100 (64.0%)`** (Wilson 95% CI `[54.24%, 72.73%]`).
    - Two-Tier (`S1-v2 + S4`, clean `high`, `40/16/26`): **`74 / 100 (74.0%)`** (Wilson 95% CI `[64.63%, 81.60%]`, exact McNemar `p = 0.001953`, `44.29 kJ/solve`): `m50 = 36/50 (72.0%)`, `holdout50 = 38/50 (76.0%, 36.65 kJ/solve)`.
    - By difficulty (`n = 100`): `<15 min = 31/34 (91.2%)`, `15m–1h = 38/56 (67.9%)`, `1–4h = 5/10 (50.0%)`.
  - Staged manifests & JSONLs ready on BAKI (zero redownload):
    - `m50` manifest: `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/swebench_verified_50_manifest.json`
    - `holdout50` manifest: `/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2/swebench_verified_holdout_50_manifest.json`
    - `m50` `S1-v2` / `S4` JSONLs: `/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60/{s1v2_minimal_40_earlynudge.jsonl,s4_high_40_escalated.jsonl}`
    - `holdout50` `S1-v2` / `S4` JSONLs: `/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2/{holdout50_pass1_s1v2.jsonl,holdout50_pass2_s4.jsonl}`
    - Runner scripts: [`scripts/run_track2_swebench60.py`](../scripts/run_track2_swebench60.py), [`scripts/run_track4_swebench80_v2.py`](../scripts/run_track4_swebench80_v2.py).
  - Middleware plugin: [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) (`v0.4.0`, `12/12` unit tests PASS in [`scripts/test_baki_inkling_budget.py`](../scripts/test_baki_inkling_budget.py), `auto_escalate_coding_effort: false` opt-in).
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — cap builds strictly at **`-j3` max**; verify `df -h ~ >= 3 GiB` free before building; ROCm LLVM tools under `/home/neonlab/workspace/inkling2-optimization/toolchain/rocm-10.3.0a20261126/lib/llvm/bin/`). Active clean branch `v17-opt` (`e6716363a`) in `~/workspace/upstream-pr-staging/llama.cpp`, shared build dir `~/workspace/upstream-pr-staging/build-gfx1201`.
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM, `/tmp/baki_swebench_sandboxes/` empty.
- **Upstream PR Gate (Decoupled):** All 19 prepared PRs (`PR-1..PR-19`) remain staged locally in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md). **Do NOT push to any `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without explicit user sign-off.**

---

## Hard Operational Guardrails (All Tracks)

1. **Single GPU job at a time on BAKI.** Always manage port `8091` via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT` (or `abba_runner.ManagedServer`). Run CLI `llama-bench` / `test-backend-ops` / `rocprofv3` *only* when `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases or live Hermes `:9119`.** Immutable V2–V17 releases (`candidates/cand19_v17_*`, `releases/v17_*`, etc.), live Hermes `:9119`, and inactive `hermes-inference-model.service` remain untouched unless a V18 candidate passes every promotion gate (Gates 1–6) and provides a round-trip tested `scripts/rollback_daily_to_v17.sh` + `run-model.v17.bak`.
3. **Thermal, VRAM, Sandbox, & Build-Host Safety:**
   - Keep `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce steady-state `min_vram_free_mib >= 1,900 MiB` (`daily96k`), `>= 1,000 MiB` (`long128k`), and post-run recovery to `~57.14 MiB`.
   - When using `llvm-objcopy --dump-section .hip_fatbin=... <lib>` to inspect ELF spills, **always pass `/dev/null` as the output path** so symlinks are never rewritten in place!
   - All `SWE-bench` runs must use ephemeral `git archive <base_commit>` + fresh `git init` sandboxes in `/tmp/baki_swebench_sandboxes/` (destroyed in `finally:`).
   - Strictly `-j3` max on `neon-bonsai-lab`; check `df -h ~ >= 3 GiB` free before building.
4. **Strict Single-Variable Discipline, Bit-Exactness, Zero Leakage, & Repo Hygiene:**
   - Test **one** kernel/graph/scaffolding variable per commit on branch `v18-opt` (branched from `v17-opt` `e6716363a`); revert any kernel change that introduces register spill (`> 0 B`), shifts `kld_vs_V17` (`> 0.000000`), breaks `4/4` `diverse_fixed_decode` SHAs or `3/3` `d8k/d48k/d90k` SHAs, or regresses Gate 4A (`12/12`).
   - **LLVM FMA Bit-Exactness Lesson (V17 `17a-3`):** Whenever fusing `RMS_NORM` on `gfx1201`, match `norm.cu`'s exact single-pass float4 FMA reduction order: `__fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y))))` — otherwise a 1-ULP sum-of-squares diff can flip a MoE router boundary!
   - **Zero leakage:** All `SWE-bench` Track C experiments may consume **only** the unmodified repository's existing tracked test files (present at `base_commit`) and model-generated sandbox artifacts — **NEVER** gold `test_patch`, `FAIL_TO_PASS`/`PASS_TO_PASS` test names, or gold patches!
   - Commit ONLY docs, sanitized JSON summaries, patch files, and plugin/harness source to `BAKI-inkling2-mini-repo` — zero raw JSONL dumps, binaries, tarballs, weights, or credentials.

---

## Execution Overview (`Track 1` → `Track 2` → `Track 3` → `Track 4`)

| Track | Scope | Est. Time | Expected Gain & Risk |
|---|---|---:|---|
| **Track 1 (V18 Dispatch Compression Wave 2)** | **Unlock `17a-4` `fixup + FWHT<64>` (`-51` dispatches) + optional `FWHT<64>+Q8_1` (`-35`); fuse `depth_mix_f32 + RMS_NORM/Q8_1` (`-66..-119`); fuse `l2_clip_f32` into `mul_mat_k16` (`-48`); inspect remaining `short_conv` (`128` calls)** | `~2–4 h` | Targets **`-200` to `-340` dispatches/verify-pass** (`1,745 -> ~1,405–1,545`), cutting **`~0.9–1.5 ms/step`** = **`+3%..+6%` `tok/s` at ALL depths**, `0 B` spill, bit-exact. |
| **Track 2 (Long-Context `D5` `M=6` Verify FA Specialization)** | **Audit & test `0 B`-spill `ncols1=6, ncols2=3` (`18`-row, `nbatch_fa=32`) verify FA kernel vs V17's padded `<128,128,8,4>` (`32`-row, `4.502 ms` at `65K`)** | `~1–2 h` | Targets **`~0.6–1.0 ms/step` (`+2%..+5%`) at `>= 32K`** (`d48k`, `d90k`, `128K`). Keep ONLY if `0 B` spill, `0.000000` KLD, and bit-exact `D5` SHAs! |
| **Track 3 (Full 6-Gate V18 Promotion)** | **Stage `cand20_v18_*_gfx1201`, run Gates 1–6 vs immutable V17 `e6716363a`, live `rocprofv3` capture, tested `rollback_daily_to_v17.sh`, `run-model.v17.bak`, `v18_release/` patches & provenance, update `UPSTREAM-PR-PREP`** | `~1.5–2 h` | Promotes V18 ONLY if clear net win over V17 across all 6 gates (`0 B` spill, `0.000000` KLD, `12/12` quality, `10/10` soak, `6/6` 120K needles, `3/3` Stage B2). |
| **Track 4 (`SWE-bench Verified 80%+` on `n = 100`)** | **Zero-leakage Pre-Finish Module Regression Gate (`S5-reg`) + Verification-Guided Best-of-K Selection (`S5-select`, ranking `K=2/3` fresh `S4` candidates by existing base-repo module tests + self-repro) across the `26/100` misses (`14` `m50` + `12` `holdout50`)** | `~2–4 h` | Converts **`+6..+10` of the `26` remaining misses** (targeting `7` `partial_f2p` + `3` `p2p_regression` + `6` `empty_patch`) to cross **`>= 80 / 100 (80%+)`** with exact McNemar `p` & `kJ/solve`. |

*(Tracks 1–3 produce a clean **V18 Promotion** if net-positive; Track 4 then runs on promoted V18 — or V17 `daily96k` if Tracks 1–2 yield a clean negative result.)*

---

## Track 1 — V18 Dispatch Compression Wave 2 (`1,745 -> ~1,405–1,545` Dispatches)

### Empirical Starting Point (Live V17 `d=8K D4` & `d=65K D5` `rocprofv3` Trace)
V17 reduced target-verify dispatches from `1,976 -> 1,745` (`-231`), leaving **`6.375 ms`** (`d=8K`) / **`6.447 ms`** (`d=65K`) of CP launch gap. Sorting V17's live `1,745` dispatches by call count and kernel adjacency exposes **4 concrete, high-confidence, bit-exact fusion targets**:

| Priority | Live V17 Adjacency Pattern (Exact `rocprofv3` Sequence) | Calls / Pass | GPU ms | CP Gap Savings Est. | Target Commit |
|---|---|---:|---:|---:|---|
| **1 (`18a-1`)** | `flash_attn_stream_k_fixup_uniform<128,5/8,3/4,false>` → `fwht_cuda<64, float>` (→ `quantize_mmq_few_q8_1`) | **`51`** (`48` target + `3` DSpark) `+ 35` Q8_1 | `0.062` `+ 0.052` | **`~0.18–0.32 ms`** (`-51` to `-86` disp) | Matcher fix in `fusion.cu` (+ optional Q8_1 epilogue) |
| **2 (`18a-2`)** | `depth_mix_f32<192, 4, false/true>` → `rms_norm_mul_q8_1_f32<1024, 0/2>` / `rms_norm_f32<1024, 1>` | **`119`** `depth_mix` (`87`+`32`), **`66+`** downstream norms | `0.628` `+ 0.121` | **`~0.25–0.45 ms`** (`-66` to `-119` disp) | Fused `depth_mix_rms_q8_f32` in `inkling2.cu` + `fusion.cu` |
| **3 (`18a-3`)** | `mul_mat_f<bf16>` → `l2_clip_f32<32, true, false>` → `mul_mat_k16_f32<8>` (plus `48` `l2_clip_fwht128_f32`) | **`48`** `l2_clip_f32` + **`48`** `l2_clip_fwht128_f32` | `0.072` `+ 0.075` | **`~0.18–0.35 ms`** (`-48` to `-96` disp) | Fuse `l2_clip` into `mul_mat_k16_f32` or producer/consumer |
| **4 (`18a-4`)** | `short_conv_f32<false, false, false>` (`88`×) & `short_conv_f32<false, true, false>` (`40`×) adjacent to `rms_norm` / `depth_mix` / `mul_mat` | **`128`** remaining `short_conv` | `0.395` | **`~0.18–0.35 ms`** (`-40` to `-88` disp) | Fuse `short_conv + rms_norm` or `short_conv + depth_mix` where dataflow is 1:1 |

### Concrete Execution Plan (Stage Results under `/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_track1_dispatch/`)
Branch `v18-opt` cleanly from `v17-opt` (`e6716363a`) on `inkling-lab:~/workspace/upstream-pr-staging/llama.cpp`.

1. **Candidate `18a-1` — Fix `17a-4` `FLASH_ATTN_EXT -> FWHT<64>` Graph Matcher (`-51` dispatches immediately; optionally `-86` with `Q8_1`):**
   - **Step 1 (5-min diagnosis):** Add a 1-shot debug log (or inspect `src/models/inkling.cpp` / `src/models/dspark.cpp`) for the exact cgraph nodes between `GGML_OP_FLASH_ATTN_EXT` and the immediately following `fwht_cuda<64, float>` (observed right after `flash_attn_stream_k_fixup_uniform` at `idx 31->32` and `idx 62->63` in V17's live trace!).
   - Likely root cause in `fusion.cu:2952–3040`: `PERMUTE` (e.g., `[128, n_head, M] -> [128, M, n_head]`) or `CONT` / `RESHAPE` shape check, or `fwht->src[1]` vs `fa` use-count/overlap check.
   - **Step 2:** Relax/extend `ggml_cuda_try_fuse_fattn_indexed_bias_sinks` and `ggml_cuda_try_fuse_fattn_fwht64` safely (preserving exact contiguity, element-count, and overlap invariants; also handle `M=6` `ncols2=8` for `D5`!) so all `48` target + `3` DSpark `fwht_cuda<64>` calls execute inside `flash_attn_stream_k_fixup_uniform<..., true>`.
   - **Step 3 (Optional `18a-1b`):** Notice `idx 62->63->64` (`fixup -> fwht<64> -> quantize_mmq_few_q8_1`, `35` calls/pass). If `fwht<64>` feeds directly into `Q8_1` (`mmq_few`), add an intra-pass `ggml_cuda_q8_1_cache` write from the same `fixup + FWHT<64>` kernel (`-35` additional dispatches).
   - **Gate:** `0 B` spill, `FLASH_ATTN_EXT 4485/4485` PASS, `8/8` `0.00000000` KLD, `4/4` bit-exact `diverse` SHAs, `3/3` bit-exact `d8k/d48k/d90k` SHAs, live `rocprofv3` confirms `fwht_cuda<64>` drops `51 -> 0` (target) & `6 -> 3` (DSpark).

2. **Candidate `18a-2` — Fuse `depth_mix_f32 + RMS_NORM + MUL + Q8_1` (`-66` to `-119` dispatches):**
   - Live trace `idx 38->39` and `idx 47->48` confirm `depth_mix_f32<192, 4, false/true>` feeds directly into `rms_norm_mul_q8_1_f32<1024, 0/2>` (`30` + `12` = `42` calls) and `rms_norm_f32<1024, 1, vec=true>` (`24` calls).
   - Mirror the proven V17 `17a-3` (`loop_ctrl_fused_rms_q8_f32`) architecture: keep `depth_mix`'s exact FP32 output write (if needed by residual consumers), then perform single-pass float4 `RMS_NORM + MUL + Q8_1` (`cache_kind ∈ {-1, 0, 2}`, `ds_layout ∈ {0, 1}`) using exact `__fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y))))` order!
   - **Gate:** `0 B` spill (`<= 80` VGPRs), `RMS_NORM` PASS, `8/8` `0.00000000` KLD, `4/4` + `3/3` bit-exact SHAs, measurable `+1.5%..+3%` single-arm lift.

3. **Candidate `18a-3` — Fuse `l2_clip_f32<32>` (`48` calls) and/or `l2_clip_fwht128_f32` (`48` calls):**
   - Inspect exact cgraph sequence at `idx 26..29` (`mul_mat_f<bf16> -> l2_clip_f32<32> -> mul_mat_k16_f32<8>`) and for `l2_clip_fwht128_f32` (`40` + `8` = `48` calls).
   - Fuse `l2_clip_f32<32>` into `mul_mat_k16_f32<8>` (or `l2_clip_fwht128` into its neighbor) ONLY if `0 B` spill and `100%` bit-exact!

4. **Candidate `18a-4` — Remaining `short_conv_f32` (`88` `<false,false,false>` + `40` `<false,true,false>`):**
   - Inspect `idx 36->37` (`short_conv_f32<false,false,false> -> rms_norm_f32`) and the remaining `40` `short_conv_f32<false,true,false>` sites (attention-branch short convs vs MoE-branch short convs).
   - Fuse `short_conv_f32 + rms_norm_f32` (or `short_conv + depth_mix` where 1:1) if `0 B` spill and bit-exact.

---

## Track 2 — Long-Context `D5` (`M = 6`) Verify FlashAttention Specialization (`d >= 32K`)

### Empirical Starting Point (`v17_release/v17_rocprof_summary.json`)
In V17's live `rocprofv3` trace:
- At `d=8K` (`D4`, `M=5`): `flash_attn_ext_f16<128, 128, 5, 3, ..., Q8_0, Q4_0, true>` packs `5 × 3 = 15` query rows into one `16`-wide WMMA tile (`254` VGPRs, `0 B` spill).
- At `d=65K` (`D5`, `M=6`): `6 × 3 = 18 > 16`, so `fattn-mma-f16` falls back to `flash_attn_ext_f16<128, 128, 8, 4, ..., Q8_0, Q4_0, true>` (`8 × 4 = 32` rows — **wasting `14 / 32 = 43.8%` of WMMA query lanes!**), costing **`4.502 ms`** (`#1` kernel at `65K`, `19.0%` of GPU compute, up from `3.888 ms` at `M=5`).

### Concrete Execution Plan (Single-Variable Experiment `18b-1`)
1. **ELF & Template Audit:** Inspect `fattn-mma-f16.cuh` and `fattn-mma-f16-instance-q8_0-q4_0-d128-*.cu` for how `ncols1=6, ncols2=3` (`ncols=18`) or `ncols1=6, ncols2=4` maps to `np`, `nwarps`, and `nbatch_fa=32` on `gfx1201`.
   - Remember V16 `16c-1` & V17 `17b-2`: **NEVER change `nbatch_fa` from `32`** (changing `32 -> 64` breaks bit-exactness and Gate 4A).
   - Check whether a dedicated `<128, 128, 6, 3>` (`18`-row, `nbatch_fa=32`, `ncols_tile=24` or `32` with `gqa_ratio=3` tight indexing instead of `gqa_ratio=4` wasted head slots!) compiles with **`0 B` spill** (`<= 256` VGPRs) and cuts `4.502 ms` down toward `~3.9–4.1 ms`.
2. **Hard Gate:** `0 B` spill via `llvm-readelf --notes`, `FLASH_ATTN_EXT 4485/4485` PASS, **`0.00000000` KLD**, **`3/3` bit-exact `d8k/d48k/d90k` SHAs** (exact `2a10c2afcb720673` at `48K` and `d74bad7641b9be3c` at `90K`), and measurable `d48k`/`d90k` speedup (`>= +1.5%`). Revert cleanly if spill `> 0 B`, SHA drifts, or gain `< 1.0%`!

---

## Track 3 — Full 6-Gate V18 Promotion (ONLY If Tracks 1–2 Deliver Clear Net Win Over V17 `e6716363a`)

Stage under `/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_track3_promotion/`:
- Build full 29-binary release on `inkling-lab` (`-j3`), sync to `candidates/cand20_v18_*_gfx1201/bin/` + `releases/v18_*_gfx1201/candidate_bin_SHA256SUMS` (`29/29 OK`).
- **Gate 1 (ELF Audit):** `0 B` spill across every new/modified kernel (`llvm-objcopy ... /dev/null` + `llvm-readelf --notes`).
- **Gate 2 (Correctness):** `test-chat` `100%` PASS + `test-backend-ops -b ROCm0` `100%` PASS across all touched ops (`FLASH_ATTN_EXT`, `RMS_NORM`, `MUL_MAT`, `MUL_MAT_ID`, `MUL`, etc.).
- **Gate 3 (Counterbalanced ABBA vs Immutable V17 `e6716363a`):** `v10_bench_harness.py --mode abba` (`all_arms_ok=true`, `8/8` `0.00000000` KLD, `4/4` bit-exact `diverse` SHAs, `3/3` bit-exact `d8k/d48k/d90k` SHAs, clear net `tok/s` & `J/tok` win).
- **Gate 4 (`phase3_qualify.py`):** `12/12` coding+admin (wall & energy `<= V17`), `3/3` 87.5K needles, `3/3` cancels, `10/10` soak (`190/190` tools, `0` VRAM leak).
- **Gate 5 (`128K` & `64K` Profiles):** `6/6` 120K needles (`min_free >= 1,000 MiB`) + `64K` desktop (`19/19` tools, `min_free >= 1,500 MiB`).
- **Gate 6 (Atomic Promotion, Rollback, `rocprofv3`, & Stage B2 Smoke):**
  - 4 `v18_profile_*.env` files (`--reasoning-budget 4096` + adaptive `D4 -> D5 @ 32768`), round-trip tested `scripts/rollback_daily_to_v17.sh`, `~/.local/share/hermes-inference-ui/run-model` (`run-model.v17.bak` + `RUN_MODEL_VERIFY_EXACT_OK`), `eval_server.sh` update, `3/3` Stage B2 Hermes smoke PASS (`>= 1,900 MiB` free VRAM).
  - Live `rocprofv3` capture (`d=8K D4` & `d=65K D5`) -> `v18_release/v18_rocprof_summary.json` with exact per-commit dispatch accounting.
  - Export `v18_release/patches/*.patch`, `v18_release/V18_SOURCE_AND_BUILD_PROVENANCE.md`, `docs/V18-PROMOTION-2026-12-XX.md`, and append new PRs to `docs/UPSTREAM-PR-PREP-V6-V12.md`.

---

## Track 4 — Pushing `SWE-bench Verified` Past `80%+` on `n = 100` (Zero Leakage)

### Empirical Diagnosis of the `26 / 100` Remaining Misses (`74 / 100` Baseline)
Auditing all `26` remaining misses across `m50` (`14` misses) and `holdout50` (`12` misses) on `S1-v2 + S4` reveals **exact, actionable failure modes** (we only need **`+6` verified solves** to hit **`80 / 100`**, and **`+8..+10`** to hit **`82–84 / 100`**!):

| Failure Bucket | Count (`n=26`) | Representative Instances | Why It Missed & Zero-Leakage Lever |
|---|---:|---|---|
| **`partial_f2p_pass`** | **`7`** | `django-14315` (`7/11`), `sympy-21930` (`1/6`), `django-16667` (`1/2`), `django-16263` (`2/3`), `django-15916` (`1/2`), `django-15629` (`1/2`), `django-16256` (`6/9`) | Agent localized correctly and fixed the main case, but missed 1–3 boundary cases or related code paths. **Lever:** Pre-finish edge-case checklist + verification-guided Pass@2. |
| **`f2p_fail_and_p2p_regression`** | **`3`** | `sympy-20438` (`92/93`), `django-16642` (`20/21`), `django-15957` (`87/89`) | Agent's patch broke 1–2 **existing unmodified tests** already in the repo at `base_commit`! **Lever:** Mandatory **Pre-Finish Module Regression Gate** catches regressions 100% zero-leakage before stopping. |
| **`empty_patch`** | **`6`** | `sympy-20916`, `22080`, `23413`, `18698`, `19040`, `django-16950` | Hit step 40 with `0 B` diff (no edit landed or reverted). **Lever:** Clean `S4` (NO localization anchoring!) + single step-32 empty-patch nudge + independent fresh seed (`sympy-23413` already solved on retry!). |
| **`f2p_fail_p2p_clean`** | **`10`** | `sympy-15349`, `20428`, `21596`, `21612`, `18199`, `sphinx-10673`, `django-16502`, `16631`, `15732`, `14725` | Clean patch that missed root cause on attempt 1 (`sympy-15349` already solved on independent retry!). **Lever:** Fresh independent `S4` candidate + zero-leakage verification-guided selection. |

### Concrete Execution Plan (Stage Results under `/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100/`)
Run on the current promoted daily runtime (V18 if Track 3 promoted, else V17 `daily96k`) via a new clean script [`scripts/run_track5_swebench80_n100.py`](../scripts/run_track5_swebench80_n100.py) (reusing `run_track2_swebench60` & `run_track4_swebench80_v2` primitives, strictly zero-leakage, `/tmp/baki_swebench_sandboxes/` cleaned in `finally:`):

1. **Step 4A — Arm `S5-reg`: Clean `S4` + Mandatory Zero-Leakage Module Regression Gate (`n = 26` Misses across `m50` + `holdout50`):**
   - **No localization anchoring** (Track 4A proved localization-only hurt `-6 pp`). Run fresh `high` effort (`max_steps=40`, `nudge@16`, `urgent@26`, `seed_offset=300`) with **two lightweight, strictly zero-leakage harness upgrades**:
     1. **Auto-Mapped Existing-Module Regression Gate (on first stop attempt when `has_tracked_diff` and `step <= 35`):** Map the agent's own `modified_tracked_files()` to the **existing unmodified test file(s) already present at `base_commit`** (e.g., `sympy/a/b/foo.py` → `sympy/a/b/tests/test_foo.py` if it exists; `django/<app>/...` → matching `tests/<app_label>/` if it exists), run that base-repo test file inside the sandbox, and if any existing test fails (or if the agent never ran any existing test file), append a single prefix-stable user message with the failing base-test output so the agent fixes the regression and checks boundary cases before stopping!
     2. **Late Empty-Patch Guard (`step == 32` only, if `0 B` diff):** Single late nudge (later than V17's `step 28` so it doesn't rush normal debugging, while preventing `0 B` timeouts on the `6` empty-patch tasks).
   - **Evaluate:** Grade all `26` misses strictly via gold `test_patch` in fresh sandboxes. Report standalone `S1-v2 + S5-reg` (2-tier replacement for `S4` on `n = 100` — if `S5-reg` outperforms `S4` on the `26` misses, also validate on a random 10-task sanity check of `S4`'s `10` rescues to verify zero regression!) AND 3-tier cascade (`S1-v2 -> S4 -> S5-reg`).

2. **Step 4B — Arm `S5-select`: Zero-Leakage Verification-Guided Best-of-2 Patch Selection (`n = 26` Misses, Strictly Realistic Deployment):**
   - In real autonomous coding (without an oracle), if a two-tier pipeline runs two independent `high`-effort attempts (`cand_A = S4` + `cand_B = S5-reg`, plus an optional `cand_C` with `seed_offset=450` ONLY on tasks where both `cand_A` and `cand_B` failed base-repo module tests or produced empty diffs), **how do you pick the winning patch WITHOUT seeing gold tests?**
   - Implement a deterministic **Zero-Leakage Candidate Ranker** scoring each candidate patch solely on:
     1. Clean non-empty diff (`patch_chars > 0`, no tracked test files modified);
     2. **Base-repo existing module test pass rate** (run the existing unmodified test file(s) corresponding to `modified_files` in an isolated sandbox — penalize ANY regression vs `base_commit`!);
     3. **Cross-validation on self-generated `/tmp/repro.py`** (capture each attempt's own `/tmp/repro.py` and run `cand_A` against `cand_B`'s repro and vice versa — the patch that passes BOTH repros + zero base-test regressions wins!).
   - **Measure honestly (BOTH numbers reported side-by-side):**
     - **Deployable Zero-Leakage Score (`S1-v2 + S5-select`)** on `n = 100` (exact Wilson 95% CI, paired McNemar `p` vs `74/100`, `kJ/solve`);
     - **Oracle Upper Bound (`S1-v2 ∪ S4 ∪ S5-reg`)** on `n = 100` (measuring how close our zero-leakage ranker gets to the theoretical union!).
   - **Target:** **`>= 80 / 100 (80.0%+)` deployable zero-leakage score** (`>= +6` verified solves over `74/100`), with exact per-repo (`django`, `sympy`, `sphinx`, `pylint`, `flask`) and per-difficulty (`<15m`, `15m–1h`, `1–4h`) tables.

3. **Step 4C (Optional, CPU-only, 10 min) — Cached Venv Parity Audit (`pytest`, `pylint`):**
   - Document (or install into the isolated `uv` venvs only if desired) the exact missing deps discovered during V17 holdout prep (`more_itertools` in `swebench_work/venvs/pytest`, `py` in `swebench_work/venvs/pylint`) so future `n = 150+` slices cover all 6 cached repos evenly.

---

## Overall Exit Criteria

- **Track 1 & 2:** Per-commit `0 B`-spill ELF audits, `test-backend-ops` / `test-chat` PASS, bit-exact KLD (`0.00000000`) & SHA checks, and live `rocprofv3` dispatch comparison (`1,745 -> target ~1,405–1,545`, `M=6` FA verdict).
- **Track 3:** If Tracks 1–2 yield a clear net win over V17 `e6716363a`, complete **full 6-gate V18 promotion** (`v18_release/` patches, provenance, `v18_rocprof_summary.json`, tested `rollback_daily_to_v17.sh`, `run-model.v17.bak` + `RUN_MODEL_VERIFY_EXACT_OK`, `docs/V18-PROMOTION-2026-12-XX.md`, updated `docs/UPSTREAM-PR-PREP-V6-V12.md`); otherwise document clean negative results leaving immutable V17 untouched.
- **Track 4:** Sanitized report `docs/V18-SWEBENCH80-N100-SELECTION-2026-12-XX.md` + `v18_release/v18_track4_swebench80_summary.json` reporting:
  - Honest **deployable zero-leakage `n = 100` score** (`S1-v2 + S5-select`, Wilson 95% CI, paired McNemar `p` vs `74/100`, `kJ/solve`) alongside the union upper bound;
  - Failure-bucket conversion table (`7` `partial_f2p`, `3` `p2p_regression`, `6` `empty_patch`, `10` `f2p_fail`);
  - Strict zero-leakage verification audit.
- **Clean State & Repo Push:** `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, `port_8091=CLOSED`, live `:9119` untouched, `hermes-inference-model.service` inactive, `card1` idle at `~57.14 MiB`, clean commit & push to `BAKI-inkling2-mini-repo` `origin/main` (zero raw JSONL/binaries/credentials; zero pushes to `llama.cpp`).
