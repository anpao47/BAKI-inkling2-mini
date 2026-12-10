# V17 Execution Handoff Package: Dispatch Compression & HIP-Graph Audit, `IQ4_NL` MoE / FA Kernels, Adaptive `D5`, & `SWE-bench 80%+` / `n=100` (2026-12-10)

**Starting Baseline (Verified `origin/main` `ebd036c`, Clean & Idle):**
- **Promoted Daily Runtime:** Immutable **V16 (`cand18_v16_dspark_greedy_fastpath_gfx1201`, commit `c8a71e247fc8642477870e7ee94617975180042f`, Build `224`, stacked on V15 `1f49a4e6e` / V14 `e1e448dc7` / V13 `0cedc1bbe` / `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024/D4`, `K=q8_0/V=q4_0`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V16-PROMOTION-2026-12-10.md`](V16-PROMOTION-2026-12-10.md) & [`v16_release/V16_SOURCE_AND_BUILD_PROVENANCE.md`](../v16_release/V16_SOURCE_AND_BUILD_PROVENANCE.md).
  - Track 1 speculative sweep (`KEEP_D4_DEFAULT` + `D5` long-ctx/coding wins): [`v16_release/v16_spec_sweep_summary.json`](../v16_release/v16_spec_sweep_summary.json).
  - Live target+DSpark `rocprofv3` baseline (`d=65K`): [`v16_release/v16_rocprof_summary.json`](../v16_release/v16_rocprof_summary.json).
  - Instant V15 rollback verified: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v15.sh` + `~/.local/share/hermes-inference-ui/run-model.v15.bak`.
  - **V16 ABBA Reference (`daily96k`):** `diverse_fixed_decode = 88.64 tok/s` (`2.483 J/tok`), `d8k = 122.13 tok/s`, `d48k = 85.87 tok/s`, `d90k = 72.04 tok/s`, `warm_agent_16k = 81.25 tok/s` (`16.287 s`), DSpark draft = `2.527 ms/draft`, `min_free_vram = 1,941.32 MiB`, `8/8` `0.00000000` KLD (`mean_kl_vs_cpu = 0.004034`), `12/12` quality (`68.324 s`), `10/10` soak (`19.158 s` median).
- **Track 3 Coding-Scaffolding Baseline & Live Hermes Plugin (`v0.4.0`):**
  - Report & summary: [`docs/V16-SWEBENCH80-AND-HERMES-V040-2026-12-10.md`](V16-SWEBENCH80-AND-HERMES-V040-2026-12-10.md) & [`v16_release/v16_track3_swebench80_summary.json`](../v16_release/v16_track3_swebench80_summary.json).
  - **Arm S1-v2 (`minimal 0.1`, `max_steps=40`, `@16/@26`):** `31/50` (`62.0%`, `32.16 kJ/solve`).
  - **Blind Two-Tier `S1-v2 + S4` (`high 0.9`, `max_steps=40`):** `36/50` (`72.0%`, `15/16 = 93.8%` Django, `16/28 = 57.1%` SymPy, `52.36 kJ/solve`).
  - **Feedback Two-Tier `S1-v2 + S4-v2` (V16, `high 0.9`, `@12/@20`):** `36/50` (`72.0%`, `13/16` Django, **`18/28 = 64.3%` SymPy**, **`125.13 tok/s`** agg decode, `56.24 kJ/solve`).
  - **3-Tier Complementarity Union (`S1-v2 + S4 + S4-v2`):** **`38/50` (`76.0%`)** — `+2` SymPy wins (`sympy-23413`, `sympy-15349`) vs `-2` Django negative-anchoring regressions (`django-14376`, `django-15503`).
  - Harness scripts: [`scripts/run_track2_swebench60.py`](../scripts/run_track2_swebench60.py), [`scripts/run_track3_swebench80.py`](../scripts/run_track3_swebench80.py); staged Track 3 artifacts in `/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/stage_swebench80/`.
  - Middleware plugin: [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) (`v0.4.0`, synced byte-identical to `~/.hermes/plugins/baki-inkling-budget/`, `12/12` unit tests PASS in [`scripts/test_baki_inkling_budget.py`](../scripts/test_baki_inkling_budget.py), `0` manifest warnings, `3/3` Stage B2 live Hermes smoke PASS on V16).
  - Pre-built `SWE-bench Verified` 50-task assets ready on BAKI (zero redownload): `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/{swebench_verified_50_manifest.json, mirrors/*.git, venvs/*}`.
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — cap builds strictly at **`-j3` max**; verify `df -h ~ >= 3 GiB` free before building). Active clean branch `v16-opt` (`c8a71e247`) in `~/workspace/upstream-pr-staging/llama.cpp`, shared build dir `~/workspace/upstream-pr-staging/build-gfx1201`.
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM, `/tmp/baki_swebench_sandboxes/` empty.
- **Upstream PR Gate (Decoupled):** All 15 prepared PRs (`PR-1..PR-14` + `PR-4c` + `PR-Chat`) remain staged locally in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md). **Do NOT push to any `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without explicit user sign-off.**

---

## Hard Operational Guardrails (All 4 Tracks)

1. **Single GPU job at a time on BAKI.** Always manage port `8091` via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT` (or `abba_runner.ManagedServer`). Run CLI `llama-bench` / `test-backend-ops` / `rocprofv3` *only* when `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases or live Hermes `:9119`.** Immutable V2–V16 releases (`candidates/cand18_v16_*`, `releases/v16_*`, etc.), live Hermes `:9119`, and inactive `hermes-inference-model.service` remain untouched unless a V17 candidate passes every promotion gate (Gates 1–6) and provides a tested `scripts/rollback_daily_to_v16.sh` + `run-model.v16.bak`.
3. **Thermal, VRAM, Sandbox, & Build-Host Safety:**
   - Keep `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce `min_vram_free_mib >= 1,900 MiB` (`daily96k`), `>= 1,000 MiB` (`long128k`), and post-run recovery to `~57.14 MiB`.
   - When using `llvm-objcopy --dump-section .hip_fatbin=... <lib>` to inspect ELF spills, **always pass `/dev/null` as the output path** so symlinks are never rewritten in place!
   - All `SWE-bench` runs must use ephemeral `git archive <base_commit>` + fresh `git init` sandboxes in `/tmp/baki_swebench_sandboxes/` (destroyed in `finally:`).
   - Strictly `-j3` max on `neon-bonsai-lab`; check `df -h ~ >= 3 GiB` free before building.
4. **Strict Single-Variable Discipline, Zero Leakage, & Repo Hygiene:**
   - Test **one** graph/kernel/speculative/scaffolding variable at a time (separate commits on `v17-opt`); revert any kernel change that introduces register spill (`> 0 B`), shifts `mean_kl` (`> 1e-4`), breaks `4/4` `diverse_fixed_decode` SHAs, or regresses any depth/quality gate (`12/12` Gate 4A).
   - **Scale-precision reminder (V15 `15c-2` & V16 `16a-2B` lesson):** `mmvq` uses `half` `Q8_1` scales (`quantize_q8_1`) while `mmq-few` uses `float` scales (`quantize_mmq_few_store`). Switching quantized GEMMs across those two quantization paths can shift target KLD/SHAs — always verify `8/8` `kld_vs_V16 == 0.000000` (or `mean_kl_vs_cpu <= 0.004034 + 1e-4`) and `4/4` bit-exact `diverse` SHAs early!
   - **Zero leakage:** All `SWE-bench` escalation experiments (`S4-loc`, 3-tier cascade, `n=100`) may consume **only** the model's own self-generated sandbox artifacts — NEVER gold `test_patch` or gold patches.
   - Commit ONLY docs, sanitized JSON summaries, patch files, and plugin/harness source to `BAKI-inkling2-mini-repo` — zero raw JSONL dumps, binaries, tarballs, weights, or credentials.

---

## Execution Overview (`Track 1` → `Track 2` → `Track 3` → `Track 4`)

| Track | Scope | Est. Time | Expected Gain & Risk |
|---|---|---:|---|
| **Track 1 (Launch-Gap & Dispatch Compression)** | **Full `rocprofv3` dispatch-count histogram + DSpark HIP-Graph reuse audit + Target dispatch fusion (`short_conv` `176×`, `loop_ctrl`/`depth_mix` `183×`, top-by-count tiny ops)** | `~2–4 h` | Targets **`7.88 ms / 32.32 ms` (`24.4%` of wall time)** (`2,148` dispatches/cycle). Low risk, **bit-exact**, wins at **all depths**. |
| **Track 2 (`IQ4_NL` MoE & Verify FA Compute)** | **`mul_mat_vec_q_moe<IQ4_NL, 8>` (`3.076 ms`, #2 kernel!) `mmq-few` threshold / MoE optimization + bit-exact `nbatch_fa=32` K/V prefetching in `flash_attn_ext_f16<128,128,5,3>` (`3.888 ms`)** | `~2–4 h` | Targets **`6.96 ms` (`31%` of GPU compute)**. Must pass `0 B` spill, `0.000000` KLD delta, and `12/12` Gate 4A. |
| **Track 3 (Adaptive `D4 → D5` / `M=6` FA)** | **Depth-adaptive `--spec-draft-n-max` (`D4` `< 32K`, `D5` `>= 32K`) OR `0 B`-spill `ncols1=6` (`18`-row) WMMA FA tile** → Full **6-Gate V17 Promotion** (stacking winning Track 1–3 commits) | `~2–4 h` | Captures Track 1 V16's already-proven **`+2.3%..+8.9%`** `D5` long-context/coding gain with **`0%` `d=8K` regression**. |
| **Track 4 (`SWE-bench 80%+`, `n=100`, & Hermes `v0.4.0` Auto-Escalate)** | **Localization-only `S4-loc` (no wrong-diff anchoring) + empty-patch guard + 3-tier cascade (`n=50`) + `n=100` generalization slice + live `auto_escalate_coding_effort: true` smoke** | `~3–6 h` | Targets **`39–42 / 50` (`78–84%`)** on `n=50` (beating 3-tier union `38/50 = 76%`), `±3%` CI on `n=100`, and live Hermes auto-escalation validation. |

*(Tracks 1–3 feed into a single clean **V17 Promotion** if net-positive; Track 4 then runs on promoted V17 — or V16 if Tracks 1–3 yield a clean negative result.)*

---

## Track 1 — Attacking the `7.88 ms` (`24.4%`) Command-Processor Launch Gap & Dispatch Compression

### Empirical Starting Point (`v16_release/v16_rocprof_summary.json`, Live `d=65K` Target+DSpark)
V15 Step A.0 (`GGML_CUDA_GRAPH_DEBUG=1`) already proved HIP Graphs are **active and reusing cleanly** on target verify (`20/20` at `d=8K`, `19/19` at `d=65K`, saving `2.2–2.7 ms/step`). Yet on V16 (`d=65K`), each cycle STILL pays **`7.884 ms`** of non-GPU launch/CP gap:
- **`target_verify`:** `1,976` dispatches, `22.432 ms` GPU, **`7.193 ms` host/CP gap** (`~3.64 µs/dispatch` average, `75.7%` GPU util).
- **`dspark_draft`:** `172` dispatches, `2.008 ms` GPU, **`0.691 ms` host/CP gap** (`~4.02 µs/dispatch` average, `74.4%` GPU util).
- **Crucial visibility gap:** V16's summary only listed the top-20 kernels by **GPU ms** (`~870` of `1,976` verify dispatches). Roughly **`~1,100` tiny dispatches** (`~4.0 ms` of CP launch gap!) sit outside that top-20-by-`ms` table.

### Concrete Execution Plan (Stage Results under `/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_track1_dispatch/`)
Branch `v17-opt` cleanly from `v16-opt` (`c8a71e247`) on `inkling-lab:~/workspace/upstream-pr-staging/llama.cpp`.

1. **Step 1A — Full Dispatch-Count Histogram & DSpark HIP-Graph Audit (`~30 min`, zero compilation):**
   - Run `GGML_CUDA_GRAPH_DEBUG=1` on V16 (`daily96k`, `d=8K` and `d=65K`) and verify **both** `target_verify` AND `dspark_draft` graph reuse counts:
     - Check if `dspark_draft` (`172` dispatches, `0.691 ms` gap) is actually re-capturing or skipping HIP graphs (e.g., due to changing `out_ids` / `copyBuffer` / `n_past` or `GGML_OP_MUL_MAT_ID` sync check at `ggml-cuda.cu:3137`).
     - Check whether `ggml-cuda.cu` `chunk_size=512` splits `target_verify`'s `1,976` dispatches into `4` graph chunks with inter-chunk CPU launch bubbles (`GGML_CUDA_GRAPH_CHUNK` sweep: `512` vs `1024` vs `0`).
   - Run a single live `rocprofv3` capture of V16 (`d=65K`) and dump the **complete kernel table sorted by dispatch count** (top 40 kernels by `calls`, with `calls`, `gpu_ms`, and `avg_us/call`) into `stage_track1_dispatch/v16_dispatch_histogram.json`.
2. **Step 1B — Candidate `17a-1` (DSpark HIP-Graph Reuse Fix, if Step 1A finds DSpark misses graph replay):**
   - If `dspark_draft` fails graph reuse or re-captures every draft cycle, stabilize its graph key / dynamic params so DSpark replays cleanly from a warm HIP graph (target: cut `0.25–0.40 ms/draft`, `-10%..15%` DSpark wall, bit-exact).
3. **Step 1C — Candidate `17a-2` (Target Recurrent & Small-Op Dispatch Fusion — Top Offenders by Call Count):**
   - Target the highest-call-count non-GEMM kernels exposed by Step 1A's histogram, starting with already-known monsters:
     - **`short_conv_f32` (`176` calls = `88× true` + `88× false`, `0.539 ms` GPU + `~0.63 ms` CP gap):** Inspect why Inkling-2 emits two `short_conv_f32` launches per recurrent step (likely state-update vs conv-apply or separate pre/post projections) and fuse into a single `short_conv_f32` kernel (`-88` dispatches/cycle).
     - **`loop_ctrl_fused_f32` (`96×`, `0.953 ms`) + `depth_mix_f32` (`87×`, `0.485 ms`) = `183` dispatches:** Inspect the Inkling-2 graph around `loop_ctrl` / `depth_mix` (`src/models/inkling.cpp` or `ggml-cuda/`): fuse adjacent norm/gate/residual or combine `loop_ctrl` + `depth_mix` where dataflow permits (`-80..-160` dispatches/cycle).
     - **Any top-by-count `bin_bcast` / `rms_norm` / `copy` / `quantize_q8_1` / `mul_mat_vec_f` clusters** revealed in the `~1,100` unprofiled dispatches (e.g., fusing `add + rms_norm + quantize_q8_1` or eliding contiguous copies in `src/models/`).
   - **Target:** Cut `>= 250–500` dispatches/cycle (`>= 1.0–2.0 ms/step` = **`+3%..+7%` `tok/s` at ALL depths**), `0 B` spill, `0.00000000` KLD, `4/4` bit-exact `diverse` SHAs.

---

## Track 2 — Pure-GPU Compute Hotspots: `IQ4_NL` MoE (`3.076 ms`) & Bit-Exact Verify FA (`3.888 ms`)

### Empirical Starting Point (`v16_rocprof_summary.json` + `ggml.h` + `mmq-few.cu`)
Inspecting `ggml.h` (`GGML_TYPE_IQ4_NL = 20`) and `v16_from_upstream_ebbaef190.patch:5952` uncovered a **direct, concrete finding**:
- **`mul_mat_vec_q_moe<(ggml_type)20, 8, false>` (`GGML_TYPE_IQ4_NL`, `45` calls, `3.076 ms` — #2 kernel in the entire model, `13.7%` of all target GPU compute!)** is currently falling back to `mmvq` MoE while `IQ3_S (21)`, `IQ3_XXS (18)`, `IQ2_XXS (16)`, `IQ2_XS (17)`, `IQ2_S (22)`, `Q6_K (14)`, `Q5_K (13)`, and `Q4_K (12)` all run `mul_mat_q_few_wmma`!
- Why? In `mmq-few.cu`, `GGML_TYPE_IQ4_NL` has `make_int2(6, 16)` (minimum `M = 6`, whereas speculative `D4` verify has `M = 5`!) while `IQ3_S`/`IQ3_XXS`/`IQ2_XXS` have `make_int2(5, 16)` and `IQ2_XS`/`IQ2_S` have `make_int2(4, 16)`!
- Meanwhile, `GGML_TYPE_IQ1_S (19)` (`3` calls, `0.241 ms`) and `GGML_TYPE_Q2_0 (42)` (`3` calls, `0.216 ms`) also run `mul_mat_vec_q_moe`, and `flash_attn_ext_f16<128,128,5,3>` (`48` calls, `3.888 ms`) is the #1 GPU kernel at `d=65K`.

### Concrete Execution Plan (Test Strictly One Candidate at a Time on `v17-opt`)

1. **Candidate `17b-1` — `IQ4_NL` MoE (`3.076 ms`, #2 Target Kernel):**
   - **Step 1 (Profile & Shape Audit):** Dump exact tensor shapes `(ne00, ne01, n_experts, n_used, n_tokens)` of the `45` `mul_mat_vec_q_moe<IQ4_NL, 8, false>` calls in live `M=5` verify (confirm whether `8` is `n_used_experts` or padded `ncols_dst`, and measure achieved GB/s vs RX 9070's `~670 GB/s` HBM ceiling).
   - **Step 2A (Lower `IQ4_NL` `mmq-few` threshold `6 -> 5` — ONLY if `IQ4_NL` routes through `mmq-few` at `M=5` AND preserves exactness):**
     - Benchmark `test-backend-ops` (`MUL_MAT_ID 1506/1506`, `MUL_MAT 2877/2877`), ELF `0 B` spill, AND immediately run the `8`-probe KLD + `4/4` `diverse_fixed_decode` SHA check!
     - *Watch out for the V15 `15c-2` trap:* If `mmq-few`'s `float` scale vs `mmvq`'s `half` scale shifts `kld_vs_V16` (`> 1e-4`) or breaks `4/4` `diverse` SHAs, **do NOT force it** — pivot immediately to Step 2B!
   - **Step 2B (Bit-Exact `mul_mat_vec_q_moe<IQ4_NL>` Tuning in `mmvq.cu`):**
     - Inspect `vec_dot_iq4_nl_q8_1` & `mul_mat_vec_q_moe` occupancy, VGPR pressure, `iq4nl_values` lookup (LDS vs in-register `v_perm_b32` / nibble LUT), and warp-per-row / `nwarps` tuning on `gfx1201`.
     - **Gate:** `0 B` spill, `MUL_MAT_ID 1506/1506` PASS, `8/8` `0.000000` KLD delta, `4/4` bit-exact `diverse` SHAs, measurable `target_verify` `IQ4_NL` speedup (`>= 0.25 ms/step`).
2. **Candidate `17b-2` — Bit-Exact Verify FlashAttention (`flash_attn_ext_f16<128,128,5,3>`, `3.888 ms` at `d=65K`):**
   - **Hard lesson from V16 `16c-1`:** Changing `nbatch_fa` from `32` to `64` broke bit-exactness (`d8k` drifted `-11%`, Gate 4A dropped `12/12 -> 11/12`).
   - **Therefore keep `nbatch_fa = 32` strictly unchanged!** Test **only bit-exact micro-optimizations** inside `fattn-mma-f16.cuh` / `fattn-wmma-f16.cuh` for `<128,128,5,3, Q8_0, Q4_0>`:
     - Software-pipelined double-buffered global->register/LDS prefetch of next `K` (`Q8_0`) and `V` (`Q4_0`) tiles while WMMA executes on the current `32`-token tile.
     - Verify `0 B` spill, `FLASH_ATTN_EXT 4485/4485`, **`0.00000000` KLD**, **`4/4` bit-exact `diverse` SHAs**, **`3/3` bit-exact `d8k/d48k/d90k` SHAs**, and genuine `d48k/d90k` speedup (`>= +1.5%`). Revert immediately if neutral or if SHAs drift!

---

## Track 3 — Unlocking Long-Context `D5` (`+2.3%..+8.9%` at `48K–90K`) & Full 6-Gate V17 Promotion

### Empirical Starting Point (`v16_release/v16_spec_sweep_summary.json`)
Track 1 of V16 proved a clean split between short and long context:
- **`D4` (`M=5`):** Wins `d8k` (`120.51` vs `100.62`, `+19.8%`) and ties `diverse_fixed_decode` (`84.79` vs `84.75`) because `5 × 3 = 15 <= 16` fits V14's packed-16 WMMA FA tile.
- **`D5` (`M=6`):** Already wins **`d48k` (`+2.26%`)**, **`d90k` (`+8.88%`)**, **`warm_agent_16k` (`+1.77%`)**, **`coding_swebench_minimal` (`+2.48%`, `-2.24% J/tok`)**, and **`coding_swebench_high` (`+1.30%`)**!

### Concrete Execution Plan (Test Option A First, Then Option B If Worthwhile)

1. **Candidate `17c-1` (Option A — Depth-Adaptive `spec_draft_n_max`: `D4` `< 32K`, `D5` `>= 32K`):**
   - Add a tiny, clean, opt-in flag (e.g., `--spec-draft-n-max-long` / `--spec-draft-long-ctx-threshold 32768`, default off unless configured in profile) in `common/speculative.cpp` / `tools/server/` that dynamically selects `n_draft = 4` (`M=5`) when active KV length `< threshold` and `n_draft = 5` (`M=6`) when `>= threshold`!
   - **Verify:** Zero `d8k` / `diverse_fixed_decode` regression (`D4` used), full **`+2.2%..+8.9%`** `d48k` / `d90k` / `128K` speedup (`D5` used), `0.00000000` target-logit KLD (`8/8`), `min_free_vram >= 1,900 MiB` (`96K`) and `>= 1,000 MiB` (`128K`), and clean HIP graph handling (ensure both `M=5` and `M=6` graphs stay warm without thrashing!).
2. **Candidate `17c-2` (Option B — `0 B`-Spill `ncols1=6, ncols2=3` `18`-Row WMMA FA Kernel, Optional):**
   - Only if `17c-1` is clean or if you want universal `D5` even at `d=8K` & `diverse`: instantiate a `0 B`-spill `2×16` WMMA FA kernel for `ncols1=6, ncols2=3` (`18 <= 32`) with `nbatch_fa=32` and re-benchmark `D5` at `d8k/d48k/d90k/diverse/coding`. Keep ONLY if `D5` then beats `D4` on **every** regime including `d8k` and `diverse_fixed_decode`!
3. **Full 6-Gate V17 Promotion (Promote ONLY If Winning Track 1–3 Commits Deliver a Clear Net Win Over Immutable V16 `c8a71e247`):**
   - Stage `candidates/cand19_v17_*_gfx1201/bin` + `releases/v17_*_gfx1201/candidate_bin_SHA256SUMS` (`29/29 OK`, `bin/<file>` format!).
   - **Gate 1 (ELF):** `0 B` spill across all new/modified kernels (`llvm-objcopy ... /dev/null` + `llvm-readelf --notes`).
   - **Gate 2 (Correctness):** `test-backend-ops -b ROCm0` (`100%` PASS across all touched ops) + `test-chat` `100%` PASS (run from `llama.cpp` root!).
   - **Gate 3 (`ABBA` vs Immutable V16 `c8a71e247`):** `v10_bench_harness.py --mode abba` (`all_arms_ok=true`, `8/8` `0.00000000` KLD, `4/4` bit-exact `diverse_fixed_decode` SHAs, clear net `tok/s` & `J/tok` win, `min_free_vram >= 1,900 MiB`).
   - **Gate 4 (Quality + 10-Cycle Soak):** `phase3_qualify.py` (`12/12` coding+admin, `3/3` 87.5K needles, `3/3` cancellations, `10/10` soak `190/190` tools, `0` VRAM leak).
   - **Gate 5 (128K + 64K):** `6/6` 120K needles (`>= 1,000 MiB` free VRAM) + `64K f16/f16` smoke (`19/19` tools).
   - **Gate 6 (Promotion Wiring + Live Hermes Smoke):** 4 `v17_profile_*.env` files (`--reasoning-budget 4096` retained), tested `scripts/rollback_daily_to_v16.sh`, `~/.local/share/hermes-inference-ui/run-model` (`run-model.v16.bak` + `RUN_MODEL_VERIFY_EXACT_OK`), `eval_server.sh` `long128k` update, and `3/3` Stage B2 Hermes smoke (`>= 1,900 MiB` free VRAM).
   - Export `v17_release/` patches, `v17_rocprof_summary.json`, `V17_SOURCE_AND_BUILD_PROVENANCE.md`, `docs/V17-PROMOTION-2026-12-XX.md`, and append new PRs to `docs/UPSTREAM-PR-PREP-V6-V12.md`.

---

## Track 4 — Breaking `80%+` on `SWE-bench Verified`, `n=100` Generalization, & Live Hermes `v0.4.0` Auto-Escalation

### Empirical Diagnosis From Track 3 (`v16_release/v16_track3_swebench80_summary.json`)
Track 3 revealed **two crisp, actionable mechanisms** behind the `36/50` tie (`38/50 = 76.0%` 3-tier union):
1. **Positive Localization (`+2` SymPy) vs. Negative Diff Anchoring (`-2` Django):**
   - Giving `S4-v2` S1-v2's file path (`sympy/polys/matrices/normalforms.py`) converted `sympy__sympy-23413` (`0 B` -> `PASS`), and warning against repeating S1-v2's `451 B` patch converted `sympy__sympy-15349`.
   - Showing S1-v2's narrow wrong diff anchored `S4-v2` on `django__django-14376` (`1,583 B` vs blind S4's `2,195 B` PASS) and `django__django-15503` (`621 B` vs blind S4's `3,400 B` PASS).
2. **Five Persistent `empty_patch` SymPy Misses (`sympy-18698`, `20916`, `21612`, `19040`, `20428`):**
   - On `sympy-20428`, `S4-v2` edited at step `17` and then reverted its patch to `0 B` by step `40`! On the other 4, `high` reasoned for `112–253 s` without landing an edit (`ed1=None`), hitting step `40` empty.

### Concrete Execution Plan (Stage Results under `/home/asens/.gemini/antigravity/scratch/inkling2-v17-staging/stage_swebench80_v2/`)

Run on the current promoted daily runtime (V17 if Track 3 promoted, else V16 `daily96k`):

1. **Arm `S4-loc` — Localization-Only Escalation + Empty-Patch/Revert Guard (`n=19` S1-v2 Misses, `max_steps=40`, `@12/@20`):**
   - **Zero-Leakage Localization-Only Handoff Packet:** Reuse `/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/stage_swebench80/s1v2_handoff_packets.json`, passing **ONLY S1-v2's modified file paths (and optionally function/class names touched) — STRICTLY OMITTING S1-v2's wrong unified diff!**
     - Prompt explicitly says: *"A prior fast attempt touched `<files>` and did NOT resolve all cases; diagnose the root cause independently from first principles rather than assuming a small local patch is sufficient."*
   - **Empty-Patch / Revert Guard:** Track `git diff --stat` in the harness; if an edit was reverted back to `0 B` (`sympy-20428` pattern) OR `steps >= 28` with `0 B` diff, inject a clear deterministic prefix-stable nudge instructing the agent to apply its best candidate fix and run `/tmp/repro.py` before step `36`.
   - **Compare `S1-v2 + S4-loc`** head-to-head against blind `S1-v2 + S4` (`36/50`) and diff-conditioned `S1-v2 + S4-v2` (`36/50`) with exact McNemar `p`-values and `kJ/solve`.
   - **Target:** Retain `15/16` Django (no diff anchoring!) AND keep `17–19/28` SymPy → **`38–41 / 50` (`76%–82%`)** in a clean **two-tier** pipeline!
2. **Optional Mini-Sweep on Remaining Persistent Misses (`n <= 12`):**
   - If `S1-v2 + S4-loc` reaches `38–39/50`, test a **single-variable** 3rd-tier anti-repeat retry (`S4-v2` diff-conditioned with `high_tool_budget_tokens=3072` vs `2048`) strictly on the remaining misses (zero leakage), measuring incremental `kJ/solve` ROI and whether `>= 40/50` (`80%+`) is achieved.
3. **Generalization Check — Stratified `n=100` `SWE-bench Verified` Slice:**
   - Extend `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/swebench_verified_50_manifest.json` with **`50` additional stratified `SWE-bench Verified` tasks** drawn strictly from the **same `6` already-cached local git mirrors & `uv` venvs** (`django`, `sympy`, `sphinx`, `scikit-learn`, `pylint`, `flask` — zero new repo clones or venv builds!).
   - Run the winning two-tier pipeline (`S1-v2` + best of `{S4, S4-loc}`) on the new `n=50` holdout slice to report an unbiased **`n=100` `SWE-bench Verified`** score (`±3–4%` 95% CI, exact repo & difficulty breakdown, zero cherry-picking).
4. **Live Hermes `baki-inkling-budget v0.4.0` Auto-Escalation Validation (`auto_escalate_coding_effort: true`):**
   - Add an isolated Stage B3 live Hermes smoke test (`scripts/run_stageB3_auto_escalate_smoke.py`) exercising a real `> 20`-step debugging turn on promoted daily runtime with `auto_escalate_coding_effort: true, auto_escalate_after_step: 20`:
     - Verify `minimal -> high` escalation triggers cleanly at step `20`, enforces `high_tool_budget_tokens=2048` + `temp=0.6` anti-collapse guard, keeps `>= 80%` KV prefix-cache hit across the transition (zero ShortConv rollback!), `0` empty replies, `>= 1,900 MiB` min free VRAM, and passes all unit tests.
     - Based on the empirical Stage B3 result, decide whether to keep `auto_escalate_coding_effort: false` opt-in (`v0.4.0`) or promote a safe default in `v0.5.0`.

---

## Overall Exit Criteria

- **Track 1:** Sanitized full dispatch-count histogram (`v17_dispatch_histogram.json`), DSpark HIP-graph audit verdict, and any winning bit-exact dispatch-compression patches (`0 B` spill, `0.000000` KLD).
- **Track 2:** `IQ4_NL` MoE (`3.076 ms`) and `nbatch_fa=32` verify FA (`3.888 ms`) audit & benchmark results (keep only `0 B`-spill, `0.000000`-KLD, `4/4`-SHA-exact wins).
- **Track 3:** Depth-adaptive `D4 -> D5` (or `M=6` FA) verdict; if Tracks 1–3 deliver a clear net win over V16 `c8a71e247`, complete **full 6-gate V17 promotion** (`v17_release/` patches, provenance, `v17_rocprof_summary.json`, tested `rollback_daily_to_v16.sh`, `run-model.v16.bak` + `RUN_MODEL_VERIFY_EXACT_OK`, `docs/V17-PROMOTION-2026-12-XX.md`, updated `docs/UPSTREAM-PR-PREP-V6-V12.md`); otherwise document clean negative results leaving immutable V16 untouched.
- **Track 4:** Sanitized report `docs/V17-SWEBENCH80-N100-AND-HERMES-ESCALATION-2026-12-XX.md` + `v17_release/v17_track4_swebench_summary.json` covering paired `n=50` McNemar (`S4` vs `S4-v2` vs `S4-loc` vs 3-tier), unbiased `n=100` `SWE-bench Verified` score, and Stage B3 live Hermes `auto_escalate_coding_effort` smoke verdict.
- **Clean State & Repo Push:** `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, `port_8091=CLOSED`, live `:9119` untouched, `hermes-inference-model.service` inactive, `card1` idle at `~57.14 MiB`, clean commit & push to `BAKI-inkling2-mini-repo` `origin/main` (zero raw JSONL/binaries/credentials; zero pushes to `llama.cpp`).
