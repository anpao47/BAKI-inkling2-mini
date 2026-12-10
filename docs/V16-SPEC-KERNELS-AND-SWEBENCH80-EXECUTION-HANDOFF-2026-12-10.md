# V16 Speculative Sweep, `gfx1201` Kernels, & `SWE-bench 80%+` / Hermes `v0.4.0` Execution Handoff Package (2026-12-10)

**Starting Baseline (Verified `origin/main` `ba200fc`, Clean & Idle):**
- **Promoted Daily Runtime:** Immutable **V15 (`cand17_v15_dspark_topk_fixup_argmax_gfx1201`, commit `1f49a4e6e21a4030d8699fd189ab62befca48dd8`, build `223`, stacked on V14 `e1e448dc7` / V13 `0cedc1bbe` / `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024/D4`, `K=q8_0/V=q4_0`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V15-PROMOTION-2026-12-09.md`](V15-PROMOTION-2026-12-09.md) & [`v15_release/V15_SOURCE_AND_BUILD_PROVENANCE.md`](../v15_release/V15_SOURCE_AND_BUILD_PROVENANCE.md).
  - Live target+DSpark `rocprofv3` baseline: [`v15_release/v15_rocprof_summary.json`](../v15_release/v15_rocprof_summary.json).
  - Instant V14 rollback verified: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v14.sh` + `~/.local/share/hermes-inference-ui/run-model.v14.bak`.
- **Track B Coding-Scaffolding Baseline & Live Hermes Plugin (`v0.3.0`):**
  - Report & summary: [`docs/V15-SWEBENCH60-AND-HERMES-AUTOSCAFFOLD-2026-12-09.md`](V15-SWEBENCH60-AND-HERMES-AUTOSCAFFOLD-2026-12-09.md) & [`v15_release/v15_track2_swebench60_summary.json`](../v15_release/v15_track2_swebench60_summary.json).
  - **Arm S1-v2 (`minimal 0.1`, `max_steps=40`, `@16/@26`, post-edit verify, clean-test-tree):** **`31/50` (`62.0%`, `empty_patch=2`, `0` test-patch conflicts, `114.75 tok/s`, `32.16 kJ/solve`)**.
  - **Two-Tier `S1-v2 + S4` (`high 0.9` on `19` unresolved, `max_steps=40`):** **`36/50` (`72.0%`, `15/16 = 93.8%` Django, `123.74 tok/s`, `52.36 kJ/solve`)**.
  - Harness script: [`scripts/run_track2_swebench60.py`](../scripts/run_track2_swebench60.py); baseline Track B JSONLs in `/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60/`.
  - Middleware plugin: [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) (`v0.3.0`, synced to `~/.hermes/plugins/baki-inkling-budget/`, `coding_step_nudge_mode: "auto"` default with deterministic prefix-stable replay, `9/9` unit tests in [`scripts/test_baki_inkling_budget.py`](../scripts/test_baki_inkling_budget.py), `3/3` Stage B2 live Hermes smoke PASS).
  - Pre-built `SWE-bench Verified` 50-task assets ready on BAKI (zero redownload): `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/{swebench_verified_50_manifest.json, mirrors/*.git, venvs/*}`.
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — cap builds strictly at **`-j3` max**; verify `df -h ~ >= 3 GiB` free before building). Active clean branch `v15-opt` (`1f49a4e6e`) in `~/workspace/upstream-pr-staging/llama.cpp`, shared build dir `~/workspace/upstream-pr-staging/build-gfx1201`.
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM, `/tmp/baki_swebench_sandboxes/` empty.
- **Note on Upstream `llama.cpp` PRs (Decoupled Gate):** All 14 prepared PRs (`PR-1..PR-13` + `PR-4c` + `PR-Chat`) remain staged locally in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md). **Do NOT push to a `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without explicit user sign-off.**

---

## Hard Operational Guardrails (All 3 Tracks)

1. **Single GPU job at a time on BAKI.** Manage port `8091` strictly via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT` (or `abba_runner.ManagedServer`). Run CLI `llama-bench` / `test-backend-ops` / `rocprofv3` *only* when `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases or live Hermes `:9119`.** Immutable V2–V15 releases (`candidates/cand17_v15_*`, `releases/v15_*`, etc.), live Hermes `:9119`, and inactive `hermes-inference-model.service` remain untouched unless a V16 candidate passes every promotion gate (Gates 1–6) and provides a tested `scripts/rollback_daily_to_v15.sh` + `run-model.v15.bak`.
3. **Thermal, VRAM, Sandbox, & Build-Host Safety:**
   - Keep `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce `min_vram_free_mib >= 1,900 MiB` (`daily96k`), `>= 1,000 MiB` (`long128k`), and post-run recovery to `~57.14 MiB`.
   - When using `llvm-objcopy --dump-section .hip_fatbin=... <lib>` to inspect ELF spills, **always pass `/dev/null` as the output path** so symlinks are never rewritten in place!
   - All `SWE-bench` runs must use ephemeral `git archive <base_commit>` + fresh `git init` sandboxes in `/tmp/baki_swebench_sandboxes/` (destroyed in `finally:`).
   - Strictly `-j3` max on `neon-bonsai-lab`; check `df -h ~ >= 3 GiB` free before building.
4. **Strict Single-Variable Discipline, Zero Leakage, & Repo Hygiene:**
   - Test one speculative param, kernel, or scaffolding variable at a time; revert any kernel change that introduces register spill (`> 0 B`), regresses another regime, or shifts `mean_kl` (`> 1e-4`).
   - In Track 3 feedback-conditioned escalation (`S4-v2`), feed **only** S1-v2's own self-generated patch/repro trace (NEVER touch or leak official `test_patch` or gold patch!).
   - Commit docs, sanitized JSON summaries, patch files, and plugin/harness source ONLY — zero raw JSONL dumps, binaries, tarballs, weights, or credentials.

---

## Recommended Execution Order (`Track 1` -> `Track 2` -> `Track 3`)

| Track | Scope | Est. Time | Why This Order |
|---|---|---:|---|
| **Track 1 (Speculative Sweep)** | **Re-sweep `--draft-max` (`D4..D8`) & `--draft-p-min` on Promoted V15 (`daily96k`)** | `~45–90 m` | Zero compilation first! DSpark draft time dropped `-44.2%` from V13 -> V15 (`3.17 ms` vs `~29 ms` target verify), so optimal `n_max` may have shifted upward (`D5–D7`). Tells Track 2 immediately which verify batch `M = n_max + 1` to optimize! |
| **Track 2 (V16 `gfx1201` Kernels)** | **DSpark `Q5_K` `lm_head` audit + Bit-Exact `Q8_0 M=5` + Dispatch-Count Compression (`loop_ctrl`/`depth_mix`/`short_conv`/DSpark copies) + Optional Matching FA `ncols1` Tile** -> Full 6-Gate V16 Promotion | `~4–8 h` | Targets V15's exact remaining `rocprofv3` hotspots (`0 B` spill, `0.00000000` KLD). If V16 promotes, Track 3 runs even faster on V16. |
| **Track 3 (`SWE-bench 80%+` & Hermes `v0.4.0`)** | **Feedback-Conditioned `S4-v2` (`n=19` S1-v2 misses) + `baki-inkling-budget v0.4.0` (Shell-Edit Detection + Opt-In Auto-Escalation) + Optional `n=100` Eval Slice** | `~2–4 h` | Attacks the exact root causes of Track B's `14` remaining misses (`4` S4 blind-empty regressions on tasks S1-v2 patched, `4` late-edit timeouts, `3` early/repeat-patch traps) and hardens live Hermes middleware. |

*(All 3 tracks are modular — you can execute `1 -> 2 -> 3` in sequence or run any track standalone.)*

---

## Track 1 — Speculative Decoding Re-Tune on Promoted V15 (`D4..D8` & `--draft-p-min`)

### Motivation & Starting Point
- In `v15_profile_96k_b2048_ub1024_default.env`, `SPEC_DRAFT_N_MAX="4"` (`D4`, verify `M=5`) has been frozen since V12.
- Across V14 + V15, DSpark draft latency fell **`-44.2%`** (`-31.5%` in V14, `-18.5%` in V15) down to **`3.17 ms/draft`** (`~10%` of target verify time), while coding-agent acceptance is **`55.1%` (`minimal`) -> `63.0%` (`high`)** (higher on structured edits and boilerplate).
- **Important Interaction with Target FA (`14a-v4`):** V14's packed-16 WMMA FA kernel is instantiated specifically for `ncols1=5, ncols2=3` (`M=5`, i.e. `D4`). Testing `D5` (`M=6`), `D6` (`M=7`), `D7` (`M=8`) will reveal:
  1. Whether `D5..D7` already beats `D4` out-of-the-box on V15, OR
  2. Whether `D5..D7` improves tokens/verify-cycle (`mean_accepted`) enough that adding a matching `0 B`-spill packed-16 WMMA FA instantiation (`ncols1=6/7/8`, `ncols2=2` or `3`) in Track 2 unlocks a larger combined win!

### Concrete Execution Plan (Stage Results under `/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/stage_spec_sweep/`)
1. **Sweep Matrix (Fixed Seed, Deterministic Prompts, Promoted V15 `daily96k`):**
   - Test `SPEC_DRAFT_N_MAX` in `{4, 5, 6, 7, 8}` (and `draft-p-min` sweep `{default, 0.05, 0.10}` on the top two `n_max` values) across:
     - `diverse_fixed_decode` (`4` prompts at `d=8K`, `d=48K`, `d=90K` via `v10_bench_harness.py` or a clean standalone sweep harness) — measuring `tok/s`, `ms/step`, `mean_accepted_per_draft`, `draft_ms`, `verify_ms`, `min_vram_free_mib`, and `J/tok`.
     - **Coding/Agentic Subset (`warm_agent_16k` + `5` representative `SWE-bench` multi-turn replays — both `minimal` and `high`):** Speculative acceptance is significantly higher on code/diffs than prose; evaluate both prose and coding regimes!
2. **Bit-Exactness & VRAM Gate:**
   - Verify greedy/fixed-seed output SHAs remain **bit-exact** (or KLD `0.00000000` on target logits) and `min_vram_free_mib >= 1,900 MiB` (`daily96k`) and `>= 1,000 MiB` (`long128k`).
3. **Decision Gate:**
   - **Adopt in V15/V16 daily profile** ONLY if a candidate `n_max` / `draft-p-min` delivers **`>= +2.0%` net `tok/s` AND lower `J/tok`** across both `diverse_fixed_decode` and `warm_agent_16k` with **zero regression at `d=90K`** and `min_vram_free >= 1,900 MiB`.
   - If `D5` (`M=6`) or `D7` (`M=8`) increases `mean_accepted` but loses verify speed purely due to FA `<5,3>` fallback, record the exact `verify_ms` delta and hand off a targeted FA tile instantiation (`ncols1=6` or `8`) directly into Track 2!

---

## Track 2 — V16 `gfx1201` Kernel & Dispatch Push (`v16_*_gfx1201`)

### Empirical Starting Profile (`v15_release/v15_rocprof_summary.json`, Live `d=71K` Target+DSpark)
On promoted V15 (`1f49a4e6e`), one live verify+draft cycle takes **`33.567 ms`** (`29.901 ms` target verify + `3.666 ms` DSpark draft, `2,303` dispatches):

| Remaining Bottleneck | Calls / Cycle | GPU Time | Est. Live CP Gap (`~2.2 µs/disp`) | Exact Target (`llama.cpp`) |
|---|---:|---:|---:|---|
| **1. DSpark `Q5_K` `mul_mat_q_few_wmma`** | `1` | **`0.596 ms`** | — | **#1 DSpark hotspot!** Check if DSpark `lm_head` (`200K` vocab) is computing `M=5` rows when only `1` row is needed (`src/llama-graph.cpp` / DSpark draft graph)! |
| **2. `Q8_0 M=5` (`mmvq` in DSpark + Target)** | `56` (`21` + `35`) | **`0.845 ms`** (`0.530` + `0.315`) | `0.12 ms` | `ggml/src/ggml-cuda/mmvq.cu` & `mmq-few.cu` — V15's `15c-2` was `+27.2%` faster but rejected for Target KLD (`float` vs `half` `Q8_1` scale). |
| **3. Target Recurrent/Control Dispatches (`loop_ctrl` + `depth_mix` + `short_conv`)** | **`359`** (`96` + `87` + `176`) | **`1.980 ms`** (`0.954` + `0.487` + `0.539`) | **`~0.79 ms`** | `ggml/src/ggml-cuda/` custom Inkling-2 kernels (`loop_ctrl_fused_f32`, `depth_mix_f32`, `short_conv_f32`). |
| **4. DSpark Small Copy/Concat Dispatches** | **`81`** (`48` copy + `33` concat) | **`0.161 ms`** (`0.083` + `0.078`) | **`~0.18 ms`** | DSpark graph `__amd_rocclr_copyBuffer` + `concat_cont` (24.7% of all DSpark dispatches!). |
| **5. Target FA `<128, 128, 5, 3>`** | `48` | **`4.130 ms`** | `0.11 ms` | `ggml/src/ggml-cuda/fattn-wmma-f16.cuh` (software prefetching / Track 1 `ncols1` match if `D5..D7` wins). |
| *(Reference — Bandwidth Ceiling)* | `308` | `13.94 ms` | `0.68 ms` | `mul_mat_q_few_wmma` + `mul_mat_vec_q_moe<IQ4_NL, 8>` already near RX 9070 `~670 GB/s` ceiling (only pursue via Gate+Up MoE fusion if #1–#4 leave clean room). |

### Concrete Execution Plan (Stage Work under `/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/`)
Branch `v16-opt` cleanly from `v15-opt` (`1f49a4e6e`) on `neon-bonsai-lab:~/workspace/upstream-pr-staging/llama.cpp` (verify `df -h ~ >= 3 GiB` free; `-j3` max). Test **strictly one candidate at a time** (separate commits; revert any candidate with `> 0 B` spill, `mean_kl > 1e-4`, or neutral/regressive ABBA):

1. **Candidate `16a-1` (DSpark `Q5_K` `lm_head` Audit, `0.596 ms` #1 DSpark Hotspot):**
   - Dump exact tensor dimensions of that single `mul_mat_q_few_wmma<(ggml_type)13>` call in DSpark (`0.596 ms`).
   - If it is computing `M=5` rows (`n_tokens=5` verify/ingest step in DSpark) when only the final token's logits are consumed (`logits_all=false`), prune to `M=1` (via `n_outputs=1` / `out_ids` in DSpark draft graph) -> could cut **`~0.40–0.45 ms/cycle`** (`-12%` of all DSpark time!) with `0.00000000` KLD!
   - If it is genuinely `M=1` (`200K × d_model` `Q5_K` GEMV), inspect `mmq-few` vs `mmvq<Q5_K, 1>` bandwidth saturation on `gfx1201`.

2. **Candidate `16a-2` (Bit-Exact `Q8_0 M=5`, `0.845 ms` across DSpark + Target):**
   - Two clean bit-exact approaches (test in order):
     - **Option A (Exact `half`-scale `Q8_0` `mmvq` fast path on `gfx1201`):** Tune `mul_mat_vec_q<GGML_TYPE_Q8_0, 5>` (2-row/warp or vector `int4` loads while keeping exact `half` `Q8_1` scale arithmetic) -> **`0.00000000` KLD on BOTH Target and DSpark**.
     - **Option B (Exact `half`-converted `Q8_1` scale inside `mmq-few` for `Q8_0`):** Verify whether matching `mmvq`'s `half` scale path inside `mmq-few` restores `0.00000000` KLD on Target while keeping `15c-2`'s `+27.2%` speedup!
   - **Gate:** `0 B` spill, `MUL_MAT 2877/2877` PASS, `8/8` `0.00000000` KLD, `4/4` bit-exact `diverse_fixed_decode` SHAs.

3. **Candidate `16b` (Recurrent/Control & DSpark Dispatch-Count Compression — Attacking Both GPU Time & `~5.1 ms` CP Launch Floor):**
   - **`16b-1` (`loop_ctrl_fused_f32` `96×`, `0.954 ms` + `depth_mix_f32` `87×`, `0.487 ms`):** Profile occupancy/memory traffic of `loop_ctrl_fused_f32<192,4,2,5>` (`~10 µs/call` for tiny control tensors). Vectorize (`float4` / warp-level reduction) and inspect whether adjacent `loop_ctrl` + `depth_mix` or `short_conv` (`176×` calls = `88× true` + `88× false`, `0.539 ms`) can fuse or cut launch count.
   - **`16b-2` (DSpark `48× copyBuffer` + `33× concat_cont`):** Inspect why DSpark issues `81` copy/concat ops per cycle (likely KV/state shifts or Markov input assembly) and elide/fuse contiguous views where safe.
   - **Target:** Cut `>= 100–200` dispatches/cycle (`~0.25–0.45 ms` CP gap) + `>= 0.4–0.7 ms` GPU time.

4. **Candidate `16c` (Track-1-Driven FA Tile OR FA `<128,128,5,3>` Prefetching):**
   - If Track 1 showed `D5` (`M=6`) or `D7` (`M=8`) wins on acceptance but needs a fast verify FA kernel, instantiate `0 B`-spill packed-16 WMMA FA for that exact `ncols1`.
   - Otherwise, test software-pipelined K/V prefetching in `flash_attn_ext_f16<128, 128, 5, 3>` (`4.130 ms` at `d=71K`) — keep ONLY if `0 B` spill, `FLASH_ATTN_EXT 4485/4485` PASS, `0.00000000` KLD, and measurable `d=48K/90K` speedup.

5. **Full 6-Gate V16 Promotion (Promote ONLY If Clear Net Win Over Immutable V15 `1f49a4e6e`):**
   - Stage `candidates/cand18_v16_*_gfx1201/bin` + `releases/v16_*_gfx1201/candidate_bin_SHA256SUMS` (`29/29 OK`).
   - **Gate 1 (ELF):** `0 B` spill across all new/modified kernels (`llvm-objcopy ... /dev/null` + `llvm-readelf --notes`).
   - **Gate 2 (Correctness):** `test-backend-ops -b ROCm0` (`100%` PASS across all touched ops) + `test-chat` `100%` PASS.
   - **Gate 3 (`ABBA` vs V15 `1f49a4e6e`):** `v10_bench_harness.py --mode abba` (`all_arms_ok=true`, `8/8` `0.00000000` KLD, `4/4` bit-exact `diverse_fixed_decode` SHAs, clear net `tok/s` & `ms/step` win, `min_free_vram >= 1,900 MiB`).
   - **Gate 4 (Quality + 10-Cycle Soak):** `phase3_qualify.py` (`12/12` coding+admin, `3/3` 87.5K needles, `3/3` cancellations, `10/10` soak `190/190` tools, `0` VRAM leak).
   - **Gate 5 (128K + 64K):** `6/6` 120K needles (`>= 1,000 MiB` free VRAM) + `64K f16/f16` smoke (`19/19` tools).
   - **Gate 6 (Promotion Wiring + Live Hermes Smoke):** 4 `v16_profile_*.env` files (`--reasoning-budget 4096` retained), tested `scripts/rollback_daily_to_v15.sh`, `~/.local/share/hermes-inference-ui/run-model` (`run-model.v15.bak` + `RUN_MODEL_VERIFY_EXACT_OK`), `eval_server.sh` `long128k` update, and `3/3` Stage B2 Hermes smoke (`>= 1,900 MiB` free VRAM).
   - Export `v16_release/` patches, `v16_rocprof_summary.json`, `V16_SOURCE_AND_BUILD_PROVENANCE.md`, `docs/V16-PROMOTION-2026-12-XX.md`, and append new PRs to `docs/UPSTREAM-PR-PREP-V6-V12.md`.

---

## Track 3 — Push `SWE-bench Verified` to `80%+` & Upgrade `baki-inkling-budget v0.4.0`

### Empirical Failure Taxonomy of Track B's `14` Remaining Misses (`S1-v2 + S4 = 36/50 = 72.0%`)
Inspecting `/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60/{s1v2_minimal_40_earlynudge,s4_high_40_escalated}.jsonl` explains all `14` remaining misses (`12/14` are `sympy/sympy`; `django` is already `15/16 = 93.8%`):

| Failure Pattern | Count | Exact Instances & Measured Evidence | Targeted Fix in Track 3 |
|---|---:|---|---|
| **1. Blind `S4` Emitted `empty_patch` Where `S1-v2` Already Found & Patched the Right Area!** | **`4`** | `sympy-18698` (S1v2 `1430 B` vs S4 `0 B`), `sympy-20916` (`<15 min`, S1v2 `740 B` vs S4 `0 B`), `sympy-22080` (S1v2 `798 B` vs S4 `0 B`), `sympy-23413` (S1v2 `1256 B` vs S4 `0 B`) — restarting `S4` blind threw away S1-v2's file localization and wasted 40 steps re-searching! | **Feedback-Conditioned `S4-v2`:** Seed `S4-v2` with a compact summary of S1-v2's modified file paths, unified diff (truncated `<= 60` lines), and S1-v2's own final assistant summary / self-test output (zero gold test leakage!). |
| **2. Late First Edit (`step 34–40`) — Zero Post-Edit Debug Runway** | **`4`** | `sphinx-10673` (`ed1=39/40`), `sympy-20428` (`ed1=26/34`), `sympy-21612` (`ed1=37/39`), `sympy-21596` (`ed1=17/30`) — `S4` waited until step `30–40` before editing! | **Earlier `S4-v2` Nudge Schedule (`@12` / urgent `@20`)** since S4 already receives S1-v2's file localization! |
| **3. Early Stop / Identical-Patch Attractor** | **`3`** | `django-14315` (`<15 min`, `st=17/15`), `sympy-15349` (`st=13/21`, **exact same `451 B` patch in both S1-v2 & S4!**), `sympy-18199` (`st=18/28`) — stopped early believing narrow repro passed. | **Explicit Anti-Repeat & Edge-Case Prompt in `S4-v2`:** *"A prior attempt produced the patch below and did NOT fully solve all edge cases — inspect why it is incomplete, write a broader `/tmp/repro.py` edge-case check, and produce a more complete fix."* |
| **4. Deep SymPy Exploration Loops (`0` patch in both or late wrong patch)** | **`3`** | `sympy-19040` (`0 B` in both), `sympy-20438` (`st=36/40`), `sympy-21930` (`st=40/34`) | Combine feedback-conditioning + earlier `@12/@20` nudging (or test `reasoning_budget_tokens=3072` on `high` tool turns). |

*(Secondary middleware observation: across the 14 misses, `edit_file` count was `0` on `6/14` patched S1-v2 runs (`django-14315`, `sphinx-10673`, `sympy-20916`, `sympy-21596`, `sympy-23413`) and `2` patched S4 runs (`sympy-20428`, `sympy-21596`) because Inkling-2 edited files via `run_shell` (`python -c` / `sed`), which `baki-inkling-budget` doesn't yet classify as an edit!)*

### Concrete Execution Plan (Stage Results under `/home/asens/.gemini/antigravity/scratch/inkling2-v16-staging/stage_swebench80/`)

1. **Arm `S4-v2` — Feedback-Conditioned Targeted `high 0.9` Escalation (`n=19` S1-v2 Unresolved Issues, `max_steps=40`):**
   - Run on the current promoted daily runtime (V16 if Track 2 promoted, otherwise V15 `daily96k` — takes only `~45–60 min` for 19 issues!).
   - **Zero-Leakage Handoff Packet (built strictly from S1-v2's own sandbox artifacts—NEVER touches gold `test_patch`!):**
     - Save S1-v2's self-generated `git diff` (if non-empty, capped to `60` lines) + modified filenames + S1-v2's last self-test/summary into the initial `S4-v2` user prompt *(note: if S1-v2's raw diff wasn't persisted in `s1v2_minimal_40_earlynudge.jsonl`, either extract from S1-v2's saved patch field if present or re-run S1-v2 only on the `19` unresolved tasks—or add `patch_diff` logging to `run_track3_swebench80.py`—verify what's stored in `s1v2_minimal_40_earlynudge.jsonl` first!)*.
   - **Tighter `S4-v2` Nudge Cadence:** First edit nudge at step **`12`**, urgent nudge at step **`20`** (leaving `20` steps for iterative testing/edge-case refinement).
   - **Expected Result:** Convert `3–6` additional issues from Buckets 1–3 (`sympy-20916`, `django-14315`, `sympy-15349`, `sympy-18698`, `sphinx-10673`, `sympy-22080`), lifting two-tier **`S1-v2 + S4-v2` from `36/50` (`72.0%`) to `39–42/50` (`78%–84%`)** at even lower `kJ/solve`!

2. **Hermes Plugin Upgrade (`baki-inkling-budget v0.4.0`):**
   - Upgrade [`plugins/baki-inkling-budget/__init__.py`](../plugins/baki-inkling-budget/__init__.py) and [`plugin.yaml`](../plugins/baki-inkling-budget/plugin.yaml) (and sync to `~/.hermes/plugins/baki-inkling-budget/`):
     1. **Shell/Terminal File-Edit Detection:** In `_apply_coding_step_nudge`, when an assistant invokes a shell/terminal tool (`terminal`, `run_shell`, `bash`, `exec`, `run_command`), parse its JSON arguments (`command` / `cmd`) and mark `has_edited = True` when clear in-place file-edit patterns appear (`sed -i`, `perl -pi`, `git apply`, `patch -p`, `tee `, `open(..., 'w')` / `write_text(`, non-`/tmp/` `>` / `>>` redirection), while ignoring read-only commands (`pytest`, `git status`, `git diff`, `grep`, `cat <file>`, `/tmp/` scratch scripts). Keep deterministic cross-step/cross-turn KV prefix invariance `100%` intact!
     2. **Opt-In Adaptive Coding Effort Escalation (`auto_escalate_coding_effort: false` default, `auto_escalate_after_step: 20`):** When explicitly enabled by a user on a coding session (`minimal`/`low` effort), automatically elevate `reasoning_effort` (`minimal -> high`, with `high_tool_budget_tokens=2048` + `temp=0.6` guard) once a single user turn exceeds `auto_escalate_after_step` tool calls without finishing — bringing the empirical `+10 pp` two-tier coding boost directly into live Hermes sessions while keeping easy turns fast & cheap! *(Must remain `false` by default until explicitly validated in a live multi-turn escalation smoke!)*
   - **Adoption Gate:**
     - Expand [`scripts/test_baki_inkling_budget.py`](../scripts/test_baki_inkling_budget.py) to verify shell-edit detection (true positives + read-only/`/tmp/` false-positive guards), strict cross-step & cross-turn KV prefix invariance (`out_{t+1}[:len(out_t)] == out_t`), opt-in `auto_escalate_coding_effort` behavior (off by default, activates only at `>= step 20` in coding mode), and backward compatibility.
     - Hermes `parse_manifest_file` + `validate_config_schema` (`version=0.4.0`, `0` warnings).
     - Isolated Stage B2 live Hermes smoke (`run_stageB2_hermes_smoke.py`) on promoted daily profile: **`3/3` PASS (`overall_pass=True`)**, `>= 80%` cache hit, `0` empty replies, **`>= 1,900 MiB`** min free VRAM.

3. **Optional Stretch — Generalization Check (`n=100` `SWE-bench Verified` or `Aider Polyglot`):**
   - Only after Tracks 1–3 core deliverables pass: expand the stratified `SWE-bench Verified` manifest from `n=50` -> `n=100` (reusing the same `6` local mirrors & `uv` venvs, zero extra repo downloads if sampled from those 6 repos) or run `Aider Polyglot` to tighten confidence intervals (`±3%`) and validate multi-language coding generalization.

---

### Overall Exit Criteria
- **Track 1:** Sanitized speculative sweep summary (`v16_spec_sweep_summary.json`) with clear adopt/keep-D4 verdict across `d=8K/48K/90K` + coding subset.
- **Track 2:** Either **V16 promoted** (passing all 6 gates with `0 B` spill, `0.00000000` KLD, tested `rollback_daily_to_v15.sh`, `v16_release/` patches & provenance, `docs/V16-PROMOTION-2026-12-XX.md`, updated `docs/UPSTREAM-PR-PREP-V6-V12.md`) OR clean negative-result documentation keeping promoted immutable **V15 `1f49a4e6e`** untouched.
- **Track 3:** Sanitized report `docs/V16-SWEBENCH80-AND-HERMES-V040-2026-12-XX.md` with paired McNemar table (`Stage G2` vs `S1` vs `S1-v2` vs `S1-v2+S4` vs `S1-v2+S4-v2`), 14-miss conversion table, `baki-inkling-budget v0.4.0` unit tests + `3/3` Stage B2 live Hermes smoke results.
- **Clean State & Repo Push:** `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, `port_8091=CLOSED`, live `:9119` untouched, `card1` idle at `~57.14 MiB`, clean commit & push to `BAKI-inkling2-mini-repo` `origin/main` (zero raw JSONL/binaries/credentials; zero pushes to `llama.cpp`).
