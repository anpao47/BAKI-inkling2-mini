# V14 Optional Follow-Ups Execution Handoff Package — Hermes Coding Scaffolding (`SWE-bench` Empty-Patch Unlock) & V14 `gfx1201` Kernel Research (2026-12-09)

**Starting Baseline (Verified `origin/main` `d825c62`, Clean & Idle):**
- **Promoted Daily Runtime:** Immutable **V13 (`v13_rebased_gqa_fattn_mmq0spill_gfx1201`, commit `0cedc1bbe`, build `218`, rebased on `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024/D4`, `K=q8_0/V=q4_0`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V13-PROMOTION-2026-12-08.md`](V13-PROMOTION-2026-12-08.md) & [`v13_release/V13_SOURCE_AND_BUILD_PROVENANCE.md`](../v13_release/V13_SOURCE_AND_BUILD_PROVENANCE.md).
  - Stage G baseline report: [`docs/V13-CODING-AGENT-EVAL-REPORT-2026-12-08.md`](V13-CODING-AGENT-EVAL-REPORT-2026-12-08.md).
  - Instant V12 rollback verified: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v12.sh` + `~/.local/share/hermes-inference-ui/run-model.v12.bak`.
- **Live Hermes Middleware:** [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) installed and active (`minimal` `2048` / `high` `2048` tool or `4096` non-tool, `temp=0 -> 0.6/0.95` loop guard, `max_tokens` floor, plus `--reasoning-budget 4096` server backstop).
- **Pre-Built Stage G2 Assets Ready on BAKI (Zero Redownload Needed):**
  - Gold-verified 50-task manifest: `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/swebench_verified_50_manifest.json` (`django/django`: 16, `sympy/sympy`: 28, `sphinx-doc/sphinx`: 4, `pylint-dev/pylint`: 1, `pallets/flask`: 1; `<15 min`: 18, `15 min–1h`: 29, `1–4h`: 3).
  - Bare git mirrors (`6` repos): `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/mirrors/*.git`.
  - Isolated Python 3.10 `uv` virtualenvs (`6` repos): `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/venvs/*`.
  - Harness scripts: `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/scripts/{prepare_swebench_sandboxes.py,run_stageG2_swebench_eval.py}`.
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — cap builds strictly at **`-j3` max**; **`7.4 GiB` free on `/`** as of `2026-12-09` — check `df -h ~` before building and prune old `.tar.gz` bundles if `< 3 GiB` free). Active branch `v13-opt` (`0cedc1bbe`) in `~/workspace/upstream-pr-staging/llama.cpp`, shared build dir `~/workspace/upstream-pr-staging/build-gfx1201`.
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM.
- **Note on Upstream `llama.cpp` PRs (Decoupled Gate):** All 9 rebased PR branches (`PR-1..PR-6` incl. `PR-4c`) plus V13 `PR-7`, `PR-8`, and `PR-Chat` remain staged locally in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md). **Do NOT push to a `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without explicit user sign-off.**

---

## Hard Operational Guardrails (Both Follow-Up Tracks)

1. **Single GPU job at a time on BAKI.** Manage port `8091` strictly via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT` (or `abba_runner.ManagedServer`). Run CLI `llama-bench` / `test-backend-ops` / `rocprofv3` *only* when `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases or live Hermes `:9119`.** Immutable V2–V13 releases (`candidates/cand15_v13_*`, `releases/v13_*`, `candidates/cand14_v12_*`, frozen V3 `6117d0628`), live Hermes `:9119`, and inactive `hermes-inference-model.service` remain untouched unless a V14 candidate passes every promotion gate and provides a tested `scripts/rollback_daily_to_v13.sh` + `run-model.v13.bak`.
3. **Thermal, VRAM, Sandbox, & Build-Host Safety:**
   - Keep `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce `min_vram_free_mib >= 1,900 MiB` (`daily96k`), `>= 1,000 MiB` (`long128k`), and post-run recovery to `~57.14 MiB`.
   - All `SWE-bench` runs must use ephemeral `git archive <base_commit>` + fresh `git init` sandboxes in `/tmp/baki_swebench_sandboxes/` (zero future git history, zero host repo access, zero `:9119` access, destroyed in `finally:`).
   - Strictly `-j3` max on `neon-bonsai-lab`; monitor disk space (`>= 3 GiB` free).
4. **Strict Single-Variable Discipline & Repo Hygiene:** One variable at a time for both scaffolding A/Bs and kernel candidates; revert any kernel change that adds register spill (`> 0 B`), regresses another regime, or shifts `mean_kl` (`> 1e-4`). Commit docs, sanitized summaries, patch files, and plugin/harness source only — zero raw JSONL dumps, binaries, tarballs, weights, or credentials.

---

## Recommended Execution Order (`Track 1 -> Track 2` or Independent)

| Track | Scope | Est. Time | Rationale |
|---|---|---:|---|
| **Track 1 (Scaffolding)** | **Hermes Coding Scaffolding & Step-Horizon A/B** on Promoted V13 (`50` Gold-Verified `SWE-bench Verified` Tasks) | `~3–5 h` | Zero compilation; reuses existing V13 binary + pre-built mirrors/venvs/manifest immediately; directly tests the #1 Stage G2 bottleneck (`25/35` Pass-1 misses were `empty_patch` at the 28-step cap while patch precision was already `60.0%`). |
| **Track 2 (V14 Kernels)** | **V14 `gfx1201` RDNA 4 Kernel Research & Promotion Gate** (`fattn-mma-f16` GQA for DSpark `pp5`, remaining dispatch/CP host-gap cuts, live target+draft `rocprofv3`) | `~5–10 h` | Builds directly atop clean `v13-opt` (`0cedc1bbe`); targets the exact remaining V13 bottlenecks (`5.086 ms` `flash_attn_ext_f16` in `pp5_d65536`, `~1,845` decode dispatches / `6.1–6.4 ms` CP host gap, and live DSpark target+draft step overhead). |

*(The two tracks are fully decoupled: you can run Track 1 only, Track 2 only, or Track 1 → Track 2 in order. If Track 2 promotes V14, re-running Track 1's winning arm on V14 gives an apples-to-apples V13 vs V14 end-to-end coding wall-time & energy comparison.)*

---

## Track 1 — Hermes Coding Scaffolding & Step-Horizon Optimization (`SWE-bench` Empty-Patch Unlock)

### Motivation (Empirical Finding from Stage G2)
In [`docs/V13-CODING-AGENT-EVAL-REPORT-2026-12-08.md`](V13-CODING-AGENT-EVAL-REPORT-2026-12-08.md), promoted V13 (`IQ3_S`, `3.50 bpw`) achieved:
- **Pass 1 (`minimal 0.1`, max `28` steps, `budget=2048`):** `15/50` (`30.0%`) resolved — **`15/25` (`60.0%`)** among tasks where the agent emitted a non-empty patch, and **`8/16` (`50.0%`)** on `django/django` (`10/16 = 62.5%` with Pass 2 `high`).
- **Dominant Failure Mode:** **`25/35` Pass-1 misses (`71%` of all failures!)** produced `empty_patch` because the agent hit the `28`-step exploration cap (`28/50` hit cap in Pass 1; `29/35` hit the `30`-step cap in Pass 2) — heavily concentrated in `sympy/sympy` (`6/28 = 21.4%`), where deeply nested module trees consumed 20–28 search/read calls before the first `edit_file`.
- **Hypothesis:** Giving the agent explicit step-budget awareness + a realistic step horizon (`55–60` steps) + lightweight directory/symbol navigation should convert a substantial share of the `25/50` `empty_patch` bucket into real official `FAIL_TO_PASS + PASS_TO_PASS` solves without changing model weights or increasing VRAM.

### Concrete Execution Plan (Clean 3-Arm Ablation on Exact Same 50 Tasks)
Stage scripts/results under `/home/asens/.gemini/antigravity/scratch/inkling2-v14-staging/stage_scaffolding/` (keep Stage G2 V13 baseline JSONLs untouched for exact paired McNemar comparison!).

1. **Pre-Run Diagnostic (CPU-only, `5 min`):**
   - Inspect Stage G2's `25` Pass-1 `empty_patch` records in `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/results/stageG2/swebench_v13_pass1_minimal.jsonl` (steps, tool counts, `max_prompt_tokens`, repo breakdown) to confirm how many wasted steps were repeated `search_code` / `read_file` pagination vs failing `run_shell` commands.
2. **Arm S1 — Constant-Budget Scaffolding Nudge (`max_steps=28`, `minimal 0.1`, `daily96k`):**
   - Keep `max_steps=28`, `effort="minimal"`, `temp=0.6`, `budget=2048` **identical** to Stage G2 Pass 1, changing **only** the scaffolding guidance:
     1. Append a compact `[Step k/28 | remaining: R]` footer to each tool result so the model sees its remaining budget.
     2. If no file has been edited by step `16`, append a one-line nudge to the tool response: *"You have not edited any file yet and have 12 steps remaining — pinpoint the root cause, apply a minimal edit_file fix, and run tests."*
     3. Add a lightweight `list_dir(path)` tool (or allow `search_code` filename-only globbing) so the agent stops burning 5–8 shell steps on `ls`/`find`.
   - **Goal:** Quantify pure scaffolding/nudge gain at constant `28`-step ceiling (compare paired `S1` vs Stage G2 Pass 1 `15/50 = 30.0%`, `empty_patch` `25 -> ?`, wall time, Joules/issue).
3. **Arm S2 — Extended Realistic Horizon (`max_steps=55`, `minimal 0.1`, `daily96k`, Same Nudge/Tools as S1):**
   - Run **all 50 tasks** (or cleanly run `S2` on the `35` tasks unresolved by `S1`, OR run full `50` with `max_steps=55` and edit nudge at step `30` — full `50` is cleaner and avoids horizon-dependent prompt drift; with `~105 tok/s` decode and `94%` prefix cache, `50` tasks takes `~1.5–2.2 h`!).
   - Guard against context overflow cleanly (`max_prompt_tokens` warning at `72K`, hard finalize at `82K`, keeping `min_vram_free_mib >= 1,900 MiB`).
   - Also guard `test_patch` integrity: instruct the agent to run tests or scratch scripts without modifying existing tracked test files unless strictly necessary (eliminates the `1` `test_patch_apply_failed` conflict seen in Stage G2 Pass 2).
   - **Goal:** Measure exact conversion of `empty_patch` (`25/50 -> ?`), `sympy/sympy` lift (`21.4% -> ?`), overall `minimal` resolved rate (`30.0% -> ?`), `tok/s`, prefix-cache hit ratio, and `kJ/solve`.
4. **Arm S3 — Targeted `high 0.9` Escalation on S2-Unresolved Issues (`max_steps=55`, `daily96k`):**
   - Escalate **only** the issues remaining unresolved after `S2` to `effort="high"` (`baki-inkling-budget` `2048` tool / `4096` planning).
   - **Goal:** Establish the new two-tier `SWE-bench Verified` ceiling for V13 `IQ3_S` (`3.50 bpw`, `16 GiB` RX 9070) alongside `S2` energy-per-solve ROI.
5. **Hermes Adoption Decision Gate:**
   - Adopt the step-budget / edit-nudge prompt guidance into an optional Hermes coding-mode hint (or document as recommended agent-loop pattern) **only if**:
     - `S1` or `S2` lifts paired `SWE-bench Verified` resolution by **`>= +10 pp`** (e.g., `30% -> >= 40%` at `minimal` or `36% -> >= 46%` two-tier), **AND**
     - `empty_patch` drops by **`>= 50%`** (`25 -> <= 12`), **AND**
     - Isolated Hermes Stage B2 live smoke (`run_stageB2_hermes_smoke.py`) remains **`3/3` PASS** with `0` empty replies and `>= 1,900 MiB` free VRAM.

### Track 1 Exit Criteria
- Sanitized report written to `docs/V13-CODING-SCAFFOLDING-AB-2026-12-XX.md` with paired McNemar comparison (`Stage G2` vs `S1` vs `S2` vs `S3`), repo/difficulty breakdown, `empty_patch` conversion analysis, and energy/solve table.
- `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, `port_8091=CLOSED`, `card1` idle at `~57.14 MiB`.

---

## Track 2 — V14 `gfx1201` Kernel Research & Promotion Path (`v14_*_gfx1201`)

### Motivation (Empirical Findings from V13 `rocprofv3` & `ABBA`)
From [`v13_release/v13_rocprof_summary.json`](../v13_release/v13_rocprof_summary.json) and [`docs/V13-PROMOTION-2026-12-08.md`](V13-PROMOTION-2026-12-08.md):
- V13 `13c-v2` (`0cedc1bbe`) cut non-speculative `tg1_d65536` `flash_attn_ext_vec` by **`1.70×`** (`3.344 -> 1.970 ms`, `+8.85%` `tg128 d=65536`), because `tg1` (`ncols1=1`) now groups all `gqa_ratio=3` Q heads per KV head in one CTA.
- **However, under BAKI's daily DSpark speculative decoding (`n_max=4`, `M=5` verification):**
  1. `pp5_d65536` dispatches **`flash_attn_ext_f16<128, 128, 8, 4, ..., Q8_0, Q4_0, indexed_bias=true>`** (`48x`, **`5.086 ms`** — **`22.5%` of total `22.574 ms` GPU time**, the #1 hotspot!), which currently runs at `ncols2=1` because Inkling 2 Mini's `gqa_ratio = 3` (`24` Q heads / `8` KV heads) is not divisible by `2` or `4` — reading global KV cache **`3×` redundantly** on every DSpark verification step!
  2. Total decode/verify dispatches remain **`~1,845` kernels/step** (`~6.1–6.4 ms` ROCm CP hardware inter-dispatch gap, `~27%` of `pp5_d8192` wall time).
  3. We have not yet captured a **`rocprofv3` trace of an actual live target+DSpark-draft step** (including `dspark-Inkling-2-Mini-Q8_0.gguf` `block_size=8` `f16/f16` draft forward + hidden-state extraction + host sync) to see how much of the `~29–35 ms` DSpark step sits in the draft model or host synchronization.

### Concrete Execution Plan (Profile First -> Strictly Single-Variable `0 B`-Spill Candidates -> Full Gate)

1. **Step 2.0 — Fresh `rocprofv3` Baseline on Promoted V13 (`0cedc1bbe`) on Idle BAKI (`port_8091=CLOSED`):**
   - Capture canonical CLI traces (`pp1024_d0`, `pp5_d8192`, `pp5_d65536`, `tg1_d65536`) on final `0cedc1bbe` (confirming post-`13a`/`13c-v2` hotspot ranking).
   - **NEW:** Capture a targeted `rocprofv3` trace of **DSpark speculative decoding** (e.g., `llama-speculative` or a short single-request `llama-server` run with `-md dspark-Inkling-2-Mini-Q8_0.gguf` generating `32` tokens at `d=8192` and `d=65536`) to break down exact `target_pp5_ms` vs `draft_dspark_ms` vs `host_gap_ms`!
   - Branch `v14-opt` cleanly from `v13-opt` (`0cedc1bbe`) on `neon-bonsai-lab:~/workspace/upstream-pr-staging/llama.cpp` (`-j3` max; verify `df -h ~ >= 3 GiB`).

2. **Candidate 14a (Highest Expected ROI — `PR-9` Candidate): RDNA 4 `gqa_ratio=3` Multi-Head `flash_attn_ext_mma_f16` for DSpark `pp5` (`Q8_0/Q4_0` & `Q8_0/Q8_0`, `D=128`, `d=8K–96K`):**
   - **Target:** `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `ggml/src/ggml-cuda/fattn.cu`, and template instances (`ncols1=8, ncols2=3 -> ncols=24` or `ncols1=5..8` with `ncols2=3` GQA head grouping, OR `ncols1=5` packed into `16` = `5×3 + 1 pad` — note WMMA tile width `16`!!).
   - **Key Architectural Insight:** `5` tokens × `3` GQA heads = **`15 <= 16`**, which fits inside a **SINGLE `ncols = 16` RDNA 4 WMMA `16×16` tile!!**
     - Today at `M=5`, `ncols1=8, ncols2=1` uses an `8`-column tile (`3×` separate CTAs per KV head -> `3×` global KV HBM reads!).
     - Packing `ncols1=5` (or `ncols1=6`? `5×3 = 15 <= 16`!) with **`ncols2=3`** inside a single `ncols=16` (`ncols1=5, ncols2=3` or masked `ncols1=6` / dynamic `ncols1=5, ncols2=3` mapped into `16` WMMA columns with `1` dummy/masked column!) cuts global KV HBM traffic by **`3×`** on **every DSpark `n_max=4` (`M=5`) verification step** while keeping `ncols = 16` register pressure identical to existing `0 B`-spill `ncols=16` (`ncols1=8, ncols2=2`) SWA kernels!
   - **Verification Gate:**
     - `#if defined(GGML_USE_HIP)` + `amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc)` guarded, zero BAKI env vars.
     - `llvm-readelf --notes` confirms **`0 B` register spill** on `gfx1201`.
     - `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` **`4485/4485` PASS** (plus targeted `M=5, gqa_ratio=3, indexed_bias=true` stress check against CPU ground truth!).
     - Target win: **`-2.0 to -3.0 ms/step`** on `pp5_d65536` (`5.086 -> ~2.0–2.5 ms`), translating directly to **`+6% to +12%` DSpark decode speedup at `d=48K–90K`** in `v10_bench_harness.py`!

3. **Candidate 14b (Dispatch / CP Host-Gap Fusion — `PR-10` Candidate):**
   - Guided strictly by Step 2.0's `rocprofv3` top dispatch counts (`pp5_d8192` & live target+draft trace):
     1. **Fuse remaining Q-path `l2_clip_fwht128_f32` (`47x`) + `l2_clip_f32` (`47x`) + `fwht_cuda<64>` (`48x`)** or **output `short_conv` / `depth_mix` + `rms_norm` pairs** (`120x depth_mix`, `190x short_conv`, `57x rms_norm`, `17x copyBuffer`) — only pursue fusions that cut `>= 48` dispatches/step cleanly with `0 B` spill and `0.00000000` bit-exactness.
     2. **DSpark Draft-Model Bottleneck Fix (If Exposed by Step 2.0 Trace):** If the live target+draft trace shows avoidable latency in `dspark-Inkling-2-Mini-Q8_0.gguf` (`block_size=8`, `Q8_0` `mmq-few` vs `mmvq`, `f16` attention, or redundant host-device syncs during hidden-state capture), land a clean atomic fix and A/B test on `v10_bench_harness.py`.

4. **Candidate 14c (Prefill `pp1024` Hotspot Tuning — Optional, Profile-Gated):**
   - Only pursue if `14a` + `14b` leave meaningful headroom on `pp1024_d0` (`2,948.2 tok/s`): inspect `mul_mat_q<IQ4_NL, 64>` (`42.4 ms`), `mul_mat_q<Q6_K, 128>` (`41.4 ms`), and `flash_attn_ext_f16<128, 128, 16, 4>` (`33.3 ms`) in `v13_rocprof_summary.json` for `0 B`-spill RDNA 4 tile/LDS wins.

5. **Full V14 Promotion Gate (Identical Strict Bar to V12 & V13 — Promote ONLY If Clear Net Win Over Immutable V13 `0cedc1bbe`):**
   - Stage immutable candidate `candidates/cand16_v14_*_gfx1201/bin` + SHA-256 manifest `releases/v14_*_gfx1201/candidate_bin_SHA256SUMS` (with `bin/` prefix for `run-model verify()`!).
   - Pass **all** gates vs immutable V13 (`0cedc1bbe`):
     1. `0 B` spill across all new/modified kernels in `libggml-hip.so` (`llvm-readelf --notes`).
     2. `test-backend-ops -b ROCm0` (`100%` PASS across all touched ops) + `test-chat` (`100%` PASS).
     3. Counterbalanced `ABBA` `v10_bench_harness.py` (`d8k`, `d48k`, `d90k`, `warm_agent_16k`, `diverse_fixed_decode`, CPU ground-truth KLD `mean_kl <= 0.0045` / `< 1e-4` delta vs V13, `min_free_vram >= 1,900 MiB`, `gtt_delta <= 15 MiB`) — clear net win on long-context DSpark decode & energy.
     4. `phase3_qualify.py --mode quality` (`12/12` coding+admin) + `--mode soak --cycles 10` (`3/3` `87.5K` needles, `3/3` cancellations, `10/10` soak cycles, `190/190` tools, `0` VRAM leak).
     5. `run_v13_128k_and_64k_qual.py` adapted to V14 (`6/6` `120K` needles across both `128K` profiles with `>= 1,000 MiB` free VRAM + `64K` `f16/f16` 20-turn smoke).
     6. `run_stageB2_hermes_smoke.py` (`3/3` PASS on promoted V14 `daily96k`, `0` empty replies, `>= 1,900 MiB` free VRAM).
   - Wire `v14_profile_*.env` (retaining `--reasoning-budget 4096`), create & test `scripts/rollback_daily_to_v13.sh`, update `daily_hermes_default.env`, backup `run-model` → `run-model.v13.bak`, update `run-model` (`RUN_MODEL_VERIFY_EXACT_OK`), update `eval_server.sh` `long128k` case, export `v14_release/` patches & provenance, write `docs/V14-PROMOTION-2026-12-XX.md`, update `docs/UPSTREAM-PR-PREP-V6-V12.md` (`PR-9+`), and update [`README.md`](../README.md).

### Track 2 Exit Criteria
- Either **Promoted V14** verified faster than immutable V13 with `0 B` spill, `100%` tests, full qualification/soak/needles/Hermes smoke, tested `rollback_daily_to_v13.sh`, and `v14_release/` exported — **OR** a clean negative-result engineering report documenting why V13 (`0cedc1bbe`) remains the Pareto-optimal promoted runtime (never force a promotion without a real counterbalanced `ABBA` win!).
- BAKI verified idle (`port_8091=CLOSED`, `port_9119=OPEN`, `vram_used_mib ~57.14 MiB`) and `BAKI-inkling2-mini-repo` cleanly committed & pushed to `origin/main`.

---

## Quick-Start Preflight Commands for Next Session

```bash
REPO=/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo
EVAL=/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval
STAGING13=/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging
KIT=/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit

# 1. Verify BAKI idle, promoted V13 symlink, Hermes middleware, and pre-built Track 1 SWE-bench assets
"$EVAL/eval_server.sh" status
readlink "$KIT/config/daily_hermes_default.env"
/home/asens/.local/bin/hermes plugins list
ls -la "$STAGING13/swebench_work/swebench_verified_50_manifest.json" "$STAGING13/swebench_work/mirrors/" "$STAGING13/swebench_work/venvs/"

# 2. Verify neon-bonsai-lab reachability, v13-opt HEAD, and disk headroom (Track 2)
ssh inkling-lab 'cd ~/workspace/upstream-pr-staging/llama.cpp && git status -sb && git log -n 3 --oneline && df -h ~'

# 3. Execute chosen follow-up track(s):
#    Track 1: Hermes coding scaffolding & step-horizon A/B (S1 28-step nudge -> S2 55-step -> S3 high escalation)
#    Track 2: V14 gfx1201 kernel push (rocprofv3 target+draft -> 14a ncols2=3 GQA WMMA FA for pp5 -> 14b dispatch cuts -> V14 promotion gate)
```
