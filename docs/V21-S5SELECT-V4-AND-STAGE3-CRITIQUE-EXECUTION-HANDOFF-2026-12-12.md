# V21 Execution Handoff Package: `S5-select v4` (Closed-Loop DiffSynth + Pairwise Judge) & `S7-critique` (Stage-3 Execution-Feedback Critique-and-Refine) — Breaking `80%+` Deployable on `SWE-bench Verified` (`n = 100` + Disjoint `multirepo23`) (2026-12-12)

**Starting Baseline (Verified `origin/main` `692c6d4`, Clean & Idle):**
- **Promoted Daily Runtime (NO Engine Changes in V21):** Immutable **V20 (`cand22_v20_wave4_fusions_gfx1201`, commit `710d266063b553a2fea179f54909605e5cadd0cd`, Build `242`, 5 Wave-4 fusion commits above V19 `33f665bac`, stacked on `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024`, `K=q8_0/V=q4_0`, adaptive `D4 -> D5 @ 32768`, `--reasoning-budget 4096`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm TheRock `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V20-PROMOTION-2026-12-11.md`](V20-PROMOTION-2026-12-11.md), [`v20_release/V20_SOURCE_AND_BUILD_PROVENANCE.md`](../v20_release/V20_SOURCE_AND_BUILD_PROVENANCE.md), [`v20_release/v20_rocprof_summary.json`](../v20_release/v20_rocprof_summary.json).
  - Daily symlink: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/config/daily_hermes_default.env -> v20_profile_96k_b2048_ub1024_default.env`.
  - Rollback ready: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v19.sh` + `~/.local/share/hermes-inference-ui/run-model.v19.bak`.
  - **V20 Sustained Agentic Performance:** `136.7–141.3 tok/s` mean decode across 7+ continuous hours, `0` HTTP 500s, `peak_junction <= 82.0 °C`, `min_vram_free >= 1,920.15 MiB`.
- **SWE-bench Verified `n = 100` Baseline (`m50` + Disjoint `holdout50`, 100% Gold-Verified, Zero Leakage):**
  - Reports & summaries:
    - V19: [`docs/V19-SWEBENCH80-N100-PLAN2-SELECTV2-2026-12-11.md`](V19-SWEBENCH80-N100-PLAN2-SELECTV2-2026-12-11.md) & [`v19_release/v19_track4_swebench80_summary.json`](../v19_release/v19_track4_swebench80_summary.json)
    - V20: [`docs/V20-SWEBENCH80-N100-QUANT-DIFFSELECT-2026-12-11.md`](V20-SWEBENCH80-N100-QUANT-DIFFSELECT-2026-12-11.md) & [`v20_release/v20_track3_swebench80_summary.json`](../v20_release/v20_track3_swebench80_summary.json)
  - Pass 1 (`S1-v2`, `minimal`): **`64/100 (64.0%)`** (`36` Pass-1 misses).
  - Current Deployable Zero-Leakage Record (`S5-select v2/v3` on `V18 B,C,D + V19 plan2_A,B`): **`75/100 (75.0%)`** (`Wilson 95% CI [65.70%, 82.45%]`; `m50 37/50`, `holdout50 38/50`; McNemar `p = 0.000977` vs Pass-1).
  - V20 2-Seed Compact Pool (`{plan2v2_A, plan2v2_B}` + `S5-select v3`): **`73/100 (73.0%)`** (**`90.0%` selection efficiency**, `9/10` oracle, `74.2 kJ/solve`, cracked `django__django-14725`).
  - Clean 7-Arm `IQ3_S` Oracle Upper Bound (`V18 B,C,D + V19 plan2_A,B + V20 plan2v2_A,B`, excluding noisy `udq3kxl_A`): **`80/100 (80.0%)`** (`16/36` misses already solved locally; `81/100` including V17 `S4`).
  - **Decisive V20 Finding (`UD-Q3_K_XL` `0/20` on Hard Floor):** Higher-bit quant did not break the remaining `20/36` unsolved misses (`19` Hard-20 + `django__django-15973`), proving the remaining gap is **selector efficiency (`75 -> 80/100`) + single-pass reasoning blindness (`partial_f2p` & `p2p_regression` near-misses)** rather than `IQ3_S` quantization.
- **Disjoint Cross-Repo Generalization Split (`multirepo23`, `n = 23`, 100% Gold-Verified, Zero Leakage):**
  - Report & summary: [`docs/V20-SWEBENCH-MULTIREPO-GENERALIZATION-2026-12-12.md`](V20-SWEBENCH-MULTIREPO-GENERALIZATION-2026-12-12.md) & [`v20_release/v20_track4_multirepo_summary.json`](../v20_release/v20_track4_multirepo_summary.json).
  - Manifest: `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo/swebench_verified_multirepo_manifest.json` (`16` `pytest`, `4` `pylint`, `3` `requests`; `0` overlap with `m50`/`holdout50`).
  - Pass 1 (`S1-v2`): **`13/23 (56.52%)`** (`10` Pass-1 misses) -> V20 Two-Tier (`S6-plan2 v2 + S5-select v3`): **`16/23 (69.57%)`** (`100.0%` oracle, `pytest 12/16 = 75.0%`, `requests 3/3 = 100%`, `pylint 1/4 = 25.0%`).
  - Combined Disjoint `n = 123` Baseline: **`77/123 (62.6%)`** Pass 1 -> **`89/123 (72.4%)`** V20 2-seed (`91/123 = 74.0%` best deployable zero-leakage).
- **Staged Candidate JSONLs Available Immediately on Disk (Immutable Inputs — NEVER Mutate!):**
  - V18 (`n = 36` misses): `/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100/{s4clean_candA_s0,s5reg_candB_s300,s5reg_candC_s450,s5reg_candD_s600}.jsonl`
  - V19 (`n = 36` misses): `/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_swebench80_plan2/{s6plan2_A_s700,s6plan2_B_s850}.jsonl`
  - V20 (`n = 36` misses): `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_swebench80_v20/{s6plan2v2_A_s900,s6plan2v2_B_s1050}.jsonl` *(NOTE: exclude `udq3kxl_A_s1200.jsonl` from clean `IQ3_S` selector pools!)*
  - V20 `multirepo23`: `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo/{multirepo_pass1_s1v2,multirepo_pass2_plan2v2_A_s900,multirepo_pass2_plan2v2_B_s1050}.jsonl`
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service=inactive` (untouched), `card1` idle `57.14 MiB`, `0` sandboxes in `/tmp/baki_swebench_sandboxes/`.

---

## Hard Operational Guardrails (All Tracks)

1. **Single GPU job at a time on BAKI.** Manage port `8091` exclusively via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh start daily96k <log>` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT`. Never touch `:9119`, `hermes-inference-model.service`, or immutable releases `V2–V20`.
2. **Strict Zero-Leakage Invariant (CRITICAL — Audit Every Prompt & Tool!):**
   - `S5-select v4` (regression filter, closed-loop diff-test synthesizer, pairwise LLM judge) AND `S7-critique` (adversarial critic + Stage-3 refiner) may **ONLY** see:
     - `problem_statement`, `repo`, `version`
     - Unmodified `base_commit` source files and **unmodified `base_commit` existing test files**
     - Candidate patches (`git diff`) and candidate-generated repro scripts (`/tmp/plan_repro.py`, `/tmp/repro.py`, `/tmp/diff_repro.py`, `/tmp/critique_repro.py`)
     - Execution outputs/tracebacks from running candidate repros or unmodified `base_commit` existing tests
   - **NEVER** expose `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, gold `patch`, or whether a prior candidate `resolved == True/False` to ANY selector, trigger policy, critic, or refiner!
   - **Zero-Leakage Trigger Discipline:** Stage 3 (`S7-critique`) MUST trigger purely from zero-leakage observable signals (or run uniformly across all Pass-1 misses in a split) — **NEVER** filtered by `not oracle_resolved` or `not resolved`! Final scoring MUST pass `{prior candidates, stage3_refined}` through `S5-select v4` so that regressions on already-solved Pass-1 misses are faithfully measured!
3. **Never mutate `m50`, `holdout50`, `multirepo23` manifests, V17–V20 staged JSONLs, or cached venvs.** Stage all new V21 artifacts under `/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/`.
4. **Thermal, VRAM, & Sandbox Safety:**
   - Keep `SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce `min_vram_free_mib >= 1,900 MiB` (`daily96k`) and post-run recovery to `~57.14 MiB`.
   - Use ephemeral `git archive <base_commit>` sandboxes in `/tmp/baki_swebench_sandboxes/` (cleaned with `chmod -R u+w` fallback in `finally:`) and unlink `/tmp/{repro,plan_repro,diff_repro,critique_repro}.py` in `finally:`.
5. **Repo Hygiene & Upstream PR Gate:**
   - Commit ONLY docs, sanitized JSON summaries, and scripts to `BAKI-inkling2-mini-repo` `origin/main` — zero raw JSONLs, binaries, `.pyc`, weights, or credentials.
   - **NEVER** push to any `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp`.

---

## Execution Overview (`Track 1` → `Track 2` → `Track 3`)

| Track | Scope | Est. Time | Hard Target / Deliverable |
|---|---|---:|---|
| **Track 1 (`S5-select v4` — Close `75 -> 78–80/100` Selector Gap)** | **1A (CPU-only): Clean 7-arm pool hygiene (`NO udq3kxl_A`), SHA deduplication before ranking, expanded zero-leakage `base_commit` module regression suite + cross-arm verified repro matrix; 1B (GPU): Closed-Loop Discriminating Test Synthesizer (`12` steps, `high` effort, live `(base, X, Y)` execution tool); 1C (GPU): Position-Swapped Pairwise Diff-Judge Tournament (`high` effort, swapped `(X,Y)/(Y,X)` agreement)** | `~1.5–2.5 h` | Convert `>= 3` of the `5–7` missed oracle rescues on the `80/100` clean 7-arm pool -> **`>= 78/100` deployable zero-leakage** (ablation table for `1A`, `1A+1B`, `1A+1B+1C` across 2-arm, 4-arm, 5-arm, and 7-arm pools!). |
| **Track 2 (`S7-critique` — Stage-3 Execution-Feedback Critique-and-Refine on `n = 100`)** | **Build zero-leakage failure packet per Pass-1 miss (`base_commit` regression tracebacks + cross-arm verified repro failures + adversarial critic `/tmp/critique_repro.py`), run fresh-context Stage-3 Refiner (`max_steps=35`, `high` effort, `seed=1300`) starting from the `S5-select v4` winner's patch + exact tracebacks, then re-rank `{prior pool ∪ stage3_refined}` via `S5-select v4`** | `~2.5–4.0 h` | Crack **`>= 2` of the `20` unsolved `n = 100` misses** (prime targets: `p2p_reg` `django-16950`, `partial_f2p` `django-14315/16256/16263/16667/15629`, `sympy-21930`, `django-15957`), lift oracle **`>= 82/100`** and deployable zero-leakage **`>= 79–81/100`**! |
| **Track 3 (Generalization Verification on Disjoint `multirepo23`)** | **Run the exact same `S7-critique + S5-select v4` pipeline (zero repo-specific hacks!) on all `10` Pass-1 misses of `multirepo23` (`pytest`, `pylint`, `requests`)** | `~1.0–1.5 h` | Verify zero regressions on `16/23` AND test whether zero-leakage base-commit regression feedback rescues `pytest-dev__pytest-6197` (`f2p=2/2`, `p2p=143/145`!) and `pytest-dev__pytest-7205` (`1/10`) -> **`17–19/23 (73.9%–82.6%)`** and combined `n = 123` **`>= 95/123`**. |

---

## Track 1 — `S5-select v4`: Closing the `75 -> 78–80/100` Zero-Leakage Selector Gap (`scripts/run_track9_s5select_v4.py`)

Stage all outputs under `/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/stage_track1_select_v4/`.

### Empirical Diagnosis of the `7` Missed Oracle Rescues in V20 `pooled_all` (`73/100` vs `80/100` Clean 7-Arm Oracle)

All `16/36` oracle rescues in the clean 7-arm `IQ3_S` pool (`V18 B,C,D + V19 plan2_A,B + V20 plan2v2_A,B`) already have **`7–10` repro scripts** captured across arms. The `7` rescues missed by V20 `pooled_all_s5_v3` were:

| Instance ID | Split | Winning Arms (Clean 7-Arm) | Non-Empty / Unique SHAs | Repros in Pool | Why V20 `S5-select v3` Missed It |
|---|---|---|---:|---:|---|
| `django__django-14725` | `holdout50` | **`v20A`** (Hard-20 cracked!) | `6` / `6` | `9` | `udq3kxl_A` (`0/20` noisy arm) outvoted `v20A`! (`v20_AB` cleanly picked `v20A`.) |
| `pylint-dev__pylint-6386` | `m50` | `v18B, v19A, v20B` | `7` / `6` | `9` | `v18D` won tie-break despite 3 winning arms; 6-step `diff_synth` failed to separate. |
| `sympy__sympy-18698` | `m50` | `v19B, v20B` | `3` / `3` | `8` | `v18B` outvoted `v19B/v20B` without repro discrimination. |
| `django__django-16642` | `holdout50` | `v18B, v19A` | `6` / `4` | `9` | Duplicate `629 B` wrong patches (`v20A == v20B`) stacked consensus votes! |
| `sympy__sympy-23413` | `m50` | `v18C` | `6` / `6` | `7` | `plan2v2_A` won tie-break without pairwise diff inspection. |
| `sympy__sympy-19495` | `holdout50` | `v19B` | `5` / `5` | `8` | `plan2v2_B` won tie-break; 6-step `diff_synth` failed base check. |
| `django__django-15916` | `holdout50` | `v18C` | `6` / `4` | `7` | Duplicate wrong patch stacked votes; `v18B` picked over `v18C`. |

### Exact `S5-select v4` Algorithm (3 Staged, Ablated Components — Zero Leakage)

1. **Component 1A — Clean-Pool Deduplication + Execution-First Cross-Repro & Expanded Base-Commit Regression Filter (CPU-Only First!):**
   - **Clean Pools to Evaluate (No `udq3kxl_A`!):**
     1. `v20_AB` (`2` arms: `v20A, v20B`, oracle `74/100`)
     2. `plan2_4arm` (`4` arms: `v19A, v19B, v20A, v20B`, oracle `76/100` — verify exact!)
     3. `v19_pool_5arm` (`5` arms: `v18B, v18C, v18D, v19A, v19B`, oracle `79/100` — V19 `75/100` baseline)
     4. **`clean_7arm` (`7` arms: `v18B, v18C, v18D, v19A, v19B, v20A, v20B`, oracle `80/100` — primary target!)**
     5. `clean_8arm` (`8` arms: adding `v18A`, oracle `80/100` — verifies immunity to `v18A` pool dilution!)
   - **SHA Deduplication Before Ranking:** Group all clean non-empty candidate patches by normalized `patch_sha` (stripping whitespace-only diff header differences). Represent each unique patch ONCE in candidate tournaments so duplicate wrong patches (`django-16642`) cannot dominate tie-breakers, while keeping `arm_count` strictly as a *weak* final tie-breaker (NEVER overriding execution or judge verdicts!).
   - **Expanded Zero-Leakage Base-Commit Module Regression Suite:**
     - For every source file modified by ANY unique candidate patch on `instance_id`, deterministically map the file to its **existing unmodified `base_commit` test module(s)** (e.g., for `django/db/models/foo.py` -> matching `tests/*` files importing `foo` or matching app label; for `sympy/a/b.py` -> `sympy/a/tests/test_b.py`; for `pylint/a/b.py` -> `tests/**/test_*b*.py`; for `pytest/_pytest/x.py` -> `testing/test_x.py`; cap at `<= 4` fastest relevant `base_commit` test files, `60 s` timeout per file).
     - Run those unmodified `base_commit` test files ONCE on clean `base_commit` to record the **exact passing test set (`base_passing_tests`)** (ignoring any pre-existing unrelated failures on `base_commit`).
     - Run the exact same `base_passing_tests` on every unique candidate patch! Record exact **`new_regressions` (`base_pass -> cand_fail`)** and exact **failure tracebacks** (cached to disk for Track 2!).
   - **Cross-Arm Verified Repro Matrix:**
     - Collect ALL repro scripts (`repro_scripts`, Stage-1 `/tmp/plan_repro.py`) across all arms in the pool, deduplicate by content SHA, verify each FAILS (`rc != 0` and no syntax/import-only crash on missing third-party pkg) on unmodified `base_commit`, and run every verified repro against every unique candidate patch.
   - **Component 1A Primary Rank Key (Execution-First):**
     - `(clean_nonempty, zero_new_base_regressions, -new_regression_count, valid_repros_passed, -valid_repros_failed)` — **NO consensus vote overriding execution!**
     - Run Component 1A CPU-only first and print the exact ablation score (`75 -> ?/100`) and the exact remaining tied candidate sets before launching the GPU!

2. **Component 1B — Closed-Loop Discriminating Test Synthesizer (`diff_synth v4`, GPU on V20 `daily96k`):**
   - **Trigger (Zero Leakage):** Whenever Component 1A leaves `>= 2` unique deduplicated candidates tied in the top execution tier (`top_tier`, max `3` candidates — if `> 3`, take top `3` by `(ran_existing_repo_test, not hit_step_cap, -abs(patch_chars - median_chars))`).
   - **Closed-Loop Upgrade Over V20 (`16.3%` -> Target `>= 50%` Valid Discriminating Yield):**
     - Effort: **`high`** (`--reasoning-budget 4096`), **`max_steps = 12`** (up from V20's 6 steps `minimal`).
     - Tools: `read_file`, `search_code` (read-only on `base_commit`), PLUS **`run_discriminating_test(script_content)`** which writes `/tmp/diff_repro.py` and executes it in 3 isolated ephemeral sandboxes:
       1. `base_commit` (unpatched)
       2. `base_commit + Patch X` (anonymized, deterministic hash-randomized order)
       3. `base_commit + Patch Y` (anonymized)
       Returns `(base_rc, base_tail, x_rc, x_tail, y_rc, y_tail)`!
     - **Loop Termination & Anti-Cheat Gate:** Stop as soon as `base_rc != 0` AND `(x_rc == 0) != (y_rc == 0)` AND the test only imports public/documented repo APIs relevant to `problem_statement` (reject scripts that grep source code or inspect `inspect.getsource`!).
     - Cache every synthesized test by `(instance_id, sorted(sha_x, sha_y))` in `stage_track1_select_v4/diff_synth_v4_cache.jsonl`.
     - Run each valid discriminating test against ALL candidates in `top_tier` and add it directly to `valid_repros`!

3. **Component 1C — Position-Swapped Pairwise Diff-Judge Tournament (`judge_v4`, GPU on V20 `daily96k`):**
   - **Trigger (Zero Leakage):** Only on tasks where `>= 2` unique candidates STILL tie in `top_tier` after Component 1A + Component 1B!
   - **Protocol (Zero Leakage, De-Biased):**
     - For every unordered pair `(C_i, C_j)` in `top_tier` (at most 3 pairs for `<= 3` tied candidates):
       - Run TWO fresh-context single-turn `high`-effort calls: **Pass A `(Patch 1 = C_i, Patch 2 = C_j)`** and **Pass B `(Patch 1 = C_j, Patch 2 = C_i)`**.
       - Prompt provides ONLY: `problem_statement`, unified diffs of `Patch 1` and `Patch 2`, unmodified `base_commit` context (`±40` lines around edited hunks), and summary of verified repro + base-module test pass/fail results.
       - Require structured JSON verdict `{"winner": "1" | "2" | "tie", "reason": "..."}`.
       - **Strict Consistency Rule:** Award `+1` tournament win to `C_i` ONLY if Pass A picks `"1"` AND Pass B picks `"2"` (position-swap agreement!). If Pass A and Pass B disagree (position bias), score as `0` (`tie`), falling back cleanly to `(-abs(patch_chars - median_chars), not hit_step_cap)`.
     - Cache verdicts in `stage_track1_select_v4/pairwise_judge_v4_cache.jsonl`.

### Track 1 Decision Gate
- Verify full ablation table (`V19 baseline 75/100` vs `1A CPU-only` vs `1A+1B Closed-Loop DiffSynth` vs `1A+1B+1C Full S5-select v4`) across `v20_AB`, `plan2_4arm`, `v19_pool_5arm`, `clean_7arm`, and `clean_8arm`.
- **Keep each component (`1B`, `1C`) in Track 2/3 ONLY if it improves or preserves deployable accuracy without introducing selection regressions** (verify via paired McNemar + selection efficiency!).

---

## Track 2 — `S7-critique`: Stage-3 Execution-Feedback Critique-and-Refine on `n = 100` (`scripts/run_track10_s7_critique_v21.py`)

Stage all outputs under `/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/stage_track2_s7_critique/`.

### Why Stage-3 Execution-Feedback Critique Targets What Blind Restarts Miss

Across the **`20` remaining unsolved `n = 100` misses** (`19` Hard-20 + `django__django-15973`), our V20 audit found **rich near-miss execution signal** that blind restarts throw away:
- **`1` Full `FAIL_TO_PASS` Solver Blocked by 1 Existing `base_commit` Regression:** `django__django-16950` (`f2p=1/1`, `p2p=2/3`!)
- **`6` `partial_f2p` Near-Misses (2 of which ALSO break an existing `base_commit` test!):**
  - `django__django-14315` (`f2p=7/11`), `django__django-16256` (`f2p=6/9`), `django__django-16263` (`f2p=2/3`, `p2p=99/100`), `django__django-16667` (`f2p=1/2`, `p2p=23/24`), `django__django-15629` (`f2p=1/2`), `sympy__sympy-21930` (`f2p=1/6`)
- **`1` Additional Existing `base_commit` Regression:** `django__django-15957` (`p2p=88/89`)
- **`12` `f2p=0` Non-Empty Patches:** All 12 already localized files and emitted `479–5,277 B` patches where a targeted adversarial critique of the patch vs `problem_statement` can expose the exact missing edge case or wrong assumption!

### Exact Zero-Leakage `S7-critique` Pipeline (Run Uniformly on ALL `36` Pass-1 Misses — Zero Gold Peeking!)

For **every** Pass-1 miss `iid` in `miss36` (using ONLY the `S5-select v4` winner `W` from Track 1's clean 7-arm pool — NEVER checking `W["resolved"]`!):

1. **Step 2A — Assemble Zero-Leakage Failure Packet for Winner `W`:**
   - **Signal 1 (Base-Commit Regression Tracebacks):** All tests from Track 1A's expanded `base_commit` module test suite that passed on `base_commit` and FAILED on `W`, with exact pytest/Django tracebacks (capped at `2,500` chars).
   - **Signal 2 (Failing Cross-Arm Verified Repros):** All base-failing verified repros from the pool that FAILED on `W`, with exact tracebacks.
   - **Signal 3 (Adversarial Patch Critic — `max_steps = 8`, `effort = "high"`, Read-Only + Sandbox Test Tool):**
     - Run ONLY when Signal 1 is empty AND Signal 2 is empty (i.e. `W` currently passes all existing repros & base tests — zero-leakage uncertainty check!).
     - Prompt gives: `problem_statement`, `W`'s unified diff, and read-only access to `base_commit` files + a tool `test_critique_repro(script_content)` that runs `/tmp/critique_repro.py` on `(base_commit, base_commit + W)`.
     - Goal: *"Audit Patch W critically against EVERY requirement and edge case in the Problem Statement. Look for missing subclasses/callers, unhandled edge inputs, subtle return types, or unintended side effects. If you find a genuine defect, write `/tmp/critique_repro.py` that FAILS on unpatched `base_commit` AND FAILS on Patch W. If Patch W genuinely satisfies every requirement and edge case with no defect found, output `VERDICT: CLEAN_NO_DEFECT` and stop immediately."*
     - **Early-Exit Savings (Zero Leakage!):** If Signal 1 == empty AND Signal 2 == empty AND Adversarial Critic returns `VERDICT: CLEAN_NO_DEFECT` (no failing `/tmp/critique_repro.py`), **skip Stage-3 Refiner for this task**! (This naturally protects already-solved misses from unnecessary churn AND cuts GPU time/energy in half!)

2. **Step 2B — Fresh-Context Stage-3 Refiner Agent (`s7_critique_A`, `seed = 1300`, `max_steps = 35`, `effort = "high"`, `daily96k`):**
   - Triggered ONLY when `len(Signal 1) > 0` OR `len(Signal 2) > 0` OR Adversarial Critic produced a valid base-failing + `W`-failing `/tmp/critique_repro.py`!
   - **Fresh Sandbox Initialization:** Export clean `base_commit` and **pre-apply Patch `W`** (`git apply`) — keeping `git diff` live so the agent can either refine `W` incrementally OR `git checkout -- <file>` and re-implement cleanly if the root cause was wrong!
   - **Structured Handoff Prompt:**
     - `problem_statement`
     - Current applied `git diff` (Patch `W`)
     - Exact Zero-Leakage Failure Packet:
       - Base-commit regression test commands + exact tracebacks
       - Failing verified repro scripts + exact tracebacks
       - Adversarial critic diagnosis + `/tmp/critique_repro.py`
     - Hard execution discipline: `nudge@12`, `urgent@22`, `forced_edit@28` (must produce a modified non-empty `git diff` different from `W`!), and before calling `finish`, the harness runs the **Zero-Leakage Verification Gate** (all `base_passing_tests` + all previously passing repros + newly triggered `/tmp/critique_repro.py`) and bounces back once if any check fails!
   - Save every episode to `stage_track2_s7_critique/s7_critique_A_s1300.jsonl` (strictly resumable via `--resume`).

3. **Step 2C — Re-Rank `{Prior Clean Pool ∪ s7_critique_A}` Through `S5-select v4` (Zero Leakage):**
   - Add `s7_critique_A` (plus any valid base-failing `/tmp/critique_repro.py` scripts!) into the candidate pool and re-run **`S5-select v4`** (`1A + 1B + 1C`) end-to-end.
   - **Decision Gate for Optional Second Critique Seed (`s7_critique_B`, `seed = 1450`):**
     - If `s7_critique_A` breaks **`>= 2`** of the `20` unsolved tasks OR lifts deployable `S5-select v4` by **`>= +2 pp`**, optionally run a second independent critique seed (`s7_critique_B`, `seed = 1450`) ONLY on tasks still triggered (where `s7_critique_A` still had a failing regression/repro) to maximize `80%+` capture!
     - Otherwise stop after `s7_critique_A` and move directly to Track 3.

---

## Track 3 — Cross-Repo Generalization Verification on Disjoint `multirepo23` (`scripts/run_track11_multirepo_v21.py`)

Stage all outputs under `/home/asens/.gemini/antigravity/scratch/inkling2-v21-staging/stage_track3_multirepo_v21/`.

Prove that `S7-critique + S5-select v4` generalizes cleanly beyond Django/SymPy with **zero repo-specific hacks**:
1. Reuse the exact existing `multirepo23` manifest (`/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo/swebench_verified_multirepo_manifest.json`) and V20 Pass-1 + Pass-2 staged JSONLs (`13/23` Pass 1 -> `16/23` Pass 2; `10` Pass-1 misses).
2. Run **`S5-select v4` + `S7-critique`** uniformly on all **`10` Pass-1 misses** of `multirepo23` (strictly zero leakage — NEVER peeking at which 3 were already solved!).
3. **Key Scientific Check:**
   - Does `S5-select v4` preserve `100%` (`3/3`) of the existing `pytest` rescues (`pytest-10051`, `pytest-7324`, `pytest-5787`) with zero regressions?
   - Does zero-leakage base-commit regression feedback automatically catch the `2` broken existing tests on **`pytest-dev__pytest-6197`** (`f2p=2/2`, `p2p=143/145`, `1-4 hours`) and refine it into a full PASS?
   - Does adversarial critique convert **`pytest-dev__pytest-7205`** (`partial_f2p=1/10`) or any of the `3` `pylint` misses (`4970`, `8898`, `4551`)?
4. Compute combined **`n = 123`** (`n = 100` + disjoint `multirepo23`) zero-leakage scorecard with Wilson 95% CIs, paired McNemar exact `p` vs V19 (`75/100`) and V20 (`73/100` + `16/23`), and total `kJ/solve`.

---

## Exit Criteria & Final Clean State

1. **Track 1 (`S5-select v4`):** Complete ablation study (`1A` vs `1A+1B` vs `1A+1B+1C`) across `v20_AB`, `plan2_4arm`, `v19_pool_5arm`, `clean_7arm` (`80/100` oracle), and `clean_8arm`, with exact selection efficiency, Wilson 95% CIs, paired McNemar `p` vs V19 `75/100` and V17 `74/100`, and `kJ/solve`.
2. **Track 2 (`S7-critique` on `n = 100`):** Full zero-leakage evaluation of Stage-3 Execution-Feedback Critique-and-Refine + `S5-select v4`, reporting exact trigger rate, critic early-exit rate, new oracle breaks among the `20` unsolved tasks, final deployable score (`n = 100`, `m50`, `holdout50`), Wilson 95% CI, paired McNemar `p`, `kJ/solve`, and zero-leakage audit in:
   - `docs/V21-S5SELECT-V4-AND-STAGE3-CRITIQUE-N100-2026-12-XX.md`
   - `v21_release/v21_track12_swebench_n100_summary.json`
3. **Track 3 (`multirepo23` + Combined `n = 123` Generalization):** Full zero-leakage evaluation on `multirepo23` + combined `n = 123` totals reported in:
   - `docs/V21-MULTIREPO-CRITIQUE-GENERALIZATION-2026-12-XX.md`
   - `v21_release/v21_track3_multirepo_summary.json`
4. **Clean Host & Repo State:**
   - `0` sandboxes in `/tmp/baki_swebench_sandboxes/`, no `/tmp/{repro,plan_repro,diff_repro,critique_repro}.py`.
   - `port_8091=CLOSED`, live `:9119` untouched, `hermes-inference-model.service=inactive`, `card1` idle `~57.14 MiB`, `daily_hermes_default.env -> v20_profile_96k_b2048_ub1024_default.env`, `V2–V20` & `m50`/`holdout50`/`multirepo23` manifests & cached venvs 100% untouched.
   - Clean commit & push to `BAKI-inkling2-mini-repo` `origin/main` (ONLY docs, sanitized JSON summaries, and scripts — zero raw JSONLs, binaries, `.pyc`, weights, or credentials; **NEVER push to `llama.cpp` or open public PRs**).
