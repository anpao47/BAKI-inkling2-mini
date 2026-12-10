# V17 Track 4 — SWE-bench Verified `S4-loc` Ablation, Stratified `n = 100` Generalization & Stage B3 Live Hermes Escalation

- **Date:** `2026-12-10`
- **Runtime:** Promoted V17 `daily96k` (`e6716363a`, `cand19_v17_dispatch_fusion_adapt_d5_gfx1201`, `Q8_0/Q4_0`, DSpark adaptive `D4 -> D5 @ 32K`, `--reasoning-budget 4096`) on BAKI RX 9070 (`gfx1201`, 16 GiB VRAM)
- **Middleware:** Real installed Hermes `baki-inkling-budget v0.4.0` (`auto` coding-mode step-budget footers, `high_tool_budget_tokens=2048`, `temp=0.6, top_p=0.95`)
- **Zero-Leakage & Sandbox Integrity:** `100 / 100` gold-verified tasks (`50` `m50` + `50` strictly disjoint `holdout50`, `0` overlap); ephemeral `git archive` + `git init` sandboxes in `/tmp/baki_swebench_sandboxes/` destroyed in `finally:`; agents never see gold patches or gold `test_patch`.
- **Machine-Readable Summary:** [`v17_release/v17_track4_swebench_summary.json`](../v17_release/v17_track4_swebench_summary.json)

---

## 1. Executive Summary

| Benchmark / Experiment | Pass 1 (`S1-v2`, `minimal`) | Two-Tier (`S1-v2 + Pass 2`) | Wilson 95% CI | Exact McNemar `p` | Energy (`kJ/solve`) | Stability |
|---|---:|---:|---|---:|---:|---|
| **Track 4A: `m50` `S4-loc` Ablation** (`n=50`, loc-only + guards) | `31/50 (62.0%)` | `33/50 (66.0%)` (`+2/19`) | `[52.15%, 77.56%]` | `0.500` vs `S1-v2` | `55.16` | `127.68 tok/s`, `0` HTTP 500s |
| **Frozen Baseline: `m50` `S1-v2 + S4`** (clean `high`, `40/16/26`) | `31/50 (62.0%)` | **`36/50 (72.0%)`** (`+5/19`) | `[58.33%, 82.53%]` | `0.0625` vs `S1-v2` | `53.21` | Winner (`S4` = `S4-v2` at `36/50`) |
| **Track 4B: Disjoint `holdout50` (`S1-v2 + S4`)** (`n=50`, V17) | **`33/50 (66.0%)`** | **`38/50 (76.0%)`** (`+5/17`) | **`[62.59%, 85.70%]`** | `0.0625` vs `S1-v2` | **`36.65`** | `124–128 tok/s`, `0` HTTP 500s |
| **Combined `n = 100` (`m50 + holdout50`, `S1-v2 + S4`)** | **`64/100 (64.0%)`** | **`74/100 (74.0%)`** (`+10` rescues) | **`[64.63%, 81.60%]`** | **`0.001953`** (`p < 0.002`) | **`44.29`** | `0` conflicts, `0` thermal pauses |
| **Track 4C: Stage B3 Live Hermes `auto_escalate` Smoke** | `steps 0..19` (`minimal`) | `steps 20..24` (`high`, `temp=0.6`) | `12/12` unit tests | `overall_pass = true` | `88.39%` cache hit | `1,935.11 MiB` free VRAM |

**Headline Conclusion:** The two-tier **`S1-v2 (minimal 40/16/26) -> S4 (clean high 40/16/26)`** architecture generalizes **with zero overfitting** — scoring **`76.0%` (`38/50`)** on a strictly disjoint, harder-difficulty 50-task holdout (`43` Django, `7` SymPy; `7` multi-hour tasks vs `3` in `m50`) and **`74.0%` (`74/100`, 95% CI `[64.63%, 81.60%]`, McNemar `p = 0.001953`)** across `n = 100` gold-verified SWE-bench Verified tasks on a single local 16 GiB RX 9070 GPU.

---

## 2. Track 4A — `S4-loc` Localization-Only Ablation (`m50`, `n = 19` Misses)

In Track 3 (`m50`), full-feedback `S4-v2` (`36/50`) tied clean fresh `S4` (`36/50`), suggesting the prior failed diff might have anchored `S4-v2`. Track 4A tested **Arm `S4-loc`** (`scripts/run_track4_swebench80_v2.py --mode s4loc`) on the `19` `S1-v2` misses on promoted V17 `daily96k`:
- **Treatment:** Inject ONLY `S1-v2`'s `modified_files` paths (strictly omitting `patch_diff_60`, `final_summary`, and `last_shell_output`) + deterministic empty-patch/revert guards (`revert_guard`, `step28_empty_guard`, `finish_empty_retry`).
- **Measured Result:**
  - `S4-loc` rescued **`2 / 19`** (`django__django-16877`, `sympy__sympy-15349`) -> **`33 / 50 (66.0%)`**, underperforming both clean fresh `S4` (`36/50`, `4` S4-only wins vs `1` S4-loc-only win, `p = 0.375`) and full-feedback `S4-v2` (`36/50`, `3` S4-v2-only wins vs `0` S4-loc-only wins, `p = 0.250`).
  - Guard mechanics worked as engineered (`revert_guard` fired `3` times, `step28_empty_guard` fired `12` times, saving multiple episodes from 0-byte diffs; `5` empty patches remained, `0` HTTP 500s, `0` test-patch conflicts, `127.68 tok/s` aggregate decode, `95.95%` prefix-cache hit).
  - **Root Cause:** Naming a candidate file without either a fresh search (`S4`) or explicit anti-repeat diff context (`S4-v2`) narrowed exploration without explaining *what already failed*, causing longer deliberation (`mean_steps = 35.42`) and regressions on `django__django-14376`, `django__django-15503`, `pylint-dev__pylint-6386`, `sympy__sympy-23413`, and `sympy__sympy-15599`.
  - **Decision Gate:** Because `S1-v2 + S4-loc` scored `33/50` (not `38–39/50`), the optional 3rd-tier mini-sweep was skipped, and **clean fresh `S4` (`high`, `40/16/26`, zero handoff anchoring)** was selected as the winning Pass-2 escalator for Track 4B.
  - *(Note: On `m50`, the empirical union of two independent high-effort passes `S1-v2 ∪ S4 ∪ S4-v2` reached `38/50 = 76.0%`, confirming stochastic pass@k headroom on the hardest SymPy/Django misses.)*

---

## 3. Track 4B — Stratified `n = 100` Generalization Holdout (`holdout50` on Promoted V17)

### 3.1 Disjoint Gold-Verified Holdout Construction
Using the locally cached `princeton-nlp/SWE-bench_Verified` dataset and the 6 cached mirrors & Python 3.10 `uv` venvs (`django`, `sympy`, `sphinx`, `pytest`, `pylint`, `flask`), we fixed a strictly additive docstring-key parsing omission in `parse_django_test_results` (SWE-bench Verified stores Django test docstrings as `PASS_TO_PASS` IDs when present) and passed `50` strictly disjoint tasks (`0` overlap with `m50`) through the 100% Gold-Verification Gate (`base_commit` fails `FAIL_TO_PASS`, `gold_patch` passes 100% of `FAIL_TO_PASS` + `PASS_TO_PASS`):
- **Repos (`holdout50`):** `43` `django/django` (`4.0–5.0`), `7` `sympy/sympy` (`1.7`).
- **Difficulty (`holdout50` vs `m50`):** `16` `<15 min` (vs `18`), `27` `15 min - 1 hour` (vs `29`), **`7` `1-4 hours` (vs `3`)** — harder than `m50`.

### 3.2 Holdout & Combined `n = 100` Results
Running `run_track4_swebench80_v2.py --mode holdout --pass2-style s4 --nudge 16 --urgent 26 --max-steps 40` continuously for **1h 59m 26s** (`67` total episodes) on promoted V17 `daily96k`:

- **Holdout Pass 1 (`S1-v2`, `minimal`):** **`33 / 50 (66.0%)`** (`mean_steps = 23.70`, `124.08 tok/s`, `94.67%` cache hit, `57.69%` DSpark acceptance, `781.81 kJ`).
- **Holdout Pass 2 (`S4`, `high` on `17` misses):** **`+5 / 17` (`29.41%` rescue rate)** — rescued `sympy__sympy-19495`, `django__django-16454`, `django__django-17084`, `django__django-15973`, `django__django-16032` (`mean_steps = 36.41`, **`127.57 tok/s`**, `95.79%` cache hit, `60.76%` DSpark acceptance, `610.97 kJ`).
- **Holdout Two-Tier (`S1-v2 + S4`):** **`38 / 50 = 76.0%`** (Wilson 95% CI **`[62.59%, 85.70%]`**), **`36.65 kJ/solve`**.
- **GPU & Stability Telemetry:** `0` HTTP 500s, `0` test-patch conflicts, `0` thermal pauses (`peak_junction = 82.0°C`, `peak_mem = 84.0°C`), `min_vram_free = 1,920.95 MiB`, mean power `121.35 W`, clean stop (`port_8091=CLOSED`, `vram_used_mib=57.14`).

#### Per-Repository Breakdown (`n = 100`)

| Repository | `m50` Pass 1 | `m50` Two-Tier | `holdout50` Pass 1 | `holdout50` Two-Tier | Combined `n=100` Pass 1 | Combined `n=100` Two-Tier |
|---|---:|---:|---:|---:|---:|---:|
| `django/django` | `12/16 (75.0%)` | `15/16 (93.8%)` | `27/43 (62.8%)` | `31/43 (72.1%)` | `39/59 (66.1%)` | **`46/59 (78.0%)`** |
| `sympy/sympy` | `15/28 (53.6%)` | `16/28 (57.1%)` | `6/7 (85.7%)` | **`7/7 (100.0%)`** | `21/35 (60.0%)` | **`23/35 (65.7%)`** |
| `sphinx-doc/sphinx` | `3/4 (75.0%)` | `3/4 (75.0%)` | — | — | `3/4 (75.0%)` | `3/4 (75.0%)` |
| `pylint-dev/pylint` | `0/1 (0.0%)` | `1/1 (100.0%)` | — | — | `0/1 (0.0%)` | `1/1 (100.0%)` |
| `pallets/flask` | `1/1 (100.0%)` | `1/1 (100.0%)` | — | — | `1/1 (100.0%)` | `1/1 (100.0%)` |
| **Total** | **`31/50 (62.0%)`** | **`36/50 (72.0%)`** | **`33/50 (66.0%)`** | **`38/50 (76.0%)`** | **`64/100 (64.0%)`** | **`74/100 (74.0%)`** |

#### Per-Difficulty Breakdown (`n = 100`)

| Difficulty Tier | `m50` Two-Tier | `holdout50` Two-Tier | Combined `n=100` Pass 1 | Combined `n=100` Two-Tier | Pass-2 Lift |
|---|---:|---:|---:|---:|---:|
| `<15 min fix` (`n=34`) | `16/18 (88.9%)` | `15/16 (93.8%)` | `29/34 (85.3%)` | **`31/34 (91.2%)`** | `+5.9 pp` |
| `15 min - 1 hour` (`n=56`) | `18/29 (62.1%)` | `20/27 (74.1%)` | `31/56 (55.4%)` | **`38/56 (67.9%)`** | **`+12.5 pp`** |
| `1-4 hours` (`n=10`) | `2/3 (66.7%)` | `3/7 (42.9%)` | `4/10 (40.0%)` | **`5/10 (50.0%)`** | `+10.0 pp` |

---

## 4. Track 4C — Stage B3 Live Hermes `baki-inkling-budget` Auto-Escalation Smoke

Executed [`scripts/run_stageB3_auto_escalate_smoke.py`](../scripts/run_stageB3_auto_escalate_smoke.py) against promoted V17 `daily96k` with `auto_escalate_coding_effort=True, auto_escalate_after_step=20` on a real 21-hop chained specification & debugging task in an isolated temporary sandbox (never mutating `~/.hermes`, `:9119`, or `hermes-inference-model.service`):

- **Unit Tests (`scripts/test_baki_inkling_budget.py`):** **`12/12 PASS`** (`0.003 s`).
- **Pre-Escalation (Steps `0..19`):** Stayed on `reasoning_effort=minimal`, `temp=0.0`, `budget=2048`, `max_tokens=1024->3584`, `coding_step=1/40..19/40` (`edit_nudge` at steps `16..19`), `~174 tok/s`, `>95%` cache hit.
- **Exact Step-20 Transition:** Triggered `auto_escalate=minimal->high@step20;effort=high,budget=2048;temp=0->0.6;max_tokens=1024->3584;coding_step=20/40,edit_nudge` with `top_p=0.95`.
- **Outcome:** **`overall_pass = true`**, `EXIT_CODE=0 STAGE_B3_TESTS_PASSED`, `0` empty final replies, **`88.39%` overall prefix-cache hit** (`42,003 / 47,521`), `min_vram_free_mib = 1,935.11 MiB`, `peak_junction = 73.0°C`, clean stop (`port_8091=CLOSED`, `vram_used_mib=57.14`).
- **Key Architectural Finding & Default Recommendation (`KEEP OPT-IN v0.4.0`):**
  - Because Inkling-2's chat template encodes `reasoning_effort` (`minimal` vs `high`) inside the **system prompt header** at token 0, escalating `minimal -> high` mid-turn triggered a one-time full KV re-prefill at step 20 (`pn=2875, cn=0`), before immediately resuming `>95%` cache hits on steps `21..24` (`cn=2915..3430`).
  - On short/medium interactive turns (`<= 8K`), that one-time re-prefill is negligible (`~1.2 s`), so `auto_escalate_coding_effort: true` is fully verified as an opt-in power feature in `v0.4.0`. On deep `32K–64K` coding sessions, however, an unexpected mid-turn full re-prefill would add `~15–30 s` latency; therefore we **keep `auto_escalate_coding_effort: false` by default (`v0.4.0`)** and recommend two-tier fresh `S4` retries for deep autonomous coding pipelines.
