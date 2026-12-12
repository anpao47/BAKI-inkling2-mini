# V20 Track 4: Cross-Repo Generalization Split (`pytest`, `pylint`, `requests`, `n = 23`, Disjoint, Zero Leakage)

- **Date:** `2026-12-12`
- **Runtime:** Promoted V20 (`v20_wave4_fusions_gfx1201`, commit `710d26606`, Build `242`, `daily96k`: `96K` ctx, `Q8_0/Q4_0` KV, adaptive DSpark `D4 -> D5 @ 32768`, `--reasoning-budget 4096`) on BAKI RX 9070 (`gfx1201`, `16,304 MiB`)
- **Benchmark:** Brand-new **strictly disjoint** CPU-only gold-verified SWE-bench Verified cross-repo split (`n = 23`: `16` `pytest-dev/pytest`, `4` `pylint-dev/pylint`, `3` `psf/requests`; `0` overlap with `m50` or `holdout50`, `100%` gold-verified in isolated venvs — `m50`, `holdout50`, and cached `v13` venvs untouched)
- **`pallets/flask` Availability Note:** `pallets/flask` contains **only 1 instance total** in SWE-bench Verified (`pallets__flask-5014`), which is already in `m50` (and resolved on Pass 1). Accordingly, `0` disjoint `pallets/flask` rows exist in SWE-bench Verified.
- **Script:** [run_track8_multirepo_v20.py](file:///home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/scripts/run_track8_multirepo_v20.py)
- **Sanitized Summary JSON:** [v20_track4_multirepo_summary.json](file:///home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/v20_release/v20_track4_multirepo_summary.json)

---

## Executive Summary

1. **Strong Cross-Repo Generalization Outside Django/SymPy (`56.52% -> 69.57%`, `+13.04 pp`):**
   - Pass 1 (`S1-v2`, `minimal`, `max_steps=40`) solved **`13/23` (`56.52%`, Wilson 95% CI `[36.81%, 74.37%]`, `28.48 kJ/solve`, `0/23` empty patches)** on three repository families that represent only `1/100` of the `n = 100` Django/SymPy-heavy benchmark (`0` `pytest`, `0` `requests`, `1` `pylint` in `n = 100`).
   - Escalating the `10` Pass-1 misses to V20's two-stage **`S6-plan2 v2` (`plan2v2_A` `seed=900`, `plan2v2_B` `seed=1050`) + `S5-select v3`** rescued **`+3/10` (`+13.04 pp`, McNemar exact `p = 0.25`, `3` wins vs `0` losses)** -> **`16/23` (`69.57%`, Wilson 95% CI `[49.13%, 84.40%]`, `87.84 kJ/solve`)**, capturing **`100.0%` (`3/3`) of the oracle rescues** with zero leakage.
2. **Matches `n = 100` Accuracy on `pytest` (`75.0%`) and Perfect `100%` on `requests` (`3/3`):**
   - **`psf/requests`:** **`3/3` (`100.0%`)** resolved on Pass 1 (`S1-v2`, `minimal`) alone!
   - **`pytest-dev/pytest`:** **`9/16` (`56.25%`)** on Pass 1 -> **`12/16` (`75.0%`)** after `S6-plan2 v2`, directly matching the `73–75%` tier achieved on Django/SymPy `n = 100` — including rescuing the `1-4 hours` multi-file `pytest-dev__pytest-5787` (`5,203 B` patch) in both independent seeds!
   - **`pylint-dev/pylint`:** **`1/4` (`25.0%`)** (note that `2/4` disjoint `pylint` rows are `1-4 hours` AST/checker architecture tasks: `pylint-8898` and `pylint-4551`).
3. **`S6-plan2 v2` Low Empty-Patch Rate Holds Across Unseen Repos:**
   - Empty patches remained minimal across unseen codebases: **`0/23` (`0.0%`)** on Pass 1, **`0/10` (`0.0%`)** on `plan2v2_A`, and **`1/10` (`10.0%`)** on `plan2v2_B`.
   - Zero-leakage Differential Test Synthesis (`diff_synth`) triggered on `8` tied pairs, synthesized **`3/8` (`37.5%`)** valid base-failing discriminating tests (more than double its `16.3%` yield on `n = 100`), and changed 1 winner while maintaining `100%` (`16/23`) oracle capture.
4. **Combined `n = 123` SWE-bench Verified Totals (Strictly Disjoint `n = 100` + `n = 23`, Zero Leakage):**
   - Pass-1 `S1-v2` (`minimal`): **`77/123` (`62.6%`)** (`64/100` + `13/23`)
   - V20 Two-Tier `S6-plan2 v2` (`2` seeds) + `S5-select v3`: **`89/123` (`72.4%`)** (`73/100` + `16/23`)
   - Best Deployable Zero-Leakage (`75/100` + `16/23`): **`91/123` (`74.0%`)**

---

## Main Cross-Repo Scorecard (`n = 23`, Zero Leakage)

| Configuration (`n = 23` Disjoint Cross-Repo) | Resolved | Rate (%) | Wilson 95% CI (%) | Rescues / `10` Misses | Sel. Eff. | Total Energy (`kJ`) | `kJ/solve` |
|---|---:|---:|---|---:|---:|---:|---:|
| Pass 1 (`S1-v2`, `minimal`, `max_steps=40`) | `13/23` | `56.52%` | `[36.81, 74.37]` | — | — | `370.30` | **`28.48`** |
| Two-Tier `S1-v2 + plan2v2_A` (`seed=900`) | `16/23` | `69.57%` | `[49.13, 84.40]` | `3/10` | — | `876.62` | `54.79` |
| Two-Tier `S1-v2 + plan2v2_B` (`seed=1050`) | `16/23` | `69.57%` | `[49.13, 84.40]` | `3/10` | — | `828.07` | `51.75` |
| **Two-Tier `S1-v2 + S5-select v2` (`{A, B}`)** | **`16/23`** | **`69.57%`** | **`[49.13, 84.40]`** | **`3/10`** | **`100.0%`** | `1,334.39` | `83.40` |
| **Two-Tier `S1-v2 + S5-select v3` (`{A, B}` + DiffSynth)** | **`16/23`** | **`69.57%`** | **`[49.13, 84.40]`** | **`3/10`** | **`100.0%`** | `1,405.44` | `87.84` |
| *Oracle Upper Bound (`Pass 1 + {plan2v2_A, plan2v2_B}`)* | *`16/23`* | *`69.57%`* | *`[49.13, 84.40]`* | *`3/10`* | *upper* | — | — |

*(McNemar exact `p` for Two-Tier `16/23` vs Pass-1 `13/23`: `3` wins vs `0` losses, `p = 0.2500`.)*

---

## Per-Repository & Per-Difficulty Breakdown (`n = 23`)

### Per-Repository

| Repository | Total | Pass-1 (`S1-v2`) | `plan2v2_A` | `plan2v2_B` | **`S5-select v3`** | Pass-1 -> Two-Tier Delta |
|---|---:|---:|---:|---:|---:|---:|
| `pytest-dev/pytest` | `16` | `9/16` (`56.3%`) | `12/16` (`75.0%`) | `12/16` (`75.0%`) | **`12/16` (`75.0%`)** | **`+3` (`+18.8 pp`)** |
| `pylint-dev/pylint` | `4` | `1/4` (`25.0%`) | `1/4` (`25.0%`) | `1/4` (`25.0%`) | `1/4` (`25.0%`) | `+0` |
| `psf/requests` | `3` | **`3/3` (`100.0%`)** | `3/3` (`100.0%`) | `3/3` (`100.0%`) | **`3/3` (`100.0%`)** | `+0` (ceiling) |
| **Total** | **`23`** | **`13/23` (`56.5%`)** | **`16/23` (`69.6%`)** | **`16/23` (`69.6%`)** | **`16/23` (`69.6%`)** | **`+3` (`+13.0 pp`)** |

### Per-Difficulty

| Difficulty | Total | Pass-1 (`S1-v2`) | **`S5-select v3`** | Two-Tier Rate |
|---|---:|---:|---:|---:|
| `<15 min fix` | `10` | `8/10` (`80.0%`) | **`8/10`** | **`80.0%`** |
| `15 min - 1 hour` | `8` | `5/8` (`62.5%`) | **`7/8`** | **`87.5%`** (`+25.0 pp`) |
| `1-4 hours` | `5` | `0/5` (`0.0%`) | **`1/5`** | **`20.0%`** (`+20.0 pp`) |

---

## Runtime Telemetry & Per-Task Outcome Table

### Promoted V20 `daily96k` Runtime Telemetry (`2h 01m` Continuous Run)

| Stage | Episodes | Resolved | Empty Patches | Mean Wall (`s`) | Total Wall (`s`) | Energy (`kJ`) | Mean Decode (`tok/s`) | Peak Junction | Min Free VRAM | HTTP 500s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pass 1 (`S1-v2`, `minimal`) | `23` | `13/23` | `0/23` (`0%`) | `82.0 s` | `1,884.9 s` | `370.30` | `136.70 tok/s` | `76.0 °C` | `1,926.60 MiB` | `0` |
| Pass 2 `mr_plan2v2_A` (`s=900`) | `10` | `3/10` | `0/10` (`0%`) | `256.1 s` | `2,561.4 s` | `506.32` | `137.75 tok/s` | `82.0 °C` | `1,924.18 MiB` | `0` |
| Pass 2 `mr_plan2v2_B` (`s=1050`) | `10` | `3/10` | `1/10` (`10%`) | `231.7 s` | `2,317.0 s` | `457.77` | `137.19 tok/s` | `82.0 °C` | `1,924.14 MiB` | `0` |

### Per-Task Results (`n = 23`)

| Instance ID | Repo | Ver | Difficulty | Pass 1 (`S1-v2`) | `plan2v2_A` | `plan2v2_B` | `S5-select v3` |
|---|---|---|---|---:|---:|---:|---:|
| `pytest-dev__pytest-10051` | `pytest` | `7.2` | `15m-1h` | miss | **PASS** | **PASS** | **PASS** (`A`) |
| `pytest-dev__pytest-10081` | `pytest` | `7.2` | `<15 min` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-10356` | `pytest` | `7.2` | `1-4 hours` | miss | fail | fail | fail (`A`) |
| `pytest-dev__pytest-8399` | `pytest` | `6.3` | `15m-1h` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-7982` | `pytest` | `6.2` | `<15 min` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-7490` | `pytest` | `6.0` | `15m-1h` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-7521` | `pytest` | `6.0` | `<15 min` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-7571` | `pytest` | `6.0` | `15m-1h` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-7205` | `pytest` | `5.4` | `<15 min` | miss | fail | fail | fail (`B`) |
| `pytest-dev__pytest-7236` | `pytest` | `5.4` | `15m-1h` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-7324` | `pytest` | `5.4` | `15m-1h` | miss | **PASS** | **PASS** | **PASS** (`A`) |
| `pytest-dev__pytest-7432` | `pytest` | `5.4` | `<15 min` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-6197` | `pytest` | `5.2` | `1-4 hours` | miss | fail | fail | fail (`A`) |
| `pytest-dev__pytest-6202` | `pytest` | `5.2` | `<15 min` | **PASS** | — | — | **PASS** |
| `pytest-dev__pytest-5787` | `pytest` | `5.1` | `1-4 hours` | miss | **PASS** | **PASS** | **PASS** (`A`) |
| `pytest-dev__pytest-5840` | `pytest` | `5.1` | `15m-1h` | miss | fail | fail | fail (`B`) |
| `pylint-dev__pylint-8898` | `pylint` | `3.0` | `1-4 hours` | miss | fail | fail | fail (`A`) |
| `pylint-dev__pylint-6903` | `pylint` | `2.15` | `<15 min` | **PASS** | — | — | **PASS** |
| `pylint-dev__pylint-4970` | `pylint` | `2.10` | `<15 min` | miss | fail | empty | fail (`A`) |
| `pylint-dev__pylint-4551` | `pylint` | `2.9` | `1-4 hours` | miss | fail | fail | fail (`B`) |
| `psf__requests-5414` | `requests` | `2.26` | `<15 min` | **PASS** | — | — | **PASS** |
| `psf__requests-2931` | `requests` | `2.9` | `15m-1h` | **PASS** | — | — | **PASS** |
| `psf__requests-1142` | `requests` | `1.1` | `<15 min` | **PASS** | — | — | **PASS** |

---

## Key Conclusions

1. **Zero Overfitting to Django/SymPy:** The V20 `S1-v2 -> S6-plan2 v2 -> S5-select v3` two-tier pipeline generalizes directly to unseen Python repositories with zero prompt tuning (`75.0%` on `pytest`, `100.0%` on `requests`, `69.57%` overall despite `21.7%` `1-4 hours` hard tasks vs `10.0%` in `n = 100`).
2. **Stage-1/Stage-2 Planner Robustness:** Both independent `S6-plan2 v2` seeds rescued the same 3 misses (`pytest-10051`, `pytest-7324`, `pytest-5787`), lifting `15m-1h` from `62.5% -> 87.5%` and `1-4 hours` from `0% -> 20.0%` with almost zero empty patches (`1/20` across both Pass-2 arms).
3. **Production Stability on Promoted V20 `daily96k`:** `43` full agentic episodes + `8` differential synthesis runs completed over `2h 01m` with `0` HTTP 500s, `136.7–137.8 tok/s` mean decode, `<= 82.0 °C` junction, and `>= 1,924.1 MiB` VRAM reserve.
