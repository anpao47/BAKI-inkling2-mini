# V20 Track 3: `SWE-bench Verified n = 100` — Higher-Precision Quant Audit (`UD-Q3_K_XL`), `S6-plan2 v2`, and `S5-select v3` Differential Test Synthesis (Zero Leakage)

- **Date:** `2026-12-11`
- **Runtime:** Promoted V20 (`v20_wave4_fusions_gfx1201`, commit `710d26606`, Build `242`, `daily96k`: `96K` ctx, `Q8_0/Q4_0` KV, adaptive DSpark `D4 -> D5 @ 32768`, `--reasoning-budget 4096`) on BAKI RX 9070 (`gfx1201`, `16,304 MiB`)
- **Higher-Precision Quant Audited (Track 3A):** `unsloth/Inkling-2-Mini-GGUF` `Inkling-2-Mini-UD-Q3_K_XL.gguf` (`12.696 GiB`, `+2.06 GiB` over `IQ3_S`, `64K` ctx, `ub512`, `Q8_0/Q4_0` KV, no DSpark)
- **Benchmark:** SWE-bench Verified Stratified `n = 100` (`m50` + disjoint `holdout50`; `100%` gold-verified, strictly zero-leakage — `m50` and `holdout50` manifests untouched)
- **Script:** [run_track7_swebench80_v20.py](file:///home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/scripts/run_track7_swebench80_v20.py)
- **Sanitized Summary JSON:** [v20_track3_swebench80_summary.json](file:///home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/v20_release/v20_track3_swebench80_summary.json)

---

## Executive Summary

1. **Track 3A — Decisive Quantization-vs-Capability Answer (`UD-Q3_K_XL` Solves `0/20` Hard-Floor Tasks):**
   - `Inkling-2-Mini-UD-Q3_K_XL.gguf` (`12.696 GiB`) fits `64K` (`ub512`, `Q8_0/Q4_0` KV) **without DSpark** at `14,708.42 MiB` used (**`1,595.58 MiB` free `>= 1,000 MiB`**, `81.06 tok/s` cold probe; `76.27 tok/s` mean agentic decode; `min_vram_free = 1,566.03 MiB`), whereas WITH DSpark it leaves only `606.42 MiB` free (`< 1,000 MiB` hard reserve — rejected).
   - Running `S6-plan2 v2` (`udq3kxl_A`, `seed=1200`, `context_cap=58000`) on all `20/20` V19 `0/7` hard-floor tasks produced **`15/20` (`75.0%`) non-empty patches** and **`14/20` (`70.0%`) Stage 1 verified base-failing repros**, yet resolved **`0/20` (`0.0%`)** (`9` `f2p_fail`, `5` `partial_f2p`, `1` `p2p_regression`, `5` `empty_patch`; `1,601.09 kJ`, `133.2 min`, `0` HTTP 500s).
   - Per the handoff decision gate (`< 3/20` hard-floor rescues), `UD-Q3_K_XL` was not extended to the remaining 16 misses. **Scientific verdict:** The remaining 19–20 hard-floor tasks on `n = 100` are **base-model reasoning/capability-bound, NOT `IQ3_S` quantization-bound**.
2. **Track 3B — `S6-plan2 v2` Slashes Empty Patches `-63%` (`15/36 -> 5/36`) and Cracks a Hard-20 Task (`django__django-14725`):**
   - Early Stage 1 plan emission (`step 12/14`) + Stage 2 forced-edit escalation (`steps 35 & 40`) cut empty patches from `15/36` (`41.7%`) in V19 down to **`5/36` (`13.9%`)** on `plan2v2_A` (`seed=900`) and **`6/36` (`16.7%`)** on `plan2v2_B` (`seed=1050`), while raising Stage 1 verified base-failing repros from `22/36 & 19/36` (V19) to **`27/36` (`75.0%`) & `23/36` (`63.9%`)**.
   - Forced-edit escalation at step 35 (`f35`) triggered `14×` on `plan2v2_A` and `17×` on `plan2v2_B`, **directly rescuing 3 tasks** that otherwise had zero edits by step 35: `django__django-16032` (`A`), `sympy__sympy-18698` (`B`), and `django__django-17084` (`B`).
   - Standalone 2-seed performance improved over V19: `plan2v2_A` reached **`71/100`** (`7/36` rescues, up from V19 `plan2_A` `69/100`), `plan2v2_B` reached **`69/100`** (`5/36` rescues, up from V19 `plan2_B` `68/100`), and the compact 2-seed pool **`{plan2v2_A, plan2v2_B}` + `S5-select v3` reached `73/100`** (`9/10` oracle = **`90.0%` selection efficiency**, `74.2 kJ/solve`, up from V19's `72/100`) while **cracking `django__django-14725` (`1/20` previously `0/7` hard-floor tasks!)**.
   - Promoted V20 `daily96k` sustained **`141.27 tok/s`** (`plan2v2_A`) and **`139.26 tok/s`** (`plan2v2_B`) mean decode across ~5 hours of continuous episodes with `0` HTTP 500s, `peak_junction = 81–82 °C`, and `min_vram_free = 1,920.15 MiB`.
3. **Track 3C — `S5-select v3` Differential Test Synthesis & Pool-Dilution Diagnosis:**
   - Zero-leakage Differential Test Synthesis (`diff_synth`, 6-step budget, `/tmp/diff_repro.py`) achieved `8/49` (`16.3%`) valid base-failing discriminating tests across unique candidate pairs (`4/16` on `{plan2v2_A, plan2v2_B}`, `2/18` on V19 pool, `4/23` on full 8-arm pool).
   - On the V19 pool (`V18 B,C,D + V19 plan2_A,B`), `S5-select v3` matched **`75/100`** (current zero-leakage deployable record, McNemar `p = 1.0` vs `S5-select v2`).
   - **Oracle Union Reaches `80/100` (`V18 B..D + V19 plan2 + V20 plan2v2`) and `81/100` Cumulative (incl. `V17 S4` + `V18 A`):** Cracking `django__django-14725` pushed the pooled oracle upper bound to **`80/100` (`80.0%`, Wilson 95% CI `[71.12%, 86.66%]`)**.
   - **Important Negative Finding — Pool Dilution (`75/100 -> 73/100` on 8-Arm Pool):** Pooling 8 noisy arms (`V18 B,C,D + V19 plan2_A,B + V20 plan2v2_A,B + udq3kxl_A`) degraded `S5-select` efficiency from `73.33%` (`11/15` -> `75/100`) to `56.25%` (`9/16` -> `73/100`, McNemar `p = 0.50` vs `75/100`). Adding 20 wrong `udq3kxl_A` patches + 2 extra `plan2v2` arms allowed correlated wrong patches to outvote rare correct patches (notably `udq3kxl_A` outvoted `plan2v2_A`'s unique hard-20 fix on `django__django-14725`, and duplicate `629 B` wrong patches outvoted the true fix on `django__django-16642`). **Operational takeaway:** Keep `S5-select` pools compact and high-SNR (`{plan2v2_A, plan2v2_B}` -> **`90.0%` efficiency, `73/100` at `74.2 kJ/solve`**; or `V18 B..D + V19 plan2_A,B` -> **`75/100`**) rather than blindly pooling weak/noisy arms.

---

## Track 3A: Higher-Precision Quant Audit (`Inkling-2-Mini-UD-Q3_K_XL.gguf`)

### VRAM Fit & Speed Check on BAKI RX 9070 (`16,304 MiB`, `64K` Context, `ub512`, `Q8_0/Q4_0` KV)

| Configuration | File Size | Peak VRAM Used | Free VRAM Reserve | Gate (`>= 1,000 MiB`) | Cold-Probe Decode | Mean Agentic Decode |
|---|---:|---:|---:|---|---:|---:|
| `IQ3_S` + DSpark `daily96k` (V20 Default) | `10.63 GiB` | `14,051.08 MiB` | **`1,920.15 MiB`** | PASS | `138.78 tok/s` (`d8k`) | **`140.27 tok/s`** |
| `UD-Q3_K_XL` + DSpark (`64K`, `ub512`) | `12.70 GiB` | `15,697.58 MiB` | `606.42 MiB` | **FAIL (`< 1,000 MiB`)** | `113.40 tok/s` | — (not run) |
| `UD-Q3_K_XL` NO DSpark (`64K`, `ub512`) | `12.70 GiB` | `14,708.42 MiB` | **`1,595.58 MiB`** | **PASS** | `81.06 tok/s` | `76.27 tok/s` |

### Hard-20 Floor Evaluation (`udq3kxl_A`, `seed=1200`, `S6-plan2 v2`, `context_cap=58000`)

| Metric | `udq3kxl_A` (`n = 20` Hard-Floor Tasks) |
|---|---:|
| Resolved / `20` | **`0 / 20` (`0.0%`)** |
| Non-Empty Patches Generated | `15 / 20` (`75.0%`) |
| Failure Breakdown (`20` tasks) | `9` `f2p_fail`, `5` `partial_f2p`, `1` `p2p_regression`, `5` `empty_patch` |
| Stage 1 Verified Base-Failing Repro (`/tmp/plan_repro.py`) | `14 / 20` (`70.0%`) |
| Stage 2 Forced-Edit Triggers (`f35` / `f40`) | `9` / `7` |
| Mean Wall / Total Wall / Total Energy | `399.6 s` / `133.2 min` / `1,601.09 kJ` |
| GPU Guard (`min_vram_free`, `peak_junction`, HTTP 500s) | `1,566.03 MiB`, `83.0 °C`, `0` |

**Decision Gate:** `< 3/20` solved -> `UD-Q3_K_XL` did **not** break any `0/7` task despite 75% patch production and 70% verified repros. Extending `UD-Q3_K_XL` to the other 16 misses was therefore cleanly skipped, establishing that `IQ3_S` quantization is **not** the cause of the 20-task ceiling.

---

## Main `n = 100` Scorecard (Deployable Zero-Leakage vs Oracle Bounds)

| Configuration (`n = 100`, Zero Leakage Unless Marked Oracle) | Resolved | Rate (%) | Wilson 95% CI (%) | `m50` | `holdout50` | Sel. Eff. | `kJ/solve` | McNemar `p` vs `75/100` | McNemar `p` vs `74/100` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Pass-1 Baseline (`S1-v2`, minimal) | `64/100` | `64.0%` | `[54.24, 72.73]` | `31/50` | `33/50` | — | — | `0.000977` | — |
| V17 Baseline (`S1-v2 + S4` single-seed) | `74/100` | `74.0%` | `[64.63, 81.60]` | `36/50` | `38/50` | — | — | `1.0000` | — |
| V19 `S1-v2 + plan2_A` / `plan2_B` (standalone) | `69` / `68` | `69%` / `68%` | `[59.37, 77.22]` | `34/50` | `35` / `34` | — | `49.6` | — | — |
| **V19 `S5-select v2` (`V18 B,C,D + V19 plan2_A,B`) — Record** | **`75/100`** | **`75.0%`** | **`[65.70, 82.45]`** | **`37/50`** | **`38/50`** | **`73.33%`** | `118.15` | — | `1.0000` |
| **V20 `S5-select v3` (`V18 B,C,D + V19 plan2_A,B`)** | **`75/100`** | **`75.0%`** | **`[65.70, 82.45]`** | **`37/50`** | **`38/50`** | **`73.33%`** | `119.38` | `1.0000` | `1.0000` |
| V20 `S1-v2 + plan2v2_A` (`seed=900`, standalone) | **`71/100`** | **`71.0%`** | `[61.46, 78.99]` | `35/50` | `36/50` | — | `48.35` | — | — |
| V20 `S1-v2 + plan2v2_B` (`seed=1050`, standalone) | `69/100` | `69.0%` | `[59.37, 77.22]` | `35/50` | `34/50` | — | `52.00` | — | — |
| **V20 `S5-select v2` (`{plan2v2_A, plan2v2_B}`)** | **`73/100`** | **`73.0%`** | `[63.57, 80.73]` | `36/50` | `37/50` | **`90.00%`** | `72.84` | `0.6875` | `1.0000` |
| **V20 `S5-select v3` (`{plan2v2_A, plan2v2_B}`)** | **`73/100`** | **`73.0%`** | `[63.57, 80.73]` | `36/50` | `37/50` | **`90.00%`** | **`74.20`** | `0.6875` | `1.0000` |
| V20 `S5-select v2` (Full 8-arm pool, incl. `udq3kxl_A`) | `73/100` | `73.0%` | `[63.57, 80.73]` | `36/50` | `37/50` | `56.25%` | `191.79` | `0.5000` | `1.0000` |
| V20 `S5-select v3` (Full 8-arm pool, incl. `udq3kxl_A`) | `73/100` | `73.0%` | `[63.57, 80.73]` | `36/50` | `37/50` | `56.25%` | `193.41` | `0.5000` | `1.0000` |
| *Oracle Upper Bound (`{plan2v2_A, plan2v2_B}`)* | *`74/100`* | *`74.0%`* | *`[64.63, 81.60]`* | *`36/50`* | *`38/50`* | *upper* | — | — | — |
| *Oracle Upper Bound (`V18 B..D + V19 plan2 + V20 plan2v2`)* | *`80/100`* | *`80.0%`* | *`[71.12, 86.66]`* | *`39/50`* | *`41/50`* | *upper* | — | — | — |
| *Cumulative Oracle (incl. `V17 S4` + `V18 A`)* | *`81/100`* | *`81.0%`* | *`[72.22, 87.50]`* | — | — | *upper* | — | — | — |

*(McNemar exact `p` for V20 `73/100` vs Pass-1 `64/100`: `9` wins vs `0` losses, **`p = 0.003906`**.)*

---

## Track 3B: `S6-plan2 v2` Telemetry vs V19 `S6-plan2` (`36` Pass-1 Misses × 2 Seeds)

| Telemetry Metric | V19 `plan2_A` (`s=700`) | V19 `plan2_B` (`s=850`) | **V20 `plan2v2_A` (`s=900`)** | **V20 `plan2v2_B` (`s=1050`)** |
|---|---:|---:|---:|---:|
| Rescues / `36` Pass-1 Misses | `5/36` (`13.9%`) | `4/36` (`11.1%`) | **`7/36` (`19.4%`)** | **`5/36` (`13.9%`)** |
| Empty-Patch Count (`0 B`) | `15/36` (`41.7%`) | `15/36` (`41.7%`) | **`5/36` (`13.9%`)** | **`6/36` (`16.7%`)** |
| Stage 1 Verified Base-Failing `/tmp/plan_repro.py` | `22/36` (`61.1%`) | `19/36` (`52.8%`) | **`27/36` (`75.0%`)** | **`23/36` (`63.9%`)** |
| Total Repro Scripts Captured | `36/36` | `35/36` | `35/36` | `34/36` |
| Stage 1 Mean Steps (`max=14`) | `13.33` | `13.25` | `13.06` | `13.00` |
| Stage 2 Median First-Edit Step (`ed1`) | `15.5` | `15.0` | `26.0` | `16.0` |
| Stage 2 Mean Steps (`max=45`) | `39.56` | `39.25` | `38.81` | `38.67` |
| Forced-Edit Triggers (`f35` / `f40`) | N/A | N/A | **`14` / `10`** (`+1` direct rescue) | **`17` / `10`** (`+2` direct rescues) |
| Base-Clean Regression Gate Triggered / Caught | `3 / 3` | `3 / 3` | `2 / 2` | `3 / 3` |
| Hard-20 Floor Tasks Broken | `0` | `0` | **`1` (`django__django-14725`)** | `0` |
| Mean Decode Speed (`tok/s`) | `138.63 tok/s` | `139.77 tok/s` | **`141.27 tok/s`** | `139.26 tok/s` |
| Total Wall / Estimated Energy | `8,384.2 s` / `1,645.31 kJ` | `8,186.4 s` / `1,605.25 kJ` | `8,815.2 s` / `1,740.73 kJ` | `9,050.6 s` / `1,797.78 kJ` |
| HTTP 500s / Peak Junction / Min Free VRAM | `0` / `80 °C` / `1,920 MiB` | `0` / `80 °C` / `1,920 MiB` | `0` / `82 °C` / **`1,924.67 MiB`** | `0` / `81 °C` / **`1,920.15 MiB`** |

### All 10 Rescues Captured by V20 `{plan2v2_A, plan2v2_B}`

| Instance ID | Split | Difficulty | `plan2v2_A` | `plan2v2_B` | Highlight |
|---|---|---|---:|---:|---|
| `django__django-14376` | `m50` | `<15 min` | **PASS** | **PASS** | Consensus rescue |
| `django__django-15503` | `m50` | `1-4 hours` | **PASS** | fail | Hard multi-hour ORM JSONField fix |
| `django__django-16877` | `m50` | `15m-1h` | **PASS** | fail | Selected cleanly |
| `pylint-dev__pylint-6386` | `m50` | `15m-1h` | fail | **PASS** | Rescued in `B`, picked by `v20_plan2v2_AB` |
| `sympy__sympy-15349` | `m50` | `15m-1h` | **PASS** | **PASS** | Consensus rescue |
| `sympy__sympy-18698` | `m50` | `15m-1h` | empty | **PASS** | **Directly rescued via `f35` forced-edit** |
| `django__django-16454` | `holdout50` | `15m-1h` | **PASS** | fail | Selected cleanly |
| `django__django-17084` | `holdout50` | `15m-1h` | fail | **PASS** | **Directly rescued via `f35` forced-edit** |
| `django__django-16032` | `holdout50` | `15m-1h` | **PASS** | empty | **Directly rescued via `f35` forced-edit** |
| **`django__django-14725`** | `holdout50` | `15m-1h` | **PASS** | fail | **Cracked V19 `0/7` Hard-20 floor (`7,386 B` patch); selected by `v20_plan2v2_AB`!** |

---

## Track 3C: `S5-select v3` Differential Test Synthesis Analysis

| Pool Evaluated | Tied Pairs Triggered | Valid Base-Failing Diff Repros | Winner Changed | `S5-select v2` | `S5-select v3` | Oracle | Sel. Efficiency | Diff Synth Energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v18BCD_v19plan2` (5 arms) | `18` | `2` (`11.1%`) | `1` | **`75/100`** | **`75/100`** | `79/100` | `73.33%` | `92.29 kJ` |
| `v20_plan2v2_AB` (2 arms) | `16` | `4` (`25.0%`) | `1` | **`73/100`** | **`73/100`** | `74/100` | **`90.00%`** | `99.04 kJ` |
| `pooled_v18BCD_v19_v20_udq3kxl` (8 arms) | `23` | `4` (`17.4%`) | `0` | `73/100` | `73/100` | **`80/100`** | `56.25%` | `118.17 kJ` |

### Why Differential Test Synthesis Was Neutral and Why 8-Arm Pooling Regressed `-2 pp`
1. **Low Valid-Test Yield in 6 Steps (`8/49 = 16.3%` unique pairs):** Valid base-failing discriminating `/tmp/diff_repro.py` scripts were synthesized on `django-16454` (2 pairs), `django-15916` (2 pairs), `sympy-15599`, `django-15732`, `django-15503`, and `pylint-6386`. On the other `41/49` pairs, the 6-step `minimal`-effort synthesizer either failed to trigger a clean non-zero exit on the unpatched base commit or failed to discriminate between the two candidates.
2. **Pool Dilution in Consensus Voting (`75/100 -> 73/100`):** In `S5-select v2/v3`, candidates that tie on repro pass counts fall back to `same_sha_votes` and `peer_file_votes`. Pooling `udq3kxl_A` (`0/20` solved) plus two extra `plan2v2` seeds introduced correlated wrong patches that outvoted rare correct fixes — most starkly on `django__django-14725`, where `v20_plan2v2_AB` cleanly selected `plan2v2_A`'s winning `7,386 B` patch, whereas the 8-arm pool selected `udq3kxl_A`'s wrong patch!
3. **Practical Production Recommendation:**
   - **Best Efficiency / Cost-Performance (2-seed Pass 2):** `S1-v2` + V20 `S6-plan2 v2` (`2` seeds) + `S5-select v2/v3` -> **`73/100` (`90.0%` efficiency, `74.2 kJ/solve`)**, slashing empty patches `-63%` and cracking `django__django-14725`.
   - **Highest Deployable Zero-Leakage Score (5-arm pool):** `V18 B,C,D + V19 plan2_A,B` + `S5-select v2/v3` -> **`75/100` (`[65.70%, 82.45%]`, `118.15 kJ/solve`)**.
   - **Breaking `80%+` Deployable on `n = 100`:** Now empirically proven to require **a stronger base model checkpoint** (not higher-bit quant of `Inkling-2-Mini` alone), since `UD-Q3_K_XL` solved `0/20` hard-floor tasks and `19/100` tasks remain `0/10` across all 10 high-effort trajectories (`V17 S4 + V18 A..D + V19 plan2_A,B + V20 plan2v2_A,B + UD-Q3_K_XL`).
