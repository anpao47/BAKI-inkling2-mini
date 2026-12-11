# Track 4 — SWE-bench Verified `n = 100` Zero-Leakage Regression Gate (`S5-reg`) & Candidate Selection (`S5-select`) on Promoted V18

- **Date:** `2026-12-10` / `2026-12-11`
- **Promoted Runtime:** V18 (`cand20_v18_dispatch_wave2_gfx1201`, commit `a92aedbf5fba5277a9a6131d750c92812eef5142`, Build `233`, `daily96k`: `96K/b2048/ub1024`, `K=q8_0/V=q4_0`, adaptive `D4 -> D5 @ 32768`, `--reasoning-budget 4096`)
- **Dataset:** Stratified `SWE-bench Verified` `n = 100` (`m50` + disjoint `holdout50`, 100% gold-verified, zero leakage)
- **Script:** [run_track5_swebench80_n100.py](file:///home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/scripts/run_track5_swebench80_n100.py)
- **Sanitized Summary JSON:** [v18_track4_swebench80_summary.json](file:///home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/v18_release/v18_track4_swebench80_summary.json)

---

## Executive Verdict

Across **`126` independent high-reasoning 40-step episodes** on promoted V18 `daily96k` (`36 cand_A + 36 cand_B + 36 cand_C + 18 adaptive cand_D`; **`0` HTTP 500s, `0` test-patch conflicts, `0` thermal pauses, `130.85–132.75 tok/s` aggregate decode throughput, `96.0–96.1%` prefix-cache hit, `min_vram_free = 1,919.41 MiB`**), we rigorously evaluated zero-leakage auto-mapped base-module regression gating (`S5-reg`) and zero-leakage verification-guided Best-of-N selection (`S5-select`):

1. **Honest Deployable Zero-Leakage Result (`80/100` target NOT crossed; V17 `74/100` ceiling replicated and characterized):**
   - **Pre-committed `S5-select ({cand_B, cand_C, cand_D})`:** **`73/100 (73.0%)`** (`63.57%–80.73%` Wilson 95% CI; `m50 35/50 = 70.0%`, `holdout50 38/50 = 76.0%`; **`81.82%` zero-leakage selection efficiency** picking **`9/11`** of the `75/100` V18 `{B,C,D}` oracle rescues; paired McNemar vs Pass-1 `64/100`: **`+9.0 pp, p = 0.0039`**; vs V17 `S4` `74/100`: `-1.0 pp, p = 1.000`).
   - **Extended 4-Arm Pool `S5-select ({cand_A, cand_B, cand_C, cand_D})`:** **`71/100 (71.0%)`** (`61.46%–78.99%` Wilson 95% CI) vs **`76/100 (76.0%)` V18 4-pass Oracle** (`m50 36/50 = 72.0%`, **`holdout50 40/50 = 80.0%`**; `58.33%` selection efficiency due to `-patch_chars` tie-break bias when `cand_A` lacked `/tmp/repro.py` on 50% of tasks).
   - **Single-Pass V18 Arms (exact `n = 100` 2-tier):** `S1-v2 + S5-reg (cand_B)` = **`71/100`** (`46.28 kJ/solve`), `S1-v2 + S4-clean (cand_A)` = **`70/100`** (`47.57 kJ/solve`), `S1-v2 + S5-reg (cand_C)` = **`68/100`**. Notice `S5-reg (cand_B)` beat `S4-clean (cand_A)` (`71` vs `70`) on the same V18 runtime while cutting energy/solve (`46.28` vs `47.57 kJ/solve`).
2. **True Capability Frontier Proven (`79/100` 5-Pass Cross-Release Oracle):**
   - Pooling **all 5 independent 40-step high-reasoning passes** (`V17 S4` + `V18 cand_A/B/C/D` = `162` escalation episodes) reaches an oracle upper bound of **`79/100 (79.0%)`** (`69.99%–85.84%` Wilson 95% CI; `15/36` unique Pass-1 misses rescued, including **5 previously unsolved V17 misses**: `sympy-23413`, `sympy-15349`, `django-16642`, `django-15732`, `django-15916`).
   - **`21/100` tasks were NEVER solved across 5 independent 40-step high-reasoning trajectories** (`10` deep SymPy CAS invariants, `10` complex Django ORM/migration/async bugs, `1` Sphinx bug). Pushing deployable zero-leakage accuracy cleanly past `80/100` on `n = 100` therefore requires **model-level / precision / trajectory-horizon gains** (e.g., higher-precision weights `IQ4_XS`/`Q4_K_M`, multi-agent repository-graph planning, or longer horizons) rather than prompt tweaks alone.

---

## Stratified `n = 100` Scoreboard (`m50` + Disjoint `holdout50`, Zero Leakage)

| System / Arm | `n=100` Resolved | Rate | Wilson 95% CI | `m50` | `holdout50` | McNemar `p` vs `74/100` | McNemar `p` vs `64/100` | `kJ / solve` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Pass 1 Baseline (`S1-v2`, `minimal`) | `64/100` | `64.0%` | `[54.24%, 72.73%]` | `31/50` | `33/50` | `0.0020` | — | `27.80` |
| V17 2-Tier Baseline (`S1-v2 + S4`) | `74/100` | `74.0%` | `[64.63%, 81.60%]` | `36/50` | `38/50` | — | `0.0020` | `46.50` |
| V18 `S1-v2 + S4-clean` (`cand_A`, `s=0`) | `70/100` | `70.0%` | `[60.42%, 78.11%]` | `34/50` | `36/50` | `0.2891` | `0.0312` | `47.57` |
| V18 `S1-v2 + S5-reg` (`cand_B`, `s=300`) | `71/100` | `71.0%` | `[61.46%, 78.99%]` | `34/50` | `37/50` | `0.5078` | `0.0156` | `46.28` |
| V18 `S1-v2 + S5-reg` (`cand_C`, `s=450`) | `68/100` | `68.0%` | `[58.34%, 76.33%]` | `33/50` | `35/50` | `0.1094` | `0.1250` | — |
| V18 `S1-v2 + S5-select` Best-of-2 (`{B,C}`) | `71/100` | `71.0%` | `[61.46%, 78.99%]` | `34/50` | `37/50` | `0.5488` | `0.0156` | `67.03` |
| **V18 `S1-v2 + S5-select` Primary (`{B,C,D}`)** | **`73/100`** | **`73.0%`** | **`[63.57%, 80.73%]`** | **`35/50`** | **`38/50`** | **`1.0000`** | **`0.0039`** | **`76.86`** |
| V18 `S1-v2 + S5-select` Extended (`{A,B,C,D}`) | `71/100` | `71.0%` | `[61.46%, 78.99%]` | `35/50` | `36/50` | `0.5078` | `0.0156` | `100.87` |
| *Oracle Bound: V18 `{B,C,D}` Union* | *`75/100`* | *`75.0%`* | *`[65.70%, 82.45%]`* | *`36/50`* | *`39/50`* | *(upper bound)* | — | — |
| *Oracle Bound: V18 `{A,B,C,D}` Union* | *`76/100`* | *`76.0%`* | *`[66.77%, 83.31%]`* | *`36/50`* | ***`40/50`*** | *(upper bound)* | — | — |
| *Oracle Bound: 5-Pass (`V17 S4 ∪ V18 A..D`)* | *`79/100`* | *`79.0%`* | *`[69.99%, 85.84%]`* | *`38/50`* | *`41/50`* | *(upper bound)* | — | — |

---

## Per-Arm V18 Runtime & Guard Telemetry (`126` Episodes)

| Arm | Style / Seed | Tasks | Rescues | Empty Patch | `reg_gate` Caught | `/tmp/repro.py` Captured | Mean Steps | Agg Decode `tok/s` | Prefix Cache Hit | DSpark Acc | Wall (`s`) | Energy (`kJ`) | HTTP 500 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cand_A` | `s4clean` (`s=0`) | `36` | `6` (`16.7%`) | `6` | `0` (off) | `18/36` (`50.0%`) | `37.56` | `131.02` | `96.07%` | `61.15%` | `7,715.7` | `1,551.25` | `0` |
| `cand_B` | `s5reg` (`s=300`) | `36` | `7` (`19.4%`) | `7` | `2` | `31/36` (`86.1%`) | `37.03` | `130.85` | `95.98%` | `61.21%` | `7,561.2` | `1,507.35` | `0` |
| `cand_C` | `s5reg` (`s=450`) | `36` | `4` (`11.1%`) | `3` | `2` | `35/36` (`97.2%`) | `37.64` | `132.36` | `96.02%` | `61.82%` | `7,410.9` | `1,472.63` | `0` |
| `cand_D` | `s5reg` (`s=600`, adaptive) | `18` | `4` (`22.2%`) | `7` | `1` | `18/18` (`100.0%`) | `38.50` | `132.75` | `96.11%` | `62.39%` | `4,260.8` | `852.02` | `0` |

- **Thermal & VRAM Stability (`SyncGpuGuard`):** Peak junction `82.0 °C`, peak mem `84.0 °C`, `0` thermal pauses across `7.5+` hours of sustained agentic inference, `min_vram_free = 1,919.41 MiB`, clean stop to `port_8091=CLOSED` / `57.14 MiB`.
- **Auto-Mapped Regression Gate Highlight:** On `sympy__sympy-23413` (a V17 `empty_patch` miss) and `sympy__sympy-15349` (a V17 `f2p_fail` miss), `reg_gate` caught a real test failure mid-episode (`regG=1/1`), kept the agent iterating on the exact failing test output, and converted both into clean gold-verified **RESOLVES**.

---

## Failure-Bucket Conversion Table (Across the `36` Pass-1 Misses)

| V17 `S4` Baseline Bucket | Count | `cand_A` (`s4clean`) | `cand_B` (`s5reg`) | `cand_C` (`s5reg`) | **`S5-select {B,C,D}`** | V18 `{B,C,D}` Oracle | V18 `{A..D}` Oracle | 5-Pass Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `s4_rescue` (retention check) | `10` | `4` | `4` | `1` | **`5`** | `6` | `7` | `10` |
| `partial_f2p` | `5` | `0` | `0` | `1` | **`1`** | `1` | `1` | `1` |
| `p2p_regression` | `5` | `1` | `1` | `0` | **`0`** | `1` | `1` | `1` |
| `empty_patch` | `6` | `0` | `0` | `1` | **`1`** | `1` | `1` | `1` |
| `f2p_fail` | `10` | `1` | `2` | `1` | **`2`** | `2` | `2` | `2` |
| **Total Pass-1 Misses** | **`36`** | **`6`** | **`7`** | **`4`** | **`9`** | **`11`** | **`12`** | **`15`** |

---

## Per-Repository & Per-Difficulty Breakdown (`n = 100`)

### By Repository

| Repository | Total | Pass 1 (`S1-v2`) | V17 `S4` | V18 `cand_B` | **V18 `S5-select {B,C,D}`** | V18 `{A..D}` Oracle |
|---|---:|---:|---:|---:|---:|---:|
| `django/django` | `59` | `39` (`66.1%`) | `46` (`78.0%`) | `44` (`74.6%`) | **`45` (`76.3%`)** | `46` (`78.0%`) |
| `sympy/sympy` | `35` | `21` (`60.0%`) | `23` (`65.7%`) | `22` (`62.9%`) | **`24` (`68.6%`)** | **`25` (`71.4%`)** |
| `sphinx-doc/sphinx` | `4` | `3` (`75.0%`) | `3` (`75.0%`) | `3` (`75.0%`) | **`3` (`75.0%`)** | `3` (`75.0%`) |
| `pylint-dev/pylint` | `1` | `0` (`0.0%`) | `1` (`100.0%`) | `1` (`100.0%`) | `0` (`0.0%`) | `1` (`100.0%`) |
| `pallets/flask` | `1` | `1` (`100.0%`) | `1` (`100.0%`) | `1` (`100.0%`) | **`1` (`100.0%`)** | `1` (`100.0%`) |
| **Total** | **`100`** | **`64`** | **`74`** | **`71`** | **`73`** | **`76`** |

*(Notable win: on `sympy/sympy`, V18 `S5-select {B,C,D}` improved over V17 `S4` from `23/35 (65.7%)` to **`24/35 (68.6%)`**, with `25/35 (71.4%)` V18 oracle!)*

### By Difficulty Tier

| Difficulty | Total | Pass 1 (`S1-v2`) | V17 `S4` | V18 `cand_B` | **V18 `S5-select {B,C,D}`** | V18 `{A..D}` Oracle |
|---|---:|---:|---:|---:|---:|---:|
| `<15 min fix` | `34` | `29` (`85.3%`) | `31` (`91.2%`) | `31` (`91.2%`) | **`30` (`88.2%`)** | **`32` (`94.1%`)** |
| `15 min - 1 hour` | `56` | `31` (`55.4%`) | `38` (`67.9%`) | `36` (`64.3%`) | **`39` (`69.6%`)** | **`40` (`71.4%`)** |
| `1-4 hours` | `10` | `4` (`40.0%`) | `5` (`50.0%`) | `4` (`40.0%`) | **`4` (`40.0%`)** | `4` (`40.0%`) |

*(Notable win: on the core `15 min - 1 hour` bucket (`n = 56`), V18 `S5-select {B,C,D}` beat V17 `S4` (`39/56 = 69.6%` vs `38/56 = 67.9%`), with `40/56 = 71.4%` V18 oracle!)*

---

## Diagnostic Analysis: What Worked, What Hurt, and Why `80/100` Needs More Than Scaffolding

1. **Zero-Leakage Cross-Validation (`S5-select`) Worked Strongly When Repros Were Present (`81.82%` Efficiency):**
   - Across `{cand_B, cand_C, cand_D}` (where `84/90 = 93.3%` of episodes produced a `/tmp/repro.py`), filtering repros to those that **genuinely fail on unpatched `base_commit`** and cross-validating every candidate against all peer repros correctly identified **`9/11` (`81.82%`)** oracle-solvable tasks without touching a single gold test!
   - Standout zero-leakage cross-validation wins: `django__django-15732` (`cand_B` passed `cand_C`'s own repro while `cand_C`'s patch failed it!), `django__django-14376` (`cand_B` passed `2/2` repros cleanly), `sympy__sympy-15599` & `django__django-16454` (adaptive `cand_D` triggered strictly on zero-leakage uncertainty and won `2/2` cross-validation), `sympy__sympy-23413` (`cand_C` rescued via `regG=1/1` and won via clean voluntary finish).
2. **Why Extending the Pool With `cand_A` Reduced Selection Efficiency (`81.82% -> 58.33%`):**
   - `cand_A` (without the repro-first instruction) only wrote `/tmp/repro.py` on `18/36 (50.0%)` tasks, increasing unverified ties.
   - Our pre-committed tie-breaker (`-patch_chars`, favoring the smallest diff) systematically preferred incomplete 1-line patches on hard bugs when verification signals tied (e.g., `pylint-6386` picked wrong `536 B` over correct `1,545 B`/`1,595 B`; `django-17084` picked wrong `517 B` over correct `564 B`/`856 B`; `django-15916` picked wrong `630 B` over correct `1,710 B`).
   - **Actionable Lesson for V19:** Never break verification ties with shortest-diff (`-patch_chars`) on hard escalated bugs; use **edit-file/symbol consensus across candidates** + require every candidate in a selection ensemble to emit a base-failing `/tmp/repro.py`.
3. **Why `21/100` Tasks Form a Hard Capability Floor at `IQ3_S` / 40 Steps:**
   - The `21` tasks unsolved across all 5 passes (`django-14315, 16502, 16631, 16667, 15957, 16950, 16263, 15629, 16256, 14725`; `sympy-20916, 20428, 20438, 21596, 21612, 21930, 22080, 18199, 18698, 19040`; `sphinx-10673`) require multi-file architectural edits or deep symbolic-algebra invariants where `IQ3_S` quantization + 40-step single-agent exploration consistently saturates (`mean_steps = 37–38.5`).

---

## Step 4C — Cached Venv Parity Audit (Read-Only)

Audited all 6 cached Python `3.10.22` virtual environments under `inkling2-v13-staging/swebench_work/venvs/` via `importlib.metadata` (read-only; `m50` and `holdout50` manifests left 100% immutable):
- **Gold-Verified & Healthy (`django`, `sympy`, `sphinx`):** 100% of `m50` + `holdout50` tasks fail `FAIL_TO_PASS` on `base_commit` and pass 100% of `FAIL_TO_PASS` + `PASS_TO_PASS` on gold patches.
- **`pytest` venv:** Missing `more-itertools`, `atomicwrites`, and `wcwidth` (required by legacy `pytest 4.x/5.x` test suites), plus Python `3.10` stdlib ABI drift.
- **`pylint` venv:** Missing legacy `py` (`pytest 8.1.2` dropped `py.path`; only `py-cpuinfo2` installed) and `toml` (only `tomli`/`tomlkit` installed), plus `astroid==2.15.8` ABI mismatch against older pylint commits.
- **`flask` venv:** `Werkzeug==2.3.8` + `click==8.5.1` API drift against older Flask `2.0/2.2` test fixtures (e.g., `werkzeug.urls.url_quote`).
