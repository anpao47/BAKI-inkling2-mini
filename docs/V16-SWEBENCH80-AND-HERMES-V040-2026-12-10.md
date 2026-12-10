# Track 3 — Feedback-Conditioned `S4-v2` (`SWE-bench Verified`) & `baki-inkling-budget v0.4.0` on Promoted V16 (`n=50` Paired) — 2026-12-10

**Evaluated Runtime:** Promoted Immutable **V16** (`cand18_v16_dspark_greedy_fastpath_gfx1201`, commit `c8a71e247fc8642477870e7ee94617975180042f`, Build `224`, `daily96k`, `K=q8_0/V=q4_0`, DSpark `n_max=4` greedy fast path) — see [`V16-PROMOTION-2026-12-10.md`](V16-PROMOTION-2026-12-10.md)  
**Hardware:** BAKI — `AMD Radeon RX 9070` (`gfx1201`, RDNA 4, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`)  
**Model & Middleware:** `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`3.50 bpw`, `26.07 B` MoE) via real Hermes `hermes_cli.middleware.apply_llm_request_middleware` + `baki-inkling-budget v0.4.0`  
**Reliability & Safety:** `BakiGpuGuard(card1, pause>=89 °C junction / >=92 °C mem, abort>=98 °C)` active across all `38` Track 3 runs (`19` zero-leakage S1-v2 artifact scouts + `19` feedback-conditioned `S4-v2` runs, `771` S4-v2 tool calls); **`0` HTTP 500s**, **`0` thermal pauses**, **`0` test-patch conflicts**, peak junction **`81.0 °C`** (`82.0 °C` mem), min free VRAM **`1,928.57 MiB`**, `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, clean idle recovery to `57.14 MiB` (`port_8091=CLOSED`, live Hermes `:9119` untouched).

---

## 1. Executive Summary & Empirical Verdict

In Track B ([`V15-SWEBENCH60-AND-HERMES-AUTOSCAFFOLD-2026-12-09.md`](V15-SWEBENCH60-AND-HERMES-AUTOSCAFFOLD-2026-12-09.md)), two-tier `S1-v2 + S4` (`minimal 0.1` pass-1 + blind clean-room `high 0.9` escalation on the `19` S1-v2 misses) reached **`36 / 50` (`72.0%`)** on `SWE-bench Verified`. Track 3 tested two concrete hypotheses on promoted **V16 `daily96k`**:

1. **Feedback-Conditioned Escalation (`S4-v2`):** Seed `high 0.9` (`max_steps=40`) on the exact `19` unresolved S1-v2 instances with a **zero-leakage handoff packet** built strictly from S1-v2's own self-generated sandbox artifacts (modified file paths, truncated `<= 60`-line unified diff, and final self-summary — **zero access to gold `test_patch` or gold patches**), combined with tighter edit nudging (`@12` / urgent `@20`) and an explicit anti-repeat / edge-case verification prompt.
2. **Hermes Plugin Upgrade (`baki-inkling-budget v0.4.0`):** Add shell/terminal in-place file-edit detection (with `/tmp/` and read-only false-positive guards + 100% cross-step/cross-turn KV prefix invariance) and opt-in `auto_escalate_coding_effort` (`false` by default, `auto_escalate_after_step: 20`).

### Headline Outcomes

- **Feedback-Conditioned `S4-v2` (`n=19` S1-v2 Misses on Promoted V16):**
  - **Resolved:** **`5 / 19` (`26.3%`)** → two-tier **`S1-v2 + S4-v2` = `36 / 50` (`72.0%`)**, tying blind two-tier `S1-v2 + S4` (`36 / 50 = 72.0%`, exact paired McNemar **`p = 1.0`**) while staying strongly ahead of Stage G2 Pass 1 (`+42.0 pp`, **`p = 0.000006`**), Arm S1 (`+16.0 pp`, **`p = 0.007812`**), and S1-v2 (`+10.0 pp`, `p = 0.0625`).
  - **Key Scientific Finding — Orthogonality (`+2` SymPy Conversions vs `-2` Django Anchoring Regressions):**
    - `S4-v2` **converted 2 of Track B's 14 misses** precisely where hypothesized: **`sympy__sympy-23413`** (Bucket 1 — blind `S4` had emitted a `0 B` empty patch, whereas feedback-conditioned `S4-v2` edited at step `18` and solved it!) and **`sympy__sympy-15349`** (Bucket 3 — blind `S4` had repeated the exact same `451 B` buggy patch as S1-v2, whereas the anti-repeat / edge-case prompt broke the attractor and solved it!). This lifted **`sympy/sympy` from `16/28` (`57.1%`) to `18/28` (`64.3%`)** and **`15 min - 1 hour` difficulty from `18/29` (`62.1%`) to `20/29` (`69.0%`)**.
    - Conversely, conditioning on S1-v2's wrong patch caused **negative anchoring** on **`django__django-14376`** and **`django__django-15503`** (both solved by clean-room blind `S4`, missed by `S4-v2`), trading `+2` SymPy wins for `-2` Django wins.
    - **Three-Tier Complementarity (`S1-v2 + S4 + S4-v2` union):** **`38 / 50` (`76.0%`)** (`15/16` `django`, `18/28` `sympy`, `3/4` `sphinx`, `1/1` `pylint`, `1/1` `flask`), demonstrating that blind clean-room escalation (`S4`) and feedback-conditioned escalation (`S4-v2`) solve genuinely distinct failure modes rather than being redundant copies.
  - **Live V16 Coding-Agent Throughput:** **`125.13 tok/s`** aggregate decode (`124.72 tok/s` per-task mean) across `41,956`-token peak prompts and `96.07%` KV prefix-cache hit — edging past V15 `S4` (`123.74 tok/s`) **despite** slightly lower DSpark acceptance (`61.73%` vs `63.00%`) and deeper peak prompt length (`41,956` vs `38,558` tokens), and **`+13.9%` faster than V13 `S3` (`109.88 tok/s`)**.
- **Hermes Plugin `baki-inkling-budget v0.4.0` — PASSED ADOPTION GATE:**
  - `12 / 12` unit tests PASS ([`scripts/test_baki_inkling_budget.py`](../scripts/test_baki_inkling_budget.py)), including shell-edit true-positive & read-only/`/tmp/` false-positive guards, byte-exact cross-step/cross-turn KV prefix invariance, and opt-in `auto_escalate_coding_effort` behavior.
  - Hermes official manifest validation (`parse_manifest_file` + `validate_config_schema`): `version=0.4.0`, `manifest_version=2`, **`0` warnings**.
  - Live Stage B2 Hermes smoke on promoted **V16 `daily96k`**: **`3 / 3` PASS (`overall_pass=True`)**, **`89.24%` / `80.67%` KV prefix-cache hit**, **`0` empty replies**, **`1,961.21 MiB` min free VRAM**, clean idle recovery to `57.14 MiB`.

---

## 2. Full Paired Progression & Exact McNemar Tests (`n=50` Identical `SWE-bench Verified` Tasks)

| Metric | Stage G2 Pass 1 *(V13, min, 28)* | Track 1 Arm S1 *(V13, min, 28, @16)* | Track B Arm S1-v2 *(V15, min, 40, @16/@26)* | Track B `S1-v2 + S4` *(V15, blind high 40)* | **Track 3 `S4-v2` *(V16, feedback high 40, n=19)*** | **Track 3 `S1-v2 + S4-v2` *(V15+V16, two-tier 40)*** |
|---|---:|---:|---:|---:|---:|---:|
| **Official Resolved (`F2P+P2P 100%`)** | `15 / 50` (`30.0%`) | `28 / 50` (`56.0%`) | `31 / 50` (`62.0%`) | **`36 / 50` (`72.0%`)** | `+5 / 19` (`26.3%`) | **`36 / 50` (`72.0%`)** |
| **vs Stage G2 Pass 1 (`+gained/-lost`, McNemar `p`)** | baseline | `+26.0 pp` (`+14/-1`, `0.000977`) | `+32.0 pp` (`+17/-1`, `0.000145`) | `+42.0 pp` (`+21/-0`, `0.000001`) | — | **`+42.0 pp` (`+22/-1`, `0.000006`)** |
| **vs Arm S1 (`+gained/-lost`, McNemar `p`)** | — | baseline | `+6.0 pp` (`+3/-0`, `0.250000`) | `+16.0 pp` (`+8/-0`, `0.007812`) | — | **`+16.0 pp` (`+8/-0`, `0.007812`)** |
| **vs Arm S1-v2 (`+gained/-lost`, McNemar `p`)** | — | — | baseline | `+10.0 pp` (`+5/-0`, `0.062500`) | — | **`+10.0 pp` (`+5/-0`, `0.062500`)** |
| **vs `S1-v2 + S4` (`+gained/-lost`, McNemar `p`)** | — | — | — | baseline | — | **`0.0 pp` (`+2/-2`, `1.000000`)** |
| **`empty_patch` Count** | `25 / 50` | `8 / 50` | `2 / 50` | `5 / 19` *(S4)* | **`5 / 19`** *(S4-v2)* | — |
| **Non-Empty Patch Precision** | `15/25` (`60.0%`) | `28/42` (`66.7%`) | `31/48` (`64.6%`) | `5/14` (`35.7%`, S4) | **`5/14` (`35.7%`)** | — |
| **`test_patch` Apply Conflicts** | `0` | `1` | `0` | `0` | **`0`** | **`0`** |
| **Hit Step Cap (`steps == max_steps`)** | `30 / 50` | `25 / 50` | `14 / 50` | `12 / 19` *(S4)* | `13 / 19` | — |
| **Mean Steps / First Edit Step** | `22.62` / — | `21.70` / `15.81` | `26.04` / `18.02` | `36.42` / `23.60` *(S4)* | `38.32` / `24.33` | — |
| **Peak Prompt Tokens (of `96K`)** | `26,642` | `23,626` | `29,381` | `38,558` | **`41,956`** | `41,956` |
| **Prefix-Cache Hit Ratio (`cache_n`)** | `93.64%` | `93.50%` | `94.94%` | `96.05%` *(S4)* | **`96.07%`** | `94.9–96.1%` |
| **Decode Throughput (`tok/s`)** | `104.73` | `103.43` | `114.75` | `123.74` *(S4)* | **`125.13`** *(agg)* / `124.72` *(mean)* | `114.8–125.1` |
| **DSpark Acceptance Rate** | `56.03%` | `54.42%` | `55.05%` | `63.00%` *(S4)* | `61.73%` | `55.1–61.7%` |
| **GPU Energy (`kJ`) / `kJ/solve`** | `733.5` / `48.90` | `769.1` / `27.47` | `997.1` / `32.16` | `1,884.9` / `52.36` | `1,027.5` / `205.51 inc.` | `2,024.6` / **`56.24`** |
| **Min Free VRAM / Peak Junction** | `1,931.7 MiB` / `79 °C` | `1,931.6 MiB` / `78 °C` | `1,930.5 MiB` / `82 °C` | `1,931.5 MiB` / `82 °C` | **`1,928.6 MiB` / `81 °C`** | **`>=1,928.6 MiB` / `82 °C`** |
| **`HTTP 500` / Thermal Pauses** | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | **`0 / 0`** | **`0 / 0`** |

*(Note: In `S4-v2`, `322` nudge footers and `177` urgent nudge footers fired across `771` tool calls; `2` tool-argument JSON parse retries occurred and were cleanly recovered with `0` HTTP 500s. Sanitized summary artifact: [`v16_release/v16_track3_swebench80_summary.json`](../v16_release/v16_track3_swebench80_summary.json).)*

---

## 3. Complete `n=19` Escalated / `14`-Miss Conversion Table (`S1-v2` vs `S4` vs `S4-v2`)

All `19` unresolved S1-v2 tasks (`5` previously solved by blind `S4`, plus all `14` remaining misses grouped by the Track 3 failure taxonomy):

| Instance ID | Repo | Difficulty | Track 3 Bucket | S1-v2 Patch (`B`) | Blind `S4` (`V15`, `@16/@26`) | Feedback `S4-v2` (`V16`, `@12/@20`) | Outcome Delta (`S4 -> S4-v2`) |
|---|---|---|---|---:|---|---|---|
| **`sympy__sympy-23413`** | `sympy` | `15m–1h` | **B1: Blind S4 empty** | `1,256` | `FAIL` (`0 B`, `ed1=None`, `st=40`) | **`PASS`** (`1,192 B`, `ed1=18`, `st=40`, `517s`) | **NEW WIN (`+1`)** — localization broke `0 B` stall! |
| `sympy__sympy-18698` | `sympy` | `15m–1h` | B1: Blind S4 empty | `1,430` | `FAIL` (`0 B`, `ed1=28`, `st=40`) | `FAIL` (`0 B`, `ed1=None`, `st=40`, `207s`) | Both miss (`empty_patch`) |
| `sympy__sympy-20916` | `sympy` | `<15m` | B1: Blind S4 empty | `740` | `FAIL` (`0 B`, `ed1=None`, `st=40`) | `FAIL` (`0 B`, `ed1=None`, `st=40`, `250s`) | Both miss (`empty_patch`) |
| `sympy__sympy-22080` | `sympy` | `15m–1h` | B1: Blind S4 empty | `798` | `FAIL` (`0 B`, `ed1=None`, `st=40`) | `FAIL` (`540 B`, `ed1=28`, `st=40`, `263s`) | Emitted patch (`0 -> 540 B`), tests failed |
| `sphinx-doc__sphinx-10673` | `sphinx` | `15m–1h` | B2: Late first edit | `1,171` | `FAIL` (`1,375 B`, `ed1=40`, `st=40`) | `FAIL` (`1,740 B`, `ed1=32`, `st=40`, `155s`) | Earlier edit (`40 -> 32`), tests failed |
| `sympy__sympy-20428` | `sympy` | `15m–1h` | B2: Late first edit | `636` | `FAIL` (`644 B`, `ed1=34`, `st=40`) | `FAIL` (`0 B`, `ed1=17`, `st=40`, `328s`) | Edited at `17` then reverted to `0 B` |
| `sympy__sympy-21596` | `sympy` | `15m–1h` | B2: Late first edit | `1,334` | `FAIL` (`1,869 B`, `ed1=30`, `st=39`) | `FAIL` (`2,812 B`, `ed1=17`, `st=34`, `286s`) | Earlier edit (`30 -> 17`), tests failed |
| `sympy__sympy-21612` | `sympy` | `15m–1h` | B2: Late first edit | `676` | `FAIL` (`701 B`, `ed1=39`, `st=40`) | `FAIL` (`0 B`, `ed1=None`, `st=40`, `253s`) | Both miss (`empty_patch`) |
| **`sympy__sympy-15349`** | `sympy` | `15m–1h` | **B3: Repeat attractor** | `451` | `FAIL` (`451 B` identical, `ed1=8`, `st=21`) | **`PASS`** (`471 B`, `ed1=19`, `st=29`, `206s`) | **NEW WIN (`+1`)** — anti-repeat prompt worked! |
| `django__django-14315` | `django` | `<15m` | B3: Early stop | `479` | `FAIL` (`508 B`, `ed1=10`, `st=15`) | `FAIL` (`1,916 B`, `ed1=19`, `st=33`, `275s`) | Deeper exploration (`15 -> 33`), tests failed |
| `sympy__sympy-18199` | `sympy` | `1–4h` | B3: Early stop | `597` | `FAIL` (`505 B`, `ed1=14`, `st=28`) | `FAIL` (`822 B`, `ed1=22`, `st=39`, `420s`) | Deeper exploration (`28 -> 39`), tests failed |
| `sympy__sympy-19040` | `sympy` | `15m–1h` | B4: Deep SymPy loop | `0` | `FAIL` (`0 B`, `ed1=None`, `st=40`) | `FAIL` (`0 B`, `ed1=None`, `st=40`, `112s`) | Both miss (`empty_patch`, no scout patch) |
| `sympy__sympy-20438` | `sympy` | `15m–1h` | B4: Deep SymPy loop | `450` | `FAIL` (`828 B`, `ed1=25`, `st=40`) | `FAIL` (`1,187 B`, `ed1=33`, `st=40`, `198s`) | Both miss (`tests_failed`) |
| `sympy__sympy-21930` | `sympy` | `15m–1h` | B4: Deep SymPy loop | `666` | `FAIL` (`700 B`, `ed1=28`, `st=34`) | `FAIL` (`1,275 B`, `ed1=25`, `st=40`, `182s`) | Both miss (`tests_failed`) |
| `django__django-16877` | `django` | `15m–1h` | *Prior S4 Solve* | `1,471` | **`PASS`** (`1,596 B`, `ed1=26`, `st=38`) | **`PASS`** (`648 B`, `ed1=24`, `st=40`, `219s`) | Retained (`PASS`) |
| `pylint-dev__pylint-6386` | `pylint` | `15m–1h` | *Prior S4 Solve* | `1,026` | **`PASS`** (`1,128 B`, `ed1=27`, `st=40`) | **`PASS`** (`1,721 B`, `ed1=27`, `st=40`, `271s`) | Retained (`PASS`) |
| `sympy__sympy-15599` | `sympy` | `15m–1h` | *Prior S4 Solve* | `756` | **`PASS`** (`815 B`, `ed1=4`, `st=40`) | **`PASS`** (`757 B`, `ed1=24`, `st=34`, `473s`) | Retained (`PASS`) |
| `django__django-14376` | `django` | `<15m` | *Prior S4 Solve* | `785` | **`PASS`** (`2,195 B`, `ed1=19`, `st=37`) | `FAIL` (`1,583 B`, `ed1=21`, `st=39`, `226s`) | **REGRESSION (`-1`)** — negative anchoring |
| `django__django-15503` | `django` | `1–4h` | *Prior S4 Solve* | `0` *(scout `1,132`)* | **`PASS`** (`3,400 B`, `ed1=22`, `st=40`) | `FAIL` (`621 B`, `ed1=39`, `st=40`, `286s`) | **REGRESSION (`-1`)** — negative anchoring |

### Root-Cause Diagnosis: Positive Localization vs. Negative Anchoring

1. **Where Feedback Conditioning Won (`+2` SymPy Conversions):**
   - On `sympy__sympy-23413`, blind `S4` never found/edited the target file within 40 steps (`0 B`), whereas receiving S1-v2's file localization (`sympy/polys/matrices/normalforms.py`) let `S4-v2` edit by step `18` and pass the full official test suite.
   - On `sympy__sympy-15349`, S1-v2 and blind `S4` had both converged to the exact same incomplete `451 B` patch in `sympy/algebras/quaternion.py`; explicitly warning `S4-v2` that the prior patch was incomplete broke the attractor and produced the passing `471 B` fix.
2. **Where Feedback Conditioning Lost (`-2` Django Regressions):**
   - On `django__django-14376` and `django__django-15503`, S1-v2's scout patch localized only a narrow surface edit (`785 B` / `1,132 B`), whereas the true fixes required broader structural changes (`2,195 B` / `3,400 B` in blind `S4`). Seeing S1-v2's narrower patch anchored `S4-v2` around the incomplete approach (`1,583 B` / `621 B`), costing `-2` solves.
3. **Practical Architecture Implication (Next Campaign):**
   - Because blind `S4` and feedback-conditioned `S4-v2` are orthogonal (**3-tier union = `38 / 50 = 76.0%`**), the optimal escalation policy is **selective conditioning**: run clean-room `S4` first (or pass **file-path hints only**, omitting S1-v2's wrong patch diff) so the escalated agent gets localization speed without anchoring to a flawed implementation, reserving full anti-repeat diff conditioning for a second retry only when an escalated run still fails.

---

## 4. Repository & Difficulty Breakdown (Including 3-Tier Complementarity)

| Slice | `n` | Stage G2 Pass 1 | Arm S1 | Arm S1-v2 | `S1-v2 + S4` *(Blind)* | **`S1-v2 + S4-v2` *(Feedback)*** | **3-Tier Union *(S1-v2 + S4 + S4-v2)*** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`django/django`** | `16` | `8/16` (`50.0%`) | `10/16` (`62.5%`) | `12/16` (`75.0%`) | **`15/16` (`93.8%`)** | `13/16` (`81.2%`) | **`15/16` (`93.8%`)** |
| **`sympy/sympy`** | `28` | `6/28` (`21.4%`) | `14/28` (`50.0%`) | `15/28` (`53.6%`) | `16/28` (`57.1%`) | **`18/28` (`64.3%`)** | **`18/28` (`64.3%`)** |
| **`sphinx-doc/sphinx`** | `4` | `1/4` (`25.0%`) | `3/4` (`75.0%`) | `3/4` (`75.0%`) | `3/4` (`75.0%`) | `3/4` (`75.0%`) | `3/4` (`75.0%`) |
| **`pallets/flask`** | `1` | `0/1` (`0.0%`) | `1/1` (`100.0%`) | `1/1` (`100.0%`) | `1/1` (`100.0%`) | `1/1` (`100.0%`) | `1/1` (`100.0%`) |
| **`pylint-dev/pylint`** | `1` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `1/1` (`100.0%`) | `1/1` (`100.0%`) | `1/1` (`100.0%`) |
| **Difficulty: `<15 min fix`** | `18` | `8/18` (`44.4%`) | `13/18` (`72.2%`) | `15/18` (`83.3%`) | **`16/18` (`88.9%`)** | `15/18` (`83.3%`) | **`16/18` (`88.9%`)** |
| **Difficulty: `15 min - 1 hour`** | `29` | `6/29` (`20.7%`) | `14/29` (`48.3%`) | `15/29` (`51.7%`) | `18/29` (`62.1%`) | **`20/29` (`69.0%`)** | **`20/29` (`69.0%`)** |
| **Difficulty: `1-4 hours`** | `3` | `1/3` (`33.3%`) | `1/3` (`33.3%`) | `1/3` (`33.3%`) | **`2/3` (`66.7%`)** | `1/3` (`33.3%`) | **`2/3` (`66.7%`)** |
| **Total (`SWE-bench Verified`)** | **`50`** | `15/50` (`30.0%`) | `28/50` (`56.0%`) | `31/50` (`62.0%`) | **`36/50` (`72.0%`)** | **`36/50` (`72.0%`)** | **`38/50` (`76.0%`)** |

---

## 5. End-to-End Live Coding-Agent Runtime Speedup: V13 → V15 → V16

Across escalated `high (0.9)` SWE-bench Verified workloads on BAKI `RX 9070` (`daily96k`, `K=q8_0/V=q4_0`, DSpark `n_max=4`):

| Runtime Generation | Commit | Live Escalated `high (0.9)` Decode (`tok/s`) | DSpark Acceptance | Peak Prompt Tokens | Speedup vs V13 |
|---|---|---:|---:|---:|---:|
| **Immutable V13** (`S3`) | `0cedc1bbe` | `109.88 tok/s` | `62.70%` | `54,930` | baseline |
| **Immutable V15** (`S4`) | `1f49a4e6e` | `123.74 tok/s` | `63.00%` | `38,558` | `+12.61%` |
| **Promoted V16** (`S4-v2`) | **`c8a71e247`** | **`125.13 tok/s`** *(agg)* / `124.72` *(mean)* | `61.73%` | `41,956` | **`+13.88%`** *(agg)* |

Despite lower DSpark acceptance (`61.73%` vs `63.00%`) and deeper prompts (`41,956` vs `38,558`), promoted V16's DSpark greedy fast path (`PR-14`, `-20.7%` draft latency) still delivered a higher live coding-agent decode rate than V15.

---

## 6. Hermes Plugin Upgrade (`baki-inkling-budget v0.4.0`) & Live Stage B2 Verification

Upgraded [`plugins/baki-inkling-budget/__init__.py`](../plugins/baki-inkling-budget/__init__.py) and [`plugins/baki-inkling-budget/plugin.yaml`](../plugins/baki-inkling-budget/plugin.yaml) from `0.3.0` to **`0.4.0`** (synced byte-identical to `~/.hermes/plugins/baki-inkling-budget/`):

1. **Shell/Terminal In-Place File-Edit Detection (`_shell_command_edits_repo_file`):**
   - Inspects assistant tool calls to shell/terminal tools (`terminal`, `run_shell`, `bash`, `exec`, `run_command`, `execute_code`, `shell`) and marks `has_edited = True` when clear in-place file-edit operations occur (`sed -i`, `perl -pi`, `git apply`, `patch -p`, `tee <path>`, Python `open(..., 'w')` / `.write_text(`, non-`/tmp/` `>` / `>>` redirection), while guarding against false positives on read-only commands (`pytest`, `git status`, `git diff`, `grep`, `cat`) and `/tmp/` scratch writes (`/tmp/repro.py`, `>/dev/null`).
   - Preserves **100% deterministic cross-step and cross-turn KV prefix invariance** (`out_{t+1}[:len(out_t)] == out_t`), preventing ShortConv KV-cache rollbacks on Inkling-2.
2. **Opt-In Adaptive Coding Effort Escalation (`auto_escalate_coding_effort: false` default, `auto_escalate_after_step: 20`):**
   - Disabled (`false`) by default so live Hermes behavior stays conservative and predictable.
   - When explicitly enabled by a user on a `minimal`/`low` coding session, automatically elevates `reasoning_effort` (`minimal -> high`, enforcing `high_tool_budget_tokens=2048` and `temp=0.6` anti-collapse guard) once a single user turn reaches `>= auto_escalate_after_step` tool calls without finishing.

### Adoption Gate Evidence (`v0.4.0` on Promoted V16 `daily96k`)

- **Unit Tests (`scripts/test_baki_inkling_budget.py`):** **`12 / 12` PASS** — verifying shell-edit true positives (`sed -i`, `python -c write_text`, `tee`, non-`/tmp/` `>`), false-positive guards (`pytest`, `git diff`, `/tmp/repro.py`, `2>/dev/null`), strict cross-step & cross-turn KV prefix invariance, opt-in `auto_escalate_coding_effort` (off by default; activates at step `>= 20` when enabled), and backward compatibility.
- **Hermes Manifest & Schema Validation:** Passed `hermes_cli.plugins_manifest.parse_manifest_file` + `validate_config_schema` (`version=0.4.0`, `manifest_version=2`, **`0` warnings**).
- **Stage B2 Live Hermes Smoke (`run_stageB2_hermes_smoke.py` on Promoted V16 `c8a71e247`):**

| Stage B2 Scenario | Pass | Tool Calls | Empty Replies | Prefix-Cache Hit (`cache_n`) | Decode Throughput (`tg`) | Min Free VRAM |
|---|---:|---:|---:|---:|---:|---:|
| **S1: `minimal` Multi-Turn Debug (`3` turns)** | **PASS** | `11` | `0` | **`89.24%`** (`17,960 / 20,126`) | `112.1–177.7 tok/s` | `1,973.46 MiB` |
| **S2: `high` No-Tool Greedy Guard (`temp 0→0.6`)** | **PASS** | `0` | `0` | — | `114.92 tok/s` | `1,973.43 MiB` |
| **S3: `high` + Tools Greedy Guard (`2` turns)** | **PASS** | `7` | `0` | **`80.67%`** (`8,090 / 10,029`) | `113.5–167.4 tok/s` | **`1,961.21 MiB`** |
| **Overall Stage B2 Verdict** | **`3 / 3` (`overall_pass=True`)** | `18` | **`0`** | **`>= 80%` PASS** | — | **`1,961.21 MiB` (`>= 1,900` PASS)** |
