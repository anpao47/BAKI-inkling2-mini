# Track B — `SWE-bench Verified 60%+` & Hermes Auto-Coding Scaffolding (`v0.3.0`) on Promoted V15 (`n=50` Paired) — 2026-12-09

**Evaluated Runtime:** Promoted Immutable **V15** (`cand17_v15_dspark_topk_fixup_argmax_gfx1201`, commit `1f49a4e6e21a4030d8699fd189ab62befca48dd8`, Build `223`, `daily96k`, `K=q8_0/V=q4_0`, DSpark `n_max=4`) — see [`V15-PROMOTION-2026-12-09.md`](V15-PROMOTION-2026-12-09.md)  
**Hardware:** BAKI — `AMD Radeon RX 9070` (`gfx1201`, RDNA 4, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`)  
**Model & Middleware:** `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`3.50 bpw`, `26.07 B` MoE) via real Hermes `hermes_cli.middleware.apply_llm_request_middleware` + `baki-inkling-budget`  
**Reliability & Safety:** `BakiGpuGuard(card1, pause>=89 °C junction / >=92 °C mem, abort>=98 °C)` active across all `69` runs (`1,997` tool calls); **`0` HTTP 500s**, **`0` JSON tool-argument parse errors**, **`0` thermal pauses**, **`0` test-patch conflicts**, peak junction **`82.0 °C`**, min free VRAM **`1,930.54 MiB`**, `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, clean idle recovery to `57.14 MiB` (`port_8091=CLOSED`, live Hermes `:9119` untouched).

---

## 1. Executive Summary & Hermes Adoption Gate Verdict

In Track 1 ([`V13-CODING-SCAFFOLDING-AB-2026-12-09.md`](V13-CODING-SCAFFOLDING-AB-2026-12-09.md)), Arm S1 lifted `SWE-bench Verified` pass-1 `minimal (0.1)` from `15/50` (`30.0%`, Stage G2) to `28/50` (`56.0%`), but an error taxonomy of S1's `22` misses revealed four clean, fixable causes: `8` `tests_failed` capped right after their first edit at step `25–28`, `8` `empty_patch` capped at step `28`, `5` `tests_failed` early stops, and `1` `test_patch_apply_failed` (`sympy__sympy-15349`).

Running Track B on promoted **V15 `daily96k`** (`scripts/run_track2_swebench60.py`) cleanly cleared **`60%+` single-pass `minimal`** and pushed **two-tier `SWE-bench Verified` to `72.0%` (`36/50`)** on a single `16 GiB` RX 9070 running a `3.50 bpw` `IQ3_S` quant — while cutting two-tier GPU energy per solve **`-43.5%`** vs Track 1 (`92.59 -> 52.36 kJ/solve`) and demonstrating **`+10.94%..+12.61%` live coding-agent decode speedup** from V13 to V15:

- **Arm S1-v2 (`minimal 0.1`, `max_steps=40`, early edit nudge@16 + urgent nudge@26 + post-edit verify nudge + clean-test-tree guard, all `50` tasks):**
  - **Resolved:** **`31 / 50` (`62.0%`)** — **`+32.0 pp`** over Stage G2 Pass 1 (`15/50 = 30.0%`, `+17 gained / -1 lost`, two-sided exact McNemar **`p = 0.000145`**) and **`+6.0 pp`** over Track 1 Arm S1 (`28/50 = 56.0%`, **`+3 gained / 0 lost`** — **`28/28` S1 solves retained**!).
  - **`empty_patch`:** Slashed **`-92.0%`** vs Stage G2 (`25 -> 2`, down from `8` in S1 and `4` in S2)!
  - **`test_patch` conflicts:** **`0`** (eliminated `sympy__sympy-15349` collision via clean-test-tree guard).
  - **Throughput & Energy:** **`114.75 tok/s`** mean decode (**`+10.94%`** vs S1 on V13 `103.43 tok/s`), `94.94%` prefix-cache hit, **`32.16 kJ/solve`** (`997.05 kJ` / `83.5 min` total), **`1,930.54 MiB`** min free VRAM.
- **Arm S4 (Targeted `high 0.9` Escalation on ONLY the `19` S1-v2 Unresolved Issues, `max_steps=40`):**
  - **Recovered:** **`+5 / 19` (`+10.0 pp`)** — `django__django-14376`, `django__django-15503`, `django__django-16877`, `pylint-dev__pylint-6386`, `sympy__sympy-15599`.
  - **Throughput & Energy:** **`123.74 tok/s`** mean decode (**`+12.61%`** vs S3 on V13 `109.88 tok/s`), `96.05%` prefix-cache hit, `63.00%` DSpark acceptance, `177.57 kJ` per incremental solve (**`2.56×` more energy-efficient** than S3's `454.36 kJ` on `max_steps=55`), **`1,931.54 MiB`** min free VRAM.
- **Combined Two-Tier `S1-v2 + S4`:**
  - **Resolved:** **`36 / 50` (`72.0%`)** on `SWE-bench Verified`!
  - **`+36.0 pp`** vs Stage G2 Combined (`18/50 = 36.0%`, **`+18 gained / 0 lost`**, exact McNemar **`p = 0.000008`**).
  - **`+16.0 pp`** vs Track 1 Arm S1 (`28/50 = 56.0%`, **`+8 gained / 0 lost`**, exact McNemar **`p = 0.007812`**).
  - **`+14.0 pp`** vs Track 1 S2+S3 (`29/50 = 58.0%`, **`+7 gained / 0 lost`**, exact McNemar **`p = 0.015625`**).
  - **Slice Highlights:** **`15/16` (`93.8%`) on `django/django`**, **`16/18` (`88.9%`) on `<15 min fix`**, **`18/29` (`62.1%`) on `15 min - 1 hour`**, **`2/3` (`66.7%`) on `1-4 hours`**, **`1/1` (`100%`) on `pallets/flask` & `pylint-dev/pylint`**.
  - **Combined Energy ROI:** **`52.36 kJ/solve`** (`1,884.93 kJ` total) — **`-43.5%` less GPU energy per solve** than Track 1 S2+S3 (`92.59 kJ/solve`) while solving `+7` more issues.
- **Hermes Plugin Upgrade (`baki-inkling-budget v0.3.0`) & Adoption Gate — PASSED:**
  - Because `S1-v2` strictly beat `S1` (`31/50 > 28/50`, `0` regressions), upgraded [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) (and synced `~/.hermes/plugins/baki-inkling-budget/`) to **`v0.3.0`** with `coding_step_nudge_mode: "auto"` default (activating **only** when coding/edit tools are attached), backward-compatible legacy `coding_step_nudge_enabled`, and S1-v2 two-stage defaults (`40 / 16 / 26`).
  - **Critical Live-Smoke Engineering Catch Fixed:** The first Stage B2 run with `auto` enabled caught a hybrid-recurrent KV-cache rollback bug (`cache_hit` dipped `89.4% -> 67.8%` in S1 and `81.1% -> 53.6%` in S3, `min_vram_free` dipped to `1,883.22 MiB`) caused by appending an ephemeral footer only to `messages[-1]` (so prior tool messages lost their footer on the next call, forcing `llama-server` to roll back Inkling-2's ShortConv checkpoint). Rewriting `_apply_coding_step_nudge` to **deterministically replay footers across completed tool steps per user turn** guaranteed byte-exact cross-step and cross-turn prefix extension (`out_{t+1}[:len(out_t)] == out_t`), immediately restoring Stage B2 to **`3/3` PASS (`overall_pass=True`)**, **`87.8%` / `81.0%` cache hit**, `0` empty replies, and **`1,973.09 MiB`** min free VRAM (`>= 1,900 MiB`).

---

## 2. Full Paired Comparison & Exact McNemar Tests (`n=50` Identical Tasks)

| Metric | Stage G2 Pass 1 *(V13, min, 28, no nudge)* | Stage G2 Combined *(V13, min→high)* | Track 1 Arm S1 *(V13, min, 28, @16)* | Track 1 S2+S3 *(V13, 55, @30)* | **Track B Arm S1-v2 *(V15, min, 40, @16/@26)*** | **Track B Arm S4 *(V15, high, 40, n=19)*** | **Track B S1-v2 + S4 Combined *(V15, 40)*** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Official Resolved (`F2P+P2P 100%`)** | `15 / 50` (`30.0%`) | `18 / 50` (`36.0%`) | `28 / 50` (`56.0%`) | `29 / 50` (`58.0%`) | **`31 / 50` (`62.0%`)** | `+5 / 19` (`26.3%`) | **`36 / 50` (`72.0%`)** |
| **vs Stage G2 (`+gained / -lost`, McNemar `p`)** | baseline | baseline | `+26.0 pp` (`+14/-1`, `0.000977`) | `+22.0 pp` (`+12/-1`, `0.003418`) | **`+32.0 pp` (`+17/-1`, `0.000145`)** | — | **`+36.0 pp` (`+18/-0`, `0.000008`)** |
| **vs Arm S1 (`+gained / -lost`, McNemar `p`)** | — | — | baseline | `+2.0 pp` | **`+6.0 pp` (`+3/-0`, `0.250000`)** | — | **`+16.0 pp` (`+8/-0`, `0.007812`)** |
| **vs S2+S3 (`+gained / -lost`, McNemar `p`)** | — | — | — | baseline | `+4.0 pp` | — | **`+14.0 pp` (`+7/-0`, `0.015625`)** |
| **`empty_patch` Count (`%` vs G2 `25`)** | `25` | `25` *(P2)* | `8` (`-68%`) | `4` *(S2)* / `10` *(S3)* | **`2` (`-92%`)** | `5` *(of 19)* | — |
| **Non-Empty Patch Precision** | `15/25` (`60.0%`) | `18/32` (`56.3%`) | `28/42` (`66.7%`) | `26/46` *(S2)* | **`31/48` (`64.6%`)** | `5/14` (`35.7%`) | — |
| **`test_patch` Apply Conflicts** | `0` | `0` | `1` | `2` | **`0`** | **`0`** | **`0`** |
| **Hit Step Cap (`steps == max_steps`)** | `30 / 50` | `32 / 35` *(P2)* | `25 / 50` | `11 / 50` *(S2)* | **`14 / 50`** | `12 / 19` | — |
| **Mean Steps / First Edit Step** | `22.62` / — | — | `21.70` / `15.81` | `32.00` / `23.61` *(S2)* | **`26.04` / `18.02`** | `36.42` / `23.60` | — |
| **Peak Prompt Tokens (of `96K`)** | `26,642` | `31,437` | `23,626` | `54,930` | `29,381` | `38,558` | `38,558` |
| **Total Wall Time** | `62.5 m` | `133.7 m` | `65.2 m` | `229.5 m` | **`83.5 m`** | `73.7 m` | **`157.2 m`** |
| **Prefix-Cache Hit Ratio (`cache_n`)** | `93.64%` | `93.6–94.6%` | `93.50%` | `96.1–97.1%` | **`94.94%`** | **`96.05%`** | `94.9–96.1%` |
| **Mean Decode Throughput (`tg`)** | `104.73 tok/s` | `104.7–110.5` | `103.43 tok/s` | `104.1–109.9` | **`114.75 tok/s`** | **`123.74 tok/s`** | **`114.8–123.7 tok/s`** |
| **DSpark Acceptance Rate** | `56.03%` | `56.0–61.8%` | `54.42%` | `55.8–62.7%` | `55.05%` | **`63.00%`** | `55.1–63.0%` |
| **Total GPU Energy (`kJ`)** | `733.5 kJ` | `1,566.8 kJ` | `769.1 kJ` | `2,685.0 kJ` | `997.1 kJ` | `887.9 kJ` | **`1,884.9 kJ`** |
| **GPU Energy per Resolved Issue** | `48.90 kJ` | `87.05 kJ` | `27.47 kJ` | `92.59 kJ` | **`32.16 kJ / solve`** | `177.57 kJ / inc.` | **`52.36 kJ / solve`** |
| **Min Free VRAM / Peak Junction** | `1,931.7 MiB` / `79 °C` | `1,927.2` / `83 °C` | `1,931.6` / `78 °C` | `>=1,931.5` / `82 °C` | **`1,930.5 MiB` / `82 °C`** | **`1,931.5 MiB` / `82 °C`** | **`>= 1,930.5 MiB` / `82 °C`** |
| **`HTTP 500` / JSON / Thermal Pauses** | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`0 / 0 / 0`** |

Sanitized summary artifact: [`v15_release/v15_track2_swebench60_summary.json`](../v15_release/v15_track2_swebench60_summary.json).

---

## 3. Arm S1 Failure-Bucket Conversion Table (`22` S1 Misses → `8` Converted, `0` Regressions)

| Arm S1 Outcome Bucket | S1 Count | Resolved by `S1-v2` | Resolved by `S1-v2 + S4` | Exact Converted Issue IDs |
|---|---:|---:|---:|---|
| **`resolved` (Retention Check)** | `28` | **`28 / 28` (`100%`)** | **`28 / 28` (`100%`)** | `0` regressions (100% of S1 solves preserved) |
| **1. `tests_failed_early` (Stopped early)** | `5` | `2 / 5` (`40.0%`) | **`3 / 5` (`60.0%`)** | `S1-v2`: `django__django-15127`, `django__django-15851`; `S4`: `django__django-14376` |
| **2. `tests_failed_capped` (Hit 28-step cap)** | `8` | `0 / 8` (`0.0%`) | **`3 / 8` (`37.5%`)** | `S4`: `django__django-15503`, `django__django-16877`, `sympy__sympy-15599` |
| **3. `empty_patch_capped` (Hit 28-step cap)** | `8` | `1 / 8` (`12.5%`) | **`2 / 8` (`25.0%`)** | `S1-v2`: `sympy__sympy-23262`; `S4`: `pylint-dev__pylint-6386` |
| **4. `test_patch_apply_failed`** | `1` | `0 / 1` *(conflict fixed)* | `0 / 1` *(conflict fixed)* | `sympy__sympy-15349` cleanly kept test tree untouched (`test_patch_conflicts = 0`) |
| **Total (`n=50`)** | **`28` pass / `22` miss** | **`31 / 50` (`+3/-0`)** | **`36 / 50` (`+8/-0`)** | **8 net new solves, 0 lost** |

**Key Causal Takeaways:**
1. **Post-edit verify nudge + 40-step runway + urgent@26** converted `2/5` early-stop misses (`django-15127`, `django-15851`) and `1/8` empty-patch misses (`sympy-23262`) at `minimal` effort while collapsing `empty_patch` from `8 -> 2` (`81` urgent nudges fired across S1-v2) and maintaining **`100%` (`28/28`) retention** of S1's solves.
2. **Targeted `high 0.9` escalation (`S4`) at `max_steps=40`** delivered a **`26.3%` (`5/19`) hit rate** on the remaining hard tasks — **more than double** S3's `12.5%` (`3/24`) hit rate at `55` steps — and cut incremental energy per solve by **`60.9%`** (`454.36 -> 177.57 kJ/inc. solve`), proving that coupling `high 0.9` with the tighter `40`-step two-stage nudge (`@16/@26`) prevents Parkinson's-law exploration drift.

---

## 4. Repository & Official Difficulty Breakdown

| Slice | `n` | Stage G2 Pass 1 | Stage G2 Combined | Track 1 Arm S1 | Track 1 S2+S3 | **Track B Arm S1-v2 (`minimal 40`)** | **Track B S1-v2 + S4 (`two-tier 40`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`django/django`** | `16` | `8/16` (`50.0%`) | `10/16` (`62.5%`) | `10/16` (`62.5%`) | `12/16` (`75.0%`) | **`12/16` (`75.0%`, `1` empty)** | **`15/16` (`93.8%`)** |
| **`sympy/sympy`** | `28` | `6/28` (`21.4%`) | `7/28` (`25.0%`) | `14/28` (`50.0%`) | `13/28` (`46.4%`) | **`15/28` (`53.6%`, `1` empty)** | **`16/28` (`57.1%`)** |
| **`sphinx-doc/sphinx`** | `4` | `1/4` (`25.0%`) | `1/4` (`25.0%`) | `3/4` (`75.0%`) | `3/4` (`75.0%`) | **`3/4` (`75.0%`, `0` empty)** | **`3/4` (`75.0%`)** |
| **`pallets/flask`** | `1` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `1/1` (`100.0%`) | `1/1` (`100.0%`) | **`1/1` (`100.0%`, `0` empty)** | **`1/1` (`100.0%`)** |
| **`pylint-dev/pylint`** | `1` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`, `0` empty) | **`1/1` (`100.0%`)** |
| **Difficulty: `<15 min fix`** | `18` | `8/18` (`44.4%`) | `10/18` (`55.6%`) | `13/18` (`72.2%`) | `15/18` (`83.3%`) | **`15/18` (`83.3%`, `0` empty)** | **`16/18` (`88.9%`)** |
| **Difficulty: `15 min - 1 hour`** | `29` | `6/29` (`20.7%`) | `7/29` (`24.1%`) | `14/29` (`48.3%`) | `13/29` (`44.8%`) | **`15/29` (`51.7%`, `1` empty)** | **`18/29` (`62.1%`)** |
| **Difficulty: `1-4 hours`** | `3` | `1/3` (`33.3%`) | `1/3` (`33.3%`) | `1/3` (`33.3%`) | `1/3` (`33.3%`) | `1/3` (`33.3%`, `1` empty) | **`2/3` (`66.7%`)** |

---

## 5. End-to-End Runtime Speedup: Immutable V13 vs Promoted V15 on Live Coding-Agent Workloads

Because Track 1 ran on promoted **V13** (`0cedc1bbe`) and Track B ran the identical 50-task `SWE-bench Verified` workload on promoted **V15** (`1f49a4e6e` — stacking V14's `14a-v4` packed-16 WMMA FA + `14b` `small_k` MMVQ plus V15's `15b` block-radix `top_k` + `15c-1` batched FA stream-K fixup + `15d-1` multi-block `argmax`), this provides a real-world end-to-end coding-agent speed & energy comparison on BAKI `RX 9070`:

| Coding-Agent Workload Tier | V13 (`0cedc1bbe`) | **Promoted V15 (`1f49a4e6e`)** | V13 → V15 Delta |
|---|---:|---:|---:|
| **Pass-1 `minimal (0.1)` Mean Decode (`tg`)** | `103.43 tok/s` *(S1)* / `104.11` *(S2)* | **`114.75 tok/s`** *(S1-v2)* | **`+10.94%`** *(vs S1)* / **`+10.22%`** *(vs S2)* |
| **Escalated `high (0.9)` Mean Decode (`tg`)** | `109.88 tok/s` *(S3)* | **`123.74 tok/s`** *(S4)* | **`+12.61%`** *(vs S3)* |
| **Two-Tier Resolved (`n=50`)** | `29 / 50` (`58.0%`, S2+S3) | **`36 / 50` (`72.0%`, S1-v2+S4)** | **`+14.0 pp`** (`+7` solves, `0` lost) |
| **Two-Tier Total Wall Time** | `229.5 min` | **`157.2 min`** | **`-31.5%` wall time** |
| **Two-Tier GPU Energy per Solve** | `92.59 kJ / solve` | **`52.36 kJ / solve`** | **`-43.5%` energy per solve** |

---

## 6. Hermes Middleware Upgrade (`baki-inkling-budget v0.3.0`) & Live Stage B2 Verification

Upgraded [`plugins/baki-inkling-budget/__init__.py`](../plugins/baki-inkling-budget/__init__.py) and [`plugins/baki-inkling-budget/plugin.yaml`](../plugins/baki-inkling-budget/plugin.yaml) from `0.2.0` to **`0.3.0`** (synced byte-identical to `~/.hermes/plugins/baki-inkling-budget/`):

1. **Auto-Coding Detection (`coding_step_nudge_mode: "auto" | "on" | "off"`, default `"auto"`):**
   - Activates step-budget footers & two-stage nudging **only** when `request["tools"]` includes either a direct file-edit/patch tool (`edit_file`, `write_file`, `patch`, `apply_diff`, `str_replace_editor`, etc.) OR a shell/terminal tool (`terminal`, `run_shell`, `bash`, `execute_code`) paired with a file read/search tool (`read_file`, `search_files`, `search_code`, `list_dir`, `grep`).
   - Leaves standard chats, shell-only sessions, and non-coding tool suites (`web_search`, `memory`, `todo_list`, `write_email`, `edit_calendar_event`, `feishu_doc_read`, etc.) `100%` untouched.
   - Preserves backward compatibility with v0.2.0 `coding_step_nudge_enabled` when `coding_step_nudge_mode` is unset.
2. **S1-v2 Validated Two-Stage Thresholds:**
   - Defaults updated to `coding_step_budget: 40`, `coding_step_nudge_after: 16`, `coding_step_urgent_after: 26` (`<= 0` disables urgent escalation).
3. **Deterministic Prefix-Stable Replay (Hybrid-Recurrent KV-Cache Fix Caught by Stage B2):**
   - Appending an ephemeral footer only to `messages[-1]` breaks `out_{t+1}[:len(out_t)] == out_t` whenever the caller holds raw un-footnoted history; on hybrid recurrent models like Inkling-2 Mini (ShortConv + Attention), that mid-turn mismatch forces `llama-server` to roll back its recurrent checkpoint on every step (observed live on Stage B2: `cache_hit` dropped `89.4% -> 67.8%` in S1 and `81.1% -> 53.6%` in S3, pushing re-prefill `prompt_n` past `ubatch=1024` and lowering `min_vram_free` to `1,883.22 MiB`).
   - Rewriting `_apply_coding_step_nudge` to deterministically replay footers across completed `(assistant[tool_calls] -> contiguous tool responses)` steps per user turn (without mutating the caller's list/dicts) makes every consecutive request a **100% byte-exact KV prefix extension**, immediately lifting Stage B2 back to **`87.8%` / `81.0%` cache hit** and **`1,973.09 MiB`** free VRAM.
4. **Verification Results:**
   - **Pure-Python Unit Tests ([`scripts/test_baki_inkling_budget.py`](../scripts/test_baki_inkling_budget.py)):** **`9 / 9` PASS (`0.001 s`)** covering `mode=auto/on/off`, coding vs non-coding tool detection, two-stage `40/16/26` progression & post-edit suppression, multi-turn window reset, cross-step & cross-turn byte-exact KV prefix invariance, idempotency, legacy `coding_step_nudge_enabled` precedence, and core budget/greedy-temperature guards.
   - **Hermes Real Manifest & Schema Validation:** `parse_manifest_file` + `validate_config_schema` passed (`version=0.3.0`, `0` warnings, `HERMES_MANIFEST_VALIDATION_OK`).
   - **Isolated Live Stage B2 Hermes Smoke (`run_stageB2_hermes_smoke.py` on promoted V15 `daily96k`):**
     - **`3 / 3` PASS (`overall_pass=True`)**:
       - `S1` minimal multi-turn (`auto` coding active): `pass=True`, `mw_ok=True`, `11` calls / `9` tools, **`87.8%` prefix-cache hit**, `0` empty replies, **`1,973.33 MiB`** min free VRAM.
       - `S2` high non-tool greedy→`0.6` (`auto` coding inactive): `pass=True`, `mw_ok=True`, `temp=0.6`, `top_p=0.95`, `max_tok=5632`, `budget=4096`, `fr=stop`, `1,973.30 MiB` free VRAM.
       - `S3` high tool-attached greedy→`0.6` (`auto` coding active): `pass=True`, `mw_ok=True`, `8` calls / `7` tools, **`81.0%` prefix-cache hit**, `0` empty replies, **`1,973.09 MiB`** min free VRAM.
     - **Clean Shutdown Verified:** `port_8091=CLOSED`, `port_9119=OPEN` (live Hermes untouched), `vram_used_mib=57.14 MiB`, `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`.
