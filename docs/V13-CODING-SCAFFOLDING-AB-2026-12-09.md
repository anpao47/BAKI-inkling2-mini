# Track 1 — Hermes Coding Scaffolding & Step-Horizon A/B on Promoted V13 (`SWE-bench Verified`, `n=50` Paired) — 2026-12-09

**Evaluated Runtime:** Promoted Immutable **V13** (`v13_rebased_gqa_fattn_mmq0spill_gfx1201`, commit `0cedc1bbe`, Build `218`, `daily96k`, `K=q8_0/V=q4_0`, DSpark `n_max=4`)  
**Hardware:** BAKI — `AMD Radeon RX 9070` (`gfx1201`, RDNA 4, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`)  
**Model & Middleware:** `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`3.50 bpw`, `26.07 B` MoE) via real Hermes `hermes_cli.middleware.apply_llm_request_middleware` + `baki-inkling-budget`  
**Reliability & Safety:** `BakiGpuGuard(card1, pause>=89 °C junction / >=92 °C mem, abort>=98 °C)` active throughout all `124` runs (`3,788` tool calls); **`0` HTTP 500s**, **`0` JSON tool-argument parse errors**, **`0` thermal pauses**, peak junction **`<= 82.0 °C`**, min free VRAM **`>= 1,931.51 MiB`**, `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, clean idle recovery to `57.14 MiB` (`port_8091=CLOSED`, live Hermes `:9119` untouched).

---

## 1. Executive Summary & Hermes Adoption Gate Verdict

In [`docs/V13-CODING-AGENT-EVAL-REPORT-2026-12-08.md`](V13-CODING-AGENT-EVAL-REPORT-2026-12-08.md) (Stage G2), promoted V13 resolved `15/50` (`30.0%`) in Pass 1 (`minimal 0.1`, 28-step cap) and `18/50` (`36.0%`) two-tier (`+3` via Pass 2 `high`), but **`25/35` (`71%`) of all Pass-1 misses were `empty_patch`** (`23/25` hit the exact 28-step ceiling while still reading files, despite **`60.0%`** precision whenever a patch was emitted).

This clean 3-arm paired ablation on the exact same `50` gold-verified `SWE-bench Verified` tasks proves that **step-budget visibility + an early edit nudge** (without changing model weights, VRAM, or `minimal` effort) nearly **doubles** `SWE-bench Verified` resolution and cuts GPU energy per solve by **`43.8%`**:

- **Arm S1 (`max_steps=28`, `minimal 0.1`, `[Step k/28 | remaining: R]` footer + step-16 edit nudge + `list_dir`):**
  - **Resolved:** **`28 / 50` (`56.0%`)** — **`+26.0 pp`** over Stage G2 Pass 1 (`15/50 = 30.0%`) at the **exact same 28-step ceiling and `minimal` effort** (`+14 gained / -1 lost`, two-sided exact McNemar **`p = 0.000977`**)!
  - **`empty_patch`:** Dropped **`-68%`** (`25 -> 8`), converting `18/25` (`72.0%`) of Stage G2's empty-patch bucket into real patches and **solving `12/25` (`48.0%`)** of them!
  - **Non-empty patch precision:** **`28 / 42` (`66.7%`)** (up from `60.0%`).
  - **Energy ROI:** Dropped **`-43.8%`** from **`48.90 kJ/solve`** to **`27.47 kJ/solve`** (`65.2 min` total wall time, `103.43 tok/s`).
- **Arm S2 (`max_steps=55`, `minimal 0.1`, identical scaffolding/tools, nudge at step 30):**
  - **Resolved:** **`26 / 50` (`52.0%`)** — **`+22.0 pp`** over Stage G2 Pass 1 (`+11 gained / 0 lost`, exact McNemar **`p = 0.000977`**), `empty_patch` dropped **`-84%`** (`25 -> 4`), `django/django` reached **`11/16` (`68.8%`)**, prefix-cache hit ratio **`96.11%`**.
  - **Key Causal Finding (`S1` vs `S2`):** Raising `max_steps` from `28 -> 55` with a later step-30 nudge did **not** beat `S1` (`26/50` vs `28/50`, McNemar `p = 0.6875`) and nearly doubled energy per solve (`50.84` vs `27.47 kJ/solve`) because the extra slack induced Parkinson's-law over-exploration (`mean_first_edit_step` slipped from `15.81 -> 23.61`). **Budget urgency + an early edit nudge is the true causal lever.**
- **Arm S3 (Targeted `high 0.9` Escalation on `24` S2-Unresolved Issues, `max_steps=55`):**
  - Recovered **`+3 / 24`** (`django__django-15127`, `sphinx-doc__sphinx-10449`, `sympy__sympy-22456`), lifting **S2 + S3 combined to `29 / 50` (`58.0%`)** — **`+22.0 pp`** over Stage G2 Combined (`18/50 = 36.0%`, `+12 gained / -1 lost`, exact McNemar **`p = 0.003418`**), with **`12/16` (`75.0%`) on `django/django`** and **`15/18` (`83.3%`) on `<15 min fix`**, though at steep marginal energy (`454.36 kJ` per incremental S3 solve).
- **Hermes Adoption Decision Gate — PASSED (Adopted as Opt-In Coding Mode in `baki-inkling-budget` `v0.2.0`):**
  - Resolution lift: **`+26.0 pp`** (`>= +10 pp` required) — **PASS**.
  - `empty_patch` reduction: **`-68%` (`25 -> 8`)** in S1 and **`-84%` (`25 -> 4`)** in S2 (`<= 12` required) — **PASS**.
  - Isolated Stage B2 Hermes live smoke (`run_stageB2_hermes_smoke.py`): **`3/3` PASS**, `0` empty replies, **`1,966.96 MiB`** min free VRAM (`>= 1,900 MiB`) — **PASS**.
  - Added opt-in `coding_step_nudge_enabled` (`default: false`), `coding_step_budget` (`default: 28`), and `coding_step_nudge_after` (`default: 16`) to [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) (`v0.2.0`), appending only to the latest tool message so KV prefix caching stays `100%` intact and default non-coding chats remain zero-change.

---

## 2. Full Paired Comparison (`Stage G2` vs `S1` vs `S2` vs `S3`, Exact Same 50 Tasks)

| Metric | Stage G2 Pass 1 (`minimal`, `28` steps, no nudge) | Stage G2 Combined (`minimal -> high`, `28/30`) | **Arm S1 (`minimal`, `28` steps, nudge@16)** | **Arm S2 (`minimal`, `55` steps, nudge@30)** | **Arm S3 (`high`, `55` steps, `n=24` unres.)** | **S2 + S3 Combined (`55` steps)** |
|---|---:|---:|---:|---:|---:|---:|
| **Official Resolved (`F2P + P2P 100%`)** | `15 / 50` (`30.0%`) | `18 / 50` (`36.0%`) | **`28 / 50` (`56.0%`)** | **`26 / 50` (`52.0%`)** | `+3 / 24` (`12.5%`) | **`29 / 50` (`58.0%`)** |
| **Paired Delta vs Stage G2 (`+gained / -lost`)** | baseline | baseline | **`+26.0 pp` (`+14 / -1`)** | **`+22.0 pp` (`+11 / -0`)** | — | **`+22.0 pp` (`+12 / -1`)** |
| **Exact Two-Sided McNemar `p`** | — | — | **`0.000977`** | **`0.000977`** | — | **`0.003418`** |
| **`empty_patch` Count (`%` vs G2 `25`)** | `25` | `25` *(in P2)* | **`8` (`-68%`)** | **`4` (`-84%`)** | `10` *(of 24)* | — |
| **Non-Empty Patch Precision** | `15 / 25` (`60.0%`) | `18 / 32` (`56.3%`) | **`28 / 42` (`66.7%`)** | `26 / 46` (`56.5%`) | `3 / 14` (`21.4%`) | — |
| **Hit Step Cap (`steps == max_steps`)** | `30 / 50` | `32 / 35` *(P2)* | `25 / 50` | `11 / 50` | `14 / 24` | — |
| **Mean Steps / First Edit Step** | `22.62` / — | — | **`21.70` / `15.81`** | `32.00` / `23.61` | `46.33` / `27.53` | — |
| **Peak Prompt Tokens (of `96K`)** | `26,642` | `31,437` | `23,626` | `32,279` | `54,930` | `54,930` |
| **Mean Wall Time / Total Wall Time** | `75.0 s` / `62.5 m` | `133.7 m` total | **`78.2 s` / `65.2 m`** | `135.8 s` / `113.1 m` | `291.0 s` / `116.4 m` | `229.5 m` total |
| **Prefix-Cache Hit Ratio (`cache_n`)** | `93.64%` | `93.6–94.6%` | `93.50%` | **`96.11%`** | **`97.05%`** | `96.1–97.1%` |
| **Mean Decode Throughput (`tg`)** | `104.73 tok/s` | `104.7–110.5 tok/s` | `103.43 tok/s` | `104.11 tok/s` | **`109.88 tok/s`** | `104.1–109.9 tok/s` |
| **DSpark Acceptance Rate** | `56.03%` | `56.0–61.8%` | `54.42%` | `55.81%` | **`62.74%`** | `55.8–62.7%` |
| **Total GPU Energy / Energy per Issue** | `733.5 kJ` / `14.67 kJ` | `1,566.8 kJ` / `31.34 kJ` | **`769.1 kJ` / `15.38 kJ`** | `1,322.0 kJ` / `26.44 kJ` | `1,363.1 kJ` / `56.79 kJ` | `2,685.0 kJ` / `53.70 kJ` |
| **GPU Energy per Resolved Issue** | `48.90 kJ / solve` | `87.05 kJ / solve` | **`27.47 kJ / solve`** | `50.84 kJ / solve` | `454.36 kJ / inc. solve` | `92.59 kJ / solve` |
| **Min Free VRAM / Peak Junction** | `1,931.7 MiB` / `79 °C` | `1,927.2 MiB` / `83 °C` | **`1,931.6 MiB` / `78 °C`** | **`1,931.5 MiB` / `80 °C`** | **`1,934.1 MiB` / `82 °C`** | `>= 1,931.5 MiB` / `<= 82 °C` |
| **`HTTP 500` / JSON Errors / Thermal Pauses** | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`0 / 0 / 0`** |

---

## 3. Repository, Difficulty & `empty_patch` Conversion Breakdown

### By Repository & Official Difficulty

| Slice | `n` | Stage G2 Pass 1 | Stage G2 Combined | **Arm S1 (`28` steps, `minimal`)** | **Arm S2 (`55` steps, `minimal`)** | **S2 + S3 Combined (`55` steps)** |
|---|---:|---:|---:|---:|---:|---:|
| **`django/django`** | `16` | `8/16` (`50.0%`) | `10/16` (`62.5%`) | `10/16` (`62.5%`, `0` empty) | `11/16` (`68.8%`, `0` empty) | **`12/16` (`75.0%`)** |
| **`sympy/sympy`** | `28` | `6/28` (`21.4%`) | `7/28` (`25.0%`) | **`14/28` (`50.0%`, `7` empty)** | `12/28` (`42.9%`, `4` empty) | `13/28` (`46.4%`) |
| **`sphinx-doc/sphinx`** | `4` | `1/4` (`25.0%`) | `1/4` (`25.0%`) | **`3/4` (`75.0%`, `0` empty)** | `2/4` (`50.0%`, `0` empty) | **`3/4` (`75.0%`)** |
| **`pallets/flask`** | `1` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | **`1/1` (`100.0%`)** | **`1/1` (`100.0%`)** | **`1/1` (`100.0%`)** |
| **`pylint-dev/pylint`** | `1` | `0/1` (`0.0%`) | `0/1` (`0.0%`) | `0/1` (`0.0%`, `1` empty) | `0/1` (`0.0%`, `0` empty) | `0/1` (`0.0%`) |
| **Difficulty: `<15 min fix`** | `18` | `8/18` (`44.4%`) | `10/18` (`55.6%`) | `13/18` (`72.2%`, `0` empty) | `13/18` (`72.2%`, `1` empty) | **`15/18` (`83.3%`)** |
| **Difficulty: `15 min - 1 hour`** | `29` | `6/29` (`20.7%`) | `7/29` (`24.1%`) | **`14/29` (`48.3%`, `8` empty)** | `12/29` (`41.4%`, `3` empty) | `13/29` (`44.8%`) |
| **Difficulty: `1-4 hours`** | `3` | `1/3` (`33.3%`) | `1/3` (`33.3%`) | `1/3` (`33.3%`, `0` empty) | `1/3` (`33.3%`, `0` empty) | `1/3` (`33.3%`) |

### Conversion of Stage G2's `25` Pass-1 `empty_patch` Tasks
- **Arm S1 (`28`-step nudge@16):** Converted **`18 / 25` (`72.0%`)** into non-empty patches and **officially resolved `12 / 25` (`48.0%`)** (`django-{15572, 15930, 16901}`, `sphinx-{10449, 11445}`, `sympy-{15345, 21379, 22456, 22714, 22914, 23950, 24443}`).
- **Arm S2 (`55`-step nudge@30):** Converted **`21 / 25` (`84.0%`)** into non-empty patches and officially resolved **`9 / 25` (`36.0%`)** (including `sympy__sympy-23262` at step 36, which S1 timed out on).
- **S2 + S3 Combined:** Officially resolved **`11 / 25` (`44.0%`)** of Stage G2's empty-patch bucket.
- **Tool Usage Insight:** Across S1 (`1,061` tool calls) and S2 (`1,572` tool calls), `list_dir` was used sparingly (`8–9` calls total) while Inkling 2 Mini relied primarily on `run_shell` (`653`/`1,050`), `search_code` (`213`/`262`), and `read_file` (`171`/`230`) — confirming that **explicit step-budget awareness + the early edit nudge** (not `list_dir`) drove almost the entire `+26 pp` jump.

---

## 4. Hermes Middleware Adoption & Live Stage B2 Verification

Following the Track 1 decision gate, [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) was upgraded from `0.1.0` to **`0.2.0`** (and synced to `~/.hermes/plugins/baki-inkling-budget/`):
- Adds three **opt-in** schema keys (`coding_step_nudge_enabled: false`, `coding_step_budget: 28`, `coding_step_nudge_after: 16`) so non-coding daily chats remain 100% unchanged by default.
- When enabled in coding sessions, appends `[Step k/N | remaining: R]` (plus the one-line edit nudge once `k >= 16` and no edit/write tool has run) **only** to the final `role="tool"` message — keeping earlier turns immutable so `llama-server` KV prefix-cache hit ratios (`93.5%–97.1%`) remain untouched.
- **Unit tests:** Verified off-mode no-op, step-16 footer + edit nudge, prefix immutability, and automatic nudge suppression once an edit tool executes (`UNIT_TESTS_PASSED`).
- **Live Isolated Stage B2 Smoke (`run_stageB2_hermes_smoke.py` on promoted V13 `daily96k`):**
  - **`3 / 3` PASS** (`overall_pass=True`): `S1` minimal multi-turn (`11` tools, `89.4%` cache hit, `0` empty, `1,967.20 MiB` free VRAM), `S2` high non-tool greedy→0.6 (`temp=0.6`, `max_tok=5632`, `budget=4096`, `fr=stop`, `1,967.16 MiB`), `S3` high tool-attached greedy→0.6 (`7` tools, `81.1%` cache hit, `0` empty, `1,966.96 MiB`).
  - Clean shutdown verified: `port_8091=CLOSED`, `vram_used_mib=57.14 MiB`, `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`.
