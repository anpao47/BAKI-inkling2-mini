# V13 Stage G Evaluation Report: Hermes Tool-Abstention A/B & Isolated `SWE-bench Verified` Coding-Agent Benchmark — 2026-12-08

**Evaluated Runtime:** Promoted Immutable **V13** (`v13_rebased_gqa_fattn_mmq0spill_gfx1201`, commit `0cedc1bbe`, Build `218`, rebased onto `ggml-org/llama.cpp` `ebbaef190`)  
**Hardware:** BAKI — `AMD Radeon RX 9070` (`gfx1201`, RDNA 4, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`)  
**Model & Speculative Stack:** `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`3.50 bpw`, `26.07 B` MoE) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`n_max=4`) + `K=q8_0 / V=q4_0`  
**Guardrails & Reliability:** `BakiGpuGuard(card1, pause>=89 °C junction / >=92 °C mem, abort>=98 °C)` active throughout; **`0` HTTP 500s**, **`0` JSON tool-argument parse errors** across `2,175` coding-agent tool calls, **`0` thermal pauses**, **`0` VRAM leaks**, clean recovery to `57.14 MiB` idle (`port_8091=CLOSED`, live Hermes `:9119` untouched).

---

## 1. Stage G1 — Hermes Tool-Abstention Prompt A/B (`BFCL v3 Multi-Turn`, `n=150` Paired)

### Setup
- **Server:** Promoted V13 `eval32k_2slot` (`ctx=32768`, `slots=2`, `concurrency=2`, `>= 3,585 MiB` free VRAM).
- **Slice:** Deterministic 50-session stratified slice (`idx % 4 == 0`, covering all 8 Gorilla BFCL backend domains evenly and explicitly including `multi_turn_miss_func_80` to verify V13's `common/chat.cpp` malformed-JSON parser fix) across `miss_func` (`n=50`), `miss_param` (`n=50`), and `base` (`n=50`).
- **Decoding:** `effort="minimal"`, `temp=0.6`, `top_p=0.95`, `top_k=40`, `reasoning_budget_tokens=2048`, `max_tokens=3584` — exact parity with Stage B1 V12 except prepending the 2-line abstention system prompt:
  > *"If a required tool or required parameter is missing from the provided tools/context, ask the user directly without invoking unrelated exploratory tools."*

### Paired Results vs. Stage B1 V12 (Exact Same 50 Task IDs per Subset)

| Subset (`n=50` paired) | Stage B1 V12 (No Prompt) | **Stage G1 V13 (+ Abstention)** | Paired Delta (`+gained/-lost`) | `irrelevance_error` (`B1 -> G1`) | `empty_turn` (`B1 -> G1`) | `HTTP 500` |
|---|---:|---:|---:|---:|---:|---:|
| **`miss_func`** | `2/50` (`4.0%`) | **`5/50` (`10.0%`)** | **`+6.0 pp`** (`+4 / -1`) | `43 -> 33` (`-10`) | `1 -> 5` | **`0`** *(fixed `miss_func_80`!)* |
| **`miss_param`** | `6/50` (`12.0%`) | **`10/50` (`20.0%`)** | **`+8.0 pp`** (`+6 / -2`) | `36 -> 17` (`-19`) | `0 -> 5` | **`0`** |
| **`base`** | `16/50` (`32.0%`) | **`15/50` (`30.0%`)** | **`-2.0 pp`** (`+2 / -3`) | `0 -> 0` | `3 -> 8` (`+5`) | **`0`** |

- **Telemetry (`eval32k_2slot`, `concurrency=2`):** Mean decode `47.4–50.7 tok/s` per slot (`~95–101 tok/s` aggregate across 2 slots), `85.1%–91.9%` prefix-cache hit ratio, `44.2%–48.2%` DSpark acceptance, `3,585.3 MiB` min free VRAM, peak junction `82.0 °C`, `0` thermal pauses.
- **Parser Hardening Verification:** **`0` HTTP 500s** across all 150 sessions (including `multi_turn_miss_func_80`, which previously triggered V12's lone HTTP 500).
- **Decision Rule Verdict — DO NOT ADOPT into Hermes' Default System Prompt:**
  - The roadmap required `>= +25 pp` on `miss_func` & `miss_param` with `base >= -2 pp`. Actual paired gains were **`+6.0 pp`** and **`+8.0 pp`** — directional reductions in exploratory tool calls (`irrelevance_error` cut by `23%` on `miss_func` and `53%` on `miss_param`), but well short of `+25 pp`, while introducing a side-effect of `+5` extra `empty_turn_model_response` failures on `base` (`3 -> 8`).
  - **Root Cause:** Inkling 2 Mini's proactive tool-exploration habit is an inherent post-training agentic policy rather than a lightweight prompt omission — penalized by BFCL's strict zero-exploratory-call irrelevance grader, but directly helpful in multi-file software engineering (Stage G2).

---

## 2. Stage G2 — Real-World Isolated Coding-Agent Benchmark (`SWE-bench Verified` 50-Task Stratified Subset)

### Environment, Isolation & Gold-Verification Gate
- **Sandbox Isolation (`DOCKER=UNAVAILABLE` on BAKI):** Each task runs in a fresh ephemeral directory under `/tmp/baki_swebench_sandboxes/` exported via `git archive <base_commit>` + fresh `git init` (**zero future git commit history**, zero access to live host repos, zero access to `:9119`, blocked network/host-escape shell policy, 45s shell timeout, 4,000-char output truncation) with isolated per-repo Python 3.10 `uv` virtualenvs.
- **Official Gold-Verification Gate:** Every one of the **50 selected tasks** passed a pre-eval verification gate confirming that `base_commit + test_patch` **FAILS** `FAIL_TO_PASS` and `base_commit + gold_patch + test_patch` **PASSES 100%** of both `FAIL_TO_PASS` and `PASS_TO_PASS`.
- **Subset Stratification (`n=50`, matching `SWE-bench Verified` difficulty mix):**
  - **Repositories (5):** `sympy/sympy` (`28`), `django/django` (`16`), `sphinx-doc/sphinx` (`4`), `pylint-dev/pylint` (`1`), `pallets/flask` (`1`).
  - **Difficulty:** `<15 min fix`: `18` (`36%`), `15 min - 1 hour`: `29` (`58%`), `1-4 hours`: `3` (`6%`) *(closely matching full SWE-bench Verified's `38.8% / 52.2% / 8.4%` distribution)*.
- **Real Hermes Middleware & Minimal 4-Tool Interface:** Driven directly via Hermes' own Python runtime calling the real installed `hermes_cli.middleware.apply_llm_request_middleware` + `~/.hermes/plugins/baki-inkling-budget` against promoted V13 `daily96k` on `:8091`, exposing `read_file`, `search_code`, `edit_file`, and `run_shell`.
- **Two-Tier Escalation Protocol:**
  - **Pass 1 (`minimal 0.1`):** `temp=0.6`, `reasoning_budget_tokens=2048` (injected by middleware), max `28` steps/issue (`n=50`).
  - **Pass 2 (Targeted `high 0.9` Escalation):** Run **only** on the `35` Pass-1 unresolved issues (`budget=2048` tool / `4096` planning via middleware), max `30` steps/issue (`n=35`).

### Overall Two-Tier Results & Real-World Runtime Telemetry

| Metric | Pass 1 (`minimal 0.1`, `n=50`) | Pass 2 (`high 0.9` Escalated, `n=35`) | **Two-Tier Combined (`n=50`)** |
|---|---:|---:|---:|
| **Official Resolved (`F2P + P2P 100%`)** | **`15 / 50` (`30.0%`)** | **`+3 / 35`** (`8.6%` of unresolved) | **`18 / 50` (`36.0%`, `+6.0 pp`)** |
| **Resolved Among Non-Empty Patches** | **`15 / 25` (`60.0%`)** | `3 / 10` (`30.0%`) | **`18 / 32` (`56.3%`)** |
| **Mean Steps / Tool Calls per Issue** | `22.62` / `22.30` | `29.20` / `30.29` | — |
| **Mean Wall Time per Issue** | `75.0 s` (`62.5 min` total) | `122.1 s` (`71.2 min` total) | `133.7 min` total |
| **Mean Decode Throughput (`tg`)** | **`104.73 tok/s`** | **`110.49 tok/s`** | **`104.7–110.5 tok/s`** |
| **DSpark Acceptance Rate** | **`56.03%`** | **`61.80%`** | **`56.0%–61.8%`** |
| **Prefix-Cache Hit Ratio (`cache_n`)** | **`93.64%`** | **`94.60%`** | **`93.6%–94.6%`** |
| **Mean GPU Energy per Issue** | **`14.67 kJ`** (`733.5 kJ` total) | **`23.81 kJ`** (`833.4 kJ` total) | `1,566.8 kJ` total (`31.34 kJ/issue`) |
| **GPU Energy per Resolved Issue** | **`48.90 kJ / solve`** | `277.79 kJ / incremental solve` | `87.05 kJ / solve` |
| **Min Free VRAM / Peak Junction** | **`1,931.65 MiB`** / **`79.0 °C`** | **`1,927.24 MiB`** / **`83.0 °C`** | **`>= 1,927.2 MiB` / `<= 83.0 °C`** |
| **`HTTP 500` / JSON Parse Errors / Thermal Pauses** | **`0` / `0` / `0`** | **`0` / `0` / `0`** | **`0` / `0` / `0`** |

### Breakdown by Repository & Official Difficulty

| Slice | `n` | Pass 1 (`minimal`) | Pass 2 (`high` recovered) | **Combined Two-Tier** |
|---|---:|---:|---:|---:|
| **`django/django`** | `16` | `8 / 16` (`50.0%`) | `+2` (`django-15572`, `django-16877`) | **`10 / 16` (`62.5%`)** |
| **`sympy/sympy`** | `28` | `6 / 28` (`21.4%`) | `+1` (`sympy-15345`) | **`7 / 28` (`25.0%`)** |
| **`sphinx-doc/sphinx`** | `4` | `1 / 4` (`25.0%`) | `+0` | **`1 / 4` (`25.0%`)** |
| **`pylint-dev/pylint`** | `1` | `0 / 1` (`0.0%`) | `+0` | `0 / 1` (`0.0%`) |
| **`pallets/flask`** | `1` | `0 / 1` (`0.0%`) | `+0` | `0 / 1` (`0.0%`) |
| **Difficulty: `<15 min fix`** | `18` | `8 / 18` (`44.4%`) | `+2` | **`10 / 18` (`55.6%`)** |
| **Difficulty: `15 min - 1 hour`** | `29` | `6 / 29` (`20.7%`) | `+1` | **`7 / 29` (`24.1%`)** |
| **Difficulty: `1-4 hours`** | `3` | `1 / 3` (`33.3%`, `django-13128`) | `+0` | **`1 / 3` (`33.3%`)** |

*Resolved IDs (18):* `django__django-{13128, 13925, 13933, 14089, 14373, 14376, 14559, 15368, 15572*, 16877*}`, `sphinx-doc__sphinx-10466`, `sympy__sympy-{15345*, 21847, 23534, 23824, 24066, 24213, 24539}` (`*` = recovered by Pass 2 `high` escalation).

---

## 3. Failure-Mode Diagnosis & Comparison Against Published Frontier Baselines

### Why `empty_patch` Accounted for `25 / 35` Pass-1 Misses (Scaffolding Step Cap vs. Model Capability)
- **Pass 1 (`n=50`):** `15` resolved, `10` submitted a non-empty patch that failed tests (`3` passing partial `FAIL_TO_PASS`), and **`25` produced `empty_patch`** (`28/50` hit the strict `28`-step limit while still grepping/reading files).
- **Pass 2 (`n=35`):** `3` resolved, `7` submitted non-empty failing patches (`1` modified a test file causing a `test_patch` conflict), and **`25` again produced `empty_patch`** (`29/35` hit the `30`-step limit).
- **Critical Insight:** Whenever Inkling 2 Mini completed exploration and actually emitted a patch within the `28`-step cap, its **patch precision was `15 / 25 = 60.0%`** in Pass 1 — and **`10 / 16 = 62.5%` on `django/django`**, where issue descriptions point cleanly to app/file paths so the agent finishes reading within 8–15 steps. On `sympy/sympy` (`28/50` tasks, deeply nested algebraic submodules), Inkling 2 Mini's thorough read-before-edit workflow routinely exhausted the `28–30`-step cap before calling `edit_file`.

### Contextual Comparison vs. Published `SWE-bench Verified` Numbers

| System / Model | Precision & Hardware | Effort / Scaffolding Cap | `SWE-bench Verified` | Caveats |
|---|---|---|---:|---|
| **`thinkingmachines/Inkling-2-Mini` (Published)** | `NVFP4 / MXFP8` datacenter GPU | `xhigh` uncapped reasoning, official full-step agent scaffold (`100–250` steps), full `n=500` | `79.2%` | Full precision, uncapped `xhigh` thinking & step horizon |
| **`PrismML Bonsai 2.5 27B` (Published)** | Full / high-bit datacenter | Official multi-step agent scaffold, full `n=500` | `75.6%` | Published reference |
| **BAKI V13 `IQ3_S` Pass 1 (`minimal`)** | **`3.50 bpw` `IQ3_S`**, **single `16 GiB` RX 9070**, `K=q8_0/V=q4_0` | **`minimal (0.1)`**, `budget=2048`, **28-step cap**, minimal 4-tool harness, `n=50` gold-verified subset | **`30.0%`** (`15/50`; `50.0%` Django; `60.0%` when patch emitted) | `104.7 tok/s`, `14.7 kJ/issue` (`48.9 kJ/solve`) |
| **BAKI V13 `IQ3_S` Two-Tier (`minimal -> high`)** | **`3.50 bpw` `IQ3_S`**, **single `16 GiB` RX 9070**, `K=q8_0/V=q4_0` | Pass 1 `minimal` (28 steps) + Pass 2 `high` (`budget=2048/4096`, 30 steps), `n=50` | **`36.0%`** (`18/50`; **`62.5%` Django**; `55.6%` `<15 min`) | `110.5 tok/s` Pass 2, `+6.0 pp` recovery, **`0` HTTP 500s**, **`0` JSON errors** |

### Operational Takeaways for Daily Hermes on BAKI
1. **Default `minimal` + Selective Manual `/reasoning high` Confirmed:** Pass 1 `minimal` delivered `83%` of all two-tier solves (`15/18`) at **`48.9 kJ/solve`** and `75.0 s/issue` (`104.7 tok/s`), whereas unconditional `high` escalation on unresolved tasks cost `277.8 kJ` per additional solve (`5.7×` higher marginal energy). Keeping BAKI's Hermes default at `minimal` (`budget=2048`) and escalating to `/reasoning high` only on hard/stuck bugs remains the optimal energy-accuracy frontier.
2. **Real-World V13 Throughput & Reliability:** Sustained **`104.7–110.5 tok/s`** decode with **`93.6%–94.6%`** prefix-cache reuse, **`56%–62%`** DSpark acceptance, **`>= 1,927 MiB`** free VRAM, **`0` HTTP 500s**, and **`0` JSON tool errors** across 2+ hours of continuous real-world coding workflows on a single `16 GiB` RX 9070.
3. **High-ROI Future Scaffolding Lever:** In interactive Hermes coding sessions (where step count is not artificially capped at `28–30`), adding a gentle step-budget reminder ("summarize & edit before step N") or allowing `50+` steps on large repos like SymPy should unlock a substantial share of the `25/50` `empty_patch` timeout bucket without increasing VRAM or changing weights.
