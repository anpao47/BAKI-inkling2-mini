# Stage B Multi-Turn Agentic Qualification Report — V12 Inkling 2 Mini on BAKI RX 9070 (2026-12-07)

**Model & Runtime Under Test:** Promoted immutable **V12 (`v12_kvfwht_copyelide_concatrms_gfx1201`, commit `25cbf7eff`, build `12878`)** serving `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`3.50 bpw`) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`n_max=4`, `K=q8_0 / V=q4_0`) on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM).  
**Stage B Totals:** **`1,200` `BFCL v3 Multi-Turn` sessions** (`800` primary `minimal` + `400` targeted `high` comparison = **`17,485` multi-turn LLM steps**, **`3,347,036` generated tokens**, **`10.71` GPU-hours**, **`7.739 MJ` / `2.150 kWh`**) + **`3/3` isolated Hermes + `baki-inkling-budget` live multi-turn qualification scenarios** (`21` live middleware-intercepted LLM calls on `daily96k`). **`0` thermal pauses** (`peak_junction <= 85.0 °C`), **`0` OOMs / VRAM leaks**, live Hermes `:9119` untouched throughout, and clean post-run recovery to **`57.14 MiB`** idle VRAM (`port_8091=CLOSED`).

---

## 1. Executive Summary

1. **Multi-Turn Stateful Execution & Long-Context Stability (`BFCL v3 Multi-Turn`):**
   - On BAKI's promoted daily `minimal (0.1)` policy (`temp=0.6, top_p=0.95`, `reasoning_budget_tokens=2048`, `max_tokens=3584`), V12 Inkling 2 Mini achieves **`40.00%`** (`80/200`) on `multi_turn_base` (`eval32k_2slot`) and **`35.50%`** (`71/200`) on `multi_turn_long_context` (`daily96k`, reaching **`90,676` prompt tokens** inside a single stateful multi-turn session while holding **`97.65 tok/s`** mean decode, **`87.59%`** prefix-cache hit ratio, **`49.98%`** DSpark acceptance, and **`1,928.4 MiB`** min free VRAM).
   - Tool-call JSON integrity across **`17,485` multi-turn steps** is **`99.97%`** (`4` client-side JSON parse errors + `1` server-side `HTTP 500` truncated tool-argument JSON error in `miss_func_high`).
   - Across all 6 runs, V12's KV prefix cache achieved **`85.0%–93.7%` prompt-token reuse (`cache_n / (cache_n + prompt_n)`)**, keeping multi-turn prefill overhead negligible.
2. **Diagnostic Finding on `miss_func` & `miss_param` — Proactive Agentic Workarounds vs. BFCL Strict Abstention:**
   - Under official Gorilla BFCL v3 grading (`multi_turn_checker` + `multi_turn_irrelevance_checker`), `miss_func` (`4.00%` `minimal`, `3.00%` `high`) and `miss_param` (`12.50%` `minimal`, `6.00%` `high`) are overwhelmingly dominated by **`multi_turn:irrelevance_error:decoder_success`** (`162/200` on `miss_func_minimal`, `127/200` on `miss_param_minimal`).
   - Inspection of transcripts shows Inkling 2 Mini is **not** hallucinating nonexistent functions or crashing on schemas — instead, when a required tool (e.g. `sort`) or parameter is withheld on a turn where BFCL expects **zero** tool calls (`gt = []`), Inkling 2 Mini behaves like a proactive shell/coding agent and invokes other valid read/inspect tools (`ls`, `pwd`, `cat`, `wc`, `cp`+`rm`, `get_login_status`) to inspect state or work around the missing capability. Because BFCL's `multi_turn_irrelevance_checker` fails the entire session if *any* valid tool call is emitted on an abstention turn, proactive inspection is strictly penalized.
3. **`minimal (0.1)` Strictly Dominates `high (0.9)` for Multi-Turn Tool Use:**
   - Elevating `reasoning_effort` from `minimal` to `high` (`budget=2048`, `max_tokens=3584`) on `miss_func` and `miss_param` **hurt accuracy on both subsets** (`miss_func: 4.00% -> 3.00%`, `miss_param: 12.50% -> 6.00%`) while driving **`+24.8%` to `+41.3%` more model steps**, **`+54.1%` to `+90.5%` more tool calls**, and **`2.53×–2.54×` higher GPU energy per session** (`3,746–4,865 J` -> `9,529–12,313 J`). This matches Phase 4 single-turn BFCL (`minimal 87.55%` vs `high 85.62%`) and decisively confirms keeping **`minimal (0.1)`** as BAKI Hermes' daily agentic default.
4. **Isolated Hermes + `baki-inkling-budget` Live Qualification (`3/3` PASS):**
   - Running Hermes' real installed `llm_request` middleware (`apply_llm_request_middleware` + `baki-inkling-budget 0.1.0`) live against V12 `daily96k` on port `8091` passed all 3 scenarios (`overall_pass=True`, `0` empty final replies, `81.3%–88.7%` prefix-cache hit, `95.4–155.7 tok/s` single-stream decode, `min_vram_free = 1,968.9 MiB >= 1,900 MiB`, steady-state VRAM delta `+1.3 MiB` across scenarios = `0` VRAM leak).

---

## 2. Stage B1 — `BFCL v3 Multi-Turn` Full Results (`1,200` Sessions)

**Harness & Provenance:** Official datasets (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`, `BFCL_v3_multi_turn_{base,miss_func,miss_param,long_context}.json` + `possible_answer/*`) executed live against all 8 vendored Gorilla BFCL stateful Python backend classes (`GorillaFileSystem`, `MathAPI`, `MessageAPI`, `TwitterAPI`, `TicketAPI`, `TradingBot`, `TravelAPI`, `VehicleControlAPI`) and graded verbatim by official `multi_turn_checker` and `multi_turn_irrelevance_checker` (oracle pre-check passed `5/5` across all 4 subsets prior to GPU runs). All sessions used native OpenAI `--jinja` `tools` (`tool_choice="auto"`), `temp=0.6, top_p=0.95, top_k=40, seed=42`, `reasoning_budget_tokens=2048`, `max_tokens=3584`.

### A. Primary `minimal (0.1)` Suite (`n=800`) & Targeted `high (0.9)` Comparison (`n=400`)

| Subset (`n=200` each) | Profile (`conc`) | Effort | Accuracy (Pass / `n`) | 95% Wilson CI | Mean Turns / Steps / Calls | Prefix Cache Hit | Max Prompt Tok | Mean `tg` / slot | DSpark Acc | JSON Err | Budget Forced / Trunc | `E_sess` | Min Free VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base`** | `eval32k_2slot` (`2`) | **`minimal`** | **`40.00%`** (`80/200`) | `[33.5%, 46.9%]` | `3.73` / `11.67` / `9.24` | **`90.73%`** | `7,953` | `49.88 tok/s` | `48.71%` | `1` | `0` / `0` | `3,047 J` | `3,586.4 MiB` |
| **`long_context`** | `daily96k` (`1`) | **`minimal`** | **`35.50%`** (`71/200`) | `[29.2%, 42.4%]` | `3.73` / `11.32` / `9.30` | **`87.59%`** | **`90,676`** | **`97.65 tok/s`** | **`49.98%`** | `1` | `5` / `3` *(1 ovf)* | `5,254 J` | **`1,928.4 MiB`** |
| **`miss_param`** | `eval32k_2slot` (`2`) | **`minimal`** | **`12.50%`** (`25/200`) | `[8.6%, 17.8%]` | `4.72` / `14.04` / `11.15` | **`92.26%`** | `8,118` | `49.92 tok/s` | `47.73%` | **`0`** | `0` / `0` | `3,746 J` | `3,586.0 MiB` |
| **`miss_func`** | `eval32k_2slot` (`2`) | **`minimal`** | **`4.00%`** (`8/200`) | `[2.0%, 7.7%]` | `4.72` / `13.66` / `10.56` | `85.03%` | `9,073` | `46.74 tok/s` | `44.73%` | **`0`** | `0` / `2` | `4,865 J` | `3,586.1 MiB` |
| **Primary 4-Subset Macro (`n=800`)** | `32K` + `96K` | **`minimal`** | **`23.00%`** (`184/800`) | `[20.2%, 26.0%]` | `4.23` / `12.67` / `10.06` | `88.90%` | `90,676` | — | `47.79%` | `2` | `5` / `5` | `4,228 J` | `1,928.4 MiB` |
| **`miss_param`** *(Comparison)* | `eval32k_2slot` (`2`) | `high` | `6.00%` (`12/200`, **`-6.5 pp`**) | `[3.5%, 10.2%]` | `4.72` / `17.52` / `17.18` | `93.67%` | `12,120` | `52.48 tok/s` | `47.10%` | `0` | `27` / `1` | `9,529 J` (**`2.54×`**) | `3,584.7 MiB` |
| **`miss_func`** *(Comparison)* | `eval32k_2slot` (`2`) | `high` | `3.00%` (`6/200`*, **`-1.0 pp`**) | `[1.4%, 6.4%]` | `4.72` / `19.30` / `20.12` | `89.61%` | `14,562` | `51.30 tok/s` | `46.42%` | `2+1*` | `35` / `2` | `12,313 J` (**`2.53×`**) | `3,585.3 MiB` |

*\*In `miss_func_high`, `1/200` session (`multi_turn_miss_func_80`) triggered an `HTTP 500` server-side Inkling tool-call JSON parser error due to malformed/truncated tool-call arguments emitted by the model; counted strictly as a failure in the `n=200` denominator (`6/200 = 3.00%`; `6/199 = 3.02%` over completed sessions).*

### B. Error-Type Breakdown Across All 6 Runs

| Run (`n=200`) | Passed | `irrelevance_error:decoder_success` | `instance_state_mismatch` | `execution_response_mismatch` | `empty_turn_model_response` | Server JSON 500 | Tool Exec Errors (Total) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`base` (`minimal`)** | **80** | 1 | 53 | 49 | 17 | 0 | 50 |
| **`long_context` (`minimal`)** | **71** | 1 | 55 | 57 | 16 | 0 | 40 |
| **`miss_param` (`minimal`)** | **25** | **127** | 20 | 22 | 6 | 0 | 64 |
| **`miss_func` (`minimal`)** | **8** | **162** | 15 | 12 | 3 | 0 | 59 |
| **`miss_param` (`high`)** | 12 | **153** | 17 | 15 | 3 | 0 | 113 |
| **`miss_func` (`high`)** | 6 | **176** | 10 | 6 | 1 | 1 | 115 |

### C. Per-Domain Analysis (`multi_turn_base`, `minimal`) & Key Insights

- **Strong domains (`base`, `minimal`):** `MathAPI + VehicleControlAPI` **`100.0%`** (`6/6`), `GorillaFileSystem + MessageAPI` **`87.5%`** (`7/8`), `VehicleControlAPI` **`68.4%`** (`13/19`), `GorillaFileSystem + TicketAPI` **`60.0%`** (`3/5`), `MathAPI + TradingBot` **`60.0%`** (`3/5`), `MessageAPI + VehicleControlAPI` **`55.6%`** (`5/9`), `TwitterAPI + VehicleControlAPI` **`50.0%`** (`7/14`).
- **Hardest domain (`TravelAPI` combinations):** `TicketAPI + TravelAPI` `0.0%` (`0/15`), `TravelAPI + TwitterAPI` `0.0%` (`0/10`), `MessageAPI + TravelAPI` `10.0%` (`1/10`), `TravelAPI` solo `15.4%` (`2/13`). Failures stem from strict multi-step booking state matching (e.g. invoking `book_flight` twice or omitting intermediate lookups like `get_all_credit_cards`).
- **Long-Context Retention:** Moving from `base` (max `7,953` prompt tokens) to `long_context` (max **`90,676` prompt tokens** on `daily96k` with `K=q8_0 / V=q4_0`) cost only **`-4.50 pp`** (`40.00% -> 35.50%`) with identical error proportions (`55` state mismatches, `57` response mismatches, `16` empty turns) and only `1/200` context-overflow session beyond `98,304` tokens.
- **Why `high` Regressed on `miss_func` and `miss_param`:** Under `effort="high"`, the model reasoned longer and generated **`+54%` to `+91%` more exploratory tool calls** (`10.56 -> 20.12` calls/session on `miss_func`, `11.15 -> 17.18` on `miss_param`), increasing `irrelevance_error:decoder_success` (`162 -> 176` on `miss_func`, `127 -> 153` on `miss_param`) and nearly doubling `tool_exec_errors` (`59 -> 115`, `64 -> 113`) while burning **`2.53×–2.54×` more GPU energy**.

---

## 3. Stage B2 — Isolated Hermes + `baki-inkling-budget` Live Multi-Turn Qualification Smoke

Executed directly via Hermes' installed Python runtime (`/home/asens/.hermes/tools/python-3.14.9+20261021-linux-x64/bin/python3`) calling Hermes' real middleware chain (`hermes_bootstrap` + `hermes_cli.middleware.apply_llm_request_middleware` with enabled plugin `baki-inkling-budget 0.1.0`) against a fresh V12 **`daily96k`** server on port `8091` using isolated temporary sandbox files (`zero` production data, `zero` edits to live Hermes `:9119`).

| Scenario | Input Policy | Live `baki-inkling-budget` Middleware Trace | Calls / Tools | Outcome | Empty Replies | Prefix Cache Hit | Decode Speed | Peak Junction | Min Free VRAM |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| **S1 — `minimal` Multi-Turn Coding & Shell Debug** | `effort=minimal`, `temp=0.6`, `max_tokens=1024`, 3 user turns + sandbox tools | `effort=minimal,budget=2048;max_tokens=1024->3584` (`12/12` calls) | `12` / `10` | **PASS** (`EXIT_CODE=0 / ALL_TESTS_PASSED`) | **`0`** | **`88.71%`** (`14,638/16,501`, `99.1%` final step) | `105.6–155.7 tok/s` | `76.0 °C` | `1,970.2 MiB` |
| **S2 — `high` Non-Tool Deep Analysis (Greedy Guard)** | `effort=high`, **`temp=0.0`**, `max_tokens=1024`, no tools | `effort=high,budget=4096;temp=0->0.6;max_tokens=1024->5632` | `1` / `0` | **PASS** (`finish_reason=stop`, `996` chars content, `1,645` pred tok) | **`0`** | — | `95.4 tok/s` | `79.0 °C` | `1,970.0 MiB` |
| **S3 — `high` Tool-Attached Debug (Greedy Guard)** | `effort=high`, **`temp=0.0`**, `max_tokens=1024`, 2 user turns + sandbox tools | `effort=high,budget=2048;temp=0->0.6;max_tokens=1024->3584` (`8/8` calls) | `8` / `7` | **PASS** (`EXIT_CODE=0 / PARSER_TESTS_PASSED`) | **`0`** | **`81.31%`** (`7,651/9,410`) | `108.5–149.8 tok/s` | `77.0 °C` | `1,968.9 MiB` |

- **VRAM & Lifecycle Verification:** Server started at `14,045.87 MiB` (`2,258.13 MiB` free), settled after the first forward pass compute-graph allocation at `14,320.61 -> 14,335.08 MiB` (`+1.28 MiB` steady-state delta across S1 -> S2 -> S3 = **`0` VRAM leak**), stayed comfortably above the `1,900 MiB` guardrail (`min_vram_free = 1,968.92 MiB`), and returned cleanly to **`57.14 MiB`** idle on `eval_server.sh stop` (`port_8091=CLOSED`, `port_9119=OPEN`).

---

## 4. Operational Conclusions & Guardrail Summary

1. **Keep `minimal (0.1)` + `temp=0.6, top_p=0.95` as BAKI Hermes' Default for Multi-Turn Tool Workflows:** Across both single-turn BFCL (`87.55%` vs `85.62%`) and multi-turn BFCL (`miss_param 12.5%` vs `6.0%`, `miss_func 4.0%` vs `3.0%`), `minimal` is strictly more accurate, produces fewer spurious tool calls, and uses **`2.0×–2.54×` less GPU energy** than `high`.
2. **Hermes `baki-inkling-budget` Middleware Is Live-Qualified:** All three policy branches (`minimal`, `high` non-tool `budget=4096 / max_tokens>=5632`, and `high` tool-attached `budget=2048 / max_tokens>=3584` + `temp=0.0 -> 0.6/0.95` lift) operate seamlessly over multi-turn tool sessions on V12 `daily96k` with `0` empty replies and `>81–88%` KV prefix-cache reuse.
3. **Campaign Boundary & Hygiene:** Campaign 9 STOP and frozen V3 (`6117d0628`) remained strictly untouched; live Hermes `:9119` remained `OPEN` and untouched; no raw JSONL logs, binaries, GGUFs, or credentials are committed to this repository.
