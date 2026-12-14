# BAKI Inkling 2 Mini — V20.2 `rocprofv3` Hotspot Audit (V21 Roadmap) & Track B Execution-Backed `DEFECT` Gate (Arm C)

**Date:** 2026-12-13  
**Evaluated Release:** **V20.2** (`cand24_v20_2_ops100_gfx1201`, Build `247`, commit `ea3d155fd8c142bfba0de0cd121b799b88fb793a`)  
**Structured Evidence:** [`v20_2_rocprof_v21_hotspot_audit.json`](../v20_2_release/v20_2_rocprof_v21_hotspot_audit.json) · [`m50_reviewer_calibration_armC_exec_gate_summary.json`](../v22_trackb_prep/m50_reviewer_calibration_armC_exec_gate_summary.json) · [`m50_reviewer_calibration_armD_adversarial_high_summary.json`](../v22_trackb_prep/m50_reviewer_calibration_armD_adversarial_high_summary.json) · Harness: [`run_track11_blind_reviewer_v22.py`](../scripts/run_track11_blind_reviewer_v22.py)

---

## Part 1 — Track B Blinded Reviewer Calibration A/B/C/D (`m50`, `n = 12`, `trackb30` 100% Unseen)

Root-cause analysis of Arm A (static-only) and Arm B (`--allow-readonly-test`) revealed two exact causes of false alarms and truncations:
1. **Source-only patch vs outdated pre-fix test:** In SWE-bench, `P0` modifies source code only (no `test_patch`), so old `base_commit` tests asserting the pre-fix buggy behavior fail even when `P0` is correct (`sympy__sympy-15349`, `sympy__sympy-18698`).
2. **Unverified `DEFECT` hallucinations:** Without a mechanical gate, the model emitted `DEFECT` even after `run_readonly_test` returned `0` failures (`valid_fails=0`).

### Execution-Backed `DEFECT` Gate Upgrades (`run_track11_blind_reviewer_v22.py`)
- Added `classify_readonly_test_outcome` and `execute_readonly_tool_detailed` to track every `run_readonly_test` exit code and filter out reviewer command/syntax errors (`rc ∈ {126, 127}`, pytest CLI errors, inline `<string>` `SyntaxError`/`IndentationError`).
- Added `--require-repro-failure` and `--require-custom-repro`: mechanically downgrades `DEFECT -> ABSTAIN` unless (a) findings cite a non-test source file (rejecting unmodified `tests/` complaints) and (b) at least one valid failing custom inline repro actually ran (`rc != 0`) on `base_commit + P0`.
- Clarified the source-only patch rule in `REVIEWER_SYSTEM_PROMPT` and raised the final-step output budget (`max_tokens=4096` at `max_steps=16`) to eliminate JSON truncation.
- Added `--adversarial-test-first` (tested in Arm D with `--reasoning-effort high`) to force boundary/guard-order adversarial probing and cap untested `ACCEPT(high)` confidence to `"medium"`.
- Verified with `49 / 49` offline unit tests ([`test_trackb_reviewer.py`](../scripts/test_trackb_reviewer.py)).

### Paired Calibration Scorecard (`m50`, `6` Clean Passing + `6` Subtle Failing Real Model Patches)

| Metric | Arm A: Static-Only (`V20.1`) | Arm B: `--allow-readonly-test` (`V20.2`) | Arm C: Exec-Backed Gate (`V20.2`, `medium`, **Winner**) | Arm D: `--adversarial-test-first` (`V21`, `high`) |
|---|---:|---:|---:|---:|
| Valid JSON Verdict Rate | `10 / 12` (`83.3%`) | `10 / 12` (`83.3%`) | **`12 / 12` (`100.0%`)** | `11 / 12` (`91.7%`) |
| **Clean `P0` False Alarms (`n=6`)** | `1 / 6` (`16.67%`) | `2 / 6` (`33.33%`) | **`0 / 6` (`0.00%`)** | **`0 / 6` (`0.00%`)** |
| Failing `P0` True Defect Catches (`n=6`) | `0 / 6` (`0.00%`) | `1 / 6` (`16.67%`) | **`1 / 6` (`16.67%`)** | `0 / 6` (`0.00%`) |
| **`DEFECT` Precision (`TP / (TP + FP)`)** | `0 / 1` (`0.0%`) | `1 / 3` (`33.3%`) | **`1 / 1` (`100.0%`)** | `0 / 0` (N/A) |
| Abstentions (`n=12`) | `4 / 12` (`33.3%`) | `4 / 12` (`33.3%`) | **`2 / 12` (`16.7%`)** | `7 / 12` (`58.3%`) |
| `DEFECT -> ABSTAIN` Auto-Downgrades | `0` | `0` | **`2`** (`sympy-18698` clean FP blocked; `sympy-19040` unverified) | `0` |
| Severe Misses (`high`-conf `ACCEPT` on fail) | `2 / 6` (`33.33%`) | `3 / 6` (`50.00%`) | `3 / 6` (`50.00%`) | **`2 / 6` (`33.33%`)** |
| `DEFECT` Citation Validity / Nudges / RO Blocks | `100%` / `0` / `0` | `100%` / `0` / `0` | **`100%` / `0` / `0`** | **`100%` / `0` / `0`** |
| Review Latency (`p50` / `p95`) | `41.76 s` / `74.66 s` | `55.20 s` / `98.16 s` | `55.13 s` / `108.25 s` | `60.83 s` / `115.89 s` |
| Energy (`mean J/review` / total `kJ`) | `7,582.29 J` / `90.99 kJ` | `8,368.91 J` / `100.43 kJ` | `8,526.77 J` / `102.32 kJ` | `10,805.57 J` / `129.67 kJ` |
| GPU Guard (`peak junc` / `mem` / `min free VRAM`) | `79 °C` / `80 °C` / `1931.39 MiB` | `77 °C` / `78 °C` / `1936.03 MiB` | **`78 °C` / `78 °C` / `1935.16 MiB`** (`0` pauses) | `79 °C` / `80 °C` / `1934.03 MiB` (`0` pauses) |

**Calibration Conclusion:** Across all 4 arms (`48` reviews total, `trackb30` 100% unseen), **Arm C** (`--allow-readonly-test --require-repro-failure --require-custom-repro --max-steps 16 --reasoning-effort medium`) is the clear winner: **`0/6` (`0.0%`) false alarms**, **`100.0%` (`1/1`) `DEFECT` precision**, **`100.0%` (`12/12`) JSON compliance**, lowest abstention (`16.7%`), and `8.53 kJ/review`. Arm D (`--adversarial-test-first` + `high` effort on promoted V21) preserved `0/6` false alarms and lowered severe misses (`3/6 → 2/6`), but over-abstained (`58.3%`, `0/6` catches) at `+26.7%` higher energy (`10.81 kJ/review`). Use **Arm C** as the locked reviewer profile when frozen DISIRI `P0` patches arrive on `trackb30`.

---

## Part 2 — V20.2 `rocprofv3` Hotspot Audit (`RX 9070`, `gfx1201`) & V21 Optimization Roadmap

Traced promoted V20.2 (`ea3d155fd`, Build `247`, `K=q8_0, V=q4_0, fa=1, b=2048, ub=1024, t=6`, non-speculative `llama-bench`) across steady-state decode (`60` tokens at `d8k`, `d48k`, `d90k`) and measured prefill (`p2048 @ d8k`):

### Steady-State Decode Kernel Breakdown (`60` Tokens = `78,593` Dispatches = `1,310` Dispatches/Token)

| Kernel Family | `d8k` (`10.76 ms/tok` GPU) | `d48k` (`11.67 ms/tok` GPU) | `d90k` (`12.60 ms/tok` GPU) | Calls / 60 tok | Avg µs (`d8k` → `d90k`) |
|---|---:|---:|---:|---:|---:|
| `mul_mat_vec_q` (all quant types) | **63.92%** (`412.8 ms`) | **58.85%** (`412.2 ms`) | **54.49%** (`412.0 ms`) | `19,884` (`331`/tok) | `20.8 µs` |
| ↳ `IQ3_S` (`type 20`) | 19.67% (`127.0 ms`) | — | — | `2,655` | `47.8 µs` |
| ↳ `Q5_K` (`type 13`) / `Q6_K` (`type 14`) | 10.44% / 9.90% | — | — | `2,656` / `7,021` | `25.4` / `9.1 µs` |
| ↳ `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ4_NL` | ~16.5% combined | — | — | `2,655` | `32.4–46.3 µs` |
| **`flash_attn_ext_vec<128, 3, Q8_0, Q4_0>`** | **6.19%** (`40.0 ms`) | **13.41%** (`93.9 ms`) | **19.83%** (`149.9 ms`) | `2,832` (`47`/tok) | `14.1` → **`52.9 µs`** |
| `loop_ctrl_fused_rms_q8_f32` | 8.14% (`52.6 ms`) | 7.52% (`52.7 ms`) | 6.96% (`52.6 ms`) | `5,664` (`94`/tok) | `9.3 µs` |
| `depth_mix` (`rms_q8` + `f32<false/true>`) | 6.23% (`40.3 ms`) | 5.79% (`40.6 ms`) | 5.36% (`40.5 ms`) | `7,080` (`118`/tok) | `4.3–7.1 µs` |
| `mul_mat_vec_f<bf16>` + `mul_mat_vec_f<f32>` | 4.06% (`26.2 ms`) | 3.73% (`26.1 ms`) | 3.46% (`26.1 ms`) | `6,667` (`111`/tok) | `3.4–4.3 µs` |
| `topk_moe_cuda<128, true>` | 1.54% (`9.9 ms`) | 1.43% (`10.0 ms`) | 1.32% (`10.0 ms`) | `2,832` (`47`/tok) | `3.5 µs` |
| `short_conv` + `short_conv_moe` + `qkv_fwht_set_rows` + `situ` + `k16_sinks` | 5.39% (`34.8 ms`) | 5.00% (`35.0 ms`) | 4.62% (`34.9 ms`) | `15,576` (`260`/tok) | `1.6–3.4 µs` |
| **Launch Gap (wall vs kernel sum, traced)** | **29.96%** (`4.60 ms/tok`) | **28.83%** (`4.73 ms/tok`) | **27.77%** (`4.84 ms/tok`) | `58.2%` `< 5 µs` | `39.9%` `< 3 µs` |

### Measured Prefill Breakdown (`p2048 @ d8k`, `2,350.25 tok/s`, `5,799` Dispatches, `776.91 ms` GPU)

- **`mul_mat_q` = `52.47%` (`407.63 ms`, `672` calls):** All IQ weight types (`IQ3_S` `10.64%`, `IQ3_XXS` `6.54%`, `IQ2_S` `4.86%`, `IQ4_NL` `4.51%`, `IQ2_XXS` `4.02%`, `IQ2_XS` `3.77%`, `IQ1_S` `1.75%` = **`36.1%` of total prefill GPU time**) execute at tile width **`mmq_x = 64`** (`0.92–2.50 ms`/call), whereas K-quants (`Q6_K`, `Q5_K`, `Q4_K`) run at **`mmq_x = 128`** (`0.19–0.34 ms`/call).
- **`flash_attn_ext_f16<128, 128, 16, 4, F16, F16, true>` = `24.32%` (`188.92 ms`, `96` calls, `1,968 µs`/call):** Single largest prefill attention kernel (`ncols1=16, ncols2=4`).
- **`rocBLAS` BF16/F16 GEMMs = `4.49%` (`34.96 ms`, `672` calls)**; `situ_f32_vec4` (`2.18%`), `mul_mat_k16_l2_clip` (`1.83%`), `moe_weighted_reduction` (`1.71%`).

### Ranked V21 Optimization Candidates (From Measured `rocprofv3` Data)

1. **V21-A (Decode Launch Overhead & Router Fusion):** `58.2%` of decode dispatches are `< 5 µs` (`1,310`/tok). Fusing the `47` back-to-back **`mul_mat_vec_f<f32>` (MoE router GEMV) + `topk_moe_cuda<128, true>`** pairs (`2.8%`–`3.0%` GPU + `47` launches/tok saved) and auditing HIP Graph eligibility for recurrent Inkling 2 decode loops are the highest-leverage decode-latency targets.
2. **V21-B (Long-Context `d48k`–`d90k` Decode Attention):** `flash_attn_ext_vec<128, 3, Q8_0, Q4_0>` grows to **`19.83%`** (`2.50 ms/tok`) at `d90k` (`+0.86%` combine = `20.7%`). Tuning split-K partition count / Q4_0 V dequant vectorization on `gfx1201` directly improves 48K–90K token generation speed.
3. **V21-C (Prefill `p2048` IQ MMQ `mmq_x=128` + `flash_attn_ext_f16` RDNA4 WMMA Tile Tuning):** Lifting IQ-quant `mul_mat_q` tiles from `mmq_x = 64` → `128` (zero-spill verified) and tuning `flash_attn_ext_f16` (`ncols1`/`ncols2`) directly targets **`60%+`** of prefill GPU time (`36.1%` IQ MMQ + `24.3%` FA).
