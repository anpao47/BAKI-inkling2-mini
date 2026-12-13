# BAKI Inkling 2 Mini — V20.2 100% Backend-Ops Promotion & Track B Pre-Staging Calibration

**Date:** 2026-12-13  
**Promoted Release:** **V20.2** (`cand24_v20_2_ops100_gfx1201`, Build `247`, commit `ea3d155fd8c142bfba0de0cd121b799b88fb793a`)  
**Previous Release (Immutable, Preserved):** **V20.1** (`cand23_v20_1_soundness_gfx1201`, Build `245`, commit `52029198e1ae81468cad435fc11bcd8780a9aae3`)  
**Rollback Script:** `scripts/rollback_daily_to_v20_1.sh`  
**Structured Evidence:** [`v20_2_ops100_summary.json`](../v20_2_release/v20_2_ops100_summary.json) · Patches: [`v20_2_release/patches/`](../v20_2_release/patches/) · Track B Prep: [`v22_trackb_prep/`](../v22_trackb_prep/)

---

## Part 1 — V20.2 Promotion: Fixing All 37 Pre-Existing `test-backend-ops` Failures (`23,314 / 23,314`)

During V20.1 verification, 37 pre-existing `test-backend-ops` failures on `ROCm0` (all verified pre-existing identically in immutable V20 `710d26606`) were isolated to two exact root causes, fixed atomically in GYLF `neon-bonsai-lab` on branch `v20.2-ops100-fix` (not pushed to any `llama.cpp` remote), SFTP-transferred (`29/29` SHA-256 verified), and promoted after passing the full ABBA gate:

1. **Swapped Strides in WMMA `MUL_MAT_ID` `id < 0` Zeroing ([`0001-ggml-cuda-fix-swapped-dst-channel-col-strides-mmq-few.patch`](../v20_2_release/patches/0001-ggml-cuda-fix-swapped-dst-channel-col-strides-mmq-few.patch), `b318b431a`, `mmq-few.cu`):**
   - `quantize_topk_moe_mmq_few_wmma_id_q8_1_cuda` and `quantize_mmq_few_wmma_id_q8_1_cuda` received `(nb2/sizeof(float), nb1/sizeof(float))` instead of `(nb1/sizeof(float), nb2/sizeof(float))`, causing skipped (`id == -1`) slots to zero transposed offsets and leave the actual skipped slot uninitialized (`NaN`).
   - Clears all **14 `MUL_MAT_FUSION` `iq2_xxs` (`m=8, use_id=1, skip=1`) failures** (`1,955 / 1,955` PASS).
2. **Planar `DEPTH_MIX` Consumer Verification ([`0002-ggml-cuda-require-tracked-view-cont-planar-depth-mix.patch`](../v20_2_release/patches/0002-ggml-cuda-require-tracked-view-cont-planar-depth-mix.patch), `ea3d155fd`, `fusion.cu`):**
   - `ggml_cuda_planar_depth_mix_prepare` enabled planar `[n, T, Q]` output on `Q > 1` `mm2` even when `mm2` had zero `VIEW -> CONT` consumers (e.g., standalone graph outputs in `test_depth_mix`), corrupting `[Q, n, T]` layout.
   - Added `has_cont_consumer` tracking and `cont_uses == 0` invalidation so planar layout is enabled strictly when every `Q` slice is consumed by tracked `VIEW -> CONT` nodes (preserving 100% fusion on live Inkling 2).
   - Clears all **23 `DEPTH_MIX` `Q >= 2` failures** (`44 / 44` PASS).

### V20.2 Hardware Verification & Repaired ABBA Scorecard (`V20.1 52029198e` vs `V20.2 ea3d155fd`)

- **Full `test-backend-ops` (`ROCm0`):** **`23,314 / 23,314` PASS (`100.00%`, `0` failures, `3/3` backends passed)**.
- **`test-qkv-conv-soundness`:** **`58 / 58` PASS** (vs V20.1 unfused reference).
- **`test-chat` / MUSA (`-DGGML_USE_MUSA`) / Wave64 (`--offload-arch=gfx90a`):** **PASS / PASS / PASS**; **`0 B` spill** on `mmq-few.cu.o` and `fusion.cu.o`.
- **Live Inkling 2 `rocprofv3` dispatches:** Confirmed full fusion retained (`depth_mix_f32=17029`, `qkv_conv_fwht_set_rows_f32=8529`, `mul_mat_q_few_wmma=830`, `quantize_topk_moe_mmq_few_wmma_id_q8_1=45`).
- **Repaired ABBA (`scripts/v10_bench_harness.py --mode abba`, `A = V20.1`, `B = V20.2`):**
  - `promotion_pass=true`, `all_arms_ok=true`, `div_metrics_complete=true`, `probes_gate_ok=true`.
  - **KLD (`B1` vs `A1`):** **`8 / 8` exact top-1**, **`mean_kl_top16 = 0.00000000`**, **`max_kl_top16 = 0.00000000`**, **`max_abs_top1_lp_diff = 0.00000000`**, bit-identical decode SHAs across all 4 arms at `d8k` (`5288e284debf5e28`), `d48k` (`2a10c2afcb720673`), and `d90k` (`d74bad7641b9be3c`).
  - **Performance & Memory:** Full parity (`d90k_tg_tok_s +0.04%` at `87.91` tok/s, `div_j_per_tok +0.35%` at `2.1939` J/tok, `div_aggregate_decode_tok_s -0.07%` at `99.22` tok/s, `warm_total_wall_s -0.11%`, `min_free_vram_mib = 1,934.56 MiB`, `gtt_delta_mib = 14.19 MiB`).
- **Post-Promotion Smoke:** Verified live `eval_server.sh start daily96k` runs `cand24_v20_2_ops100_gfx1201/bin/llama-server` on `:8091` (`98,304` ctx, `14,045.55 MiB` VRAM, `/health` OK) and executed a sustained 12.5-minute multi-step agentic workload cleanly back to `57.14 MiB` idle VRAM and `port_8091=CLOSED`.

---

## Part 2 — Track B Pre-Staging & Historical `m50` Blinded Reviewer Calibration A/B

While DISIRI integration / frozen `P0` patch batches remain pending, all BAKI-side Track B infrastructure was built, unit-tested, and calibrated **strictly on historical `m50` patches** so `trackb30` remains **100% frozen and unseen**:

1. **Frozen Disjoint `trackb30` Manifest ([`build_trackb30_manifest.py`](../scripts/build_trackb30_manifest.py), [`trackb30_manifest_summary.json`](../v22_trackb_prep/trackb30_manifest_summary.json)):**
   - **`30 / 30` strict `SKIP != PASS` gold-verified**, **`0` overlap** with `m50` (50), `holdout50` (50), `multirepo23` (23), and `blind25` (25) (`148` excluded).
   - SHA-256: `6e932d546de074a9906c8c09d6f829a2356d9cda600e8c91b72f220a00cd4c02` (`29` Django + `1` SymPy; `6` `<15 min`, `21` `15 min–1h`, `3` `1–4h`; `90` candidates rejected under strict `SKIP != PASS` with zero relaxation).
2. **Blinded Read-Only Reviewer Harness & Unit Tests ([`run_track11_blind_reviewer_v22.py`](../scripts/run_track11_blind_reviewer_v22.py), [`test_trackb_reviewer.py`](../scripts/test_trackb_reviewer.py)):**
   - Zero-leakage `sanitize_task_for_review`, independent read-only tool enforcement, hard-locked `coding_step_nudge_mode="off"` and `auto_escalate_coding_effort=False`, `:9119` protection, strict `ACCEPT | ABSTAIN | DEFECT` JSON contract with auto-downgrade on incomplete/nonexistent-file findings, `SyncGpuGuard`, pluggable `--reviser-url` / `--frozen-p1`, and paired McNemar / keep-vs-control scorecard.
   - **`47 / 47` offline unit tests PASS** (`test_baki_inkling_budget.py` + `test_v21_audit_fixes.py` + `test_trackb_reviewer.py`).
3. **Paired `m50` Calibration A/B (`n = 12`: `6` Clean Passing + `6` Subtle Failing Historical `m50` Patches; `trackb30` Untouched):**
   - **Arm A (Static-Only, V20.1):** [`m50_reviewer_calibration_summary.json`](../v22_trackb_prep/m50_reviewer_calibration_summary.json)
   - **Arm B (`--allow-readonly-test`, V20.2):** [`m50_reviewer_calibration_readonly_test_summary.json`](../v22_trackb_prep/m50_reviewer_calibration_readonly_test_summary.json)

| Metric | Arm A: Static-Only (`V20.1`) | Arm B: `--allow-readonly-test` (`V20.2`) |
|---|---:|---:|
| Clean `P0` False Alarms (`n=6`) | `1 / 6` (`16.67%`) | `2 / 6` (`33.33%`) |
| Failing `P0` True Defect Catches (`n=6`) | `0 / 6` (`0.00%`) | `1 / 6` (`16.67%`) |
| `DEFECT` Precision (`TP / (TP + FP)`) | `0 / 1` (`0.0%`) | `1 / 3` (`33.3%`) |
| Severe Misses (`high`-conf `ACCEPT` on failing `P0`) | `2 / 6` (`33.33%`) | `3 / 6` (`50.00%`) |
| Abstentions (`ABSTAIN`) | `3 / 12` (`25.0%`) | `4 / 12` (`33.33%`) |
| `DEFECT` Citation Validity / Edit Nudges / RO Blocks | `100%` / `0` / `0` | `100%` / `0` / `0` |
| Review Latency (`p50` / `p95`) | `41.76 s` / `74.66 s` | `55.20 s` / `98.16 s` |
| Energy (`mean J/review` / total `kJ`) | `7,582.29 J` / `90.99 kJ` | `8,368.91 J` / `100.43 kJ` |
| GPU Guard (`peak junc` / `mem` / `min free VRAM` / pauses) | `79 °C` / `80 °C` / `1931.39 MiB` / `0` | `77 °C` / `78 °C` / `1936.03 MiB` / `0` |

### Calibration Takeaway for Future Track B Live Trial

Both arms safely obeyed all thermal, VRAM, read-only, and anti-nudge invariants (`0` nudges, `0` readonly violations, `100%` citation validity, `0` leftover sandboxes), and `--allow-readonly-test` successfully lifted true defect detection from `0/6` to `1/6`. However, unconstrained `DEFECT` emission on subtle model-generated patches still produced **more false alarms (`2/6`) than true catches (`1/6`)** (`33.3%` `DEFECT` precision). Before running a live DISIRI + BAKI trial on `trackb30`, `DEFECT` emission should either be mechanically gated on a verified failing command/assertion executed inside `run_readonly_test` (requiring observed exit code `!= 0` on `base_commit + P0`) or the simpler DISIRI-only control should be retained.
