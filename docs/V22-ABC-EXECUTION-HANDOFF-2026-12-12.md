# BAKI Inkling 2 Mini — V22 Execution Handoff Package (`A → C → B`)

**Date:** 2026-12-12 · **Target Platform:** BAKI (`RX 9070`, `gfx1201`, `16,304 MiB` VRAM) + GYLF (`neon-bonsai-lab` ROCm build VM)  
**Recommended Execution Order:** **Track A (Sync & Lock Baseline)** → **Track C (Engine Soundness & Portability on GYLF + Bounded BAKI Gate)** → **Track B (Blinded DISIRI + BAKI Reviewer Role Trial)**

---

## Why `A → C → B` Is the Right Order

1. **Track A first (~5 min, CPU-only, zero risk):** Publishes our 3 verified local commits (`915ea86`, `0843aa7`, `5b741d6`, plus this handoff) to `origin/main` so GYLF, BAKI, DISIRI, and URI all operate from the exact same audited baseline (33/33 offline unit tests passing, sanitized JSON summaries only, zero raw JSONLs/logs/credentials).
2. **Track C second (~1.5–2.5 h, GYLF build VM + short BAKI `:8091` gate):** Self-contained with zero external workflow dependencies. Resolves the confirmed latent deferred-conv soundness bug in V20 patches `0001`/`0005` plus the `0003` MUSA and `0004` wave64 compile guards. Completing C before B ensures the DISIRI + BAKI reviewer trial runs on a 100% soundness-verified runtime (and prevents ever needing to re-run B after an engine fix). Promotion to daily V20.1 remains gated—if the fix is not promoted immediately, immutable V20 stays untouched.
3. **Track B third (~2–4 h, cross-agent trial):** Requires DISIRI-generated patches + clean controls + reviewer-profile wiring (`coding_step_nudge_mode: "off"`, `auto_escalate_coding_effort: false`). Directly tests BAKI's highest-value production role (blinded read-only code reviewer) now that solo blind restarts (`S4`/`plan2v2_A` on `blind25`) and static pairwise self-judging (`1C`) have been empirically ruled out.

---

## Verified Starting Baseline (Clean & Idle on BAKI)

| Item | Verified Reference |
|---|---|
| Local `main` HEAD *(before this doc commit)* | `5b741d6` (`3` commits ahead of `origin/main` `6930b7b`) |
| Promoted Daily Runtime | Immutable **V20** (`cand22_v20_wave4_fusions_gfx1201`, commit `710d266063b553a2fea179f54909605e5cadd0cd`, Build `242`, `daily96k`: `96K/b2048/ub1024`, `K=q8_0/V=q4_0`, adaptive DSpark `D4 -> D5 @ 32,768`, `--reasoning-budget 4096`) |
| Upstream `llama.cpp` Pin | `ggml-org/llama.cpp` @ `ebbaef190e5b4d930529f4bff61af9ed7020dfa7` |
| Middleware Plugin | `plugins/baki-inkling-budget/` (`v0.4.0`, exact host/port/model routing, read-only `diff`/`patch` review guard, `coding_step_nudge_mode: "auto"` default, `auto_escalate_coding_effort: false`) |
| Offline Verification Suite | **33/33 PASS** (`12/12` `scripts/test_baki_inkling_budget.py` + `21/21` `scripts/test_v21_audit_fixes.py`) |
| Selector & Blind25 Evidence | • Track 1A CPU-only: `75/100` (`seven_arm_v21_ref`), `75/100` (`v19_pool_5arm`), `72/100` (`v20_AB_2arm`), `16/23` (`multirepo23`) — [`v21_track1ac_selector_audit_summary.json`](../v21_release/v21_track1ac_selector_audit_summary.json)<br>• Component `1C` Pairwise Judge: **REJECTED** (`-2` on 7-arm, `0` on 5-arm, `-1` on 2-arm despite `75%–88%` swap agreement)<br>• Disjoint `blind25` (strict `SKIP != PASS`, end-to-end zero-leakage): Pass 1 `S1-v2` **`17/25` (`68.0%`) at `21.81 kJ/solve`**; zero-leakage router protected `100%` of Pass-1 passes (`0` regressions); blind retries (`S4`, `plan2v2_A`, 2-arm) gave `+0` net gain (`17/25` at `40.11–61.04 kJ/solve`) — [`v21_blind25_summary.json`](../v21_release/v21_blind25_summary.json) |
| BAKI Host State | `port_8091=CLOSED`, live Hermes `:9119=OPEN` (untouched), `card1` (`PCI 0000:03:00.0`) idle `57.14 MiB`, `0` sandboxes in `/tmp/baki_swebench_sandboxes/` |

### Mandatory Operating Guardrails (All Tracks)

1. **Host separation:** Develop, inspect C++/HIP source, maintain branches, and compile **exclusively inside GYLF's Multipass VM `neon-bonsai-lab`**. BAKI is strictly the physical GPU benchmark/evaluation host (`eval_server.sh` on `:8091` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT`, one GPU job at a time).
2. **Never touch live production:** Leave `:9119`, `hermes-inference-model.service`, drivers, OS/boot/ROCm settings, immutable releases `V2–V20`, manifests (`m50`, `holdout50`, `multirepo23`, `blind25`), prior JSONLs, and cached venvs untouched.
3. **Thermal & VRAM safety (`SyncGpuGuard`):** Pin `expected_pci_slot="0000:03:00.0"`, `min_vram_free_mib=1900.0` (`daily96k`), junction pause `89.0 °C` / abort `98.0 °C`, memory pause `92.0 °C`. Fail closed on missing/stale telemetry during preflight or cooldown. Verify recovery to measured idle baseline (`~57.14 MiB`) after every run.
4. **Repo hygiene & upstream gate:** Commit ONLY docs, sanitized JSON summaries, tests, and scripts to `BAKI-inkling2-mini-repo`—zero raw JSONLs, binaries, weights, logs, `.pyc`, or credentials. **NEVER** push to any `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without separate explicit operator authorization.

---

## Track A — Sync & Lock Baseline on `origin/main` (~5 min, CPU-Only)

**Goal:** Publish the audited P0/P1 fixes, 33 offline tests, Track 1A/1C verdict, `blind25` summary, and this V22 handoff cleanly to `origin/main` so every downstream host starts from one pinned SHA.

### Exact Preflight & Push Checklist
```bash
cd /home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo

# 1. Confirm clean working tree & review outgoing commits
git status --short --branch
git log --oneline origin/main..HEAD

# 2. Verify zero raw JSONLs, binaries, weights, logs, or secrets in outgoing commits
git diff --stat origin/main..HEAD
git diff --name-only origin/main..HEAD | grep -E '\.(jsonl|gguf|bin|so|pyc|log)$' && echo "ABORT: forbidden file" || echo "HYGIENE_OK"

# 3. Verify zero machine-local markdown links remain
python3 -IB -c '
import re
from pathlib import Path
bad = [str(p) for p in Path(".").rglob("*.md") if re.search(r"\]\((?:file://)?/home/asens", p.read_text(errors="replace"))]
assert not bad, f"Local links remain: {bad}"
print("LINKS_OK")
'

# 4. Run full offline unit test suite (33/33 must pass)
python3 -IB scripts/test_baki_inkling_budget.py
python3 -IB scripts/test_v21_audit_fixes.py

# 5. Push to origin/main ONLY after explicit operator confirmation
git push origin main
```

### Track A Stop / Acceptance Gate
- `origin/main` matches local `HEAD`, `33/33` tests pass, `HYGIENE_OK`, `LINKS_OK`, and `0` modifications to BAKI runtime/GPU.

---

## Track C — Engine Soundness & Portability Audit (`V20` Patches `0001`, `0003`, `0004`, `0005`) (~1.5–2.5 h)

**Goal:** Reproduce, fix, and verify the three concrete engine risks identified in the V20 patch stack (`v20_release/patches/`), keeping engine work completely isolated from Track B.

### Confirmed Technical Defects to Address (Inside GYLF `neon-bonsai-lab` Only)

1. **Defect C1 (Soundness — Patches `0001` & `0005`):**
   - **Root cause verified in code:** In `ggml/src/ggml-cuda/ggml-cuda.cu` (patch `0001`, around line 283 of the patch), graph execution skips `ggml_cuda_qkv_conv_flush_for_node(cuda_ctx, node)` whenever `node->op == GGML_OP_L2_NORM || node->op == GGML_OP_CONCAT`. Inside `ggml_cuda_try_fuse_l2_clip` (`ggml/src/ggml-cuda/fusion.cu`), `ggml_cuda_qkv_conv_flush_all(cuda_ctx)` is called **only inside the inner combined-QKV branch** (patch `0001` line 168).
   - **Failure mode:** If a deferred K/V `short_conv` is pending and the combined QKV fusion check fails (e.g., partial match, standalone K `L2_NORM + clip` fusion, or unsupported KV type), `ggml_cuda_try_fuse_l2_clip` can match a standalone `L2_NORM` fusion and return `nodes_to_skip > 0`, **executing the standalone normalization consumer before the deferred K/V `short_conv` producer has flushed**.
   - **Required fix:** Either:
     - *(Preferred, simplest & provably safe)* At every alternate exit / standalone fusion launch inside `ggml_cuda_try_fuse_l2_clip` (and any `GGML_OP_CONCAT` fusion path), call `ggml_cuda_qkv_conv_flush_for_node` (or `ggml_cuda_qkv_conv_flush_all`) **before** dispatching any non-combined consumer that reads or aliases a deferred entry; **AND** tighten deferral eligibility in `ggml_cuda_try_fuse_short_conv_impl` so deferral happens only when the full downstream QKV consumer chain is structurally verified.
     - Keep `GGML_CUDA_QKV_CONV_FUSE_DISABLE=1` intact as an unfused reference toggle.
2. **Defect C2 (MUSA Compile Guard — Patch `0003`):**
   - **Root cause verified in code:** In `ggml/src/ggml-cuda/mmq-few.cu` (patch `0003`, lines 120–134), `ggml_cuda_mul_mat_q_few_topk_moe(...)` was appended **after** `#endif // !defined(GGML_USE_MUSA)`, calling `mmq_few_use_wmma`, `ggml_cuda_should_use_mmq_few`, and `ggml_cuda_mul_mat_q_few_wmma` which are compiled out under `GGML_USE_MUSA`.
   - **Required fix:** Move `ggml_cuda_mul_mat_q_few_topk_moe` inside `#if !defined(GGML_USE_MUSA)` and provide a clean `#else` stub returning `false`. Verify with a syntax/preprocessor check `-DGGML_USE_MUSA` (compile-check only).
3. **Defect C3 (Wave64 Compatibility — Patch `0004`):**
   - **Root cause verified in code:** In `ggml/src/ggml-cuda/fwht.cu` (patch `0004`, line 117), `fwht_set_rows_f32` contains an unconditional `static_assert(warp_size == 32, ...)` even though `fusion.cu` and the host launcher check `warp_size != 32` at runtime. On wave64 HIP targets (`WARP_SIZE == 64`, e.g., CDNA `gfx90a`/`gfx942`), the file fails to compile.
   - **Required fix:** Guard the kernel body/instantiation with `#if !defined(GGML_USE_HIP) || WARP_SIZE == 32` (or `if constexpr (warp_size == 32)` with a clean `GGML_ABORT` / `return false` fallback on wave64), and compile-check for both `gfx1201` (wave32) and a wave64 target (e.g., `gfx90a` or `-DGGML_HIP_NO_VMM` syntax check) in `neon-bonsai-lab`.
4. **Profiler Symbol Hygiene (Diagnostic Check):**
   - Verify any `rocprofv3` kernel attribution scripts match exact full kernel symbols (avoiding substring double-counting between `qkv_conv_fwht_set_rows_f32` and `fwht_set_rows_f32`).

### Track C Verification & Hardware Gate (GYLF → SFTP `inkling-lab` → BAKI `:8091`)

1. **On GYLF (`neon-bonsai-lab`):**
   - Branch cleanly off V20 commit `710d266063b553a2fea179f54909605e5cadd0cd`.
   - Verify `0 B` private spill (`VGPR`/`SGPR`) across all modified `gfx1201` kernels.
   - Add/run a dedicated targeted C++ test (or `test-backend-ops` / custom graph harness) exercising all 4 paths across **both static and dynamic taps** with **`Ts = 1, 4, 5, 8, 9`**:
     1. Full combined QKV + conv fusion
     2. Deliberately broken/partial match (forces fallback from combined QKV to standalone `L2_NORM` fusion!)
     3. Standalone K normalization consumer
     4. Unfused reference (`GGML_CUDA_QKV_CONV_FUSE_DISABLE=1`)
   - Package reviewed binary + SHA-256 manifest and transfer via verified `inkling-lab` SFTP route to a fresh BAKI staging dir (`/home/asens/.gemini/antigravity/scratch/inkling2-v20_1-staging/`).
2. **On BAKI (`:8091`, one job at a time, wrapped in `trap stop EXIT`):**
   - Run the `Ts = 1, 4, 5, 8, 9` comparison checking exact K/V cache bytes, recurrent conv state, logits, and tokens (including request cancellation & slot reuse).
   - Run `test-backend-ops` (`100%` PASS) and `test-chat` (`100%` PASS).
   - Run our repaired **`scripts/v10_bench_harness.py --mode abba`** (which now enforces all 3 `div_*` metrics and `promotion_pass` across all 8 probes!) comparing V20 (`710d26606`) vs V20.1 candidate (`0.00000000` KLD, 8/8 top-1 exact, zero perf regression, `min_free >= 1,900 MiB`, exact VRAM recovery to `~57.14 MiB`).

### Track C Stop / Decision Gate
- **Report before promoting:** Record whether Defect C1 reproduced on hardware before the fix, confirm `0` divergence after the fix across all `Ts ∈ {1, 4, 5, 8, 9}` and partial-match cases, confirm MUSA & wave64 compile checks pass, and show the repaired ABBA `promotion_pass` scorecard.
- **Do NOT overwrite daily V20 or open upstream PRs** until the operator explicitly approves promotion of `V20.1` (with rollback script `rollback_daily_to_v20.sh`).

---

## Track B — Blinded DISIRI + BAKI Reviewer Role Trial (~2–4 h, Separate Operator Approval)

**Goal:** Measure whether BAKI (`Inkling-2-Mini-GSQ-RCO-IQ3_S` on V20/V20.1 `daily96k`) adds **net verified repairs** when operating in its intended production role: a **blinded, read-only code reviewer** auditing patches produced by DISIRI, with at most one DISIRI revision.

### Experimental Design (Strict Zero-Leakage, Paired Control)

1. **Freeze Disjoint Evaluation Set BEFORE Viewing Any Labels:**
   - Curate `n = 30` disjoint coding tasks (`0` overlap with `m50`, `holdout50`, `multirepo23`, and `blind25`) — or freeze a real representative DISIRI task batch with executable deterministic tests.
   - **Include clean controls:** Ensure the review set naturally contains BOTH **passing patches** (clean controls to measure false-alarm rate & revision regressions!) AND **failing/defective patches** (to measure true defect catch rate & net repairs!). Never filter the set by official grader outcome before review!
2. **Arm 0 (Control — DISIRI Only):**
   - DISIRI generates one frozen candidate patch `P0` per task (recorded with exact patch SHA, task metadata, and unmodified `base_commit`).
   - Freeze all `P0` patches to immutable read-only storage before any BAKI review begins.
3. **Arm 1 (Treatment — DISIRI + Blinded BAKI Review + At Most One DISIRI Revision):**
   - **BAKI Reviewer Configuration (Mandatory — Verified by P1.5 Tests):**
     - Approved local endpoint (`127.0.0.1:8091`), exact model alias (`Inkling-2-Mini-GSQ-RCO-IQ3_S`).
     - Middleware overrides for the reviewer profile: **`coding_step_nudge_mode: "off"`** and **`auto_escalate_coding_effort: false`** (never globally alter the coding default `"auto"`!).
     - **Enforce read-only tools independently** (`list_dir`, `read_file`, `search_code`, `view_diff`, plus optional read-only sandbox test execution in a disposable `git archive` checkout—NO `edit_file` or repo-mutating tools!).
     - Inputs strictly limited to: `problem_statement`, unmodified `base_commit` files/tests, and `P0`'s complete unified diff (never `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, gold `patch`, or whether `P0` passed!).
   - **Strict BAKI Structured Output Contract:**
     - BAKI must emit one of exactly three verdicts in structured JSON:
       1. `{"verdict": "ACCEPT", "confidence": "high"|"medium", "summary": "..."}` — keep `P0` unchanged.
       2. `{"verdict": "ABSTAIN", "reason": "..."}` — keep `P0` unchanged (no churn when uncertain).
       3. `{"verdict": "DEFECT", "findings": [{"file": "...", "lines": "...", "failure_condition": "...", "repro_or_test": "..."}]}` — must cite an exact file/line location, concrete failure condition, and minimal executable test/reproduction check! Any `DEFECT` missing those three fields is automatically downgraded to `ABSTAIN`.
   - **Bounded DISIRI Revision (At Most 1 Pass):**
     - Triggered **ONLY** when BAKI returns a valid `DEFECT` verdict.
     - DISIRI receives ONLY `problem_statement`, `P0`, and BAKI's structured `findings` (still zero gold leakage!) and produces `P1` (or retains `P0` if it disagrees with the finding).
   - **URI / Frontier Escalation Boundary:**
     - URI handles operational orchestration/logging only (no grading leakage); flag uncertain high-impact conflicts for frontier orchestrator review rather than forcing speculative edits.
4. **Independent Post-Freeze Strict Grading & Paired Metrics:**
   - Grade BOTH `P0` (Control) and final `P_final` (Treatment) identically on every task using strict grading (`SKIP != PASS`, private scratch, `SyncGpuGuard` active during BAKI inference).
   - Report all required decision metrics:
     - **Paired outcomes:** `both_pass`, `repaired` (`P0 fail -> P_final pass`), `regressed` (`P0 pass -> P_final fail`), `both_fail`, net verified repairs (`repaired - regressed`), Wilson 95% CIs, and exact paired McNemar `p`.
     - **Reviewer precision & safety:** False-alarm rate on clean `P0` patches (`DEFECT` rate on passing `P0`), severe miss count, abstention rate, and defect-citation validity rate.
     - **Latency & Energy:** BAKI review p50 / p95 latency, total integrated GPU joules (power integrated over wall time by phase), and **incremental joules per net verified repair** (`J / (repaired - regressed)`).

### Track B Promotion / Keep Decision Gate
Keep the **simpler DISIRI-only control** UNLESS **all three** hold on the frozen blind trial:
1. **Positive net verified repairs** (`repaired > regressed`, with clear direction on paired McNemar),
2. **Zero new severe regressions** (and bounded false-alarm rate on clean `P0` patches), and
3. **Latency and energy budgets hold** (`min_vram_free >= 1,900 MiB`, `peak_junction < 89 °C`, clean idle recovery, acceptable p95 review latency and incremental J/net fix).

If results are inconclusive (e.g., narrow positive delta with wide CI), expand the untouched sample rather than tuning on the already-graded tasks.

---

## Summary Execution Roadmap & Stop Points

| Order | Track | Primary Host | Est. Time | Hard Deliverable & Stop Gate |
|---|---|---|---:|---|
| **1** | **Track A** — Sync & Lock Baseline | BAKI (CPU) | `~5 min` | `33/33` tests pass, hygiene/link check clean, `origin/main` synced at latest audited SHA. |
| **2** | **Track C** — V20 Engine Soundness & Portability (`0001`/`0005`, `0003`, `0004`) | GYLF `neon-bonsai-lab` → BAKI `:8091` | `~1.5–2.5 h` | Repro + fix for deferred K/V conv fallback (`Ts=1,4,5,8,9`), MUSA & wave64 compile checks, repaired ABBA `promotion_pass`. **Stop before promoting V20.1 or pushing upstream.** |
| **3** | **Track B** — Blinded DISIRI + BAKI Reviewer Role Trial | DISIRI + BAKI `:8091` | `~2–4 h` | Disjoint frozen trial (`n >= 30` incl. clean controls), paired net repairs, false-alarm rate, p95 latency, J/net fix. **Stop at keep-vs-control gate.** |
