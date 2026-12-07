# V12 Next-Stage Execution Handoff Package — Budget Validation, Multi-Turn Agentic Qualification, & Upstream PR Series (2026-12-07)

**Starting Baseline (Verified & Pushed `efc6b1f`):**
- **Promoted Runtime:** Immutable **V12 (`v12_kvfwht_copyelide_concatrms_gfx1201`, commit `25cbf7eff`, build `12878`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`).
- **Completed Evaluation Record (`13,645 / 13,645` completions, `0` failures, `0` thermal pauses):** See [`docs/V12-EVAL-REPORT-2026-12-06.md`](V12-EVAL-REPORT-2026-12-06.md).
- **Active Automatic Thinking-Budget Guardrails (Live-Verified 2026-12-07):**
  - **Layer 1 (Hermes Plugin):** [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) installed & enabled at `~/.hermes/plugins/baki-inkling-budget/` (`llm_request` middleware: `minimal/low -> budget 2048`, `medium -> budget 2048`, `high/xhigh -> budget 4096` [`2048` with tools], greedy `temp=0 -> 0.6/0.95` lift, `max_tokens >= budget + 1536` floor).
  - **Layer 2 (Server Safety Net):** `--reasoning-budget 4096 --reasoning-budget-message ...` wired into BAKI V12 `.env` profiles (`v12_profile_96k_b2048_ub1024_default.env`, `128k`, `64k`), `eval_server.sh`, and `~/.local/share/hermes-inference-ui/run-model`.
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM.

---

## Hard Operational Guardrails (All Stages A–C)

1. **Single GPU job at a time on BAKI.** Manage port `8091` strictly via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` (always wrap runs with `trap "$EVAL/eval_server.sh stop" EXIT`). Never touch live Hermes `:9119`, inactive `hermes-inference-model.service`, or immutable V1–V12 releases (`candidates/cand14_v12_*` and `releases/v12_*` stay read-only).
2. **Respect the Campaign 9 STOP boundary.** Do **not** override Campaign 9 STOP, modify frozen V3 (`6117d0628`), or run scored Campaign 10 attempts until GYLF's isolated one-use admission proof described in [`docs/CAMPAIGN10-REENTRY-OFFLINE-2026-12-02.md`](CAMPAIGN10-REENTRY-OFFLINE-2026-12-02.md) is frozen and independently reviewed. All Stage B Hermes testing runs strictly in isolated fixture mode on port `8091`.
3. **Thermal & VRAM guards:** Keep `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU batches and verify `min_vram_free_mib >= 1,000 MiB` (`daily96k` / `long128k`) and post-run recovery to `~57 MiB`.
4. **Repo hygiene:** Commit documentation, sanitized summaries, scripts, and plugin source only — zero raw JSONL dumps, binaries, GGUF weights, or credentials.

---

## Recommended Execution Order (`Stage A -> Stage B -> Stage C`)

| Stage | Goal | Est. Time | Why This Order |
|---|---|---:|---|
| **Stage A** | Close remaining two clipped eval cells (`MMLU-Pro high` + `RULER cwe`) using native V12 `reasoning_budget_tokens` | `~45–90 min` | Fastest feedback, reuses existing `inkling2-v12-eval` scripts immediately, completes the V12 eval matrix before moving on |
| **Stage B** | Multi-turn agentic qualification (`BFCL v3 Multi-Turn` + isolated Hermes + `baki-inkling-budget` live multi-turn smoke) | `~2–3 h` | Highest practical value for daily Hermes use; validates stateful multi-turn tool loops & middleware under real multi-step trajectories |
| **Stage C** | Upstream `ggml-org/llama.cpp` PR series (V6–V12 RDNA 4 & Inkling 2 kernels) | `~3–5 h` | Highest long-term maintenance ROI; builds on `neon-bonsai-lab` (`-j3`) + verifies on BAKI RX 9070 without interfering with Stage A/B eval data |

---

## Stage A — Targeted Validation of `baki-inkling-budget` on `MMLU-Pro` & `RULER cwe`

### Objective
In our 2026-12-07 A/B study, single-pass native V12 `reasoning_budget_tokens` + `temp=0.6` lifted `IFEval high` from `74.86% -> 91.87%` (`0` empty replies) and `GPQA-Diamond high` from `39.90% -> 73.23%` (`0%` truncation). Two suites from Phases 3 & 5 still had clipped thinking baselines:
- **`MMLU-Pro high`:** `64.71%` raw (`27.79%` truncated, `law` dropped `57% -> 17%`), while non-truncated scored **`89.61%`**.
- **`RULER cwe`:** `0.0%` across `8K–120K` because counting-reasoning exceeded the `512`-token cap (and `word_bank` capped `cwe` prompts at `~44.8K` tokens on `64K–120K`).

### Concrete Execution Plan
1. **A1 — `MMLU-Pro` (`high 0.9`, `temp=0.6, top_p=0.95`, `reasoning_budget_tokens=2048`, `max_tokens=3584`):**
   - Server profile: `eval32k_2slot` (`concurrency=2`).
   - Write `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/scripts/run_stageA_budget_validation.py` reusing `build_mmlu_pro_tasks` (`run_phase3.py`) and `grade_mcq` (`grade_phase3.py`).
   - Run a fast 3-category gate first (`law`, `engineering`, `philosophy`, `n=300`, `~20 min`). If `law` recovers cleanly (`>= 55%` with `trunc < 3%`), run the remaining `1,100` categories to complete the full stratified `1,400` (`results/stageA/mmlu_pro_1400_high_t06_budget2k.jsonl`).
   - Compare directly against Phase 3 baselines (`minimal 76.29%`, `high greedy 64.71%`) on overall accuracy, per-category breakdown, truncation rate, DSpark acceptance, and `E_task` (Joules/problem).
2. **A2 — `RULER cwe` Recovery Check (`8K`, `16K`, `32K`, `48K`, `64K`, `88K`):**
   - Server profile: `daily96k` (`concurrency=1`).
   - Expand `RulerDataPool.word_bank` from `4,000` -> `15,000` deterministic words so `64K` and `88K` `cwe` prompts hit their true target token counts (`~63K` and `~86K`).
   - Run `cwe` (`4` samples at `8K/16K`, `3` at `32K/48K`, `2` at `64K/88K` = `18` prompts total, `~12 min`) with `effort="minimal"`, `temp=0.6`, `reasoning_budget_tokens=384`, `max_tokens=768`, plus `reasoning_budget_message`.
   - Grade with `grade_phase5.py`'s exact `score_item` logic and compute updated 13-task RULER overall scores.
3. **Stage A Deliverable & Exit Criteria:**
   - Append Stage A results to [`docs/V12-EVAL-REPORT-2026-12-06.md`](V12-EVAL-REPORT-2026-12-06.md) and update [`README.md`](../README.md).
   - Verify `port_8091=CLOSED`, `port_9119=OPEN`, `card1` VRAM `~57 MiB`.

---

## Stage B — Multi-Turn Agentic Qualification (`BFCL v3 Multi-Turn` + Hermes Middleware Smoke)

### Objective
Single-turn benchmarks are now thoroughly characterized. Stage B evaluates **stateful multi-turn tool execution, missing-function/missing-parameter recovery, and end-to-end Hermes `baki-inkling-budget` middleware behavior** under realistic multi-turn trajectories.

### Concrete Execution Plan
1. **B1 — `BFCL v3 Multi-Turn` (`800` multi-turn sessions across 4 official subsets):**
   - Official datasets already verified on HuggingFace (`gorilla-llm/Berkeley-Function-Calling-Leaderboard`):
     - `BFCL_v3_multi_turn_base.json` (`n=200`)
     - `BFCL_v3_multi_turn_miss_func.json` (`n=200`)
     - `BFCL_v3_multi_turn_miss_param.json` (`n=200`)
     - `BFCL_v3_multi_turn_long_context.json` (`n=200`)
     - Ground truth under `possible_answer/BFCL_v3_multi_turn_*.json`.
   - **Execution harness:** Install or vendor BFCL's stateful Python multi-turn environment handlers (`GorillaFileSystem`, `MathAPI`, `MessageAPI`, `PostingAPI`, `TicketAPI`, `TradingBot`, `TravelAPI`, `VehicleControlAPI`) into the isolated eval venv (`/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/.venv`) so every tool call executes against real stateful Python objects and feeds tool results back across turns!
   - **Server profiles & modes:**
     - Run `base`, `miss_func`, `miss_param` on `eval32k_2slot` (`concurrency=2`) and `long_context` on `daily96k` (`concurrency=1`) so long multi-turn histories never clip.
     - **Primary mode:** `effort="minimal"`, `temp=0.6, top_p=0.95`, `reasoning_budget_tokens=2048` (exact BAKI daily Hermes + `baki-inkling-budget` policy!).
     - **Targeted comparison:** Re-run `miss_func` & `miss_param` (`n=400`) at `effort="high"`, `temp=0.6`, `reasoning_budget_tokens=2048` (matching `baki-inkling-budget`'s `high_tool_budget_tokens=2048` rule) to measure whether elevated effort helps or hurts multi-turn recovery.
   - **Grading:** Official BFCL state-based + response-based multi-turn check (final environment state equality + per-turn valid execution), logging per-subset accuracy, mean turns/session, JSON/tool error count, prefix-cache hit ratio (`cache_n`), DSpark acceptance, and GPU Joules/session.
2. **B2 — Isolated Hermes + `baki-inkling-budget` Live Multi-Turn Qualification Smoke:**
   - Start V12 `daily96k` on port `8091` via `eval_server.sh start daily96k`.
   - Run an isolated Hermes agent test script (using `config/hermes_baseline.yaml`-style isolated mock/sandbox tools, pointing `base_url=http://127.0.0.1:8091/v1`, **zero** production data, **zero** edits to `:9119`) covering:
     1. Multi-turn coding & shell-tool debugging loop at default `minimal (0.1)` — verify `baki-inkling-budget` trace fires (`effort=minimal,budget=2048`), tool calls succeed cleanly, and prefix-cache `cache_n` stays high across turns.
     2. Escalated `/reasoning high` (both non-tool deep analysis -> `budget=4096, max_tokens >= 5632` and tool-attached debugging -> `budget=2048, max_tokens >= 3584`) with intentional greedy `temp=0.0` input to confirm live automatic lift to `temp=0.6, top_p=0.95` and `0` empty responses.
     3. Verify `min_vram_free_mib >= 1,900 MiB`, `0` VRAM leak, and clean stop to `~57 MiB`.
   - *(Note on Campaign 10 formal gate: keep Campaign 9 STOP intact; if the operator later wants to progress Campaign 10 controlled re-entry, execute the isolated GYLF synthetic crash/contender proof per [`docs/CAMPAIGN10-REENTRY-OFFLINE-2026-12-02.md`](CAMPAIGN10-REENTRY-OFFLINE-2026-12-02.md) as its own separate offline package.)*
3. **Stage B Deliverable & Exit Criteria:**
   - Write sanitized report `docs/V12-MULTITURN-AGENTIC-REPORT-<date>.md` and update `README.md`.
   - Verify `port_8091=CLOSED`, `port_9119=OPEN`, `card1` VRAM `~57 MiB`.

---

## Stage C — Upstream `ggml-org/llama.cpp` PR Series (V6–V12 RDNA 4 & Inkling 2 Kernels)

### Objective
Eliminate long-term rebase debt on our local V12 fork (`25cbf7eff`) by packaging the verified, bit-exact, `0 B`-spill V6–V12 kernel patches into clean, atomic, reviewer-friendly upstream PR branches rebased on current `ggml-org/llama.cpp` `master`.

### Ordered PR Stack (Lowest Friction / Zero Dependencies -> Stacked Inkling 2 Fusions)

| PR | Patch File(s) in This Repo | Scope | Risk / Dependencies | Key Evidence |
|---|---|---|---|---|
| **PR-0** *(Open First)* | [`v12_release/v12_phase12d_barrier_stream_fix.patch`](../v12_release/v12_phase12d_barrier_stream_fix.patch) | Fix `loop_ctrl_get_barrier` first-launch stream race (`cudaMemset` -> `cudaMemsetAsync(..., stream)` in `inkling2.cu`) | **Standalone 2 KB bugfix**, zero dependencies | Eliminates startup race on `cudaStreamNonBlocking` |
| **PR-1** | [`v6_release/v6_phase6b2_prefill_vec4.patch`](../v6_release/v6_phase6b2_prefill_vec4.patch) | `float4` vectorization for `cpy_f32` (incl. `ne00=1` strided gathers), `k_bin_bcast`, `situ_f32`, `moe_weighted_reduction_f32` | **Clean on master**, zero BAKI env vars | `-30–36%` elementwise/copy kernels, `+2.5%` cold 8K/16K PP, bit-exact |
| **PR-2** | [`v6_release/v6_phase6c2_rdna4_mmvq_mmq.patch`](../v6_release/v6_phase6c2_rdna4_mmvq_mmq.patch) + [`v9_release/v9_phase9c1_iq4nl_mmvq_rpb8.patch`](../v9_release/v9_phase9c1_iq4nl_mmvq_rpb8.patch) + [`v9_release/v9_phase9c2_fast_iq_sign_neg_int2.patch`](../v9_release/v9_phase9c2_fast_iq_sign_neg_int2.patch) | RDNA 4 `IQ2_XS J=16` `0 B` spill (`unroll 2`), `MMVQ rpb=2/4/8` (`IQ4_NL`), fast IQ sign/negation (`int2`) | Strip BAKI env toggles; independent of Inkling 2 | `256 VGPR / 16 B spill -> 152 VGPR / 0 B spill`; `MUL_MAT`/`MUL_MAT_ID` 100% PASS |
| **PR-3** | [`v10_release/v10_phase10c1_wmma_moe_fastiq.patch`](../v10_release/v10_phase10c1_wmma_moe_fastiq.patch) + [`v10_release/v10_phase10a2_pad_k16_elision.patch`](../v10_release/v10_phase10a2_pad_k16_elision.patch) | RDNA 4 WMMA `mmq-few` for `IQ3_S`/`IQ3_XXS`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` row-split `MUL_MAT_ID` (`0 B` spill) + `PAD` K16 elision | Supersedes experimental V7 7d; strip debug env vars | `-24%` MoE `gate_up` kernels, `+5.5%` `pp5 @ d8192`, `0 B` spill |
| **PR-4** | [`v7_release/v7_from_v6.patch`](../v7_release/v7_from_v6.patch) + [`v8_release/v8_phase8c_native_qkv_fa.patch`](../v8_release/v8_phase8c_native_qkv_fa.patch) + [`v10_release/v10_phase10c2_swa_native_qkv_fa.patch`](../v10_release/v10_phase10c2_swa_native_qkv_fa.patch) | Inkling 2 `loop_ctrl` apply fusions + indexed-bias FA `table-sinks` fold + native QKV FlashAttention (global & SWA) | Apply after PR-1 (`situ_f32_vec4`); keep HIP FMA-contraction & overlap guards | `+4.2–5.0%` cold PP, `4425/4425` `FLASH_ATTN_EXT`, 100% bit-exact |
| **PR-5** | [`v9_release/v9_phase9b1_planar_depth_mix.patch`](../v9_release/v9_phase9b1_planar_depth_mix.patch) + [`v9_release/v9_phase9b3_k16_rel_bias_gemm.patch`](../v9_release/v9_phase9b3_k16_rel_bias_gemm.patch) + [`v11_release/v11_from_v10.patch`](../v11_release/v11_from_v10.patch) *(split into 2–3 sub-PRs)* | Planar `depth_mix` + `K16` rel-bias GEMM + V11 Q8 cache / `RMS_NORM+MUL+Q8` / fused `loop_ctrl` / FWHT fusions / short-conv prefill | Split V11 cleanly: (5a) generic Q8 cache + `RMS_NORM+MUL+Q8`, (5b) Inkling 2 planar `depth_mix` + `loop_ctrl` + FWHT + short-conv | Major decode/prefill dispatch cuts, `0 B` spill, bit-exact |
| **PR-6** | [`v12_release/v12_phase12a_fwht_set_rows.patch`](../v12_release/v12_phase12a_fwht_set_rows.patch) + [`v12_release/v12_phase12b_q1_cont_elide.patch`](../v12_release/v12_phase12b_q1_cont_elide.patch) + [`v12_release/v12_phase12c_concat_rms_norm.patch`](../v12_release/v12_phase12c_concat_rms_norm.patch) | Fused KV `l2_clip/rms_norm + FWHT + SET_ROWS` (`Q8_0`/`Q4_0`/`F16`), `Q=1 depth_mix` `CONT` elision, prefill `CONCAT+RMS_NORM` | Apply after PR-5; strip `GGML_CUDA_*_DISABLE` ablation vars if requested by reviewers | `-157` dispatches/step decode, `-259`/pass prefill, `0 B` spill, `0.00000000` bit-exact |

### Per-PR Verification Gate (Required Before Opening Any PR)
1. **Clean Rebase & Hygiene:** Clone/fetch fresh `ggml-org/llama.cpp` `origin/master` into a separate staging clone (never touch `inkling2-baki-starter-kit`'s frozen build tree!), apply patch cleanly, remove BAKI-only ablation env vars unless explicitly upstream-friendly, verify `clang-format` / upstream style, and check CUDA `#ifdef` guards compile cleanly even without HIP.
2. **Build (`neon-bonsai-lab`, `-j3` max) & BAKI RX 9070 Verification:**
   ```bash
   cmake --build build --target llama-bench test-backend-ops -j3
   ./build/bin/test-backend-ops test -b ROCm0 -o <TOUCHED_OPS>
   # Verify 0 B register spill in gfx1201 ELF notes:
   llvm-objcopy --dump-section=.hip_fatbin=/tmp/fat.bin <OBJ>
   clang-offload-bundler --type=o --targets=hip-amdgcn-amd-amdhsa--gfx1201 --input=/tmp/fat.bin --output=/tmp/dev.o --unbundle
   llvm-readelf --notes /tmp/dev.o | grep -E '\.name:|\.vgpr_count:|\.private_segment_fixed_size:'
   # Before/after canonical llama-bench on BAKI (server stopped, ~57 MiB idle):
   ./build/bin/llama-bench -m /home/asens/.local/share/baki-inkling2/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
     -ngl 999 -fa 1 -b 2048 -ub 1024 -ctk q8_0 -ctv q4_0 -p 512,1024 -n 128 -d 0,8192 -r 5
   ```
3. **Human Review Before External Push:** Prepare local branches, PR titles/bodies, and benchmark tables in `docs/UPSTREAM-PR-PREP-V6-V12.md`; **do not open public PRs on `ggml-org/llama.cpp` without explicit user sign-off**.

---

## Quick-Start Commands for Next Session

```bash
EVAL=/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval
PY="$EVAL/.venv/bin/python"
REPO=/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo

# 1. Verify BAKI idle & Hermes plugin active before starting Stage A
"$EVAL/eval_server.sh" status
/home/asens/.local/bin/hermes plugins list | grep baki-inkling-budget || true

# 2. Always run GPU server phases inside a cleanup trap so port 8091 & VRAM auto-recover
#    Stage A1 (MMLU-Pro): eval32k_2slot  |  Stage A2 (RULER cwe): daily96k
#    Stage B1 (BFCL v3 Multi-Turn): eval32k_2slot + daily96k
#    Stage B2 (Isolated Hermes live smoke): daily96k
#    Stage C  (Upstream PR verification): port 8091 CLOSED (~57 MiB idle)
```
