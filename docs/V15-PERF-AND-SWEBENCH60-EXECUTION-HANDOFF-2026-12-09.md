# V15 Performance Push (HIP Graphs + Draft/Fixup Kernels) & `SWE-bench 60%+` / Hermes Auto-Scaffolding Execution Handoff Package (2026-12-09)

**Starting Baseline (Verified `origin/main` `635ff08`, Clean & Idle):**
- **Promoted Daily Runtime:** Immutable **V14 (`v14_dspark_gqa_fattn_mmvq_gfx1201`, commit `e1e448dc7`, build `220`, stacked on V13 `0cedc1bbe` / `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024/D4`, `K=q8_0/V=q4_0`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V14-PROMOTION-2026-12-09.md`](V14-PROMOTION-2026-12-09.md) & [`v14_release/V14_SOURCE_AND_BUILD_PROVENANCE.md`](../v14_release/V14_SOURCE_AND_BUILD_PROVENANCE.md).
  - Live target+DSpark `rocprofv3` baseline: [`v14_release/v14_rocprof_summary.json`](../v14_release/v14_rocprof_summary.json).
  - Instant V13 rollback verified: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v13.sh` + `~/.local/share/hermes-inference-ui/run-model.v13.bak`.
- **Track 1 Coding-Scaffolding Baseline & Live Hermes Plugin (`v0.2.0`):**
  - Report: [`docs/V13-CODING-SCAFFOLDING-AB-2026-12-09.md`](V13-CODING-SCAFFOLDING-AB-2026-12-09.md) — **Arm S1 (`max_steps=28`, `minimal 0.1`, `[Step k/28 | remaining: R]` + edit nudge@16 + `list_dir`)** reached **`28/50` (`56.0%`, `+26.0 pp`, `p = 0.000977`, `27.47 kJ/solve`)**; **S2+S3** reached **`29/50` (`58.0%`)**.
  - Harness script: [`scripts/run_track1_scaffolding_ab.py`](../scripts/run_track1_scaffolding_ab.py) (resume-safe, real `hermes_cli.middleware.apply_llm_request_middleware`).
  - Middleware plugin: [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) (`v0.2.0`, synced to `~/.hermes/plugins/baki-inkling-budget/`, currently `coding_step_nudge_enabled: false` default).
  - Pre-built `SWE-bench Verified` 50-task assets ready on BAKI (zero redownload): manifest `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/swebench_verified_50_manifest.json`, 6 bare git mirrors (`mirrors/*.git`), 6 Python 3.10 `uv` venvs (`venvs/*`), and S1–S3 baseline JSONLs in `/home/asens/.gemini/antigravity/scratch/inkling2-v14-staging/stage_scaffolding/`.
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — cap builds strictly at **`-j3` max**; verify `df -h ~ >= 3 GiB` free before building). Active clean branch `v14-opt` (`e1e448dc7`) in `~/workspace/upstream-pr-staging/llama.cpp`, shared build dir `~/workspace/upstream-pr-staging/build-gfx1201` (already configured with `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`).
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM, `/tmp/baki_swebench_sandboxes/` empty.
- **Note on Upstream `llama.cpp` PRs (Decoupled Gate):** All 12 prepared PRs (`PR-1..PR-10` + `PR-4c` + `PR-Chat`) remain staged locally in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md). **Do NOT push to a `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without explicit user sign-off.**

---

## Hard Operational Guardrails (Both Tracks)

1. **Single GPU job at a time on BAKI.** Manage port `8091` strictly via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT` (or `abba_runner.ManagedServer`). Run CLI `llama-bench` / `test-backend-ops` / `rocprofv3` *only* when `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases or live Hermes `:9119`.** Immutable V2–V14 releases (`candidates/cand16_v14_*`, `releases/v14_*`, `candidates/cand15_v13_*`, etc.), live Hermes `:9119`, and inactive `hermes-inference-model.service` remain untouched unless a V15 candidate passes every promotion gate (Gates 1–6) and provides a tested `scripts/rollback_daily_to_v14.sh` + `run-model.v14.bak`.
3. **Thermal, VRAM, Sandbox, & Build-Host Safety:**
   - Keep `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce `min_vram_free_mib >= 1,900 MiB` (`daily96k`), `>= 1,000 MiB` (`long128k`), and post-run recovery to `~57.14 MiB`.
   - When using `llvm-objcopy --dump-section .hip_fatbin=... <lib>` to inspect ELF spills, **always pass `/dev/null` as the output path** so symlinks are never rewritten in place!
   - All `SWE-bench` runs must use ephemeral `git archive <base_commit>` + fresh `git init` sandboxes in `/tmp/baki_swebench_sandboxes/` (destroyed in `finally:`).
   - Strictly `-j3` max on `neon-bonsai-lab`; check `df -h ~` (`>= 3 GiB` free).
4. **Strict Single-Variable Discipline & Repo Hygiene:** Test one kernel or scaffolding variable at a time; revert any kernel change that introduces register spill (`> 0 B`), regresses another regime, or shifts `mean_kl` (`> 1e-4`). Commit docs, sanitized JSON summaries, patch files, and plugin/harness source ONLY — zero raw JSONL dumps, binaries, tarballs, weights, or credentials.

---

## Recommended Execution Order (`Track A (V15)` -> `Track B (SWE-bench 60%+)` or Independent)

| Track | Scope | Est. Time | Why This Order |
|---|---|---:|---|
| **Track A (V15 Kernels / Runtime)** | **HIP Graphs Diagnosis & Fix (`8.67 ms/cycle` host gap) + DSpark Draft `top_k_radix` / `Q8_0 M=5` / FA `<5,3>` Fixup** -> Full 6-Gate V15 Promotion | `~4–8 h` | If V15 promotes first (e.g., `+10%–20%` faster live decode via HIP Graphs + draft/fixup cuts), Track B immediately runs faster on V15 and gives a clean apples-to-apples V14 vs V15 real-world coding-agent wall-time & energy win! |
| **Track B (`SWE-bench 60%+` & Hermes `v0.3.0`)** | **S1-v2 Early-Nudge + `40`-Step Horizon + No-Test-Edit + Targeted `high 0.9` Escalation (`S4`) + `baki-inkling-budget v0.3.0` Auto-Coding Mode** | `~2.5–4 h` | Targets the exact empirical failure modes of S1's `22` misses (`8` empty@cap, `8` wrong-patch@cap, `5` early-stop wrong-patch, `1` `test_patch_apply_failed`) to push `SWE-bench Verified` from `56.0%` (`28/50`) toward **`64%–70%` (`32–35/50`)**. |

*(Both tracks are completely decoupled — you can execute Track A -> Track B in sequence or run either track standalone.)*

---

## Track A — V15 Performance Push (`v15_*_gfx1201`): HIP Graphs & Remaining Live Hotspots

### Empirical Starting Profile (`v14_release/v14_rocprof_summary.json`, Live `d=71K` Target+DSpark)
On promoted V14 (`e1e448dc7`), one live verify+draft cycle takes **`34.367 ms`** (`29.808 ms` target verify + `4.559 ms` DSpark draft):

| Remaining Bottleneck | Calls / Cycle | Time / Cycle | Share of Cycle | Exact Code Location (`llama.cpp`) |
|---|---:|---:|---:|---|
| **1. Host/CP Launch Gap (Target + Draft)** | `2,374` (`1,976` + `398`) | **`8.666 ms`** (`7.194` + `1.472`) | **`25.2%`** (`27.0%` at `d=8K`) | `ggml/src/ggml-cuda/ggml-cuda.cu:3127–3660` (`GGML_HIP_GRAPHS=ON` already compiled in!) |
| **2. DSpark Draft `top_k_radix_*`** | **`81`** (`36` select + `36` hist + `9` gather + `9` init) | **`0.707 ms`** (`0.515 + 0.145 + 0.047`) | **`15.5%` of draft** | `ggml/src/ggml-cuda/top-k.cu:92–371` (`top_k_radix_cuda` launches 10 kernels per `TOP_K`!) |
| **3. DSpark Draft `Q8_0` at `M=5` (`mmvq`)** | `21` | **`0.528 ms`** | **`11.6%` of draft** | `ggml/src/ggml-cuda/mmq-few.cu:2059–2121` (`ggml_cuda_should_use_mmq_few`) |
| **4. Target FA `<128,5,3>` Stream-K Fixup** | `48` | **`0.497 ms`** *(up from `0.290 ms` in V13 `<8,4>`)* | **`1.4%`** (`+0.21 ms` regression vs V13) | `ggml/src/ggml-cuda/fattn-common.cuh:1236,1843` (`flash_attn_stream_k_fixup_uniform`) |
| **5. Target `mul_mat_vec_q_moe<IQ4_NL, 8>`** | `45` | **`3.018 ms`** | **`8.8%`** | `ggml/src/ggml-cuda/mmvq.cu` *(stretch candidate if #1–#4 leave clean room)* |

### Concrete Execution Plan (Stage Work under `/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/`)

1. **Step A.0 — 5-Minute `GGML_CUDA_GRAPH_DEBUG=1` Diagnostic on Promoted V14 (Zero Compilation First!):**
   - Branch `v15-opt` cleanly from `v14-opt` (`e1e448dc7`) on `neon-bonsai-lab:~/workspace/upstream-pr-staging/llama.cpp` (check `df -h ~ >= 3 GiB`).
   - On idle BAKI (`port_8091=CLOSED`), run a short single-prompt `daily96k` V14 `llama-server` diagnostic with `GGML_CUDA_GRAPH_DEBUG=1` (both `d=8K` and `d=65K`, `32` tokens, DSpark `D4`) and inspect stderr to answer **the #1 V15 question immediately**:
     - **(Case 1) Graphs disabled or never warming up:** `ggml_cuda_graph_check_compability()` returns `false`, or `ggml_cuda_graph_update_required()` reports `properties_changed=true` on every step (e.g., `n_kv` / `kq_mask` / `bias_idx` / `view_offs` / `cgraph->n_nodes` changing between target `M=5` and draft `M=1..5` steps, or `graph_key = cgraph->nodes[0]` colliding between target and draft graphs, or `cudaGraphExecUpdate` failing every step on HIP!).
     - **(Case 2) Graphs ARE already instantiating & launching, but ROCm CP packet gap remains:** Confirm whether `hipGraphLaunch` is firing and how many graph chunks (`ggml_cuda_graph_chunk_size()`) are being split/updated per pass.
     - **(Case 3) Non-speculative vs DSpark difference:** Also run a 10-second `llama-bench` with `GGML_CUDA_GRAPH_DEBUG=1` at `tg128 d=8192` and `pp5 d=8192` to compare graph hit rate in CLI vs live server + DSpark.

2. **Candidate 15a (Highest Expected ROI — `PR-11` Candidate): Fix HIP Graph Capture / Update / Multi-Graph Reuse for Live Target + DSpark Decode (`ggml-cuda.cu`):**
   - **Guided directly by Step A.0's debug log:**
     - If `graph_key` or `warmup_complete` thrashes because target verify (`M=5` or `M=1..5` depending on accepted tokens) and DSpark draft (`M=1` / `M=5`) alternate or have distinct `n_nodes`: key `cuda_graphs` cleanly (e.g., `(first_node_ptr, n_nodes, batch_shape)` or prevent unrelated graph eviction) and/or fix whichever node property triggers false `properties_changed` / `cudaGraphExecUpdate` fallback!
     - If `ggml_cuda_graph_check_compability()` rejects a specific op (`GGML_OP_MUL_MAT_ID` or Inkling-2/DSpark op) unnecessarily, fix the compatibility gate cleanly (only if genuinely sync-free on stream!).
     - If ROCm `hipGraphExecUpdate` fails due to a dynamic kernel parameter (e.g., `n_kv` / `k_shift` / `n_tokens` / `stream_k` grid dim changing as `n_kv` grows), inspect whether a small fixed-grid / device-side parameter update or chunking adjustment lets `hipGraphExecUpdate` succeed in-place without full `hipGraphInstantiate` every step!
   - **Hard Safety Gate for 15a:**
     - Must pass **both** `test-backend-ops` (`ROCm0`, `100%`) AND `0.00000000` bit-exact `kld_B1_vs_A1` (`8/8` probes) + `4/4` bit-exact `diverse_fixed_decode` SHAs + `10`-cycle Hermes soak (`0` VRAM leak, `min_free_vram >= 1,900 MiB`, `0` graph memory bloat!).
     - **Pivot rule:** If Step A.0 proves HIP Graphs are already launching cleanly with `0` re-instantiations and the `8.67 ms` gap is irreducible ROCm `10.3.0a` CP hardware inter-kernel scheduling latency, document the exact `GGML_CUDA_GRAPH_DEBUG=1` evidence cleanly and proceed immediately to `15b`–`15d` without wasting time fighting the driver.

3. **Candidate 15b (`PR-12` Candidate — DSpark Draft `top_k_radix` Single-Block / Warp Fast Path, `top-k.cu`):**
   - **Root Cause:** In V14's live trace, DSpark draft invokes `TOP_K` `9` times/cycle, and `top_k_radix_cuda` launches **10 kernels per op** (`top_k_radix_init`, `4× histogram`, `4× select`, `gather`) = `90` dispatches taking **`0.707 ms`** (`15.5%` of draft GPU time!).
   - **First check exact `(ncols, nrows, k)` shapes** of those 9 DSpark `TOP_K` calls (print once or inspect DSpark graph in `src/llama-graph.cpp` / `dspark` architecture).
   - **Fix:** For small/medium `ncols` or small `k` matching DSpark's `TOP_K` shapes (e.g., `ncols <= 2048` or `k <= 64` or single-pass shared-memory bitonic/warp top-k or fused 1-kernel radix-select for single-CTA rows), replace the 10-kernel multi-pass radix dance with a **1-kernel `0 B`-spill fused `top_k` kernel** (`#if defined(GGML_USE_HIP)` or generic CUDA/HIP!).
   - **Expected Win:** Cuts **`-81` dispatches/cycle** and **`~0.45–0.60 ms` GPU + `~0.25 ms` host gap** (`~0.7–0.85 ms/cycle`, **`~15%–18%` faster DSpark draft**!).
   - **Verification:** `0 B` spill on `gfx1201`, `test-backend-ops -b ROCm0 -o TOP_K` `100%` PASS, bit-exact DSpark draft outputs.

4. **Candidate 15c (`PR-13` Candidate — Target FA `<128,5,3>` Stream-K Fixup & DSpark `Q8_0 M=5` `mmq-few`):**
   - Test **strictly one variable at a time** (separate commits, revert either if neutral/regressive):
     1. **`15c-1` (`fattn-common.cuh` `flash_attn_stream_k_fixup_uniform<128,5,3>`):** Investigate why fixup rose from `0.290 ms` (`<8,4>`) to `0.497 ms` (`<5,3>`) — inspect block/thread grid geometry for `ncols1=5, ncols2=3` (`ncols=15`) vs `<8,4>` (`ncols=32`) and optimize tile/occupancy to recover `~0.20–0.25 ms/cycle` with `0 B` spill (`FLASH_ATTN_EXT 4485/4485` PASS).
     2. **`15c-2` (`mmq-few.cu` `Q8_0` at `M=5` in DSpark draft):** Inspect why `21` `Q8_0` `M=5` ops in DSpark draft (`0.528 ms`) fell back to `mul_mat_vec_q<Q8_0, 5>` instead of `mul_mat_q_few_wmma<Q8_0>` (line `2059` already has `case GGML_TYPE_Q8_0: return 5;` — check `nrows`/`ncols`/shape guards in `ggml_cuda_should_use_mmq_few`!). Benchmark `mmq-few` vs `mmvq` directly at DSpark's `Q8_0` shapes (`MUL_MAT 2877/2877` PASS; keep ONLY if strictly faster with `0 B` spill).

5. **Candidate 15d (Optional Stretch — `mul_mat_vec_q_moe<IQ4_NL, 8>` / Remaining Fusion):**
   - Only if `15a`–`15c` leave clear headroom: inspect `mul_mat_vec_q_moe<IQ4_NL, 8>` (`3.018 ms`, #2 target kernel at `45x` calls) for RDNA 4 `IQ4_NL` LUT/unroll/rpb tuning, OR fuse `l2_clip_fwht128_f32` / `short_conv` dispatch pairs if HIP Graphs did not eliminate host gap.

6. **Full 6-Gate V15 Promotion (Promote ONLY If Clear Net Win Over Immutable V14 `e1e448dc7`):**
   - Stage immutable candidate `candidates/cand17_v15_*_gfx1201/bin` + `releases/v15_*_gfx1201/candidate_bin_SHA256SUMS` (`bin/` prefix, `27/27 OK`).
   - **Gate 1 (ELF):** `0 B` register spill on all new/modified kernels (`llvm-objcopy ... /dev/null` + `llvm-readelf --notes`).
   - **Gate 2 (Correctness):** `test-backend-ops -b ROCm0` (`100%` PASS across all touched ops incl. `TOP_K`, `MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`), `test-chat` `100%` PASS, direct `M=5` exactness check (`0.000000e+00` Δlp/KL).
   - **Gate 3 (`ABBA` vs V14 `e1e448dc7`):** `v10_bench_harness.py --mode abba` (`all_arms_ok=true`, `8/8` `0.00000000` KLD, `4/4` bit-exact `diverse_fixed_decode` SHAs, clear net `ms/step` & `diverse_fixed_decode` win, `min_free_vram >= 1,900 MiB`).
   - **Gate 4 (Quality + 10-Cycle Soak):** `phase3_qualify.py` (`12/12` coding+admin, `3/3` 87.5K needles, `3/3` cancellations, `10/10` soak `190/190` tools, `0` VRAM leak).
   - **Gate 5 (128K + 64K):** `6/6` 120K needles (`>= 1,000 MiB` free VRAM) + `64K f16/f16` smoke (`19/19` tools).
   - **Gate 6 (Promotion Wiring + Live Hermes Smoke):** 4 `v15_profile_*.env` files (retaining `--reasoning-budget 4096`), tested `scripts/rollback_daily_to_v14.sh`, `~/.local/share/hermes-inference-ui/run-model` (`run-model.v14.bak` + `RUN_MODEL_VERIFY_EXACT_OK`), `eval_server.sh` `long128k` update, and `3/3` Stage B2 Hermes smoke.
   - Export `v15_release/` patches, `v15_rocprof_summary.json`, `V15_SOURCE_AND_BUILD_PROVENANCE.md`, `docs/V15-PROMOTION-2026-12-XX.md`, and append any new PRs to `docs/UPSTREAM-PR-PREP-V6-V12.md`.

---

## Track B — Push `SWE-bench Verified` Past `60%+` & Live Hermes Auto-Coding Mode (`v0.3.0`)

### Empirical Failure Taxonomy of Arm S1 (`28/50 = 56.0%`, `22` Misses)
Inspecting `/home/asens/.gemini/antigravity/scratch/inkling2-v14-staging/stage_scaffolding/s1_minimal_28_nudge.jsonl` explains **every single one** of S1's `22` misses:

| Failure Bucket | Count | Exact Instances & Root Cause | Targeted Fix in Track B |
|---|---:|---|---|
| **1. `tests_failed` + Hit `28`-Step Cap** | **`8`** | `django-15503`, `django-16877`, `sympy-20916` (edit@28), `sympy-20428` (edit@26), `sympy-20438` (edit@28), `sympy-21596`, `sphinx-10673` (edit@25), `sympy-15599` — ran out of steps right after first edit, with `0–3` steps left to test & debug! | **Keep early nudge@16** (preventing S2's Parkinson's drift!) **while extending `max_steps` `28 -> 40`** (`+12` post-edit test/iterate steps). |
| **2. `empty_patch` + Hit `28`-Step Cap** | **`8`** | `sympy-21612`, `sympy-21930`, `sympy-22080`, `pylint-6386`, `sympy-23262`, `sympy-23413` (edited@19 then emptied), `sympy-18698`, `sympy-19040` — all `8/8` hit step `28` (`17–24` `run_shell`/`search_code` calls). | Extended `40`-step cap + **escalating second nudge at step `26`** (*"14 steps left, still no patch — apply your best minimal edit now and test"*) + `high 0.9` escalation on leftovers. |
| **3. `tests_failed` + Stopped Early** | **`5`** | `django-14315` (13), `django-14376` (15), `django-15127` (11 — **already solved by S3 `high 0.9`!**), `django-15851` (19), `sympy-18199` (27) — declared done before running a reproduction/regression test or needed deeper `high 0.9` reasoning. | **Lightweight `verify-before-finish` hint** + **targeted `high 0.9` escalation (`S4`)** on S1-v2 misses! |
| **4. `test_patch_apply_failed`** | **`1`** | `sympy__sympy-15349` (stopped at step 11, edited `sympy/algebras/tests/test_quaternion.py:96`, colliding with official `test_patch`!). | Explicit rule + harness warning if an edit touches `tests/` / `test_*.py`: write scratch repros in `/tmp/` or run `python -c` instead of modifying tracked test files! |

*(Bonus observation from tool counts: on `17/22` misses, `edit_file` count was `0` because the model edited via `run_shell` (`python -c` / `sed`), which caused `has_edited` to rely on `git diff` detection — verify `has_edited` and nudge logic continue checking `git status --porcelain` accurately and encourage `edit_file` for clean diffs!)*

### Concrete Execution Plan (Stage Results under `/home/asens/.gemini/antigravity/scratch/inkling2-v15-staging/stage_swebench60/`)

Run on the **current promoted daily runtime** (V15 if Track A promoted, otherwise V14 `daily96k` — record exact runtime commit in summary JSON so we also get an exact V13 vs V14/V15 `tok/s` & `kJ/solve` comparison!).

1. **Arm S1-v2 — Early-Nudge + `40`-Step Post-Edit Runway + Clean-Test-Tree (`minimal 0.1`, all `50` tasks):**
   - Keep S1's winning **`minimal 0.1`, `temp=0.6`, `budget=2048`, `list_dir`, `[Step k/40 | remaining: R]`, first edit nudge at step `16`** (NOT step 30!).
   - Add **3 surgical refinements** derived directly from S1's 22 misses:
     1. **`max_steps=40`** (gives `+12` post-edit test/fix turns after S1's ~step-16 first edit, without S2's 55-step bloat).
     2. **Second urgency nudge at step `26`** (only if still `no diff`), and **one-line post-edit verification nudge** on the first edit (*"Patch detected — run a focused reproduction & related test subset via `run_shell`, and do not modify existing tracked test files."*).
     3. **Clean-test-tree guard:** Remind in the system prompt (and warn on tool output if `git diff --name-only` touches `tests/` or `test_*.py`) to keep tracked test files unmodified so `test_patch` applies `100%` cleanly.
   - **Expected Result:** Convert `~4–6` of S1's `16` capped misses + `sympy-15349`, lifting **single-pass `minimal 0.1`** from `28/50` (`56.0%`) to **`31–34/50` (`62%–68%`)** at `~25–32 kJ/solve`!

2. **Arm S4 — Targeted `high 0.9` Escalation on S1-v2 Unresolved Issues (`max_steps=40`, `daily96k`):**
   - Run `effort="high"` (`baki-inkling-budget` `2048` tool / `4096` planning) **only** on the `~16–19` tasks unresolved by S1-v2 (takes only `~35–50 min`!).
   - **Expected Result:** Add `+2..+4` hard-reasoning solves (like `django-15127`, `sphinx-10449`, `sympy-22456` in Track 1), pushing **two-tier `SWE-bench Verified` to `33–37/50` (`66%–74%`)** on a single 16 GiB RX 9070 running a `3.50 bpw` `IQ3_S` quant!

3. **Hermes Plugin Upgrade (`baki-inkling-budget v0.3.0`) — Smart Auto-Coding Step Nudging:**
   - Upgrade [`plugins/baki-inkling-budget/__init__.py`](../plugins/baki-inkling-budget/__init__.py) and [`plugin.yaml`](../plugins/baki-inkling-budget/plugin.yaml) (and sync to `~/.hermes/plugins/baki-inkling-budget/`):
     - Add `coding_step_nudge_mode: "auto" | "on" | "off"` (preserving backward compatibility with `coding_step_nudge_enabled`).
     - In `"auto"` mode, activate the prefix-cache-safe `[Step k/N | remaining: R]` + edit-nudge footer **only when coding/edit tools are attached in `request_kwargs["tools"]`** (e.g., `edit_file`, `write_file`, `patch`, `terminal`/`run_shell` + file read/search tools), leaving non-coding chats and non-coding tool sessions 100% untouched.
     - Support configurable two-stage thresholds (`coding_step_budget: 40`, `coding_step_nudge_after: 16`, optional `coding_step_urgent_after: 26`) **only if S1-v2 beats S1 (`> 28/50`)**; otherwise keep `budget: 28, nudge_after: 16`.
   - **Adoption Gate:**
     - Pure-Python unit tests covering `mode=off`, `mode=on`, `mode=auto` (coding tools vs non-coding tools vs no tools), prefix-cache preservation (zero mutation of earlier messages), and backward compatibility.
     - Isolated Stage B2 live Hermes smoke (`run_stageB2_hermes_smoke.py`) on promoted daily profile: **`3/3` PASS**, `0` empty replies, `>= 1,900 MiB` min free VRAM.

### Track B Exit Criteria
- Sanitized report written to `docs/V14-SWEBENCH60-AND-HERMES-AUTOSCAFFOLD-2026-12-XX.md` with paired McNemar comparison (`Stage G2` vs `S1` vs `S1-v2` vs `S1-v2+S4`), failure-bucket conversion table, V13 vs V14/V15 `tok/s` & `kJ/solve` comparison, and `baki-inkling-budget v0.3.0` adoption results.
- `0` leftover sandboxes in `/tmp/baki_swebench_sandboxes/`, `port_8091=CLOSED`, live `:9119` untouched, `card1` idle at `~57.14 MiB`.
- Clean commit & push to `BAKI-inkling2-mini-repo` `origin/main` (zero raw JSONL/binaries/credentials; zero pushes to `llama.cpp`).
