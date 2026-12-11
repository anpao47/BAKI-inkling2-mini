# V19 Execution Handoff Package: Cached Venv Fix (`4C`), `gfx1201` Compute & Confidence-Gated DSpark (`V19`), & `SWE-bench 80%+` Two-Stage Planner + `S5-select v2` on `n = 100` (2026-12-11)

**Starting Baseline (Verified `origin/main` `a559365`, Clean & Idle):**
- **Promoted Daily Runtime:** Immutable **V18 (`cand20_v18_dispatch_wave2_gfx1201`, commit `a92aedbf5fba5277a9a6131d750c92812eef5142`, Build `233`, stacked on V17 `e6716363a` / V16 `c8a71e247` / `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024`, `K=q8_0/V=q4_0`, adaptive `D4 -> D5 @ 32768`, `--reasoning-budget 4096`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm TheRock `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V18-PROMOTION-2026-12-10.md`](V18-PROMOTION-2026-12-10.md) & [`v18_release/V18_SOURCE_AND_BUILD_PROVENANCE.md`](../v18_release/V18_SOURCE_AND_BUILD_PROVENANCE.md).
  - Live target+DSpark `rocprofv3` baseline (`d=8K D4` & `d=65K D5`): [`v18_release/v18_rocprof_summary.json`](../v18_release/v18_rocprof_summary.json).
  - Instant V17 rollback verified: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v17.sh` + `~/.local/share/hermes-inference-ui/run-model.v17.bak`.
  - **V18 ABBA Reference (`daily96k`):** `d8k = 126.52 tok/s` (`+1.70%`, exact `D4` SHA `5288e284debf5e28`), `d48k = 91.45 tok/s` (`+1.72%`, exact `D5` SHA `2a10c2afcb720673`), `d90k = 81.55 tok/s` (`+1.13%`, exact `D5` SHA `d74bad7641b9be3c`), `warm_agent_16k = 84.32 tok/s` (`15.822 s`, `+1.79%`), `diverse_fixed_decode = 92.88 tok/s` (`2.3739 J/tok`, `+1.68%`, `4/4` bit-exact SHAs), `8/8` `0.00000000` KLD, `12/12` Gate 4A (`65.453 s`, `13,770.24 J`, faster on 12/12 tasks), `10/10` Gate 4B soak (`18.931 s` med, steady `14,371–14,378 MiB`), `6/6` 120K needles, `3/3` Stage B2 live Hermes smoke PASS (`min_free = 1,960.5 MiB`).
  - **V18 Live `rocprofv3` Profile:** `1,538` target-verify dispatches/pass (`-207` vs V17, `-438` vs V16 `-22.17%`), `169 / 191` DSpark dispatches (`D4 / D5`), `0 B` decode/verify/draft scratch. At `d=65K (D5)`: `29.120 ms` pass wall = **`23.661 ms` (`81.3%`) GPU compute** + **`5.480 ms` (`18.7%`) host/CP gap**.
- **Track 4 `SWE-bench Verified` `n = 100` Baseline (`m50` + Disjoint `holdout50`, 100% Gold-Verified, Zero Leakage):**
  - Report & summary: [`docs/V18-SWEBENCH80-N100-SELECTION-2026-12-10.md`](V18-SWEBENCH80-N100-SELECTION-2026-12-10.md) & [`v18_release/v18_track4_swebench80_summary.json`](../v18_release/v18_track4_swebench80_summary.json).
  - Pass 1 (`S1-v2`, `minimal`): **`64/100 (64.0%)`** (`[54.24%, 72.73%]`).
  - V17 2-Tier (`S1-v2 + S4`): **`74/100 (74.0%)`** (`[64.63%, 81.60%]`, `46.50 kJ/solve`).
  - V18 `S1-v2 + S5-select ({cand_B, cand_C, cand_D})`: **`73/100 (73.0%)`** (`[63.57%, 80.73%]`, **`81.82%` selection efficiency** picking `9/11` of `75/100` `{B,C,D}` oracle, `76.86 kJ/solve`).
  - V18 4-Arm Oracle (`{cand_A..D}`): **`76/100 (76.0%)`** (`m50 36/50`, **`holdout50 40/50 = 80.0%`**); 5-Pass Cross-Release Oracle (`V17 S4 ∪ V18 A..D`): **`79/100 (79.0%)`**, with **`21/100` tasks unsolved across all 5 passes**.
  - Staged V18 candidate JSONLs (with `model_patch`, `modified_files`, `repro_scripts`, and `base_module_tests` already saved): `/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100/{s4clean_candA_s0.jsonl,s5reg_candB_s300.jsonl,s5reg_candC_s450.jsonl,s5reg_candD_s600.jsonl}`.
  - Runner scripts: [`scripts/run_track2_swebench60.py`](../scripts/run_track2_swebench60.py), [`scripts/run_track4_swebench80_v2.py`](../scripts/run_track4_swebench80_v2.py), [`scripts/run_track5_swebench80_n100.py`](../scripts/run_track5_swebench80_n100.py).
- **Local Models on BAKI:**
  - Target: `~/.local/share/baki-inkling2/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`11 GiB`, `10,001 MiB` ROCm0 + `883 MiB` CPU_Mapped; `daily96k` leaves `~1,933 MiB` free VRAM).
  - Draft: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/models/dspark-Inkling-2-Mini-Q8_0.gguf` (`386 MiB`).
- **Cached SWE-bench Venvs (`uv`, Python `3.10.22`):** `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/venvs/{django,sympy,sphinx,pytest,pylint,flask}` (`uv` binary at `/home/asens/.local/bin/uv`, builder script `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/scripts/prepare_swebench_sandboxes.py`).
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — strictly **`-j3` max**; verify `df -h ~ >= 3 GiB` free before building; ROCm LLVM tools under `/home/neonlab/workspace/inkling2-optimization/toolchain/rocm-10.3.0a20261126/lib/llvm/bin/`). Clean branch `v18-opt` (`a92aedbf5`) in `~/workspace/upstream-pr-staging/llama.cpp`, build dir `~/workspace/upstream-pr-staging/build-gfx1201`.
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM, `/tmp/baki_swebench_sandboxes/` empty.
- **Upstream PR Gate (Decoupled):** All 23 prepared PRs (`PR-1..PR-23`) remain staged locally in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md). **Do NOT push to any `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without explicit user sign-off.**

---

## Hard Operational Guardrails (All Tracks)

1. **Single GPU job at a time on BAKI.** Manage port `8091` via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT` (or `abba_runner.ManagedServer`). Run CLI `llama-bench` / `test-backend-ops` / `rocprofv3` *only* when `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases (`V2–V18`), live Hermes `:9119`, or `hermes-inference-model.service`.** Promote V19 ONLY after all 6 promotion gates pass against immutable V18 `a92aedbf5`, with a round-trip tested `scripts/rollback_daily_to_v18.sh` and `run-model.v18.bak`.
3. **Never mutate `m50` or `holdout50` manifests or break existing `django`/`sympy`/`sphinx` venvs.** For Track 1 (Step 4C venv fix), back up or verify isolation of `pytest`/`pylint`/`flask` venvs so `django`/`sympy`/`sphinx` remain 100% bit-for-bit untouched.
4. **Thermal, VRAM, Sandbox, & Build-Host Safety:**
   - Keep `SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce steady-state `min_vram_free_mib >= 1,900 MiB` (`daily96k`), `>= 1,000 MiB` (`long128k`), and post-run recovery to `~57.14 MiB`.
   - Always pass `/dev/null` as the output path to `llvm-objcopy --dump-section .hip_fatbin=... <obj> /dev/null`.
   - All `SWE-bench` runs must use ephemeral `git archive <base_commit>` sandboxes in `/tmp/baki_swebench_sandboxes/` (destroyed in `finally:`) and unlink `/tmp/repro.py` in `finally:`.
   - Strictly `-j3` max on `neon-bonsai-lab`; verify `df -h ~ >= 3 GiB`.
5. **Strict Single-Variable Discipline, Bit-Exactness, Zero Leakage, & Repo Hygiene:**
   - Branch `v19-opt` cleanly from `v18-opt` (`a92aedbf5`). Test **one** kernel/speculative change per commit; revert any kernel change that introduces register spill (`> 0 B`), shifts `kld_vs_V18` (`> 0.000000`), breaks bit-exact greedy SHAs (unless explicitly evaluating a verified speculative acceptance/confidence knob, which still must keep `0.000000` KLD and exact greedy token stream!), or regresses Gate 4A (`12/12`).
   - **Zero leakage on SWE-bench:** Agents, planners, repro synthesizers, and `S5-select v2` may ONLY read unmodified repo files at `base_commit` and model-generated sandbox artifacts — NEVER gold `test_patch`, `FAIL_TO_PASS`/`PASS_TO_PASS`, or gold patches.
   - Commit ONLY docs, sanitized JSON summaries, patch files, and scripts to `BAKI-inkling2-mini-repo` — zero raw JSONLs, binaries, tarballs, weights, or credentials.

---

## Execution Overview (`Track 1` → `Track 2` → `Track 3` → `Track 4`)

| Track | Scope | Est. Time | Expected Outcome & Hard Gate |
|---|---|---:|---|
| **Track 1 (Step 4C — Cached Venv Fix Only, CPU-Only)** | **Repair `pytest`, `pylint`, and `flask` venvs under `swebench_work/venvs/` (leave `django`/`sympy`/`sphinx` and `m50`/`holdout50` untouched) and run gold-verification smoke tests** | `~15–25 min` | **`>= 3` gold-verified instances PASS per repaired repo** (fail on `base_commit`, `100%` pass on gold patch); sanitized `v19_release/v19_venv_parity_audit.json`. |
| **Track 2 (V19 `gfx1201` Inference Speed)** | **2A: Confidence-gated DSpark (`--spec-draft-p-min` + GPU `argmax` confidence fast-path + optional `D5 -> D6 @ >= 64K`); 2B: Dispatch Wave 3 (`1,538 -> ~1,320`); 2C: Top-3 GPU-busy compute audit (`mul_mat_q_few_wmma` `9.70 ms`, `flash_attn_ext_f16` `4.78 ms`, `mul_mat_vec_q_moe` `4.04 ms`)** | `~3–5 h` | Targets **`+2%..+6%` real-world decode & agentic `tok/s`** (or `-3%..-8%` `J/tok` via confidence-gated DSpark), `0 B` spill, `0.00000000` KLD, bit-exact greedy outputs. |
| **Track 3 (Conditional Full 6-Gate V19 Promotion)** | **Stage `cand21_v19_*_gfx1201`, run Gates 1–6 vs immutable V18 `a92aedbf5`, live `rocprofv3`, round-trip `rollback_daily_to_v18.sh`, `run-model.v18.bak`, `v19_release/` provenance & patches** | `~1.5–2 h` | Promotes V19 ONLY if clear net win over V18 across all 6 gates (`0 B` spill, `0.000000` KLD, `12/12` quality, `10/10` soak, `6/6` 120K needles, `3/3` Stage B2). |
| **Track 4 (`SWE-bench Verified 80%+` on `n = 100`)** | **4A: CPU-only `S5-select v2` consensus ranker validation on staged V18 `{A..D}` JSONLs; 4B: Two-Stage Planner + Fresh-Context Editor (`S6-plan2`, verified base-failing `/tmp/repro.py` + `45`-step clean editor) on the `36` Pass-1 misses; 4C: `S5-select v2` across `{V18 + S6-plan2}` (+ optional quant-fit audit if `IQ3_M`/`IQ4_XS` GGUF supplied)** | `~3–4.5 h` | Targets **`>= 80 / 100 (80%+)` deployable zero-leakage score** (or proves new capability frontier on the `21` hard-floor tasks) with Wilson 95% CI, paired McNemar `p` vs `74/100` & `73/100`, `kJ/solve`, and oracle bound. |

---

## Track 1 — Step 4C: Cached Venv Parity Fix Only (CPU-Only, `~15–25 min`)

### Objective
Repair the three non-passing cached `uv` virtual environments (`pytest`, `pylint`, `flask`) identified in V18 Step 4C's audit so future multi-repo SWE-bench expansions work out of the box — **strictly fixing the venvs and proving gold-verification parity only** (do NOT build a new manifest or touch `m50` / `holdout50`).

### Exact Root Causes Audited in V18 (`Python 3.10.22`)
1. **`swebench_work/venvs/pytest`:** Missing `more-itertools`, `atomicwrites`, `wcwidth` (required by pytest 6.x–7.x `src/_pytest/` & tests); check `packaging`/`pluggy`/`hypothesis` compatibility against recent `pytest-dev/pytest` SWE-bench Verified commits (`min_ver >= (6, 0)` in `prepare_swebench_sandboxes.py`).
2. **`swebench_work/venvs/pylint`:** Missing legacy `py` (`pytest 8.1.2` dropped `py.path`, while pylint `tests/` imports `py`; only `py-cpuinfo2` was installed) and missing `toml` (only `tomli`/`tomlkit` were installed); verify `astroid` version compatibility (`astroid==2.15.8` vs `pylint 2.15–2.17`).
3. **`swebench_work/venvs/flask`:** `Werkzeug==2.3.8` + `click==8.5.1` API drift against Flask `2.0–2.2` SWE-bench Verified commits (e.g., `werkzeug.urls.url_quote` removed in Werkzeug 3.x / click 8.x `CliRunner` changes). Pin `Werkzeug==2.2.3` and `click==8.1.7` (or check exact Flask commit versions present in the cached SWE-bench Verified parquet/mirror!).

### Concrete Execution Steps
1. **Snapshot existing package lists** of `pytest`, `pylint`, and `flask` venvs into `/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_venv_fix/before_freeze.json` (leave `django`, `sympy`, `sphinx` 100% untouched!).
2. **Repair via `/home/asens/.local/bin/uv pip install --python <venv>/bin/python ...`:**
   - `pytest` venv: install `more-itertools`, `atomicwrites`, `wcwidth` (and verify `pytest` import + collection on 3–5 SWE-bench Verified `pytest-dev/pytest` commits from the local mirror).
   - `pylint` venv: install `py>=1.11.0`, `toml>=0.10.2` (and check `pytest<8.0` if `pytest 8.1.2` breaks pylint's `pytest_configure`/legacy fixtures).
   - `flask` venv: inspect the exact Flask versions present in SWE-bench Verified (`2.0`–`2.3`) and pin compatible `Werkzeug` + `click` (`click==8.1.7`, `Werkzeug==2.2.3` or `2.3.7`) so `flask` gold patches pass cleanly.
3. **Update `prepare_swebench_sandboxes.py` `REPO_SPECS`** (optional, keeping `django`/`sympy`/`sphinx` identical) so the fix is reproducible if venvs are ever rebuilt.
4. **Gold-Verification Parity Smoke Test (CPU-only, ephemeral sandboxes in `/tmp/baki_swebench_sandboxes/` cleaned in `finally:`):**
   - Pull up to `5` candidate SWE-bench Verified instances per repaired repo (`pytest`, `pylint`, `flask`) from the local cached dataset/mirrors.
   - Verify each instance: (a) `FAIL_TO_PASS` **FAILS** on unpatched `base_commit`, and (b) `FAIL_TO_PASS` + `PASS_TO_PASS` **PASS 100%** after applying the gold patch.
   - **Hard Gate:** `>= 3` gold-verified instances PASS for each of `pytest`, `pylint`, and `flask`, AND confirm `1` existing `django`, `1` `sympy`, and `1` `sphinx` task from `m50` still gold-verify cleanly (zero regressions).
   - Save sanitized summary to `BAKI-inkling2-mini-repo/v19_release/v19_venv_parity_audit.json`.

---

## Track 2 — V19 `gfx1201` Inference Speed: Confidence-Gated DSpark, Wave 3 Dispatch, & Top-3 Compute Audit

Branch `v19-opt` cleanly from `v18-opt` (`a92aedbf5`) on `inkling-lab:~/workspace/upstream-pr-staging/llama.cpp`. Stage all experiments under `/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_track2_v19_speed/`.

### Empirical Starting Point (`v18_release/v18_rocprof_summary.json`)
At `d=65K` (`D5`, `M=6`), one target-verify pass takes **`29.120 ms` (`23.661 ms` GPU compute + `5.480 ms` host/CP gap across `1,538` dispatches)**. At `d=8K` (`D4`, `M=5`), one pass takes **`24.508 ms` (`19.097 ms` GPU compute + `5.410 ms` host/CP gap)**.

| Category | Exact V18 `rocprofv3` Kernel | Calls / Pass | `d=8K` GPU ms | `d=65K` GPU ms | Share of `d=65K` GPU |
|---|---|---:|---:|---:|---:|
| **Compute #1** | `mul_mat_q_few_wmma<...>` (`IQ3_S` / `Q8_1` WMMA) | `239` | **`9.202`** (`48.2%`) | **`9.703`** | **`41.0%`** |
| **Compute #2** | `flash_attn_ext_f16<128,128,8,4,...>` (`Q8_0/Q4_0`) | `48` | `1.351` (`7.1%`) | **`4.776`** | **`20.2%`** |
| **Compute #3** | `mul_mat_vec_q_moe<...>` (`K=8` MoE `IQ3_S`) | `51` | **`3.493`** (`18.3%`) | **`4.042`** | **`17.1%`** |
| **Wave 3 Disp** | `short_conv_f32<false,false,false>` | `88` | `0.268` | `0.299` | `1.3%` (+`~0.30 ms` CP gap) |
| **Wave 3 Disp** | `depth_mix_f32<192,4,false/true>` (`34` + `32`) | `66` | `0.337` | `0.340` | `1.4%` (+`~0.23 ms` CP gap) |
| **Wave 3 Disp** | `l2_clip_fwht128_f32` (`48`) + `..._set_rows_f32` (`48`) + `rms_norm_fwht64_set_rows_f32` (`48`) | `144` | `0.220` | `0.233` | `1.0%` (+`~0.50 ms` CP gap) |
| **Wave 3 Disp** | `quantize_mmq_few_id_q8_1` (`45`) + `quantize_mmq_few_q8_1` (`35`) + `quantize_q8_1` (`15`) | `95` | `0.205` | `0.212` | `0.9%` (+`~0.33 ms` CP gap) |
| **DSpark Draft** | `mul_mat_vec_q` (`31×`, `0.89 ms`) + `mul_mat_q_few_wmma` (`1×`, `0.59 ms`) + `flash_attn` (`3×`, `0.34 ms`) | `169 / 191` | `1.778` | `2.167` | Draft pass `2.43 / 2.92 ms` |

### Subtrack 2A — Confidence-Gated DSpark (`--spec-draft-p-min`) & Adaptive `D6 @ >= 64K` (`19a-*`)
1. **Audit `common/speculative.cpp:1764–1772` & `1929–1935`:**
   - `--spec-draft-p-min` ALREADY exists in `common/speculative.cpp` (currently unset/`0.0` in our `.env` profiles).
   - **Critical check first:** Verify whether setting `p_min > 0.0f` disables V16's GPU `argmax` greedy fast-path (`dspark` full-vocab logit D2H + CPU softmax)!
   - If `p_min > 0` triggers a full-vocab logit download, **fuse `max_logit` + `sum_exp` (exact top-1 softmax probability `1.0f / sum_exp`) directly into the GPU `argmax` kernel** (`0 B` spill, `8`-byte D2H download `(argmax_id, p_top1)` instead of full vocab!) — clean opt-in commit `19a-1`.
2. **Sweep `p_min ∈ {0.0, 0.25, 0.40, 0.55}`** on `v10_bench_harness.py` (`d8k`, `d48k`, `d90k`, `warm_agent_16k`, `diverse_fixed_decode`) — **especially `warm_agent_16k` & `diverse` where real-world DSpark acceptance is `61–62%`**!
   - Remember: changing `p_min` only changes *how many* tokens DSpark drafts per step — for `temperature=0.0` greedy verification, the target model's greedy output stream MUST remain **100% bit-exact (`0.00000000` KLD, `3/3` + `4/4` exact SHAs)**!
3. **Test `n_max_long=6` (or confidence-gated `D5/D6` at `>= 64K`):** On `d48k` & `d90k`, test whether `D6` (`M=7`, still fits inside `<128, 128, 8, 4>` `32`-row FA tile!) beats `D5` when paired with `p_min > 0` early-stop so low-confidence steps never waste a 7-token verify!
   - **Hard Gate (`19a`):** Keep ONLY if `>= +1.5%` net win on `warm_agent_16k` / `diverse` / long-context `tok/s` (or `>= -2.5%` `J/tok` with `>= +0.5%` `tok/s`), `0 B` spill, `0.00000000` KLD, and 100% bit-exact greedy SHAs.

### Subtrack 2B — Dispatch Compression Wave 3 (`1,538 -> ~1,320` Dispatches, `19b-*`)
Target the remaining highest-count, clean 1:1 adjacent small kernels in V18's `rocprofv3` CSV (`/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_track3_promotion/rocprof_v18_d65k/v18_live_d65k_kernel_trace.csv`):
1. **`19b-1` — Audit & Fuse `short_conv_f32<false,false,false>` (`88` calls, `299 µs`) + downstream consumer (`rms_norm` / `mul` / `depth_mix` / `Q8_1`):** Inspect exact adjacency in `v18_live_d65k_kernel_trace.csv` and `src/models/inkling.cpp`; fuse where 1:1 dataflow holds (`0 B` spill, `T <= 16` decode/verify-only, exact FMA order).
2. **`19b-2` — Audit & Fuse remaining `depth_mix_f32<192,4>` (`66` calls, `340 µs`) or `l2_clip_fwht128_f32` (`48` calls) / `quantize_mmq_few_id_q8_1` (`45` calls):** Check if `quantize_mmq_few_id_q8_1` (`45` calls, `135 µs`) can be populated directly via intra-pass `ggml_cuda_q8_1_cache` from its immediately preceding norm/activation producer (same proven pattern as V17 `17a-1`/`17a-3` and V18 `18a-2`).
3. **Hard Gate (`19b`):** Every commit independently verified: `0 B` spill (`llvm-readelf --notes`), `test-backend-ops` 100% PASS, `0.00000000` KLD, `3/3` + `4/4` bit-exact SHAs, and measurable net `tok/s` gain.

### Subtrack 2C — Top-3 GPU-Busy Compute Kernel Audit (`18.52 ms = 78.3%` at `d=65K`, `19c-*`)
Inspect the top 3 compute kernels on `gfx1201` (`llvm-objdump` + `llvm-readelf --notes` + `rocprofv3` occupancy/LDS/VGPR metrics):
1. **`mul_mat_q_few_wmma` (`239×`, `9.20 ms` @ `8K` / `9.70 ms` @ `65K` — `#1` kernel at ALL depths!):**
   - Audit VGPR count, LDS usage, active waves/CU, and `IQ3_S` dequantization / WMMA tile scheduling (`M=5` & `M=6`, `N` tiling, `K`-loop unrolling / prefetching) on `gfx1201`.
   - Test targeted single-variable improvements (e.g., `IQ3_S` LUT/bit-unpack instruction count, shared-memory bank padding, or optimal `nwarps` for `M ∈ {5, 6}`).
2. **`mul_mat_vec_q_moe` (`51×`, `3.49 ms` @ `8K` / `4.04 ms` @ `65K` — `#2` at `8K`, `#3` at `65K`):**
   - Audit `K=8` active MoE expert dispatch (`M=5/6`) — check whether `M=5/6` is routed through `mul_mat_vec_q_moe` (1-token vector kernel looped over `M`!) instead of a batched `M=5/6` `IQ3_S` `mul_mat_q_few_id_wmma` kernel that reuses each loaded expert weight across tokens sharing that expert!
   - **High-upside hypothesis:** In `M=5/6` verify passes, multiple tokens in the same draft sequence frequently route to the **same MoE expert** (expert overlap `~1.5–2.2×`!). If `mul_mat_vec_q_moe` reloads `IQ3_S` expert weights per token instead of grouping tokens by expert ID, expert-grouped WMMA/MMQ batching could cut `4.04 ms` by **`1.0–1.5 ms/pass` (`+4%..+6%` `tok/s` across ALL depths!!)**.
3. **Hard Gate (`19c`):** `0 B` spill, `MUL_MAT` / `MUL_MAT_ID` `test-backend-ops` 100% PASS, `0.00000000` KLD (or `<= 1e-5` ONLY if exact WMMA accumulation order changes and `12/12` Gate 4A + `4/4` diverse quality are spotless — prefer `0.00000000` KLD!), and `>= +1.5%` single-arm lift.

---

## Track 3 — Conditional Full 6-Gate V19 Promotion (ONLY If Track 2 Delivers Clear Net Win Over V18 `a92aedbf5`)

Stage under `/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_track3_promotion/`:
- Build full 29-binary release on `inkling-lab` (`-j3`), sync to `candidates/cand21_v19_*_gfx1201/bin/` + `releases/v19_*_gfx1201/candidate_bin_SHA256SUMS` (`bin/<file>` relative format, `29/29 OK`).
- **Gate 1 (ELF Audit):** `0 B` spill across every new/modified kernel (`llvm-objcopy ... /dev/null` + `llvm-readelf --notes`).
- **Gate 2 (Correctness):** `test-chat` `100%` PASS + `test-backend-ops -b ROCm0` `100%` PASS across all touched ops.
- **Gate 3 (Counterbalanced ABBA vs Immutable V18 `a92aedbf5`):** `v10_bench_harness.py --mode abba` (`all_arms_ok=true`, `8/8` `0.00000000` KLD, bit-exact greedy SHAs, clear net `tok/s` & `J/tok` win over V18).
- **Gate 4 (`phase3_qualify.py`):** `12/12` coding+admin (wall & energy `<= V18`'s `65.453 s` / `13,770.24 J`), `3/3` 87.5K needles, `3/3` cancels, `10/10` soak (`190/190` tools, `0` VRAM leak).
- **Gate 5 (`128K` x2 & `64K` Desktop):** `6/6` 120K needles (`min_free >= 1,000 MiB`) + `64K` desktop (`19/19` tools, `min_free >= 1,500 MiB`).
- **Gate 6 (Atomic Promotion, Rollback, Stage B2 Smoke, & Live `rocprofv3`):**
  - 4 `v19_profile_*.env` files, round-trip tested `scripts/rollback_daily_to_v18.sh`, `~/.local/share/hermes-inference-ui/run-model` (`run-model.v18.bak` + `RUN_MODEL_VERIFY_EXACT_OK`), `eval_server.sh` update, `3/3` Stage B2 Hermes smoke PASS (`>= 1,900 MiB` free VRAM).
  - Live `rocprofv3` capture (`d=8K D4` & `d=65K D5`) -> `v19_release/v19_rocprof_summary.json`.
  - Export `v19_release/patches/*.patch`, `v19_release/V19_SOURCE_AND_BUILD_PROVENANCE.md`, `docs/V19-PROMOTION-2026-12-XX.md`, and append new PRs to `docs/UPSTREAM-PR-PREP-V6-V12.md`.

---

## Track 4 — Breaking `80%+` on `SWE-bench Verified n = 100`: Two-Stage Planner (`S6-plan2`) + `S5-select v2` (Zero Leakage)

### Empirical Diagnosis From V18 Track 4 (`v18_release/v18_track4_swebench80_summary.json`)
- **What worked:** Zero-leakage cross-validation (`S5-select`) achieved **`81.82%` selection efficiency (`9/11` rescues)** on `{cand_B, cand_C, cand_D}` when candidates emitted base-failing `/tmp/repro.py` (`93.3%` capture rate).
- **Three exact failure mechanisms to fix:**
  1. **`-patch_chars` tie-break bias:** On unverified ties, picking the shortest diff systematically favored incomplete 1-line hacks (`pylint-6386`: wrong `536 B` over correct `1,545 B`; `django-17084`: wrong `517 B` over correct `564 B`/`856 B`; `django-15916`: wrong `630 B` over correct `1,710 B`), dropping selection efficiency from `81.8%` to `58.3%`.
  2. **Context & step-cap exhaustion on hard bugs:** Escalated runs averaged `37.0–38.5 / 40` steps and frequently burned `15–25` steps exploring/reproing before the first edit (`med_ed1 = 29–31.5`), leaving too few steps and too much stale context (`72K–82K` tokens) for multi-file architectural edits.
  3. **`21/100` hard-floor tasks (0 solves across 5 passes):** `10` SymPy (`20916, 20428, 20438, 21596, 21612, 21930, 22080, 18199, 18698, 19040`), `10` Django (`14315, 16502, 16631, 16667, 15957, 16950, 16263, 15629, 16256, 14725`), `1` Sphinx (`10673`).

### Concrete Execution Plan (New Script `scripts/run_track6_swebench80_plan2_v2.py`)
Stage raw JSONLs under `/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_swebench80_plan2/`. Run on promoted V19 `daily96k` (or V18 `daily96k` if Track 2 is a clean negative).

1. **Step 4A (CPU-Only, `~5 min`) — Validate `S5-select v2` (Consensus Tie-Breaker) on Staged V18 `{A,B,C,D}` JSONLs:**
   - Replace `-patch_chars` tie-breaking in `select_best_candidate_zero_leakage` with a strictly zero-leakage **Edit Consensus + Verification Ranker**:
     1. `clean_nonempty` (`applies_cleanly` & `0` tracked test files modified)
     2. `base_test_status` (penalize `"fail"` ONLY when `base_tests_clean_on_base == True`!)
     3. `valid_repros_passed` (count of base-failing repro scripts passed)
     4. `peer_repros_passed > 0` (cross-validation agreement)
     5. **Multi-candidate file/symbol consensus score** (`sum` of how many *other* non-empty candidates modified the same tracked file(s) & diff symbol(s), plus identical `patch_sha` majority vote!)
     6. `not hit_step_cap` (voluntary completion)
     7. Tie-break: **prefer median-sized diff** (distance from median non-empty `patch_chars` among candidates, NOT shortest diff!)
   - Run CPU-only on the already-staged V18 `{A,B,C,D}` JSONLs (`n = 36` Pass-1 misses) and log exact `S5-select v2` vs `S5-select v1` efficiency (`58.33%` -> target `>= 80%` on `{A..D}`!).

2. **Step 4B (GPU, `~2.5–3.5 h`) — Two-Stage Planner + Fresh-Context Editor (`S6-plan2`) Across All `36` Pass-1 Misses:**
   - **Stage 1 — Read-Only Planner & Repro Synthesizer (`max_steps = 14`, `effort = "high"`, NO `edit_file` tool!):**
     - Tools restricted to `list_dir`, `read_file`, `search_code`, `run_shell` (only writing `/tmp/plan_repro.py`).
     - Goal: Locate the exact root cause, target source file(s), function/class symbols, and edge cases, AND write a standalone `/tmp/plan_repro.py` that **reproduces the bug AND fails (`rc != 0`, no Syntax/Import error) on unpatched `base_commit`**.
     - Harness automatically verifies `/tmp/plan_repro.py` on `base_commit` before ending Stage 1 (if it accidentally exits `0`, appends 1 prefix-stable nudge to fix the repro assertion!).
     - Output artifact (strictly zero-leakage): `{target_files, target_symbols, root_cause_plan_500tok, verified_repro_py}`.
   - **Stage 2 — Fresh-Context Focused Editor (`max_steps = 45`, `effort = "high"`, `nudge@14`, `urgent@28`):**
     - Starts with a **completely fresh `0`-token conversation history** (eliminating 15–25 steps of exploration context bloat!) containing:
       - Problem statement
       - Stage 1's concise `root_cause_plan` + `target_files` / `target_symbols`
       - Stage 1's verified base-failing `/tmp/plan_repro.py` already placed in `/tmp/repro.py`!
     - Keeps clean `S4` editing flow + auto-mapped base-module regression gate (triggered ONLY when `base_tests_clean_on_base == True`!).
   - Run **2 independent `S6-plan2` seeds (`plan2_A` `s=700`, and `plan2_B` `s=850` on all `36` or zero-leakage uncertain subset)** across the `36` Pass-1 misses.

3. **Step 4C — Final Zero-Leakage `S5-select v2` Across `{plan2_A, plan2_B}` AND Pooled `{V18 B/C/D + plan2_A/B}`:**
   - Score every candidate strictly zero-leakage against the **shared verified base-failing repro suite** (Stage 1's `/tmp/plan_repro.py` + candidate repros) + `base_tests_clean_on_base` + consensus tie-break.
   - Report BOTH:
     - **Deployable Zero-Leakage Score (`n = 100`):** standalone `S1-v2 + S6-plan2`, `S1-v2 + S5-select-v2({plan2_A, plan2_B})`, and full zero-leakage ensemble, with exact Wilson 95% CI, paired McNemar `p` vs `74/100` and `73/100`, and `kJ/solve`.
     - **Oracle Union Upper Bound (`n = 100`):** specifically tracking how many of V18's **`21` previously never-solved tasks** `S6-plan2` breaks open!
     - Per-repo, per-difficulty, and failure-bucket conversion tables.

4. **Step 4D (Optional Feasibility Audit — ONLY If Higher-Precision GGUF Supplied):**
   - If an `IQ3_M`, `IQ4_XS`, or mixed-precision Inkling-2-Mini GGUF is added under `~/.local/share/baki-inkling2/models/`, measure exact VRAM residency (`64K` & `96K`, `K=q8_0/V=q4_0`), `d8k`/`d48k` `tok/s`, and evaluate directly on the remaining hard-floor tasks (`n <= 21`).

---

## Exit Criteria & Final Clean State

1. **Track 1 (Step 4C):** `pytest`, `pylint`, and `flask` venvs repaired (`>= 3` gold-verified instances PASS per repo), `django`/`sympy`/`sphinx` zero regression, `m50`/`holdout50` untouched, saved to `v19_release/v19_venv_parity_audit.json`.
2. **Track 2 & Track 3:** Either V19 promoted across all 6 gates (`cand21_v19_*_gfx1201`, `0 B` spill, `0.00000000` KLD, live `rocprofv3`, round-trip `rollback_daily_to_v18.sh`, `run-model.v18.bak`, `v19_release/` provenance & patches, `docs/V19-PROMOTION-2026-12-XX.md`, `UPSTREAM-PR-PREP` updated), OR clean negative verdict documented with zero mutations to promoted V18.
3. **Track 4:** Complete `n = 100` zero-leakage report at `docs/V19-SWEBENCH80-N100-PLAN2-SELECTV2-2026-12-XX.md` + sanitized `v19_release/v19_track4_swebench80_summary.json` (both deployable zero-leakage score and oracle union bound, Wilson 95% CIs, paired McNemar `p`, `kJ/solve`, `21`-hard-task conversion breakdown).
4. **Clean Host & Repo State:** `0` sandboxes in `/tmp/baki_swebench_sandboxes/`, no `/tmp/repro.py`, `port_8091=CLOSED`, live `:9119` untouched, `hermes-inference-model.service=inactive`, `card1` idle `~57.14 MiB`, clean commit & push to `BAKI-inkling2-mini-repo` `origin/main` (zero raw JSONLs/binaries/credentials; **NEVER push to `llama.cpp` or open public PRs**).
