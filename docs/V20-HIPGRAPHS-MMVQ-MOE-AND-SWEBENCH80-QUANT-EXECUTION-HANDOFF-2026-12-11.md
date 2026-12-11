# V20 Execution Handoff Package: `gfx1201` HIP Graphs & `IQ4_NL` MoE Optimization (`V20`) + Breaking `80%+` Deployable on `SWE-bench Verified` & Cross-Repo Expansion (2026-12-11)

**Starting Baseline (Verified `origin/main` `1e5de2f`, Clean & Idle):**
- **Promoted Daily Runtime:** Immutable **V19 (`cand21_v19_rdna4_wmma_qkv_gfx1201`, commit `33f665bac4b74c317ab0f43b3f4b7c3c13069b8e`, Build `237`, 4 commits above V18 `a92aedbf5`, stacked on `ggml-org/llama.cpp` `ebbaef190`, `96K/b2048/ub1024`, `K=q8_0/V=q4_0`, adaptive `D4 -> D5 @ 32768`, `--reasoning-budget 4096`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm TheRock `10.3.0a20261126`).
  - Promotion report & provenance: [`docs/V19-PROMOTION-2026-12-11.md`](V19-PROMOTION-2026-12-11.md) & [`v19_release/V19_SOURCE_AND_BUILD_PROVENANCE.md`](../v19_release/V19_SOURCE_AND_BUILD_PROVENANCE.md).
  - Live target+DSpark `rocprofv3` baseline (`d=8K D4` & `d=65K D5`): [`v19_release/v19_rocprof_summary.json`](../v19_release/v19_rocprof_summary.json).
  - Instant V18 rollback verified: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/scripts/rollback_daily_to_v18.sh` + `~/.local/share/hermes-inference-ui/run-model.v18.bak`.
  - **V19 ABBA Reference (`daily96k`):** `d8k = 135.74 tok/s` (`+7.41%` vs V18, exact `D4` SHA `5288e284debf5e28`), `d48k = 96.40 tok/s` (`+5.21%`, exact `D5` SHA `2a10c2afcb720673`), `d90k = 86.30 tok/s` (`+5.84%`, exact `D5` SHA `d74bad7641b9be3c`), `warm_agent_16k = 89.55 tok/s` (`15.114 s`, `+6.27%`, `-4.65%` J), `diverse_fixed_decode = 96.79 tok/s` (`2.2626 J/tok`, `+4.37%`, `-3.21%` J/tok), `8/8` `0.00000000` KLD, `12/12` Gate 4A (`62.706 s`, `13,079.97 J`), `10/10` Gate 4B soak (`18.230 s` med, `min_free = 1,927.85 MiB`), `6/6` 120K needles, `3/3` Stage B2 Hermes smoke PASS (`min_free = 1,975.16 MiB`).
  - **V19 Live `rocprofv3` Profile:** `1,442` target-verify dispatches/pass (`-96` vs V18, `-534` vs V16 `-27.02%`), `169 / 191` DSpark dispatches (`D4 / D5`), `0 B` decode/verify/draft scratch.
    - At `d=8K` (`D4`, `M=5`): **`22.413 ms`** pass wall = **`17.418 ms` (`77.7%`) GPU busy** + **`4.989 ms` (`22.3%`) host/CP gap**.
    - At `d=65K` (`D5`, `M=6`): **`26.925 ms`** pass wall = **`21.928 ms` (`81.4%`) GPU busy** + **`4.998 ms` (`18.6%`) host/CP gap**.
- **SWE-bench Verified `n = 100` Baseline (`m50` + Disjoint `holdout50`, 100% Gold-Verified, Zero Leakage):**
  - Report & summary: [`docs/V19-SWEBENCH80-N100-PLAN2-SELECTV2-2026-12-11.md`](V19-SWEBENCH80-N100-PLAN2-SELECTV2-2026-12-11.md) & [`v19_release/v19_track4_swebench80_summary.json`](../v19_release/v19_track4_swebench80_summary.json).
  - Pass 1 (`S1-v2`, `minimal`): **`64/100 (64.0%)`**.
  - V17 2-Tier (`S1-v2 + S4`): **`74/100 (74.0%)`**.
  - V19 Deployable Zero-Leakage Record (`S1-v2 + S5-select v2 ({V18 B,C,D + plan2_A,B})`): **`75/100 (75.0%)`** (`[65.70%, 82.45%]`; `m50 37/50`, `holdout50 38/50`; `p = 0.000977` vs Pass-1).
  - V19 `{plan2_A, plan2_B}` alone under `S5-select v2`: **`72/100 (72.0%)`** (**`100.0%` selection efficiency**, `8/8` rescues, `69.85 kJ/solve`).
  - Oracle Upper Bounds: **`79/100`** (`V18 B..D + plan2_A,B`), **`80/100`** cumulative across all 7 escalation runs (`V17 S4 ∪ V18 A..D ∪ V19 plan2_A,B`), leaving **`20/100` hard-floor tasks (`0/7`)**.
  - Staged candidate JSONLs:
    - V18 `{A,B,C,D}`: `/home/asens/.gemini/antigravity/scratch/inkling2-v18-staging/stage_swebench80_n100/`
    - V19 `{plan2_A, plan2_B}`: `/home/asens/.gemini/antigravity/scratch/inkling2-v19-staging/stage_swebench80_plan2/`
  - Repaired & Verified Cached SWE-bench Venvs (`uv`, Python `3.10.22`): `/home/asens/.gemini/antigravity/scratch/inkling2-v13-staging/swebench_work/venvs/{django,sympy,sphinx,pytest,pylint,flask}` (`pytest` `3/3`, `pylint` `4/4`, `flask` `3/3` gold-verified PASS in [`v19_release/v19_venv_parity_audit.json`](../v19_release/v19_venv_parity_audit.json)).
- **Local Models & Storage:**
  - BAKI (`1.6 TiB` free): `~/.local/share/baki-inkling2/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`11 GiB`), `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/models/dspark-Inkling-2-Mini-Q8_0.gguf` (`386 MiB`). *(No BF16/safetensors or `IQ3_M`/`IQ4_XS` GGUF currently on BAKI or `inkling-lab`.)*
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — strictly **`-j3` max**; `7.3 GiB` free; clean branch `v19-opt` `33f665bac` in `~/workspace/upstream-pr-staging/llama.cpp`, build dir `~/workspace/upstream-pr-staging/build-gfx1201`).
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service=inactive` (untouched), `card1` idle `57.14 MiB`, `0` sandboxes in `/tmp/baki_swebench_sandboxes/`.
- **Upstream PR Gate (Decoupled):** All 27 prepared PRs (`PR-1..PR-27`) remain local in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md). **NEVER push to any `llama.cpp` fork or open public PRs on `ggml-org/llama.cpp` without explicit user sign-off.**

---

## Hard Operational Guardrails (All Tracks)

1. **Single GPU job at a time on BAKI.** Manage port `8091` via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT` (or `abba_runner.ManagedServer`). Run CLI `llama-bench` / `test-backend-ops` / `rocprofv3` *only* when `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases (`V2–V19`), live Hermes `:9119`, or `hermes-inference-model.service`.** Promote V20 ONLY after all 6 promotion gates pass against immutable V19 `33f665bac`, with round-trip tested `scripts/rollback_daily_to_v19.sh` and `run-model.v19.bak`.
3. **Never mutate `m50` or `holdout50` manifests or break any cached venv.** Any new multi-repo evaluation split (Track 2D) MUST be written to a **brand-new separate manifest file** (e.g., `swebench_verified_multirepo_generalization_manifest.json`) leaving `m50` and `holdout50` bit-for-bit untouched.
4. **Thermal, VRAM, Sandbox, & Build-Host Safety:**
   - Keep `SyncGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs.
   - Enforce steady-state `min_vram_free_mib >= 1,900 MiB` (`daily96k`), `>= 1,000 MiB` (`long128k`), and post-run recovery to `~57.14 MiB`.
   - Always pass `/dev/null` as the output path to `llvm-objcopy --dump-section .hip_fatbin=... <obj> /dev/null`.
   - All SWE-bench runs must use ephemeral `git archive <base_commit>` sandboxes in `/tmp/baki_swebench_sandboxes/` (destroyed with `chmod -R u+w` fallback in `finally:`) and unlink `/tmp/repro.py` & `/tmp/plan_repro.py` in `finally:`.
   - Strictly `-j3` max on `inkling-lab`; verify `df -h ~ >= 3 GiB`.
5. **Single-Variable Discipline, Bit-Exactness, Zero Leakage, & Repo Hygiene:**
   - Branch `v20-opt` cleanly from `v19-opt` (`33f665bac`). Test one change per commit; revert any change with `> 0 B` register spill, `KLD > 0.000000` (for bit-exact kernels; see `20b-2` KLD policy below), broken greedy SHAs, or Gate 4A regression.
   - **Zero leakage on SWE-bench:** Planners, editors, differential test synthesizers, and `S5-select v3` may ONLY inspect unmodified `base_commit` files and candidate-generated sandbox artifacts — NEVER `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, or gold `patch`.
   - Commit ONLY docs, sanitized JSON summaries, patch files, and scripts to `BAKI-inkling2-mini-repo` — zero raw JSONLs, binaries, `.pyc`, tarballs, weights, or credentials.

---

## Execution Overview (`Track 1` → `Track 2` → `Track 3` → `Track 4`)

| Track | Scope | Est. Time | Hard Gate / Deliverable |
|---|---|---:|---|
| **Track 1 (V20 `gfx1201` Inference Speed)** | **1A: HIP Graph Capture Audit & Enablement (`4.99 ms` host/CP gap!); 1B: Optimize #2 GPU Kernel `mul_mat_vec_q_moe` (`IQ4_NL`/`Q2_0`, `3.49–4.04 ms`, `51×`); 1C: Optional Wave 4 Dispatch Fusion (`short_conv`/`depth_mix`) if HIP Graphs cannot cover them** | `~3–5 h` | Targets **`+5%..+18%` `tok/s` across all depths**, `0 B` spill, `0.00000000` KLD, 100% bit-exact greedy SHAs, `min_free >= 1,900 MiB` (`daily96k`). |
| **Track 2 (Conditional Full 6-Gate V20 Promotion)** | **Stage 29-binary `cand22_v20_*_gfx1201`, pass Gates 1–6 vs immutable V19 `33f665bac`, live `rocprofv3`, round-trip `rollback_daily_to_v19.sh`, `run-model.v19.bak`, `v20_release/` provenance & patches** | `~1.5–2 h` | Promotes V20 ONLY if clear net win over V19 across all 6 gates (`0 B` spill, `0.000000` KLD, `12/12` quality, `10/10` soak, `6/6` 120K needles, `3/3` Stage B2). |
| **Track 3 (`SWE-bench Verified 80%+` Deployable on `n = 100`)** | **3A: Higher-Precision Quant Audit (`IQ3_M`/`IQ4_XS` VRAM-fit & 20-hard-task eval if available/downloadable); 3B: `S6-plan2 v2` (eliminate `15/36` empty patches via forced-edit escalation + `S4` fallback); 3C: `S5-select v3` Zero-Leakage Differential Test Synthesis on disagreeing top candidates (`75 -> 78–80+/100`)** | `~3–5 h` | Targets **`>= 78–80 / 100` deployable zero-leakage score** with Wilson 95% CI, paired McNemar `p` vs `75/100` & `74/100`, `kJ/solve`, and `20`-hard-task conversion audit. |
| **Track 4 (Cross-Repo Generalization Split — `pytest`, `pylint`, `flask`)** | **Build a NEW separate gold-verified multi-repo split (`n = 24–30` across `pytest`, `pylint`, `flask`; `m50`/`holdout50` untouched) and evaluate V20 `S1-v2` + `S6-plan2 v2` + `S5-select v3` (zero leakage)** | `~1.5–2.5 h` | Proves end-to-end generalization beyond Django/SymPy with sanitized summary JSON + report in `docs/`. |

---

## Track 1 — V20 `gfx1201` Inference Speed: HIP Graphs (`20a-*`) & `IQ4_NL` MoE (`20b-*`)

Branch `v20-opt` cleanly from `v19-opt` (`33f665bac`) on `inkling-lab:~/workspace/upstream-pr-staging/llama.cpp`. Stage experiments under `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_track1_v20_speed/`.

### V19 `rocprofv3` Bottleneck Table (`v19_release/v19_rocprof_summary.json`)

| Bottleneck | Exact V19 Kernel / Phase | Calls / Pass | `d=8K` (`M=5`) | `d=65K` (`M=6`) | Optimization Target |
|---|---|---:|---:|---:|---|
| **#1 Launch Overhead** | **Host/CP Inter-Dispatch Gap** | `1,442` | **`4.989 ms`** (`22.3%` wall) | **`4.998 ms`** (`18.6%` wall) | **Subtrack 1A: HIP Graph capture (`-2.0 to -3.5 ms`!)** |
| **#2 Compute Kernel** | `mul_mat_q_few_wmma<...>` (`Q6_K`, `Q5_K`, `Q4_K`, `IQ2/IQ3` MoE) | `239` | `7.681 ms` | `8.150 ms` | Already cut `-16.5%` in V19 |
| **#3 Compute Kernel** | **`mul_mat_vec_q_moe<IQ4_NL / Q2_0>`** (`ffn_down_exps`) | **`51`** (`45` `IQ4_NL`, `6` `Q2_0`/`IQ1`) | **`3.49 ms`** | **`4.04 ms`** | **Subtrack 1B: RDNA 4 `IQ4_NL` MoE (`-1.0 to -1.5 ms`!)** |
| **#4 Compute Kernel** | `flash_attn_ext_f16<128,128,...>` | `48` | `1.35 ms` | `4.78 ms` | Memory-bandwidth bound at 65K |
| **#5 Small Kernels** | `short_conv_f32` (`88×`) + `depth_mix_f32` (`66×`) + `mul_mat_f` (`64×`) | `218` | `1.02 ms` + `0.74 ms` gap | `1.06 ms` + `0.74 ms` gap | **Subtrack 1C** (only if HIP Graphs don't eliminate gap) |

### Subtrack 1A — HIP Graph Capture Audit & Enablement (`20a-*`, HIGHEST UPSIDE)
1. **5-Minute Diagnostic First (Zero Code Changes):**
   - Run V19 `llama-server` on `:8091` with `GGML_CUDA_GRAPH_DEBUG=1` (and `GGML_CUDA_FORCE_CUBLAS` unset) for one `d=8K` (`D4`) + one `d=48K` (`D5`) decode request, capturing stderr (`ggml-cuda.cu:3129–3665`).
   - Inspect the exact diagnostic output to answer:
     1. Is `graph->disable_due_to_gpu_arch` firing on `gfx1201` (`ggml-cuda.cu:3587`)?
     2. Is `graph->disable_due_to_too_many_updates` or `disable_due_to_failed_graph_capture` firing?
     3. Which specific node / op / property change (`n_tokens` oscillating between `1` and `5`/`6` during DSpark verify vs draft, `ggml_cgraph` address churn, `GGML_OP_SET_ROWS` / `SSM_CONV` / `short_conv` / `loop_ctrl` / `ggml_cuda_q8_1_cache` / `hipMemcpyAsync` / `cuda_graph_update_required`) prevents steady-state replay?
     4. Check `ggml-cuda.cu:3699–3718` (`ggml_backend_cuda_graph_optimize`): verify whether `use_cuda_graph == true` disables `graph_optimize` fusions — **CRITICAL:** we MUST keep all V17–V19 fusions active alongside HIP Graph capture!
2. **Targeted Engineering Fixes (`20a-1`, `20a-2`):**
   - **If `graph_optimize` is skipped when `use_cuda_graph == true`:** Fix `ggml-cuda.cu:3718` so safe static fusions (`fusion.cu`) remain enabled when capturing HIP Graphs (verify captured node parameters don't alias changing host pointers!).
   - **If `n_tokens` alternation (`M=5` verify vs `M=1` fallback or DSpark `n_draft=4` vs `5`) invalidates a single graph slot:** Verify whether `llama.cpp` already keys graphs per `graph_key` / `n_nodes` (`cuda_ctx->cuda_graph(graph_key)`) and extend the key or small LRU cache (`2–4` shapes: `M=1`, `M=5`, `M=6`, DSpark `D4`/`D5`) so target-verify `M=5`/`M=6` hits warm HIP Graph replay on **every steady-state verify pass** without recompiling!
   - **If a specific Inkling-2 or DSpark op blocks `hipStreamBeginCapture` (e.g., synchronous `hipMemcpy` inside `ggml_cuda_op_*` or host-side dynamic allocation):** Audit that exact op and eliminate the blocking sync call (or keep graph capture scoped cleanly to the target-verify graph).
   - **VRAM Guard (CRITICAL):** Measure `min_free_vram_mib` with HIP Graphs enabled (`hipGraphInstantiate` allocates GPU command buffers per captured graph — cap active graphs to `<= 2–3` so `daily96k` strictly keeps `min_free_vram_mib >= 1,900 MiB` and `long128k >= 1,000 MiB`, with clean teardown releasing 100% of graph VRAM on exit!).
3. **Hard Gate (`20a`):**
   - `0 B` spill, `0.00000000` KLD (`8/8` top-1 exact), `3/3` + `4/4` bit-exact greedy SHAs, `min_free_vram_mib >= 1,900 MiB`, clean 10-cycle soak with `0` VRAM leak (`card1` returns to `57.14 MiB`), and **`>= +3.0%` net `tok/s` gain** across `d8k`, `d48k`, `d90k`, `warm_agent_16k`, and `diverse`.
   - Also check `rocprofv3` inter-dispatch gap: confirm host/CP gap drops from `4.99 ms` toward `<= 2.5 ms`!

### Subtrack 1B — Optimize #2 GPU Kernel: `mul_mat_vec_q_moe` (`IQ4_NL` & `Q2_0`, `3.49–4.04 ms`, `20b-*`)
Audit confirmed `mmvq.cu:282` (`get_mmvq_mmid_max_batch_rdna4`) currently returns **`7`** for `GGML_TYPE_IQ4_NL`, routing all `45` `ffn_down_exps` `IQ4_NL` calls (`M=5/6`) into `mul_mat_vec_q_moe<IQ4_NL, 8, false>` (`mmvq.cu:1018`, `3.0–3.4 ms/pass`) even though `mmq-few.cu:952` ALREADY implements `mul_mat_q_few_wmma<GGML_TYPE_IQ4_NL>`!

Investigate in exact single-variable order:
1. **`20b-1` — Direct `mul_mat_vec_q_moe<IQ4_NL>` RDNA 4 Audit & Optimization (`mmvq.cu:1018–1265`, bit-exact first!):**
   - Dump `mmvq.cu.o` ELF notes (`llvm-readelf --notes`) for `mul_mat_vec_q_moe<(ggml_type)20, 8, false>` (`IQ4_NL`) and `mul_mat_vec_q_moe<(ggml_type)42, 4, false>` / `(ggml_type)19` (`Q2_0`).
   - Check VGPRs, SGPRs, LDS, occupancy, and why `45` calls on `(1152, 2304, 128)` `M=5/6` take `3.0–3.4 ms` (`68–76 µs/call`!).
   - Specifically inspect whether `mul_mat_vec_q_moe` reloads the same expert's `IQ4_NL` weights once per token in `M=5/6` (instead of expert-grouped multi-column accumulation or `ncols_dst` batching when multiple tokens hit the same expert), and check `kvalues_iq4nl` LUT lookup / `nwarps` / `rows_per_block` (`8` vs `4`) on `gfx1201`.
2. **`20b-2` — `IQ4_NL` Expert-Grouped `mul_mat_q_few_wmma` with V19 `ncols==1`/`ncols==2` Fast-Paths (`mmq-few.cu` + `mmvq.cu:282`):**
   - Note: Switching `IQ4_NL` from `mmvq_moe` to `mul_mat_q_few_wmma` (lowering `get_mmvq_mmid_max_batch_rdna4(IQ4_NL)` from `7` to `4` AND adding V19's wave-uniform `ncols==1` & `ncols==2` fast-paths to `mmq_few_wmma_vec_dot_iq4_nl` in `mmq-few.cu`!) reuses each loaded expert weight across all tokens in `M=5/6` that share an expert AND uses RDNA 4 `16×16×16` WMMA!
   - **Important KLD / Bit-Exact Check:** Because WMMA changes FP accumulation order vs `mmvq_moe`, check `kld_vs_V19` immediately:
     - Prefer `0.00000000` KLD (`20b-1` bit-exact `mmvq_moe` optimization) if it achieves `>= +2.0%` `tok/s`.
     - For `20b-2` (`IQ4_NL` WMMA), ONLY keep if: (a) `0 B` spill, (b) `test-backend-ops -b ROCm0 -o MUL_MAT_ID` `1,506/1,506` PASS, (c) **`kld_vs_V19 <= 1e-4`** (`8/8` top-1 exact on ABBA probes!), (d) Gate 4A `12/12` PASS & Gate 4B `3/3` needles + `10/10` soak PASS, and (e) **`>= +2.5%` net `tok/s` gain** over V19 (or `20b-1`). Otherwise revert cleanly and document the negative result!

### Subtrack 1C — Conditional Wave 4 Dispatch Fusion (`20c-*`, ONLY If HIP Graphs Do Not Eliminate Host Gap)
- Only pursue if Subtrack 1A cannot keep target-verify in HIP Graph replay:
  - Audit `short_conv_f32<false,false,false>` (`88×`) + `depth_mix_f32<192,4>` (`66×`) adjacency in `v19_live_d65k_kernel_trace.csv` for clean 1:1 `0 B`-spill fusions (`>= +1.5%` net `tok/s`, `0.00000000` KLD, bit-exact SHAs).

---

## Track 2 — Conditional Full 6-Gate V20 Promotion (ONLY If Track 1 Delivers Clear Net Win Over V19 `33f665bac`)

Stage under `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_track2_promotion/`:
- Build full 29-binary release on `inkling-lab` (`-j3`), sync to `candidates/cand22_v20_*_gfx1201/bin/` + `releases/v20_*_gfx1201/candidate_bin_SHA256SUMS` (`bin/<file>` relative format, `29/29 OK`).
- **Gate 1 (ELF Audit):** `0 B` spill across every new/modified kernel (`llvm-objcopy ... /dev/null` + `llvm-readelf --notes`).
- **Gate 2 (Correctness):** `test-chat` `100%` PASS + `test-backend-ops -b ROCm0` `100%` PASS across all touched ops.
- **Gate 3 (Counterbalanced ABBA vs Immutable V19 `33f665bac`):** `v10_bench_harness.py --mode abba` (`all_arms_ok=true`, `KLD <= 1e-4` / prefer `0.00000000`, `8/8` top-1 exact, clear net `tok/s` & `J/tok` win over V19, `min_free >= 1,900 MiB`).
- **Gate 4 (`phase3_qualify.py`):** `12/12` coding+admin (wall & energy `<= V19`'s `62.706 s` / `13,079.97 J`), `3/3` 87.5K needles, `3/3` cancels, `10/10` soak (`190/190` tools, `0` VRAM leak).
- **Gate 5 (`128K` x2 & `64K` Desktop):** `6/6` 120K needles (`min_free >= 1,000 MiB`) + `64K` desktop (`19/19` tools, `min_free >= 1,500 MiB`).
- **Gate 6 (Atomic Promotion, Rollback, Stage B2 Smoke, & Live `rocprofv3`):**
  - 4 `v20_profile_*.env` files, round-trip tested `scripts/rollback_daily_to_v19.sh`, `~/.local/share/hermes-inference-ui/run-model` (`run-model.v19.bak` + `RUN_MODEL_VERIFY_EXACT_OK`), `eval_server.sh` `long128k` update, `3/3` Stage B2 Hermes smoke PASS (`>= 1,900 MiB` free VRAM).
  - Live `rocprofv3` capture (`d=8K D4` & `d=65K D5`) -> `v20_release/v20_rocprof_summary.json`.
  - Export `v20_release/patches/*.patch`, `v20_release/V20_SOURCE_AND_BUILD_PROVENANCE.md`, `docs/V20-PROMOTION-2026-12-XX.md`, and append new PRs (`PR-28+`) to `docs/UPSTREAM-PR-PREP-V6-V12.md`.

---

## Track 3 — Breaking `80%+` Deployable on `SWE-bench Verified n = 100` (Zero Leakage)

Stage all raw JSONLs under `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_swebench80_v20/`. Run on promoted V20 `daily96k` (or V19 `daily96k` if Track 1 is a clean negative).

### Empirical Diagnosis From V19 Track 4 (`v19_release/v19_track4_swebench80_summary.json`)
- **What succeeded:** `S5-select v2` reached **`100.0%` (`8/8`)** efficiency on `{plan2_A, plan2_B}`, lifted pooled deployable to a new record **`75/100`** (`p = 0.000977` vs Pass-1), and pushed cumulative 7-run oracle to **`80/100`**.
- **Three exact levers to push deployable from `75/100` toward `78–82/100`:**
  1. **Subtrack 3A — Higher-Precision Quant Audit (`IQ3_M` / `IQ4_XS` / Mixed-Precision GGUF, IF Available):**
     - Check `~/.local/share/baki-inkling2/models/` (and check whether an official higher-precision Inkling-2-Mini GGUF such as `IQ3_M`, `IQ4_XS`, or `Q4_K_S` is publicly hosted on HuggingFace where `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` came from — inspect GGUF metadata `general.name`/`general.repo_url` via `llama-gguf` or Python first!).
     - **VRAM Fit Math on BAKI (`16,304 MiB`):** Currently `IQ3_S` (`11.0 GiB`, `10,001 MiB` on ROCm0) leaves `1,935 MiB` free at `96K` (`Q8_0/Q4_0`) and `~2,500+ MiB` free at `64K` (`Q8_0/Q4_0`). Any GGUF up to **`~12.0–12.5 GiB` ROCm0 residency** fits `64K`–`96K` cleanly in `16 GiB` (`min_free >= 1,000 MiB`)!
     - If a higher-precision GGUF (`IQ3_M` / `IQ4_XS` / `Q4_K_S`) is available and fits `>= 64K` with `min_free >= 1,000 MiB`:
       1. Benchmark `d8k` / `d48k` `tok/s` & VRAM headroom vs `IQ3_S`.
       2. Run targeted `S6-plan2 v2` directly on the **`20` remaining `0/7` hard-floor tasks** (`9` SymPy, `10` Django, `1` Sphinx) first (`~1.5 h`) to measure exact capability lift on the hard floor!
       3. If it solves `>= 3/20` of the hard floor, extend to all `36` Pass-1 misses and pool into `S5-select v3`!
     - If NO higher-precision GGUF is available locally or downloadable without auth, document cleanly and execute Subtracks 3B & 3C on `IQ3_S`!

  2. **Subtrack 3B — `S6-plan2 v2`: Eliminate `15/36` Empty Patches (`scripts/run_track7_swebench80_v20.py`):**
     - In V19, `plan2_A` and `plan2_B` both suffered **`15/36` (`41.7%`) empty patches** (`step28_empty_triggers = 21/36`), vs only `6/36` in V18 `cand_A`, because when Stage 1 exhausted its 14-step budget without a clean plan/repro, Stage 2 still wandered until step 45 without a hard edit escalation.
     - **Three clean fixes in `S6-plan2 v2` (`plan2v2_A` `seed=900`, `plan2v2_B` `seed=1050`):**
       1. **Stage 1 early plan emission:** Enforce hard final-plan emission at step `12` (giving `2` clean steps to verify `/tmp/plan_repro.py` and emit structured `TARGET_FILES / TARGET_SYMBOLS / ROOT_CAUSE / FIX_PLAN`).
       2. **Clean `S4` fallback when Stage 1 fails:** If Stage 1 produces NO verified base-failing `/tmp/plan_repro.py` AND empty `TARGET_FILES`, launch Stage 2 with the clean `S4` prompt (avoiding poisoning Stage 2 with an unverified/incomplete Stage 1 guess!).
       3. **Staged Forced-Edit Escalation in Stage 2 (`max_steps = 45`):** Keep `nudge@14` and `urgent@28`, AND add a **hard final-edit escalation at `step 35` & `step 40`** if `git diff` is still `0 B`: instruct the model to apply its single best concrete hypothesis via `edit_file` immediately and test with `/tmp/repro.py` (target: cut empty patches from **`15/36` -> `<= 4/36`**!).

  3. **Subtrack 3C — `S5-select v3`: Zero-Leakage Differential Test Synthesis (`75 -> 78–80+/100`):**
     - **Exact diagnosis of the 4 missed oracle rescues in V19 `75/100` (`11/15`):** `pylint-6386`, `sympy-18698`, `sympy-19495`, `django-15916` all had multiple clean non-empty candidate patches that **disagreed** on behavior, while the existing repro pool either had `0` valid repros or didn't cover the exact behavioral divergence between the top two patches.
     - **Strictly Zero-Leakage Differential Verification (`S5-select v3`):**
       - Whenever `S5-select v2` has `>= 2` distinct clean non-empty candidate patches (`patch_sha_1 != patch_sha_2`) that are **tied on `(clean_nonempty, base_score, valid_repros_passed)`** (zero-leakage uncertainty trigger — typically only `8–15` of the `36` misses!):
       - Launch a **1-shot read-only Differential Test Synthesizer** (`max_steps = 6`, `effort = "high"`, NO `edit_file`, zero gold leakage) given:
         - The original problem statement
         - Candidate Patch 1 (`diff_1`) and Candidate Patch 2 (`diff_2`) (anonymized as `Patch X` and `Patch Y`, randomized order!)
         - Prompt: *"Read the relevant unmodified source file(s) if needed, analyze where Patch X and Patch Y behave differently against the Problem Statement (including edge cases), and write a standalone Python test `/tmp/diff_repro.py` that: (1) FAILS on unpatched `base_commit`, and (2) asserts the exact specification required by the Problem Statement so it cleanly distinguishes the correct fix from the incomplete/buggy fix."*
       - Harness verifies `/tmp/diff_repro.py` FAILS on unpatched `base_commit` (discarding any vacuous/broken script!), then runs it against ALL candidate patches and adds it directly into `valid_repros` for `S5-select v3`!
     - **Score & Report (Strictly Zero-Leakage):**
       - Evaluate `S5-select v3` on: (a) CPU-only + GPU diff-synth validation against V18+V19 staged pool (`75/100 -> ?/100`), (b) `{plan2v2_A, plan2v2_B}`, and (c) full pooled `{V18 B..D + V19 plan2 + V20 plan2v2}` (plus higher-precision quant arm if Subtrack 3A ran).
       - Report deployable zero-leakage score, oracle upper bound, Wilson 95% CI, paired McNemar `p` vs `75/100` & `74/100`, `kJ/solve`, and `20`-hard-task conversion in `docs/V20-SWEBENCH80-N100-QUANT-DIFFSELECT-2026-12-XX.md` + `v20_release/v20_track3_swebench80_summary.json`.

---

## Track 4 — Cross-Repo Generalization Split (`pytest`, `pylint`, `flask`; `~1.5–2.5 h`)

Now that V19 Track 1 repaired and gold-verified the `pytest`, `pylint`, and `flask` venvs (`10/10` PASS in `v19_venv_parity_audit.json`), prove that our V20 runtime + two-stage + differential-selection pipeline generalizes beyond Django/SymPy without touching `m50` or `holdout50`:
1. **Build a brand-new separate manifest** at `/home/asens/.gemini/antigravity/scratch/inkling2-v20-staging/stage_multirepo/swebench_verified_multirepo_manifest.json` (`n = 20–30` gold-verified instances sampled from `pytest-dev/pytest`, `pylint-dev/pylint`, and `pallets/flask` — every single instance pre-verified CPU-only: fails on `base_commit`, 100% passes on gold patch!).
   - Note: SWE-bench Verified contains `1` Flask row (`5014`), ~`10` Pylint rows, and ~`19` Pytest rows (use all gold-verified passing rows from SWE-bench Verified for `pytest`/`pylint`/`flask`, up to `25–30` total; keep strictly separate from `m50`/`holdout50`!).
2. **Evaluate Zero-Leakage Pipeline on V20 `daily96k`:**
   - Pass 1 (`S1-v2`, `minimal`, `max_steps=40`) across the multi-repo split.
   - Pass 2 (`S6-plan2 v2` + `S5-select v3`) on Pass-1 misses ONLY.
3. **Report:** Per-repo (`pytest`, `pylint`, `flask`) Pass-1 vs 2-Tier vs `S5-select v3` resolve rates, Wilson 95% CIs, `tok/s`, `kJ/solve`, and zero-regression verification in `docs/V20-SWEBENCH-MULTIREPO-GENERALIZATION-2026-12-XX.md` + `v20_release/v20_track4_multirepo_summary.json`.

---

## Exit Criteria & Final Clean State

1. **Track 1 & Track 2 (`V20` Runtime):** Either V20 promoted across all 6 gates (`cand22_v20_*_gfx1201`, `0 B` spill, `KLD <= 1e-4` / prefer `0.00000000`, live `rocprofv3`, round-trip `rollback_daily_to_v19.sh`, `run-model.v19.bak`, `v20_release/` provenance & patches, `docs/V20-PROMOTION-2026-12-XX.md`, `UPSTREAM-PR-PREP` updated), OR clean negative verdict documented with zero mutations to promoted V19.
2. **Track 3 (`SWE-bench Verified n = 100`):** Complete zero-leakage report at `docs/V20-SWEBENCH80-N100-QUANT-DIFFSELECT-2026-12-XX.md` + sanitized `v20_release/v20_track3_swebench80_summary.json` (quant audit verdict, `S6-plan2 v2` empty-patch reduction, `S5-select v3` differential test synthesis lift, Wilson 95% CIs, paired McNemar `p` vs `75/100` & `74/100`, `kJ/solve`, `20`-hard-task breakdown).
3. **Track 4 (Multi-Repo Generalization):** Separate gold-verified `pytest`/`pylint`/`flask` evaluation reported at `docs/V20-SWEBENCH-MULTIREPO-GENERALIZATION-2026-12-XX.md` + sanitized `v20_release/v20_track4_multirepo_summary.json` (`m50` and `holdout50` 100% untouched).
4. **Clean Host & Repo State:** `0` sandboxes in `/tmp/baki_swebench_sandboxes/`, no `/tmp/repro.py` / `/tmp/plan_repro.py` / `/tmp/diff_repro.py`, `port_8091=CLOSED`, live `:9119` untouched, `hermes-inference-model.service=inactive`, `card1` idle `~57.14 MiB`, clean commit & push to `BAKI-inkling2-mini-repo` `origin/main` (zero raw JSONLs/binaries/`.pyc`/credentials; **NEVER push to `llama.cpp` or open public PRs**).
