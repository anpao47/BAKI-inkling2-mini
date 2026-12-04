# V8 Next-Stage Optimization Handoff Package (`BAKI` + `neon-bonsai-lab`)

**Created:** 2026-12-04  
**Baseline to Beat:** Promoted **V7 (`v7_loopctrl_sinkfa_gfx1201`, commit `cedc509c56a1e6efe8440f1c66efef5c8fa61525`, tree `aa099e0d2da2e7a42203c23d127ccf12f165fb8c`)**  
**Goal:** Push **Inkling 2 Mini** (`ISTA-DASLab GSQ-RCO IQ3_S` + `DSpark Q8_0` drafter) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, 640 GB/s GDDR6) below **`~21.0–21.5 s`** on the 96K Hermes 20-turn workload (down from `30.69 s` in V3 → `24.81 s` in V4 → `23.55 s` in V5 → `22.54 s` in V6 → `21.99 s` in V7), reclaim **`+10%` (`~1,428 tok/s`)** on 95K prefill, and cut **`64K–128K` long-context decode** latency — with zero quality, long-context recall, or memory regressions.

---

## 1. Verified Starting Environment & Exact Paths

### Host Separation (Mandatory)
- **Build / Source / Git VM:** `neon-bonsai-lab` (`ssh inkling-lab`, user `neonlab`, 6 vCPUs, 7.7 GiB RAM, **0 swap — ALWAYS cap builds to `-j3`**).
  - Verify connection:
    ```bash
    hostname -s # must print BAKI
    ssh -T -o BatchMode=yes -o ConnectTimeout=12 inkling-lab \
      'hostname -s; id -un; git -C "$HOME/workspace/inkling2-optimization/wt-phase2-exp" status -sb; git -C "$HOME/workspace/inkling2-optimization/wt-phase2-exp" rev-parse HEAD'
    ```
  - Main git repo (`origin/master` remote, last fetched at `df636cd876f25b5be76f37db0f40e37a42d5ca5b`): `~/workspace/inkling2-optimization/llama.cpp`
  - Active build worktree: `~/workspace/inkling2-optimization/wt-phase2-exp` (branch `v7-exp`, HEAD `cedc509c56a1e6efe8440f1c66efef5c8fa61525`, tree `aa099e0d2da2e7a42203c23d127ccf12f165fb8c`)
  - Incremental `gfx1201` build dir: `~/workspace/inkling2-optimization/build-phase2-exp-gfx1201` (pinned TheRock ROCm `10.3.0a20261126`, CMake `4.5.1`, `GGML_CUDA_FA_ALL_QUANTS=ON`, `LLAMA_BUILD_TESTS=OFF`)
  - Standalone `test-backend-ops` build trick (avoids rebuilding `ggml-hip` when testing kernels):
    ```bash
    g++ -O2 -std=c++17 -I"$WT/ggml/include" -I"$WT/ggml/src" "$WT/tests/test-backend-ops.cpp" \
      -L"$BLD/bin" -Wl,-rpath,\$ORIGIN -lggml -lggml-base -lpthread -o "$BLD/bin/test-backend-ops"
    ```
  - ELF VGPR / spill inspection in VM (for `gfx1201` device objects):
    ```bash
    LLVM_BIN="$HOME/workspace/inkling2-optimization/toolchain/rocm-10.3.0a20261126/lib/llvm/bin"
    "$LLVM_BIN/llvm-objcopy" --dump-section=.hip_fatbin="$TMP/fat.bin" "$OBJ"
    "$LLVM_BIN/clang-offload-bundler" --type=o --targets=hip-amdgcn-amd-amdhsa--gfx1201 --input="$TMP/fat.bin" --output="$TMP/dev.o" --unbundle
    "$LLVM_BIN/llvm-readelf" --notes "$TMP/dev.o"
    ```
  - Git commits in VM require inline identity: `git -c user.name=neonlab -c user.email=neonlab@local commit ...`
  - Always transfer compiled artifacts via `.tar.gz` (`llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`, plus `test-backend-ops`) to a fresh staging dir under `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/` on BAKI and verify SHA-256 after `scp`.

- **GPU Test Host:** `BAKI` (`AMD Ryzen 7 7800X3D`, 30 GiB RAM, `RX 9070` `gfx1201` at PCI `0000:03:00.0`; GNOME on Raphael iGPU `0000:0e:00.0`).
  - Starter kit root: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit`
  - Target model (local, verified): `/home/asens/.local/share/baki-inkling2/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`SHA-256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`)
  - Drafter model (local, verified): `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/models/dspark-Inkling-2-Mini-Q8_0.gguf` (`SHA-256 7cca0010feae71c25c8530b202e05fd9d1eae09f635ae4f5f31b9f20470e8c48`)
  - Promoted V7 binaries: `candidates/cand9_v7_loopctrl_sinkfa_gfx1201/bin/`
  - Immutable V7 release (`chmod 444`): `releases/v7_loopctrl_sinkfa_gfx1201/`
  - Active daily symlink: `config/daily_hermes_default.env -> v7_profile_96k_b2048_ub1024_default.env` (`96K / b2048 / ub1024 / D4`, `K=q8_0, V=q4_0`)
  - Additional V7 profiles: `v7_profile_96k_b2048_ub1024_q8q8.env`, `v7_profile_64k_b2048_ub1024_desktop.env` (`f16/f16`), `v7_profile_128k_b2048_ub512_q8q8.env`, `v7_profile_128k_b2048_ub1024_q8q4.env`
  - UI launcher script (updated for V7, `RUN_MODEL_VERIFY_EXACT_OK`): `/home/asens/.local/share/hermes-inference-ui/run-model` (backups: `run-model.v3.bak` .. `run-model.v6.bak` under `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/backups/`)
  - Rollback scripts (immutable V1–V6 untouched): `scripts/rollback_daily_to_v6.sh`, `rollback_daily_to_v5.sh`, `rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`
  - Harnesses on BAKI:
    - `ABBA` runner: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/abba_runner.py`
      - Override binaries via `--override-a/--override-b "SERVER_BIN=..." "SERVER_LD_LIBRARY_PATH=..."` and always verify `common_params_print_info: build` in `A1`/`B1` `llama_server.log`.
    - Quality + 87.5K needle + cancel + soak harness: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/phase3_qualify.py`
    - 128K 120K-needle harness: `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/run_128k_needles_120k.py`
    - Standalone `test-backend-ops`: `/home/asens/.gemini/antigravity/scratch/inkling2-v7-staging/bins/7c2_cedc509c5/test-backend-ops` (or freshly compiled with V8 bundle)
    - Profiler: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/bin/rocprofv3` (`--kernel-trace --output-format rocpd`; query `trace_results.db` via Python `sqlite3` — never SIGTERM `llama-server` under `rocprofv3`).
  - Archived experimental V7 patches ready for V8 reuse:
    - Phase 7D RDNA 4 WMMA MoE (`IQ3_XXS/IQ3_S/IQ2_XXS/IQ2_XS/IQ2_S`, `0 B` spill): `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/notes/v7_experimental_phase7d_wmma_moe.patch`
    - Phase 7C-3 uniform `mix()` diagnostic patch: `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/notes/v7_experimental_phase7c3_uniform_mix.patch`
  - GitHub SSH Deploy Key (verified write-capable, repo-scoped to `anpao47/BAKI-inkling2-mini`, zero edits to `~/.ssh/config` or `~/.ssh/known_hosts`):
    - Local clone: `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo`
    - Command prefix:
      ```bash
      export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_baki_inkling2_github -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_github"
      ```

### Non-Negotiable Safety Gates
- **NEVER modify** frozen/immutable V1, V2 (`ec3dac264`), V3 (`6117d0628`), V4 (`4cb56b200`), V5 (`ce524843e`), V6 (`c8989a86c`), or V7 (`cedc509c5`) releases, archived Campaign 9 STOP records, BAKI OS/drivers/clocks, `~/.ssh/config`, `~/.ssh/known_hosts`, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
- **GPU runtime gates on BAKI:** single GPU job at a time, `min_free_vram >= 512 MiB` (prefer `>= 1,000 MiB` daily), `attributable GTT delta <= 128 MiB`, 100% GPU residency (`49/49` target + `4/4` draft), junction `< 101 °C`, and verified idle return (`~57.14 MiB` VRAM, `~14.79 MiB` GTT, port `:8091` closed).
- **Sanitization gate:** Keep binaries, GGUF weights, raw logs, and credentials strictly out of GitHub.

---

## 2. V7 Baseline & Post-V7 `rocprofv3` Bottleneck Map

### V7 Measured Baseline
- **Promoted 96K Daily (`v7_profile_96k_b2048_ub1024_default.env`, `K=q8_0, V=q4_0`):**
  - Hermes 20-turn wall: **`21.993 s`** (`ABBA` `-2.10%` vs V6; live smoke **`21.911 s`**), `14,568 ms` TTFT (`-2.93%`), `7,422 ms` decode (`-0.43%`), **`4,071.8 J`** (`-3.66%`; live smoke `4,068.2 J`), `19/19` tools, `TASK_COMPLETE=True`, `toks = 1116`, `draft_mean_len = 4.25` (100% bit-exact with V6).
  - Cold 8K / 16K prefill: **`2,141.7 / 2,064.9 tok/s`** (`+4.18% / +3.79%` vs V6).
  - Warm append +512: **`451.7 ms`** (`-1.92%` vs V6).
  - Short decode 256: **`65.53 tok/s`** (`+0.40%` vs V6).
  - Near-full 95K prefill / decode: **`1,291.5 tok/s`** (`+2.52%`) / **`53.78 tok/s`** (`+0.53%`).
  - Memory: **`1,962.4 MiB`** min free VRAM, `14.19 MiB` GTT delta.
  - Quality & stability: **12/12** coding+admin (12/12 faster than V6, bit-exact `5,981/9,638` draft acceptance), **3/3** 87.5K needles (`1,414–1,429 tok/s`), **6/6** 120K needles across both 128K profiles (`1,034.8 MiB` and `1,063.6 MiB` free VRAM), **3/3** cancellations, **190/190** 10-cycle soak (`23.405 s` median, `0` VRAM leak).
- **Desktop 64K (`v7_profile_64k_b2048_ub1024_desktop.env`, `K=f16, V=f16`):**
  - Hermes 20-turn wall: **`21.810 s`** (`-2.22%` vs V6), **`4,046.9 J`** (`-2.54%`), cold 8K **`2,177.6 tok/s`** (`+5.02%`), cold 16K **`2,112.5 tok/s`** (`+4.77%`), short decode **`69.79 tok/s`**, **`1,559.5 MiB`** free VRAM.

### Remaining High-Value Bottlenecks Post-V7
1. **CPU `sched_graph_realloc` Eviction Storm (`~6.6 s` on 95K prefill / `64` reallocs during Hermes):**
   - A single `n_tokens == 1` step drops 120 `ggml_repeat` nodes in `src/models/inkling2.cpp:199`, causing `ggml_gallocr_reserve_n` to overwrite the `1,283.21 MiB` worst-case startup reservation with a tiny `tg=1` buffer. Every subsequent `n_kv` growth triggers `ggml_backend_synchronize()` + full CPU graph re-reservation (`64` times in Hermes + `161` times in `near_full_96k`, dropping 95K prefill from **`~1,428 tok/s`** to `1,291 tok/s`).
2. **Upstream `concat` Launch Overhead (`34.50 ms`, `2.82%` of `pp1024`):**
   - Upstream `llama.cpp` commit **`c59af87cb`** (`cuda : batch contiguous concat slices in one launch (#33463)`) landed after `59b716523` and directly targets Inkling 2's heavy `concat_cont` usage!
3. **`M=5` Speculative Decode MoE Kernels (`d=8192`, `23.03 ms/pass`):**
   - **5 `ffn_gate_up_exps` types (`6.898 ms/pass`, `30.0%`):** `IQ3_XXS` (`1.830 ms`), `IQ2_S` (`1.431 ms`), `IQ3_S` (`1.299 ms`), `IQ2_XXS` (`1.223 ms`), `IQ2_XS` (`1.116 ms`) — **archived Phase 7D patch ALREADY cuts these `-24.0%` to `5.243 ms/pass` (`-7.60%` total `M=5`, `0 B` spill)!**
   - **`IQ4_NL` `ffn_down_exps` (`2.862 ms/pass`, `12.4%`, `45` dispatches, `K=1152`, `ne0=2304`):** #1 remaining single kernel in `M=5` decode (`mul_mat_vec_q_moe`, 56 VGPR).
4. **Long-Context (`64K–128K`) KV Dequantization (`d=65536`, `32.15 ms/pass`):**
   - **`dequantize_block_q8_0` (`2.363 ms`) + `dequantize_block_q4_0` (`2.299 ms`) = `4.662 ms/pass` (`14.5%`)** materializing `f16` K/V buffers in VRAM every decode step before `flash_attn_ext_f16` (`5.659 ms`, `17.6%`) on the 8 full-attention layers!

### Already Ruled Out (Do NOT Repeat)
- **V1–V6 ruled-out items:** `D5`/`D6` on `Q8_0` DSpark, `--ctx-checkpoints 0`, `--cache-ram 0`, Tier 2B checkpoint skipping, `J=48`/`J=96` MMQ tile overrides, `FA MMA` `nthreads=256/occ=1`, `FA MMA (128,128,64)` `occ=2` 0-spill (`Q_in_reg=false` / `nbatch_fa=32`), `128K ub1024 q8_0/q8_0`, quantized DSpark drafters (`Q5_K_M`/`Q4_K_M`/`Q4_0`), lowering `IQ2_XS`/`IQ2_S` MMVQ crossover to `4`.
- **V7 ruled-out items:**
  - `96K K=f16, V=q4_0` (`-3.30%` wall, `-3.19%` energy, `-576 MiB` free VRAM vs `K=q8_0, V=q4_0`).
  - Branching graph topology on `n_tokens > 8` in `src/models/inkling2.cpp` (causes 32 `sched_graph_realloc`s and `-1.7%` on `cold_16k`).
  - Changing `inkling2.cpp:199` `mix()` directly without fixing `galloc`/`depth_mix` offset invariance (caused `toks` `1116` → `1167` and `95K TG` `-15.6%`).
  - Merging `loop_ctrl_forget` + `loop_ctrl_gain` into one 6-op kernel (`25.10 ms` vs `16.84 ms` for the two L2-hot 3-op halves) or fusing `rms_norm` into `loop_ctrl` (1-ULP shift).
  - Shifting FlashAttention softmax sink (`sink += query_sinks`) instead of subtracting `query_sink_t` on load (1-ULP shift on Turn 19 & 95K TG).
  - Hoisting `qs_lo`/`qs_hi`/`qh0`/`qh1` across the unrolled `s=0..7` loop in `mmq_few_wmma_vec_dot_iq3_*` (caused 16–20 B register spills).
  - Running `mul_mat_q_few_wmma<has_ids=true>` with `ksplit=true` on `nunits=9` (33% warp load imbalance + barrier stalls; always use `constexpr bool ksplit = !has_ids`).

---

## 3. Phased Execution Plan for V8 (Strict Order: 8A → 8B → 8C → 8D)

Create a fresh branch `v8-exp` from promoted V7 (`cedc509c56a1e6efe8440f1c66efef5c8fa61525`) in `~/workspace/inkling2-optimization/wt-phase2-exp`. Create a fresh staging dir `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/{bins,runs,logs,patches}` on BAKI. Test **one variable per counterbalanced `ABBA` run**.

### Phase 8A — Upstream Delta (`c59af87cb` Batched `concat`) + Bit-Exact `sched_graph_realloc` Fix *(Low–Medium Risk; Est. +1–2% Hermes, +10% 95K Prefill)*
1. **8A-1 (Upstream Delta Audit & Cherry-Pick):**
   - Fetch `origin/master` in `~/workspace/inkling2-optimization/llama.cpp` and audit commits since `59b716523` (already spotted: **`c59af87cb`** `cuda : batch contiguous concat slices in one launch (#33463)` targeting `34.50 ms` prefill `concat`, and **`df636cd87`** `server: making signal handler async-signal-safe (#33481)`).
   - Cherry-pick clean, relevant commits onto `v8-exp`, run `test-backend-ops -o CONCAT`, and run counterbalanced `ABBA --suite full` vs V7 (`cedc509c5`). Keep ONLY verified net-positive, bit-exact (or regression-free) commits.
2. **8A-2 (Bit-Exact `sched_graph_realloc` High-Water-Mark Fix):**
   - Inspect `ggml/src/ggml-backend.cpp` (`ggml_backend_sched_alloc_graph`, line ~2111–2145) and `ggml/src/ggml-alloc.c` (`ggml_gallocr_reserve_n` / `ggml_gallocr_alloc_graph`) to determine why a single `n_tokens == 1` (`11,849`-node) step causes `ggml_gallocr_reserve_n` to shrink the `1,283.21 MiB` startup compute buffer and trigger `64 + 161` subsequent reallocs on `11,969`-node prefill graphs.
   - Implement a clean, minimal fix that **preserves the high-water-mark compute buffer reservation** (or re-reserves without shrinking existing `buffer_sizes` / retains the `pp` worst-case reservation alongside `tg=1`), WITHOUT changing `src/models/inkling2.cpp` or altering `depth_mix` buffer-reuse eligibility.
   - **Verification Gate:** Verify `graph reallocs = 0` during Hermes & `near_full_96k`, **`toks = 1116` & `draft_len = 4.25` bit-exact**, `min_free_vram >= 1,900 MiB`, and counterbalanced `ABBA --suite full` showing **`near_full_96k_pp` `+8–10%` (`~1,291` → `~1,410+ tok/s`)** with zero regression on `near_full_96k_tg` (`~53.8 tok/s`) or Hermes wall!

### Phase 8B — Multi-Seed Evaluation Harness + Phase 7D RDNA 4 WMMA MoE (`-7.6%` `M=5`) + `IQ4_NL` `ffn_down_exps` *(Medium–High Effort; Est. +3–6% Decode)*
1. **8B-1 (Multi-Seed + Perplexity Evaluation Wrapper):**
   - Write a standalone wrapper `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/bin/abba_multiseed.py` (leaving `abba_runner.py` completely untouched) that runs counterbalanced `ABBA` across **5 seeds (`42, 43, 44, 45, 46`)** reporting mean & median `hermes_wall_s`, `hermes_ms_per_tok`, `hermes_energy_j`, `short_decode_tok_s`, and `near_full_96k_tg_tok_s`, plus a deterministic fixed-length decode / perplexity check (`llama-perplexity` or `llama-completion --temp 0`).
2. **8B-2 (Re-Evaluate Archived Phase 7D RDNA 4 WMMA MoE Patch):**
   - Apply `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/notes/v7_experimental_phase7d_wmma_moe.patch` (`IQ3_XXS/IQ3_S/IQ2_XXS/IQ2_XS/IQ2_S` row-split WMMA `MUL_MAT_ID`, `104–128` VGPRs, `0 B` spill) on top of Phase 8A.
   - Run `test-backend-ops` (`MUL_MAT`, `MUL_MAT_ID` — require 100% PASS), `12/12` coding+admin quality, `3/3` 87.5K needles, and the **5-seed `ABBA`** vs Phase 8A (plus single-seed `ABBA --suite full` for continuity).
   - **Keep Gate:** Keep Phase 7D ONLY if **5-seed mean `hermes_wall_s`, `hermes_ms_per_tok`, `hermes_energy_j`, and `short_decode_tok_s` are all cleanly net-positive**, `near_full_96k_tg` is neutral-or-better across seeds, `12/12` quality passes with zero regressions, and `3/3` 87.5K needles pass!
3. **8B-3 (Optional Kernel Extension — `IQ4_NL` `ffn_down_exps` `K=1152`):**
   - Only if 8B-2 is kept: `ffn_down_exps` (`IQ4_NL`, `45` dispatches, `2.862 ms/pass` = `12.4%` of `M=5`) currently skips `mmq-few` because `K = 1152` is not a multiple of `QK_K = 256` (`1152 = 36 * QK4_NL`, `36 = 4.5 * 8`). Investigate whether a `QK4_NL`-multiple (`128`-element / `4`-block) row-split RDNA 4 WMMA `MUL_MAT_ID` kernel beats `mul_mat_vec_q_moe<IQ4_NL, rpb=4>` (`63.6 us/dispatch`) at `M=5` with `0 B` spill. Screen on `rocprofv3` + `llama-bench -p 5 -n 0 -d 8192` before running `ABBA`; keep ONLY if `0 B` spill, `100%` `test-backend-ops`, and net-positive on `ABBA`.

### Phase 8C — Long-Context (`64K–128K`) Decode Native Quantized-KV FlashAttention *(High Effort; Est. +10–15% on `64K–128K` Decode)*
- **Rationale:** At `d=65536` `M=5`, `dequantize_block_q8_0` (`2.363 ms`) + `dequantize_block_q4_0` (`2.299 ms`) consume **`4.662 ms/pass` (`14.5%`)** before `flash_attn_ext_f16` (`5.659 ms`) on the 8 full-attention layers.
- **Steps:**
  1. Inspect `ggml/src/ggml-cuda/fattn.cu` dispatch (`ggml_cuda_op_flash_attn_ext`) and `fattn-vec.cuh` / `fattn-tile.cu` on RDNA 4 (`gfx1201`) to see why `M=5` with `K=q8_0, V=q4_0` + `indexed_bias` currently dequantizes K/V to `f16` instead of using a native quantized-KV `fattn-vec` or `fattn-tile` kernel.
  2. Prototype (gated by `GGML_CUDA_FA_NATIVE_QKV_DECODE=1`) native `q8_0`/`q4_0` on-the-fly FlashAttention dispatch for `M <= 8` at long `n_kv >= 8192` (supporting Inkling 2's `indexed_bias` + Phase 7C-2 `query_sinks`!).
  3. Verify `0 B` (or bounded) spill, **100% `test-backend-ops -o FLASH_ATTN_EXT`**, `rocprofv3` (`-p 5 -n 0 -d 65536`), `3/3` 87.5K needles, `6/6` 120K needles, and counterbalanced `ABBA --suite full`. Keep ONLY if long-context decode (`near_full_96k_tg` + `128K` decode) improves cleanly with zero regressions on short-context decode, prefill, or recall!

### Phase 8D — Final V8 Qualification, Packaging, Promotion & GitHub Sync
- Combine all kept Phase 8A–8C commits cleanly on `v8-exp` (1 clean commit per kept subsystem, built at `-j3` in `neon-bonsai-lab`, transferred via `.tar.gz` + SHA-256 verified).
- Run `test-backend-ops test -b ROCm0` on all touched ops (`CONCAT`, `CPY`, `ADD`, `SUB`, `MUL`, `DIV`, `FLASH_ATTN_EXT`, `MUL_MAT`, `MUL_MAT_ID`) — require 100% PASS.
- Run full counterbalanced `ABBA --suite full` (and 5-seed `ABBA` if Phase 8B is included) comparing combined V8 vs immutable **V7 (`cedc509c5`)**, plus 64K desktop `ABBA --suite fast` vs V7 64K (`f16/f16`).
- Run `phase3_qualify.py --mode quality` (**12/12** coding+admin, zero regressions) and `--mode soak --cycles 10` (**3/3** 87.5K needles, **3/3** cancellations, **190/190** tools, **10/10** complete, `0` VRAM leak).
- Re-verify 128K profiles via `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/run_128k_needles_120k.py` (**6/6** 120K needles, `> 1,000 MiB` free VRAM on both `ub512 q8_0/q8_0` and `ub1024 q8_0/q4_0`).
- **Promote ONLY if combined V8 cleanly beats immutable V7 with zero quality/memory/recall regressions:**
  - Install `candidates/cand10_v8_*` + immutable `chmod 444` `releases/v8_*` (leaving V1–V7 untouched), add `scripts/rollback_daily_to_v7.sh`, create `v8_profile_*.env`, update `config/daily_hermes_default.env` and `/home/asens/.local/share/hermes-inference-ui/run-model` (backup `run-model.v7.bak`, verify `RUN_MODEL_VERIFY_EXACT_OK`), run live promoted smoke test.
  - Otherwise keep V7 promoted and document all Phase 8A–8C results cleanly.
- Push sanitized docs (`docs/V8-PROMOTION-*.md`), `v8_release/` provenance & patches, and `README.md` update (zero binaries, weights, raw logs, or credentials) to `git@github.com:anpao47/BAKI-inkling2-mini.git` (`main`) via `GIT_SSH_COMMAND`, verify exact BAKI idle return (`~57.14 MiB` VRAM, `~14.79 MiB` GTT, `:8091` closed, `:9119` untouched), and report the final summary.

---

## 4. Next-Session `/goal` Starting Prompt (Copy-Paste Ready)

```text
/goal Execute the V8 optimization handoff in /home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/docs/V8-NEXT-STAGE-HANDOFF.md autonomously in strict phase order 8A -> 8B -> 8C -> 8D on BAKI + neon-bonsai-lab.

Hard constraints:
- Do all source edits, git work (branch `v8-exp` from V7 `cedc509c5`), and builds (`-j3` max) inside `neon-bonsai-lab` (`ssh inkling-lab`), transfer `.tar.gz` bundles (`llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`, `test-backend-ops`) via `scp` to fresh staging dirs under `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/` on BAKI, and verify SHA-256 checksums before running.
- Never modify frozen/immutable V1–V7 releases, `~/.ssh/config`, `~/.ssh/known_hosts`, BAKI OS/drivers/clocks, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
- Run one GPU job at a time on BAKI, enforce `min_free_vram >= 512 MiB` (prefer `>= 1,000 MiB` daily), `gtt_delta <= 128 MiB`, 100% GPU residency (`49/49` + `4/4`), junction `< 101 °C`, and verify `common_params_print_info: build` hashes in `A1`/`B1` `llama_server.log`.
- Never repeat any already-ruled-out V1–V7 experiments listed in the handoff.

Execution & keep criteria (strict order 8A -> 8B -> 8C -> 8D):
1. Phase 8A (Upstream delta + bit-exact `sched_graph_realloc` fix):
   - 8A-1: Fetch `origin/master` in `neon-bonsai-lab`, audit commits since `59b716523` (especially `c59af87cb` batched CUDA `concat` and `df636cd87`), verify `test-backend-ops -o CONCAT`, and screen via counterbalanced `ABBA --suite full` vs V7 (`cedc509c5`).
   - 8A-2: Fix `ggml_backend_sched` / `ggml_gallocr` so a single `n_tokens == 1` step does not shrink/evict the `1,283 MiB` worst-case startup compute reservation (without editing `inkling2.cpp` or breaking `depth_mix` bit-exactness). Keep only if `graph reallocs = 0` on Hermes & `near_full_96k`, `toks = 1116` / `draft_len = 4.25` stay bit-exact, `min_free_vram >= 1,900 MiB`, and `ABBA --suite full` shows a clean net win (targeting `+8–10%` on `near_full_96k_pp`).
2. Phase 8B (Multi-seed harness + Phase 7D RDNA 4 WMMA MoE + optional `IQ4_NL` `ffn_down_exps`):
   - 8B-1: Create `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/bin/abba_multiseed.py` (5 seeds `42..46`, leaving `abba_runner.py` untouched) + deterministic perplexity/greedy check.
   - 8B-2: Apply archived `notes/v7_experimental_phase7d_wmma_moe.patch` on top of 8A, verify `0 B` spill, `100%` `test-backend-ops` (`MUL_MAT` & `MUL_MAT_ID`), `12/12` quality, `3/3` 87.5K needles, and 5-seed `ABBA`. Keep only if 5-seed mean wall, `ms/tok`, and energy are cleanly net-positive with zero quality/perplexity/needle regressions.
   - 8B-3 (only if 8B-2 kept): Prototype row-split RDNA 4 WMMA `MUL_MAT_ID` for `IQ4_NL` `ffn_down_exps` (`K=1152`, `QK4_NL=32` units); keep only if `0 B` spill, `100%` `test-backend-ops`, and net-positive on `rocprofv3` + `ABBA`.
3. Phase 8C (Long-context native quantized-KV FlashAttention decode):
   - Investigate native on-the-fly `q8_0`/`q4_0` KV FlashAttention (`fattn-vec`/`fattn-tile` supporting Inkling 2 `indexed_bias` + 7C-2 `query_sinks`) for `M <= 8` at `n_kv >= 8192` to eliminate the `4.66 ms/pass` (`14.5%` at `d=65536`) `dequantize_block_q8_0/q4_0` pass. Keep only if `100%` `test-backend-ops -o FLASH_ATTN_EXT`, `3/3` 87.5K + `6/6` 120K needles pass, and `ABBA --suite full` is cleanly net-positive.
4. Phase 8D (Final qualification, packaging & GitHub sync):
   - Run `test-backend-ops` on all touched ops, final counterbalanced `ABBA --suite full` (+ 5-seed if 8B kept) vs immutable V7 (`cedc509c5`), 64K desktop `ABBA --suite fast`, `phase3_qualify.py --mode quality` (12/12), `--mode soak --cycles 10` (3/3 87.5K needles, 3/3 cancellations, 190/190 tools, 0 VRAM leak), and 128K 120K-needle re-verification (`6/6` needles, `> 1,000 MiB` free VRAM).
   - Promote as immutable `releases/v8_*` + `candidates/cand10_v8_*` + `scripts/rollback_daily_to_v7.sh` + updated `daily_hermes_default.env` and `run-model` (`RUN_MODEL_VERIFY_EXACT_OK`) + live promoted smoke test ONLY if V8 beats V7 cleanly; otherwise keep V7 promoted and document all Phase 8A–8C findings.
   - Push sanitized docs, patches, and provenance (no binaries, weights, raw logs, or credentials) to `git@github.com:anpao47/BAKI-inkling2-mini.git` (`main`) via the verified deploy key, verify exact BAKI idle return (`~57 MiB` VRAM, `:8091` closed, `:9119` untouched), and report the final summary.
```
