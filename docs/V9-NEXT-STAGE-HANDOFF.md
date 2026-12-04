# V9 Next-Stage Optimization Handoff Package (`BAKI` + `neon-bonsai-lab`)

**Created:** 2026-12-04  
**Baseline to Beat:** Promoted **V8 (`v8_native_qkv_fa_gfx1201`, commit `3af2dd7afdc9bd5be4909e54a30a0ea638b967f3`, tree `f89aa94c84fc770e7d190dabf01c0a5924c865b6`)**  
**Goal:** Push **Inkling 2 Mini** (`ISTA-DASLab GSQ-RCO IQ3_S` + `DSpark Q8_0` drafter) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, 640 GB/s GDDR6) below **`~21.0 s`** on the 96K Hermes 20-turn workload (down from `30.69 s` in V3 → `24.81 s` in V4 → `23.55 s` in V5 → `22.47 s` in V6 → `22.00 s` in V7 → `21.81 s` in V8, live smoke `21.72 s`), cut `short_decode_256` and `d=8192` decode via the 40 sliding-window layers + `IQ4_NL` MoE (`12.7%` of decode), and accelerate prefill (`14.56 s`, `66.8%` of Hermes wall) via bit-exact `depth_mix` strided-copy fusion, low-VRAM `sched_graph_realloc` mitigation, `attn_rel_bias` GEMM, and `IQ*` `MMQ<J=64>` tuning — with zero quality, long-context recall, or memory regressions.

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
  - Main git repo (`origin/master` remote, last fetched at `d293b7dad`): `~/workspace/inkling2-optimization/llama.cpp`
  - Active build worktree: `~/workspace/inkling2-optimization/wt-phase2-exp` (branch `v8-exp`, HEAD `3af2dd7afdc9bd5be4909e54a30a0ea638b967f3`, tree `f89aa94c84fc770e7d190dabf01c0a5924c865b6`)
  - Incremental `gfx1201` build dir: `~/workspace/inkling2-optimization/build-phase2-exp-gfx1201` (pinned TheRock ROCm `10.3.0a20261126`, CMake `4.5.1`, `GGML_CUDA_FA_ALL_QUANTS=ON`, `GGML_HIP_GRAPHS=ON`, `LLAMA_BUILD_TESTS=OFF`)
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
  - Always transfer compiled artifacts via `.tar.gz` (`llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`, plus `test-backend-ops`) to a fresh staging dir under `/home/asens/.gemini/antigravity/scratch/inkling2-v9-staging/` on BAKI and verify SHA-256 after `scp`.

- **GPU Test Host:** `BAKI` (`AMD Ryzen 7 7800X3D`, 30 GiB RAM, `RX 9070` `gfx1201` at PCI `0000:03:00.0`; GNOME on Raphael iGPU `0000:0e:00.0`).
  - Starter kit root: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit`
  - Target model (local, verified): `/home/asens/.local/share/baki-inkling2/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`SHA-256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`)
  - Drafter model (local, verified): `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/models/dspark-Inkling-2-Mini-Q8_0.gguf` (`SHA-256 7cca0010feae71c25c8530b202e05fd9d1eae09f635ae4f5f31b9f20470e8c48`)
  - Promoted V8 binaries: `candidates/cand10_v8_native_qkv_fa_gfx1201/bin/`
  - Immutable V8 release (`chmod 444`): `releases/v8_native_qkv_fa_gfx1201/`
  - Active daily symlink: `config/daily_hermes_default.env -> v8_profile_96k_b2048_ub1024_default.env` (`96K / b2048 / ub1024 / D4`, `K=q8_0, V=q4_0`)
  - Additional V8 profiles: `v8_profile_96k_b2048_ub1024_q8q8.env`, `v8_profile_64k_b2048_ub1024_desktop.env` (`f16/f16`), `v8_profile_128k_b2048_ub512_q8q8.env`, `v8_profile_128k_b2048_ub1024_q8q4.env`
  - UI launcher script (updated for V8, `RUN_MODEL_VERIFY_EXACT_OK`): `/home/asens/.local/share/hermes-inference-ui/run-model` (backups: `run-model.v3.bak` .. `run-model.v7.bak` under `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/backups/`)
  - Rollback scripts (immutable V1–V7 untouched): `scripts/rollback_daily_to_v7.sh` .. `rollback_daily_to_v2.sh`
  - Harnesses on BAKI:
    - `ABBA` runner: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/abba_runner.py`
      - Fixture: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/fixtures/synthetic_hermes_20turn.json`
      - Override binaries via `--override-a/--override-b "SERVER_BIN=..." "SERVER_LD_LIBRARY_PATH=..."` and always verify `common_params_print_info: build` in `A1`/`B1` `llama_server.log`.
    - 5-seed `ABBA` + deterministic greedy parity wrapper: `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/bin/abba_multiseed.py` (leaves `abba_runner.py` untouched)
    - Quality + 87.5K needle + cancel + soak harness: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/phase3_qualify.py`
    - 128K 120K-needle harness: `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/run_128k_needles_120k.py`
    - Standalone `test-backend-ops`: `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/bins/v8_3af2dd7af/test-backend-ops` (or freshly compiled with V9 bundle)
    - Profiler: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/bin/rocprofv3` (`--kernel-trace --output-format rocpd`; query `rocpd_kernel_dispatch` + `rocpd_info_kernel_symbol.display_name` via Python `sqlite3` — never SIGTERM `llama-server` under `rocprofv3`).
  - Archived experimental patches available for reference:
    - Phase 8A-2a multi-plan `ggml_gallocr` cache (`0` reallocs, `+9.05%` `nf96k_pp`, `0 MiB` VRAM delta): `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/notes/v8_8a2a_multiplan_gallocr.patch`
    - Phase 8A-2b `depth_mix` + `fattn_sinks` `add_alloc_dep` (`0` reallocs, `+9.6%` `nf96k_pp`, `+7.4%` `nf96k_tg`, `+5.1%` `short_decode`, `+114 MiB` VRAM): `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/notes/v8_8a2b_multiplan_alloc_deps.patch`
    - Phase 7D RDNA 4 WMMA MoE (`-24%` MoE kernels, `0 B` spill; failed 5-seed `hermes_wall_s` gate in 8B-2): `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/notes/v7_experimental_phase7d_wmma_moe.patch`
  - GitHub SSH Deploy Key (verified write-capable, repo-scoped to `anpao47/BAKI-inkling2-mini`, zero edits to `~/.ssh/config` or `~/.ssh/known_hosts`):
    - Local clone: `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo`
    - Command prefix:
      ```bash
      export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_baki_inkling2_github -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_github"
      ```

### Non-Negotiable Safety Gates
- **NEVER modify** frozen/immutable V1, V2 (`ec3dac264`), V3 (`6117d0628`), V4 (`4cb56b200`), V5 (`ce524843e`), V6 (`c8989a86c`), V7 (`cedc509c5`), or V8 (`3af2dd7af`) releases, archived Campaign 9 STOP records, BAKI OS/drivers/clocks, `~/.ssh/config`, `~/.ssh/known_hosts`, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
- **GPU runtime gates on BAKI:** single GPU job at a time, `min_free_vram >= 512 MiB` (prefer `>= 1,000 MiB` daily and `>= 1,000 MiB` on both 128K profiles), `attributable GTT delta <= 128 MiB`, 100% GPU residency (`49/49` target + `4/4` draft), junction `< 101 °C`, and verified idle return (`~57.14 MiB` VRAM, `~14.79 MiB` GTT, port `:8091` closed).
- **Sanitization gate:** Keep binaries, GGUF weights, raw logs, and credentials strictly out of GitHub.

---

## 2. V8 Baseline & Clean Post-V8 `rocprofv3` Bottleneck Map

### V8 Measured Baseline (`3af2dd7af`)
- **Promoted 96K Daily (`v8_profile_96k_b2048_ub1024_default.env`, `K=q8_0, V=q4_0`):**
  - Hermes 20-turn wall: **`21.808 s`** (`ABBA` `-0.88%` vs V7; live smoke **`21.724 s`**), `14,563.9 ms` TTFT (`66.8%`), `7,241.3 ms` decode (`33.2%`, `-2.36%` vs V7), **`4,078.4 J`** (`-1.14%`; live smoke `4,065.8 J`), `19/19` tools, `TASK_COMPLETE=True`, `toks = 1116`, `draft_mean_len = 4.25` (100% bit-exact with V7).
  - Cold 8K / 16K prefill: **`2,138.5 / 2,062.0 tok/s`**.
  - Warm append +512: **`451.95 ms`**.
  - Short decode 256: **`65.39 tok/s`** (live smoke `66.78 tok/s`).
  - Near-full 95K prefill / decode: **`1,289.8 tok/s`** / **`66.645 tok/s`** (`+24.28%` vs V7).
  - Memory: **`1,962.0 MiB`** min free VRAM, `14.19 MiB` GTT delta.
  - Quality & stability: **12/12** coding+admin (bit-exact `5,981/9,638` draft acceptance), **3/3** 87.5K needles (`1,446–1,465 tok/s`), **3/3** cancellations, **190/190** 10-cycle soak (**`22.731 s`** median `-2.88%` vs V7, **`4,236.9 J`** `-2.74%`, `0` VRAM leak), **6/6** 120K needles across both 128K profiles (`128k_ub512_q8q8` `tg 55.17–59.30 tok/s` `+30.1%`, `1,034.4 MiB` free; `128k_ub1024_q8q4` `tg 59.70–63.76 tok/s` `+29.4%`, `1,063.3 MiB` free).
- **Desktop 64K (`v8_profile_64k_b2048_ub1024_desktop.env`, `K=f16, V=f16`):**
  - Hermes 20-turn wall: **`21.833 s`** (bit-exact `1130` tokens), `4,029.0 J`, **`1,559.5 MiB`** free VRAM.

### Clean V8 `rocprofv3` Kernel Profile (Captured 2026-12-04 on `3af2dd7af`)

#### A. Steady-State Prefill (`pp1024`: `388.16 ms` GPU kernel / `404.03 ms` wall, `4,708` dispatches)
1. **`MMQ<IQ*, J=64>` MoE (`149.72 ms`, `38.57%`, `93` calls):** `IQ4_NL` `42.35 ms` (45), `IQ3_XXS` `28.25 ms` (14), `IQ3_S` `21.01 ms` (10), `IQ2_S` `18.96 ms` (7), `IQ2_XXS` `17.23 ms` (8), `IQ2_XS` `15.49 ms` (6), `IQ1_S` `6.43 ms` (3).
2. **`MMQ<Q6_K/Q5_K/Q4_K, J=128>` Dense (`63.48 ms`, `16.35%`, `243` calls):** `Q6_K` `40.92 ms` (119), `Q5_K` `8.39 ms` (44), `Q4_K` ~`5.5 ms` (30).
3. **Elementwise / Copy / Glue (`59.98 ms`, `15.45%`, `2,217` calls):**
   - `cpy_f32_strided1_to_cont_vec4`: **`7.494 ms`** (`1.93%`, **`120` calls** — exact 1:1 pair with `depth_mix_f32`'s `120` calls!)
   - `mm_ids_helper<8>`: **`6.794 ms`** (`1.75%`, `96` calls)
   - `k_bin_bcast_f32_vec4<op_add>`: **`5.883 ms`** (`1.52%`, `344` calls)
   - `concat_cont`: `5.838 ms` (101); `quantize_mmq_q8_1`: `5.817 ms` (214); `concat_non_cont`: `5.602 ms` (192).
4. **rocBLAS FP32/16 GEMM (`37.66 ms`, `9.70%`, `640` calls):**
   - `Cijk_...MT128x64x8`: **`16.917 ms`** (`4.36%`, **`48` calls** = `ggml_mul_mat(pad(layer.attn_rel_bias), Rcur)` at `src/models/inkling2.cpp:376`!).
5. **FlashAttention F16 WMMA (`32.76 ms`, `8.44%`, `48` calls)** & **Inkling 2 Custom (`30.19 ms`, `7.78%`, `408` calls):** `depth_mix_f32` (`10.88 ms`, 120), `situ_f32_vec4` (`8.46 ms`, 48), `moe_weighted_reduction` (`6.65 ms`, 48).

#### B. Steady-State Decode/Verify (`pp5 @ d=8192`: `22.35 ms` GPU kernel, `2,760` dispatches)
1. **`MMVQ` MoE (`6.97 ms`, `31.17%`, `112` calls):** **`mul_mat_vec_q_moe<IQ4_NL, rpb=4>` (`2.845 ms`, `12.73%`, `45` calls)** is the #1 single decode kernel; `IQ2_S` `1.411 ms` (7), `IQ2_XS` `1.095 ms` (6), `IQ1_S` `0.236 ms` (3).
2. **`MMQ<J=16>` MoE (`4.26 ms`, `19.08%`, `32` calls):** `IQ3_XXS` `1.742 ms` (14), `IQ3_S` `1.318 ms` (10), `IQ2_XXS` `1.205 ms` (8).
3. **`MMQ-Few` WMMA Dense (`2.95 ms`, `13.19%`, `193` calls):** `Q6_K` `1.782 ms` (119), `Q5_K` `0.695 ms` (44), `Q4_K` `0.472 ms` (30).
4. **40 Sliding-Window (`SWA=1024`) FA Layers (`1.155 ms`, `5.17%`, `160` calls):**
   - `fattn.cu:771` still routes `n_kv < 4096` (`SWA=1024`) to `flash_attn_tile<F16,F16>` (`0.782 ms`, 40) + `dequantize_block_q8_0` (`0.151 ms`, 40) + `dequantize_block_q4_0` (`0.129 ms`, 40) + `flash_attn_combine_results` (`0.093 ms`, 40), whereas the 8 global layers already run V8 native QKV WMMA (`0.615 ms`, 8).
   - **Pre-audit zero-recompile screen (`GGML_CUDA_FA_INDEXED_BIAS_FORCE_WMMA=1`):** `pp5 @ d=8192` `+2.05%` (`159.93 -> 163.21 tok/s`), `short_decode_256` **`+5.26%` (`66.78 -> 70.29 tok/s`)**, `hermes_ms_per_tok` **`-1.49%` (`19.47 -> 19.18`)**, `warm_append_512` `-1.36%`, `cold_8k` `+1.00%` — shifted seed-42 `toks` (`1116 -> 1169`) due to FP32 `tile` → FP16 `WMMA` rounding on the 40 SWA layers.
5. **rocBLAS GEMM (`0.921 ms`, `4.12%`, `48` calls):** Same `attn_rel_bias * Rcur` `MT128x64x8` kernel.

### Already Ruled Out (Do NOT Repeat)
- **V1–V7 ruled-out items:** `D5`/`D6` on `Q8_0` DSpark, quantized DSpark drafters (`Q5_K_M`/`Q4_K_M`/`Q4_0`), `--ctx-checkpoints 0`, `--cache-ram 0`, Tier 2B checkpoint skipping, `J=48`/`J=96` MMQ tile overrides, `FA MMA` `nthreads=256/occ=1`, `FA MMA (128,128,64)` `occ=2` 0-spill, `128K ub1024 q8_0/q8_0`, lowering `IQ2_XS`/`IQ2_S` MMVQ crossover to `4`, `96K K=f16 V=q4_0`, branching `inkling2.cpp` graph topology on `n_tokens > 8`, merging `loop_ctrl_forget` + `loop_ctrl_gain` into one 6-op kernel, shifting FA softmax sink instead of subtracting on load.
- **V8 ruled-out items:**
  - Upstream batched CUDA `concat` (`c59af87cb`): regresses Inkling 2 `ne3 == 1` prefill `-0.77%` (`cold_8k`) / `-0.73%` (`cold_16k`) on `gfx1201`.
  - Enabling native QKV WMMA FA for `M > 8` (`pp1024`): slows `near_full_96k_pp` (`1294 -> 1227 tok/s`) due to 16× redundant dequant across Q tiles and alters `galloc` offsets.
  - Phase 7D RDNA 4 WMMA MoE (`v7_experimental_phase7d_wmma_moe.patch`) standalone: fails 5-seed `hermes_wall_s` (`-0.92%` mean, worse 4/5 seeds) and `hermes_energy_j` (`-1.98%`) due to systematic `+2.56%` token inflation.
  - Global `depth_mix` + `fattn_sinks` `add_alloc_dep` (`v8_8a2b_multiplan_alloc_deps.patch` as-is): adds `+114 MiB` VRAM (`1,848 MiB < 1,900 MiB` gate, risks `< 1,000 MiB` on 128K `ub512_q8q8`).
  - HIP Graph / multi-stream tuning (`GGML_HIP_GRAPHS=ON` is already active and reusing graphs; `GGML_CUDA_DISABLE_GRAPHS=1` and `GGML_CUDA_GRAPH_OPT=1` are neutral within `0.1 ms/tok`).

---

## 3. Phased Execution Plan for V9 (Strict Order: 9A → 9B → 9C → 9D)

Create a fresh branch `v9-exp` from promoted V8 (`3af2dd7afdc9bd5be4909e54a30a0ea638b967f3`) in `~/workspace/inkling2-optimization/wt-phase2-exp`. Create a fresh staging dir `/home/asens/.gemini/antigravity/scratch/inkling2-v9-staging/{bins,runs,logs,patches}` on BAKI. Test **one variable per counterbalanced `ABBA` run**.

### Phase 9A — 40 Sliding-Window (`SWA=1024`) Native QKV FlashAttention *(Low Effort, High Confidence; Est. +2–5% Decode, -1–2% Hermes)*
1. **9A-1 (Zero-Code 5-Seed Evaluation of Native QKV WMMA on SWA for `M >= 5`):**
   - First check whether routing `M >= 5` (`n_kv >= 512` / `SWA=1024`) to V8's existing native QKV WMMA (`GGML_CUDA_FA_INDEXED_BIAS_FORCE_WMMA=1` scoped to `Q->ne[1] >= 5` so `M=1` stays on `VEC`) wins cleanly across **5 seeds (`42..46`)** via `/home/asens/.gemini/antigravity/scratch/inkling2-v8-staging/bin/abba_multiseed.py` (with `--first-seed-full`), plus `12/12` quality and `3/3` 87.5K needles!
   - **Keep Gate (9A-1):** Keep ONLY if 5-seed mean AND median `hermes_wall_s`, `hermes_ms_per_tok`, `hermes_energy_j`, and `short_decode_tok_s` are ALL cleanly net-positive, `near_full_96k_tg` is neutral-or-better, `12/12` quality passes, and `3/3` 87.5K needles pass.
2. **9A-2 (Bit-Exact Fallback if 9A-1 Fails Multi-Seed Wall Gate — Native `Q8_0/Q4_0` in `flash_attn_tile`):**
   - If FP16 WMMA rounding causes multi-seed token inflation like 8B-2, keep the 40 SWA layers on FP32 `flash_attn_tile` **and** specialize `flash_attn_tile` (`fattn-tile.cu` + `fattn-common.cuh`) to load `Q8_0`/`Q4_0` and `Q8_0`/`Q8_0` directly into FP32/FP16 tiles on the fly (eliminating the `80` `dequantize_block_q8_0/q4_0` launches/pass with **100% bit-exact parity**).
   - **Keep Gate (9A-2):** `100%` `test-backend-ops -o FLASH_ATTN_EXT`, `toks = 1116` bit-exact, `0` VRAM regression, net-positive `ABBA --suite full`.

### Phase 9B — Bit-Exact Prefill Glue & Low-VRAM `sched_graph_realloc` *(Medium Effort; Est. +3–5% Hermes TTFT, +8–10% 95K Prefill)*
1. **9B-1 (Fuse `cpy_f32_strided1_to_cont_vec4` into `depth_mix_f32` — `7.49 ms/pass`, `120` calls):**
   - Inspect `ggml/src/ggml-cuda/{inkling2.cu,fusion.cu}` and `src/models/inkling2.cpp:205` (`ggml_cont(ctx0, ggml_transpose(ctx0, states))` or the exact 120-call strided copy paired with `depth_mix_f32`).
   - Support reading strided `states` directly inside `depth_mix_f32` (zero edits to `inkling2.cpp`; matched in `fusion.cu`, gated by `GGML_CUDA_INKLING2_FUSE_DISABLE=1`) so all `120` full-tensor copy passes disappear while staying **100% bit-exact** (preserve exact FP32 accumulation order with HIP FMA guard if needed).
   - **Keep Gate:** `0 B` spill, `100%` `test-backend-ops`, `toks = 1116` bit-exact (or bit-exact with 9A), net-positive `ABBA --suite full` (targeting `+1.5–2.0%` on `cold_8k`/`cold_16k`/`hermes_ttft`).
2. **9B-2 (Low-VRAM `sched_graph_realloc` Fix — Reclaim `+9–10%` on 95K Prefill):**
   - Start from archived `notes/v8_8a2a_multiplan_gallocr.patch` + `notes/v8_8a2b_multiplan_alloc_deps.patch`.
   - Determine **which exact `add_alloc_dep` edge** (`depth_mix` vs `fattn_sinks`, and which tensor) caused the `+114 MiB` VRAM spike in 8A-2b (`1,962 -> 1,848 MiB`). Test whether:
     - (a) keeping `8A-2a` multi-plan cache + **only** pinning `fattn_sinks` (or narrowing `depth_mix`'s dep scope so it doesn't hold all 48-layer states simultaneously) stays **`>= 1,920 MiB` free VRAM** on 96K and **`>= 1,000 MiB`** on 128K `ub512_q8q8`, **and**
     - (b) passes either bit-exact `ABBA --suite full` or 5-seed `ABBA` cleanly with `0` reallocs and **`near_full_96k_pp >= 1,400 tok/s` (`+8–10%`)**.
   - **Keep Gate:** `graph reallocs = 0` on Hermes & `near_full_96k`, `min_free_vram >= 1,900 MiB` (96K) and `>= 1,000 MiB` (128K `ub512_q8q8`), net-positive `ABBA --suite full` (and 5-seed `ABBA` if non-bit-exact).
3. **9B-3 (Audit `attn_rel_bias * Rcur` `48`-Call FP32 GEMM — `16.92 ms` Prefill / `0.92 ms` Decode):**
   - Inspect tensor shapes & types of `ggml_mul_mat(ctx0, ggml_pad(ctx0, layer.attn_rel_bias, 0, 1, 0, 0), Rcur)` (`inkling2.cpp:376`) and why `rocBLAS` picks `MT128x64x8` (`352 µs` each in prefill, `19 µs` each in decode).
   - Check if `ggml_cuda_op_mul_mat_cublas` / `mul_mat_f` (or `GGML_PREC_DEFAULT` FP16/BF16 WMMA or fused padded-bias custom kernel without `ggml_pad` copy!) cuts `16.92 ms` prefill / `0.92 ms` decode cleanly. Keep ONLY if `100%` `test-backend-ops`, zero quality/needle loss, and net-positive `ABBA --suite full`.

### Phase 9C — Top Compute/Bandwidth Kernels: `IQ4_NL` `MMVQ` Decode & `IQ*` `MMQ<J=64>` Prefill *(Medium–High Effort; Est. +2–5% Decode, +3–6% Prefill)*
1. **9C-1 (Bit-Exact `IQ4_NL` `mul_mat_vec_q_moe` Optimization — `#1` Decode Kernel at `2.845 ms`, `12.73%`, `45` Calls):**
   - Inspect `vec_dot_iq4_nl_q8_1` (`vecdotq.cuh`) and `mul_mat_vec_q_moe` (`mmvq.cu`) on `gfx1201` (disassemble + check VGPRs, `rpb` for `IQ4_NL` at `M=5`, `kvalues_iq4nl` LUT access latency, and 128-bit load coalescing).
   - Prototype bit-exact `gfx1201` optimizations (e.g., LDS-cached or `v_perm_b32`/register LUT for `kvalues_iq4nl`, optimal `nwarps`/`rpb` for `IQ4_NL` MoE `K=1152, M=5`, unrolled vectorized loads keeping exact K-reduction order).
   - Verify `0 B` spill, `100%` `test-backend-ops -o MUL_MAT_ID`, `rocprofv3` (`-p 5 -n 0 -d 8192`), `toks` bit-exactness, and counterbalanced `ABBA --suite full`.
2. **9C-2 (`MMQ<IQ*, J=64>` Prefill Audit & `gfx1201` Tuning — `#1` Prefill Bucket at `149.72 ms`, `38.57%`):**
   - Inspect `llvm-readelf --notes` VGPR/SGPR/spill/LDS of `mul_mat_q<IQ4_NL/IQ3_XXS/IQ3_S/IQ2_S/IQ2_XXS/IQ2_XS/IQ1_S, J=64>` in `build-phase2-exp-gfx1201` (using the `.hip_fatbin` unbundle command in Section 1!) and inspect `mmq-load-tiles.cuh` + `mmq.cuh` (`nwarps`, `mmq_x`, `VDR`, `K` unroll, `lds` padding, and occupancy on `gfx1201`).
   - Prototype the highest-leverage `gfx1201` improvement (e.g., fixing any register spill / low occupancy / bank conflicts in `IQ4_NL`/`IQ3_*`/`IQ2_*` `J=64` tile loaders, or testing `mmq_x` / `nwarps` tuning specifically on `GGML_CUDA_CC_IS_RDNA4`).
   - Verify `100%` `test-backend-ops -o MUL_MAT_ID`, `rocprofv3` (`-p 1024 -n 0`), and counterbalanced `ABBA --suite full`.

### Phase 9D — Final V9 Qualification, Packaging, Promotion & GitHub Sync
- Combine all kept Phase 9A–9C commits cleanly on `v9-exp` (1 clean commit per kept subsystem, built at `-j3` in `neon-bonsai-lab`, transferred via `.tar.gz` + SHA-256 verified).
- Run `test-backend-ops test -b ROCm0` on all touched ops — require 100% PASS.
- Run full counterbalanced `ABBA --suite full` (+ 5-seed `ABBA` via `abba_multiseed.py` if any kept change is non-bit-exact) comparing combined V9 vs immutable **V8 (`3af2dd7af`)**, plus 64K desktop `ABBA --suite fast` vs V8 64K (`f16/f16`).
- Run `phase3_qualify.py --mode quality` (**12/12** coding+admin, zero regressions) and `--mode soak --cycles 10` (**3/3** 87.5K needles, **3/3** cancellations, **190/190** tools, **10/10** complete, `0` VRAM leak).
- Re-verify 128K profiles via `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/run_128k_needles_120k.py` (**6/6** 120K needles, `> 1,000 MiB` free VRAM on both `ub512 q8_0/q8_0` and `ub1024 q8_0/q4_0`).
- **Promote ONLY if combined V9 cleanly beats immutable V8 with zero quality/memory/recall regressions:**
  - Install `candidates/cand11_v9_*` + immutable `chmod 444` `releases/v9_*` (leaving V1–V8 untouched), add `scripts/rollback_daily_to_v8.sh`, create `v9_profile_*.env`, update `config/daily_hermes_default.env` and `/home/asens/.local/share/hermes-inference-ui/run-model` (backup `run-model.v8.bak`, verify `RUN_MODEL_VERIFY_EXACT_OK`), run live promoted smoke test (`abba_runner.py --mode single --suite fast` with zero binary overrides).
  - Otherwise keep V8 promoted and document all Phase 9A–9C findings cleanly.
- Push sanitized docs (`docs/V9-PROMOTION-*.md`), `v9_release/` provenance & patches, and `README.md` update (zero binaries, weights, raw logs, or credentials) to `git@github.com:anpao47/BAKI-inkling2-mini.git` (`main`) via `GIT_SSH_COMMAND`, verify exact BAKI idle return (`~57.14 MiB` VRAM, `~14.79 MiB` GTT, `:8091` closed, `:9119` untouched), and report the final summary.

---

## 4. Next-Session `/goal` Starting Prompt (Copy-Paste Ready)

```text
/goal Execute the V9 optimization handoff in /home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/docs/V9-NEXT-STAGE-HANDOFF.md autonomously in strict phase order 9A -> 9B -> 9C -> 9D on BAKI + neon-bonsai-lab.

Hard constraints:
- Do all source edits, git work (branch `v9-exp` from V8 `3af2dd7af`), and builds (`-j3` max) inside `neon-bonsai-lab` (`ssh inkling-lab`), transfer `.tar.gz` bundles (`llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`, `test-backend-ops`) via `scp` to fresh staging dirs under `/home/asens/.gemini/antigravity/scratch/inkling2-v9-staging/` on BAKI, and verify SHA-256 checksums before running.
- Never modify frozen/immutable V1–V8 releases, `~/.ssh/config`, `~/.ssh/known_hosts`, BAKI OS/drivers/clocks, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
- Run one GPU job at a time on BAKI, enforce `min_free_vram >= 512 MiB` (prefer `>= 1,000 MiB` daily and `>= 1,000 MiB` on both 128K profiles), `gtt_delta <= 128 MiB`, 100% GPU residency (`49/49` + `4/4`), junction `< 101 °C`, and verify `common_params_print_info: build` hashes in `A1`/`B1` `llama_server.log`.
- Never repeat any already-ruled-out V1–V8 experiments listed in the handoff.

Execution & keep criteria (strict order 9A -> 9B -> 9C -> 9D):
1. Phase 9A (40 Sliding-Window SWA=1024 Native QKV FlashAttention):
   - 9A-1: Evaluate routing `M >= 5` SWA=1024 layers to V8 native QKV WMMA (scoped to `Q->ne[1] >= 5`) across 5 seeds (`42..46`) via `abba_multiseed.py` + `12/12` quality + `3/3` 87.5K needles. Keep only if 5-seed mean & median wall, `ms/tok`, energy, and `short_decode` are cleanly net-positive with zero quality/needle regressions.
   - 9A-2 (only if 9A-1 fails multi-seed wall gate): Implement bit-exact native `Q8_0/Q4_0` & `Q8_0/Q8_0` loading directly inside `flash_attn_tile` to eliminate the `80` SWA dequant launches/pass (`100%` `FLASH_ATTN_EXT`, bit-exact `toks`, net-positive `ABBA --suite full`).
2. Phase 9B (Bit-exact prefill glue & low-VRAM `sched_graph_realloc`):
   - 9B-1: Fuse the `120`-call `cpy_f32_strided1_to_cont_vec4` (`7.49 ms/pass`) into `depth_mix_f32` (`fusion.cu`/`inkling2.cu`, zero edits to `inkling2.cpp`, bit-exact). Keep only if `0 B` spill, `100%` `test-backend-ops`, bit-exact, and net-positive `ABBA --suite full`.
   - 9B-2: Narrow `notes/v8_8a2b_multiplan_alloc_deps.patch` on top of `v8_8a2a_multiplan_gallocr.patch` so `graph reallocs = 0` on Hermes & `near_full_96k` while keeping `min_free_vram >= 1,900 MiB` (96K) and `>= 1,000 MiB` (128K `ub512_q8q8`) and winning cleanly on `ABBA --suite full` (and 5-seed `ABBA` if non-bit-exact).
   - 9B-3: Audit & optimize the `48`-call `attn_rel_bias * Rcur` FP32 GEMM (`16.92 ms` prefill / `0.92 ms` decode); keep only if `100%` `test-backend-ops`, zero quality/needle loss, and net-positive `ABBA --suite full`.
3. Phase 9C (Top decode & prefill `IQ*` kernels):
   - 9C-1: Optimize `mul_mat_vec_q_moe<IQ4_NL>` (`2.845 ms`, `12.73%` of `d=8192` decode, 45 calls) bit-exactly for `gfx1201` (`0 B` spill, `100%` `MUL_MAT_ID`, net-positive `rocprofv3` + `ABBA --suite full`).
   - 9C-2: Inspect `.hip_fatbin` ELF VGPR/spill/LDS of `mul_mat_q<IQ*, J=64>` (`149.72 ms`, `38.57%` of `pp1024`) and tune highest-leverage `gfx1201` bottlenecks (`100%` `MUL_MAT_ID`, net-positive `rocprofv3` + `ABBA --suite full`).
4. Phase 9D (Final qualification, packaging & GitHub sync):
   - Run `test-backend-ops` on all touched ops, final counterbalanced `ABBA --suite full` (+ 5-seed if any non-bit-exact change kept) vs immutable V8 (`3af2dd7af`), 64K desktop `ABBA --suite fast`, `phase3_qualify.py --mode quality` (12/12), `--mode soak --cycles 10` (3/3 87.5K needles, 3/3 cancellations, 190/190 tools, 0 VRAM leak), and 128K 120K-needle re-verification (`6/6` needles, `> 1,000 MiB` free VRAM).
   - Promote as immutable `releases/v9_*` + `candidates/cand11_v9_*` + `scripts/rollback_daily_to_v8.sh` + updated `daily_hermes_default.env` and `run-model` (`RUN_MODEL_VERIFY_EXACT_OK`) + live promoted smoke test ONLY if V9 beats V8 cleanly; otherwise keep V8 promoted and document all Phase 9A–9C findings.
   - Push sanitized docs, patches, and provenance (no binaries, weights, raw logs, or credentials) to `git@github.com:anpao47/BAKI-inkling2-mini.git` (`main`) via the verified deploy key, verify exact BAKI idle return (`~57 MiB` VRAM, `:8091` closed, `:9119` untouched), and report the final summary.
```
