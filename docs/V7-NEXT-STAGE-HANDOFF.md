# V7 Next-Stage Optimization Handoff Package (`BAKI` + `neon-bonsai-lab`)

**Created:** 2026-12-03  
**Baseline to Beat:** Promoted **V6 (`v6_vec4_mmvq_gfx1201`, commit `c8989a86c01e94eca33fadbf235abea2c5f95c82`, tree `a5d08369e674a0a33d5af98aa9766bcc27992f95`)**  
**Goal:** Capture the remaining **3–7% end-to-end speedup** on **Inkling 2 Mini** (`ISTA-DASLab GSQ-RCO IQ3_S` + `DSpark Q8_0` drafter) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, 640 GB/s GDDR6) — targeting **`~20.8–21.8 s`** on the 96K Hermes 20-turn workload (down from `30.69 s` in V3 → `24.81 s` in V4 → `23.55 s` in V5 → `22.54 s` in V6) with zero quality, long-context recall, or memory regressions.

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
  - Main git repo (`origin/master` remote, last audited at `59b716523`): `~/workspace/inkling2-optimization/llama.cpp`
  - Active build worktree: `~/workspace/inkling2-optimization/wt-phase2-exp` (branch `v6-exp`, HEAD `c8989a86c01e94eca33fadbf235abea2c5f95c82`, tree `a5d08369e674a0a33d5af98aa9766bcc27992f95`)
  - Incremental `gfx1201` build dir: `~/workspace/inkling2-optimization/build-phase2-exp-gfx1201` (pinned TheRock ROCm `10.3.0a20261126`, CMake `4.5.1`, `GGML_CUDA_FA_ALL_QUANTS=ON`, `LLAMA_BUILD_TESTS=OFF`)
  - Standalone `test-backend-ops` build trick (avoids rebuilding `ggml-hip` when testing kernels):
    ```bash
    g++ -O2 -std=c++17 -I"$WT/ggml/include" -I"$WT/ggml/src" "$WT/tests/test-backend-ops.cpp" \
      -L"$BLD/bin" -Wl,-rpath,\$ORIGIN -lggml -lggml-base -lpthread -o "$STAGE/test-backend-ops"
    ```
  - ELF VGPR / spill inspection in VM (for `gfx1201` device objects):
    ```bash
    LLVM_BIN="$HOME/workspace/inkling2-optimization/toolchain/rocm-10.3.0a20261126/lib/llvm/bin"
    "$LLVM_BIN/llvm-objcopy" --dump-section=.hip_fatbin="$TMP/fat.bin" "$OBJ"
    "$LLVM_BIN/clang-offload-bundler" --type=o --targets=hip-amdgcn-amd-amdhsa--gfx1201 --input="$TMP/fat.bin" --output="$TMP/dev.o" --unbundle
    "$LLVM_BIN/llvm-readelf" --notes "$TMP/dev.o"
    ```
  - Git commits in VM require inline identity: `git -c user.name=neonlab -c user.email=neonlab@local commit ...`
  - Always transfer compiled artifacts via `.tar.gz` (`llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`) to a fresh staging dir on BAKI and verify SHA-256 after `scp`.

- **GPU Test Host:** `BAKI` (`AMD Ryzen 7 7800X3D`, 30 GiB RAM, `RX 9070` `gfx1201` at PCI `0000:03:00.0`; GNOME on Raphael iGPU `0000:0e:00.0`).
  - Starter kit root: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit`
  - Target model (local, verified): `/home/asens/.local/share/baki-inkling2/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`SHA-256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`)
  - Drafter model (local, verified): `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/models/dspark-Inkling-2-Mini-Q8_0.gguf` (`SHA-256 7cca0010feae71c25c8530b202e05fd9d1eae09f635ae4f5f31b9f20470e8c48`)
  - Promoted V6 binaries: `candidates/cand8_v6_vec4_mmvq_gfx1201/bin/`
  - Immutable V6 release (`chmod 444`): `releases/v6_vec4_mmvq_gfx1201/`
  - Active daily symlink: `config/daily_hermes_default.env -> v6_profile_96k_b2048_ub1024_default.env` (`96K / b2048 / ub1024 / D4`, `K=q8_0, V=q4_0`)
  - Additional V6 profiles: `v6_profile_96k_b2048_ub1024_q8q8.env`, `v6_profile_64k_b2048_ub1024_desktop.env` (`f16/f16`), `v6_profile_128k_b2048_ub512_q8q8.env`, `v6_profile_128k_b2048_ub1024_q8q4.env`
  - UI launcher script (updated for V6, `RUN_MODEL_VERIFY_EXACT_OK`): `/home/asens/.local/share/hermes-inference-ui/run-model` (backups: `run-model.v3.bak`, `run-model.v4.bak`, `run-model.v5.bak` under `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/backups/`)
  - Rollback scripts (immutable V1–V5 untouched): `scripts/rollback_daily_to_v5.sh`, `rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`
  - Harnesses on BAKI:
    - `ABBA` runner: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/abba_runner.py`
      - Override binaries via `--override-b "SERVER_BIN=..." --override-b "SERVER_LD_LIBRARY_PATH=..."` and always verify `common_params_print_info: build` in `A1/llama_server.log` and `B1/llama_server.log`.
    - Quality + 87.5K needle + cancel + soak harness: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/phase3_qualify.py`
    - 128K 120K-needle harness: `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/run_128k_needles_120k.py`
    - Standalone `test-backend-ops`: `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/bins/test-backend-ops`
    - Profiler: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/bin/rocprofv3` (`--kernel-trace --output-format rocpd`; query `trace_results.db` `kernels` view via Python `sqlite3` — note `sqlite3` CLI is not installed, use `python3 -c 'import sqlite3...'`; never SIGTERM `llama-server` under `rocprofv3`).
  - GitHub SSH Deploy Key (verified write-capable, repo-scoped to `anpao47/BAKI-inkling2-mini`, zero edits to `~/.ssh/config` or `~/.ssh/known_hosts`):
    - Local clone: `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo`
    - Command prefix:
      ```bash
      export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_baki_inkling2_github -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_github"
      ```

### Non-Negotiable Safety Gates
- **NEVER modify** frozen/immutable V1, V2 (`ec3dac264`), V3 (`6117d0628`), V4 (`4cb56b200`), V5 (`ce524843e`), or V6 (`c8989a86c`) releases, archived Campaign 9 STOP records, BAKI OS/drivers/clocks, `~/.ssh/config`, `~/.ssh/known_hosts`, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
- **GPU runtime gates on BAKI:** single GPU job at a time, `min_free_vram >= 512 MiB` (prefer `>= 1,000 MiB` daily), `attributable GTT delta <= 128 MiB`, 100% GPU residency (`49/49` target + `4/4` draft), junction `< 101 °C`, and verified idle return (`~57.14 MiB` VRAM, `~14.79 MiB` GTT, port `:8091` closed).
- **Sanitization gate:** Keep binaries, GGUF weights, raw logs, and credentials strictly out of GitHub.

---

## 2. V6 Baseline & Post-V6 `rocprofv3` Bottleneck Map

### V6 Measured Baseline
- **Promoted 96K Daily (`v6_profile_96k_b2048_ub1024_default.env`, `K=q8_0, V=q4_0`):**
  - Hermes 20-turn wall: **`22.54 s`** (`ABBA`; live smoke `22.49 s`), `7,474 ms` decode, `15,060 ms` TTFT, **`4,220 J`** (`4,205 J` smoke), `19/19` tools, `TASK_COMPLETE=True`, `draft_mean_len = 4.25–4.57`
  - Cold 8K / 16K prefill: **`2,049 / 1,980 tok/s`**
  - Warm append +512: **`462.4 ms`**
  - Short decode 256: **`65.08 tok/s`** (`67.67 tok/s` on V6 `q8_0/q8_0`; `69.02 tok/s` on V6 64K `f16/f16`)
  - Near-full 95K prefill / decode: **`1,258.1 tok/s`** / **`53.40 tok/s`**
  - Memory: **`1,964 MiB`** min free VRAM (`+473 MiB` vs V5), `14.19 MiB` GTT delta
  - Quality & stability: **12/12** coding+admin (`87.46 tok/s`), **3/3** 87.5K needles (`1,409–1,424 tok/s`), **6/6** 120K needles across both 128K profiles (`1,036 MiB` and `1,065 MiB` free VRAM), **3/3** cancellations, **190/190** 10-cycle soak (`23.40 s` median, 0 VRAM leak).
- **Desktop 64K (`v6_profile_64k_b2048_ub1024_desktop.env`, `K=f16, V=f16`):**
  - Hermes 20-turn wall: **`22.42 s`** (`-4.93%` vs V5), `7,220 ms` decode (`-10.17%`), **`4,190 J`** (`-5.41%`), `69.02 tok/s` short decode, **`1,561 MiB`** free VRAM.

### Remaining Hotspots in V6 (`pp1024` Measured; `M=5` To Be Audited in Phase 7B)
- **Prefill (`pp1024`, `1,225.04 ms` total GPU kernel time):**
  - `mul_mat_q` MoE (`J=64`) + dense (`J=128`): ~46% (0 B spill, near hardware ceiling)
  - `flash_attn_ext_f16<128, 128, 16, 4>`: 7.9% at `d=0` (~16% at long context; stock config is unimodal optimum)
  - `Cijk_Alik_Bljk` (`rocBLAS` GEMM for relative-bias `table`): **4.17%** (`51.14 ms`)
  - **`k_bin_bcast<op_sub>` (`table - sinks` on `[1025, 24, 1024]`): `3.98%` (`48.70 ms`)** — already running at `596 GB/s` (93% of RX 9070 GDDR6 peak); bottleneck is purely **202 MB/layer-pass of redundant VRAM traffic** that only graph/kernel fusion can remove!
  - **Unfused `loop_ctrl` apply (`cur - forget*cur + gain*message` in `src/models/inkling2.cpp:272`):** 4 separate `k_bin_bcast_f32_vec4` passes (`op_mul`, `op_sub`, `op_mul`, `op_add`) reading/writing `[2304, 1024]` repeatedly (`~20+ ms` combined).
  - `concat_cont` + `concat_non_cont` (`34.50 ms`, `2.82%`), `cpy_f32_strided1_to_cont_vec4` (`22.53 ms`, `1.84%`), `mm_ids_helper` (`20.44 ms`, `1.67%`).
- **Decode / `M=5` verification:**
  - **`MMQ<J=16>` MoE (`IQ3_S` / `IQ3_XXS` / `IQ2_XXS`):** ~18% of `M=5` GPU time (11 of 16 tile columns idle at `M=5` — highest remaining decode kernel ceiling via `mmq-few.cu` RDNA 4 WMMA).
  - `MMVQ` MoE (`IQ4_NL`, `IQ2_S`, `IQ2_XS` — now at `rpb=4`, 0 B spill) & `flash_attn_tile` / KV dequant (`K=q8_0, V=q4_0`).

### Already Ruled Out (Do NOT Repeat)
- All V1–V5 ruled-out items (`D5`/`D6` on `Q8_0` DSpark, `--ctx-checkpoints 0`, `--cache-ram 0`, Tier 2B checkpoint skipping, `J=48`/`J=96` MMQ tile overrides, `FA MMA` `nthreads=256/occ=1`, `128K ub1024 q8_0/q8_0`).
- **V6 ruled-out items:**
  - Quantized DSpark drafters (`Q5_K_M`, `Q4_K_M`, `Q4_0` vs `Q8_0` — none hit `>= +1.0%` Hermes wall).
  - `FA MMA (128,128,64)` `occ=2` 0-spill variants (`Q_in_reg=false` `-8.1%/-17.2%`; `nbatch_fa=32` `-1.7%/-3.2%`).
  - Lowering `IQ2_XS` or `IQ2_S` MMVQ crossover to `4` (even with 0-spill `MMQ<IQ2_XS, J=16>`, `IQ2_XS=4` regressed `-3.62%` wall and `IQ2_S=4` regressed `-1.45%` wall on real Hermes routing; keep `IQ2_S=6 / IQ2_XS=5`).

---

## 3. Phased Execution Plan for V7 (Strict Order: 7A → 7B → 7C → 7D → 7E)

Create a fresh branch `v7-exp` from V6 (`c8989a86c01e94eca33fadbf235abea2c5f95c82`) in `~/workspace/inkling2-optimization/wt-phase2-exp` before making any source edits. Create a fresh staging dir `/home/asens/.gemini/antigravity/scratch/inkling2-v7-staging/{bins,runs,logs,patches}` on BAKI. Test **one variable per counterbalanced `ABBA` run**.

### Phase 7A — Zero-Code `96K K=f16, V=q4_0` Operating Check *(Order #1; Low Risk, ~10–15 min)*
- **Rationale:** V6's `96K K=q8_0, V=q4_0` freed `+473 MiB` (`1,964 MiB` free VRAM). Upgrading only `K` from `q8_0` → `f16` (leaving `V=q4_0`) should use `~800–850 MiB` extra VRAM (still `~1,100–1,150 MiB` free, above the `1,000 MiB` daily target), eliminating `q8_0` K-cache dequantization on every decode step, improving K attention precision, and potentially recovering the `-2.49%` `short_decode_256` dip while retaining `V=q4_0`'s `+17.8%` 95K decode win.
- **Test:** Run counterbalanced `ABBA` (`--suite full`) on V6 (`c8989a86c`) comparing `v6_profile_96k_b2048_ub1024_default.env` (`K=q8_0, V=q4_0`) vs `--override-b CACHE_TYPE_K=f16 --override-b SPEC_DRAFT_TYPE_K=f16` (and optionally also check `SPEC_DRAFT_TYPE_K=q8_0` if target+draft `K=f16` dips near `1,000 MiB`).
- **Keep Gate:** Keep `96K K=f16, V=q4_0` ONLY if `min_free_vram >= 1,000 MiB` (hard floor `>= 512 MiB`), `gtt_delta <= 128 MiB`, net `ABBA` wall/energy win (or clear decode win with zero wall/energy regression), AND **12/12** coding+admin + **3/3** 87.5K needles pass; otherwise keep V6's `K=q8_0, V=q4_0`.

### Phase 7B — V6 `M=5` Decode `rocprofv3` Audit & Upstream Sync *(Order #4; Low Risk, ~10 min)*
- **Rationale:** Quantify the exact post-V6 decode kernel profile (after `rpb=4` MoE MMVQ and `V=q4_0` / Phase 7A KV winner) before writing any new decode kernels.
- **Steps:**
  1. Run finite `rocprofv3 --kernel-trace --output-format rocpd` on `llama-bench` using V6 (`cand8_v6_vec4_mmvq_gfx1201/bin/llama-bench`) at `-p 5 -n 0 -d 8192` and `-p 5 -n 0 -d 65536` with `-fa 1 -b 2048 -ub 1024` and the active 96K KV types (`q8_0/q4_0` or 7A winner). Query `trace_results.db` via Python `sqlite3` to measure exact % and ms for `MMQ<J=16>` (`IQ3_S`, `IQ3_XXS`, `IQ2_XXS`), `mul_mat_vec_q_moe`, `flash_attn_tile` (`32 B` spill), `dequantize_block_*`, and `mm_ids_helper`.
  2. In `neon-bonsai-lab`, run `git -C ~/workspace/inkling2-optimization/llama.cpp fetch origin master` and audit new commits since `59b716523` touching `inkling2`, `ggml-cuda`, `fattn`, `mmq`, `mmvq`, and `tools/server`. Cherry-pick any clean, verified wins onto `v7-exp` and screen via `ABBA` before proceeding.

### Phase 7C — Inkling 2 Graph-Level Fusions *(Order #2; Medium Effort, Est. +2.5–3.5% Hermes / +5–6% Prefill)*
1. **7C-1: Fused `loop_ctrl_apply` (`cur - forget*cur + gain*message`):**
   - Inspect `src/models/inkling2.cpp:272` (`ggml_add(ctx0, ggml_sub(ctx0, cur, ggml_mul(ctx0, forget, cur)), ggml_mul(ctx0, gain, message))`) and `ggml/src/ggml-cuda/fusion.cu` / `inkling2.cu`.
   - Fuse the 4 elementwise ops into a single `float4`-vectorized kernel `loop_ctrl_apply_f32` (in `ggml/src/ggml-cuda/fusion.cu` + `inkling2.cu`, preserving exact operation order with `__fmul_rn` / `__fsub_rn` / `__fadd_rn` so outputs remain numerically faithful, with a clean runtime fallback env var `GGML_CUDA_INKLING2_FUSE_DISABLE=1` if desired).
   - Verify with `rocprofv3` (`pp1024`) + `llama-bench` + counterbalanced `ABBA` (`--suite full`).
2. **7C-2: Fold `table - sinks` (`48.70 ms`, `202 MB` VRAM pass) into Indexed-Bias FlashAttention:**
   - Inspect `src/models/inkling2.cpp:376-386` (`table = ggml_sub(ctx0, table, ggml_reshape_3d(ctx0, sinks, 1, n_head, n_tokens))`) and the indexed-bias FlashAttention kernels (`ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `fattn-tile.cu`, `fattn-vec.cuh`, `fattn.cu`).
   - Check how `sinks` is already supported by `ggml_flash_attn_ext`! Notice the comment in `src/models/inkling2.cpp:378`:
     > `// the sink logit t is per query: exp(s - t)/(1 + sum(exp(s - t))) = exp(s)/(exp(t) + sum(exp(s))), with a zero sink`
     `table` already passes through FlashAttention (`attn_rel_bias` indexed bias) AND `ggml_flash_attn_ext` ALREADY accepts a `sinks` tensor (`dst->src[4]`)! Determine whether:
     - **(Option A — cleanest):** Pass `sinks` directly (or pass a per-query `sinks` offset to `fattn` when `sinks` has shape `[1, n_head, n_tokens]` / `[n_head, n_tokens]`), subtracting `sinks[h, t]` inside `fattn` on the fly (or using `sinks[h, t]` as the FlashAttention sink logit directly!) — completely eliminating the `ggml_sub(table, sinks)` op (`48.70 ms` + `202 MB` VRAM read/write per layer-pass!), OR
     - **(Option B):** Fuse `ggml_sub(table, sinks)` into the `fattn` indexed-bias load via `fusion.cu` / custom `sinks` pointer in `fattn`.
   - **CRITICAL CORRECTNESS GATE:** Verify mathematical equivalence on `llama-bench`, greedy token-for-token parity (or `< 1e-4` logit diff) vs V6, `test-backend-ops -o FLASH_ATTN_EXT`, **12/12** coding+admin, and **3/3** 87.5K needles!
   - Advance to counterbalanced `ABBA` (`--suite full`); keep ONLY if verified bit/logit-clean and net-positive.

### Phase 7D — Extend `mmq-few.cu` RDNA 4 WMMA to `IQ3_S` / `IQ3_XXS` *(Order #3; High Effort, Est. +2–4% Hermes / +5–9% Decode)*
- **Rationale:** `mmq-few.cu` already implements:
  - RDNA 4 WMMA `mul_mat_q_few_wmma` (`lines 722+`) for `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`.
  - NVIDIA `IQ3_S` dequantization (`lines 430–468`).
- **Steps:**
  1. Use Phase 7B's `M=5` `rocprofv3` breakdown to confirm exact GPU % spent in `mul_mat_q<IQ3_S, J=16>` and `mul_mat_q<IQ3_XXS, J=16>` (and `IQ2_XXS`).
  2. Implement `IQ3_S` (and `IQ3_XXS` if clean and zero-spill) inside `mul_mat_q_few_wmma` in `ggml/src/ggml-cuda/mmq-few.cu`, enable in `mmq_few_wmma_supported()` and dispatch (`mmq.cu`), and add a safe runtime fallback env var `GGML_CUDA_MMQ_FEW_IQ3_DISABLE=1`.
  3. Inspect `gfx1201` ELF metadata in `neon-bonsai-lab` (`vgpr_count`, `private_segment_fixed_size == 0`).
  4. **MANDATORY CORRECTNESS GATE BEFORE SERVER TESTING:** Run standalone `test-backend-ops` on BAKI for `MUL_MAT` and `MUL_MAT_ID` across all `M=1..16` shapes — require **100% PASS** (`0` failures, `0` NaN/Inf).
  5. Screen on `llama-bench` (`-p 5 -n 0`, `-p 0 -n 128`, `-p 1024 -n 0`) and `rocprofv3`, then run counterbalanced `ABBA` (`--suite full`) vs Phase 7C (or V6). Keep ONLY if net-positive on Hermes wall/energy with zero regressions!

### Phase 7E — Final V7 Qualification, Packaging, & GitHub Sync
- Combine all kept Phase 7A–7D wins cleanly on `v7-exp` (one clean commit per kept subsystem, built at `-j3` in `neon-bonsai-lab`, transferred as `.tar.gz` + SHA-256 verified).
- Run `test-backend-ops` on all touched ops (`CPY`, `ADD`, `SUB`, `MUL`, `DIV`, `FLASH_ATTN_EXT`, `MUL_MAT`, `MUL_MAT_ID`).
- Run full counterbalanced `ABBA` (`--suite full`) comparing combined V7 vs immutable **V6 (`c8989a86c`)** (and 64K desktop `ABBA --suite fast` vs V6 64K `f16/f16`).
- Run `phase3_qualify.py --mode quality` (require **12/12** coding+admin with zero regressions) and `--mode soak --cycles 10` (require **3/3** 87.5K needles, **3/3** cancellations, **190/190** tools, **10/10** complete, `0` VRAM leak).
- Re-verify 128K profiles via `/home/asens/.gemini/antigravity/scratch/inkling2-v6-staging/run_128k_needles_120k.py` (**6/6** 120K needles, `> 1,000 MiB` free VRAM on both `ub512 q8_0/q8_0` and `ub1024 q8_0/q4_0`).
- **Promote ONLY if combined V7 beats immutable V6 on wall time/energy with zero quality or memory regressions:**
  - Install `candidates/cand9_v7_*` + immutable `chmod 444` `releases/v7_*` (leaving V1–V6 completely untouched), add `scripts/rollback_daily_to_v6.sh`, update `config/daily_hermes_default.env` and `/home/asens/.local/share/hermes-inference-ui/run-model` (backup `run-model.v6.bak`, verify `RUN_MODEL_VERIFY_EXACT_OK`), run live promoted smoke test.
  - Otherwise keep V6 promoted and document all Phase 7A–7D findings cleanly.
- Push sanitized docs (`docs/V7-PROMOTION-2026-12-03.md` or findings report), `v7_release/` provenance & patches, and `README.md` update (no binaries, weights, raw logs, or credentials) to `git@github.com:anpao47/BAKI-inkling2-mini.git` (`main`) via `GIT_SSH_COMMAND`, verify exact BAKI idle return (`~57.14 MiB` VRAM, `~14.79 MiB` GTT, `:8091` closed, `:9119` untouched), and report the final summary.

---

## 4. Next-Session `/goal` Starting Prompt (Copy-Paste Ready)

```text
/goal Execute the V7 optimization handoff in /home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo/docs/V7-NEXT-STAGE-HANDOFF.md autonomously in strict phase order 7A -> 7B -> 7C -> 7D -> 7E on BAKI + neon-bonsai-lab.

Hard constraints:
- Do all source edits, git work (branch `v7-exp` from V6 `c8989a86c`), and builds (`-j3` max) inside `neon-bonsai-lab` (`ssh inkling-lab`), transfer `.tar.gz` bundles (`llama-server`, `llama-bench`, `llama-completion`, `lib*.so*`) via `scp` to fresh staging dirs under `/home/asens/.gemini/antigravity/scratch/inkling2-v7-staging/` on BAKI, and verify SHA-256 checksums before running.
- Never modify frozen/immutable V1–V6 releases, `~/.ssh/config`, `~/.ssh/known_hosts`, BAKI OS/drivers/clocks, inactive `hermes-inference-model.service`, or live Hermes `:9119`.
- Run one GPU job at a time on BAKI, enforce `min_free_vram >= 512 MiB` (prefer `>= 1,000 MiB` daily), `gtt_delta <= 128 MiB`, 100% GPU residency (`49/49` + `4/4`), junction `< 101 °C`, and verify `common_params_print_info: build` hashes in `A1`/`B1` `llama_server.log`.
- Never repeat any already-ruled-out V1–V6 experiments listed in the handoff.

Execution & keep criteria (strict order 7A -> 7B -> 7C -> 7D -> 7E):
1. Phase 7A (Zero-code `96K K=f16, V=q4_0`): run counterbalanced `ABBA` (`--suite full`) vs promoted V6 (`K=q8_0, V=q4_0`). Keep only if `min_free_vram >= 1,000 MiB`, `gtt_delta <= 128 MiB`, net `ABBA` win, and 12/12 quality + 3/3 87.5K needles pass.
2. Phase 7B (`M=5` decode `rocprofv3` audit + upstream delta): capture `rocprofv3 --kernel-trace --output-format rocpd` on V6 `llama-bench` (`-p 5 -n 0 -d 8192,65536` with active 96K KV types), inspect post-V6 decode bottlenecks via Python `sqlite3`, and audit upstream `llama.cpp` commits since `59b716523`.
3. Phase 7C (Inkling 2 graph-level fusions): implement and independently benchmark (a) fused `loop_ctrl_apply` (`cur - forget*cur + gain*message`) in `inkling2.cu`/`fusion.cu` and (b) folding `table - sinks` (`48.70 ms`, `202 MB` VRAM pass) into indexed-bias FlashAttention. Verify numerical parity (`test-backend-ops`, 12/12 quality, 3/3 87.5K needles) and keep only verified net-positive `ABBA` (`--suite full`) wins.
4. Phase 7D (`mmq-few.cu` RDNA 4 WMMA for `IQ3_S` / `IQ3_XXS`): extend `mul_mat_q_few_wmma` in `ggml/src/ggml-cuda/mmq-few.cu`, verify `0 B` spill in `gfx1201` ELF notes, pass 100% of `test-backend-ops` (`MUL_MAT` and `MUL_MAT_ID`), and run counterbalanced `ABBA` (`--suite full`). Keep only if net-positive with zero regressions.
5. Phase 7E (Final qualification, packaging & GitHub sync): run full counterbalanced `ABBA` (`--suite full`) of combined V7 vs immutable V6 (`c8989a86c`) + 64K desktop `ABBA`, `phase3_qualify.py --mode quality` (12/12), `--mode soak --cycles 10` (3/3 87.5K needles, 3/3 cancellations, 190/190 tools, 0 VRAM leak), and 128K 120K-needle re-verification (`6/6` needles, `> 1,000 MiB` free VRAM). Promote as immutable `releases/v7_*` + `candidates/cand9_v7_*` + `scripts/rollback_daily_to_v6.sh` + updated `daily_hermes_default.env` and `run-model` (`RUN_MODEL_VERIFY_EXACT_OK`) + live promoted smoke test ONLY if V7 beats V6 cleanly; otherwise keep V6 promoted and document all Phase 7A–7D results.
6. Push sanitized docs, patches, and provenance (no binaries, weights, raw logs, or credentials) to `git@github.com:anpao47/BAKI-inkling2-mini.git` (`main`) via the verified deploy key, verify exact BAKI idle return (`~57 MiB` VRAM, `:8091` closed), and report the final summary.
```
