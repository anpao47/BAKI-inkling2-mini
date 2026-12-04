# V6 Next-Stage Optimization Handoff Package (`BAKI` + `neon-bonsai-lab`)

**Created:** 2026-12-03  
**Baseline to Beat:** Promoted **V5 (`v5_t3_loopctrl_gfx1201`, commit `ce524843e84d4518491a6bd438092ad7121c2da3`)**  
**Goal:** Capture the remaining feasible **4–10% end-to-end speedup** on **Inkling 2 Mini** (`ISTA-DASLab GSQ-RCO IQ3_S` + `DSpark` drafter) on **BAKI** (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, 640 GB/s GDDR6) — targeting **`~21.5–22.5 s`** on the 96K Hermes 20-turn workload (down from `30.69 s` in V3 → `24.81 s` in V4 → `23.53 s` in V5) without compromising quality, memory safety, or long-context recall.

---

## 1. Verified Starting Environment & Exact Paths

### Host Separation (Mandatory)
- **Build / Source / Unit-Test VM:** `neon-bonsai-lab` (`ssh inkling-lab`, user `neonlab`, 6 vCPUs, 7.7 GiB RAM, **0 swap — ALWAYS cap builds to `-j3`**).
  - Verify connection:
    ```bash
    hostname -s # must print BAKI
    ssh -T -o BatchMode=yes -o ConnectTimeout=12 inkling-lab \
      'hostname -s; id -un; test -d "$HOME/workspace/inkling2-optimization" && echo "Inkling workspace ready"'
    ```
  - Main git repo (upstream `origin/master` remote): `~/workspace/inkling2-optimization/llama.cpp`
  - Active build worktree: `~/workspace/inkling2-optimization/wt-phase2-exp` (branch `v5-exp-tiers`, HEAD `ce524843e84d4518491a6bd438092ad7121c2da3`, tree `de8e8b5d97b1c1ae583be1c62e4bd223ba3568ad`)
  - Incremental `gfx1201` build dir: `~/workspace/inkling2-optimization/build-phase2-exp-gfx1201` (pinned TheRock ROCm `10.3.0a20261126`, CMake `4.5.1`, `GGML_CUDA_FA_ALL_QUANTS=ON`)
  - Git commits in VM require inline author identity: `git -c user.name=neonlab -c user.email=neonlab@local commit ...`
  - Always transfer compiled artifacts via `.tar.gz` (`llama-server` + `lib*.so*`, NOT `llama-server` alone because `libllama-server-impl.so` and `libggml-hip.so` are shared libraries!) to a fresh staging dir on BAKI and verify SHA-256 after `scp`.

- **GPU Test Host:** `BAKI` (`AMD Ryzen 7 7800X3D`, 30 GiB RAM, `RX 9070` `gfx1201` at PCI `0000:03:00.0`; GNOME runs on Raphael iGPU `0000:0e:00.0`).
  - Starter kit root: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit`
  - Target model (local, verified): `/home/asens/.local/share/baki-inkling2/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`SHA-256 8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb`)
  - Drafter model (local, verified): `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/models/dspark-Inkling-2-Mini-Q8_0.gguf` (`SHA-256 7cca0010feae71c25c8530b202e05fd9d1eae09f635ae4f5f31b9f20470e8c48`)
  - Promoted V5 binaries: `candidates/cand7_v5_t3_loopctrl_gfx1201/bin/`
  - Immutable V5 release (`chmod 444`): `releases/v5_t3_loopctrl_gfx1201/`
  - Active daily symlink: `config/daily_hermes_default.env -> v5_profile_96k_b2048_ub1024_default.env`
  - Additional V5 profiles: `v5_profile_64k_b2048_ub1024_desktop.env`, `v5_profile_128k_b2048_ub512_q8q8.env`, `v5_profile_128k_b2048_ub1024_q8q4.env`
  - UI launcher script (updated for V5, `RUN_MODEL_VERIFY_EXACT_OK`): `/home/asens/.local/share/hermes-inference-ui/run-model` (backups: `run-model.v3.bak`, `run-model.v4.bak` under `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/backups/`)
  - Rollback scripts (immutable V1–V4 untouched): `scripts/rollback_daily_to_v4.sh`, `scripts/rollback_daily_to_v3.sh`, `scripts/rollback_daily_to_v2.sh`
  - Harnesses on BAKI:
    - `ABBA` runner: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/abba_runner.py`
      - **CRITICAL:** Override binaries via `--override-b "SERVER_BIN=..." --override-b "SERVER_LD_LIBRARY_PATH=..."` (NOT `CANDIDATE_BIN`!), and always verify loaded build hash in `A1/llama_server.log` and `B1/llama_server.log`.
    - Quality + needle + cancel + soak harness: `/home/asens/.gemini/antigravity/scratch/inkling2-phase1-staging/bin/phase3_qualify.py`
    - Profiler: `/home/asens/.gemini/antigravity/scratch/inkling2-baki-starter-kit/toolchain/rocm-10.3.0a20261126/bin/rocprofv3` (use only on finite normal-exit `llama-bench` / `llama-completion`, never SIGTERM on `llama-server`; query `trace_results.db` `kernels` view via `sqlite3`).
  - GitHub SSH Deploy Key (verified write-capable, repo-scoped to `anpao47/BAKI-inkling2-mini`, zero edits to `~/.ssh/config` or `~/.ssh/known_hosts`):
    - Local clone: `/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo`
    - Command prefix:
      ```bash
      export GIT_SSH_COMMAND="ssh -i $HOME/.ssh/id_ed25519_baki_inkling2_github -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$HOME/.ssh/known_hosts_github"
      ```

### Non-Negotiable Safety Gates
- **NEVER modify** frozen V1, V2 (`ec3dac264`), V3 (`6117d0628`), immutable V4 (`4cb56b200`), immutable V5 (`ce524843e`), archived Campaign 9 STOP records, BAKI OS/drivers/clocks, `~/.ssh/config`, or live Hermes services (`127.0.0.1:9119`, inactive `hermes-inference-model.service`).
- **GPU runtime gates on BAKI:** `min_free_vram >= 512 MiB` (prefer `>= 1,000 MiB` daily), `attributable GTT delta <= 128 MiB`, 100% GPU residency (`49/49` target + `4/4` draft), junction `< 101 °C`, single GPU job at a time, and verified idle return (`~57.14 MiB` VRAM, `~14.78 MiB` GTT, port `:8091` closed).
- **Sanitization gate:** Keep binaries, GGUF weights, raw logs, and credentials strictly out of GitHub.

---

## 2. V5 Baseline & `rocprofv3` Bottleneck Map

### V5 Measured Baseline (`96K / b2048 / ub1024 / D4`, `q8_0/q8_0`)
- **Hermes 20-turn:** `23.53 s` (`ABBA`; live daily smoke `23.51 s`), `8,023 ms` decode (`6.995 ms/tok`), `4,418 J` (`4,383 J` smoke), `19/19` tools, `TASK_COMPLETE=True`, `draft_mean_len = 4.17–4.53`
- **Cold 8K / 16K prefill:** `2,000 / 1,939 tok/s`
- **Warm append +512:** `473.9 ms`
- **Short decode 256 (hard Python):** `66.70 tok/s`
- **Near-full 95K prefill:** `1,240.0 tok/s`
- **Memory:** `1,492 MiB` min free VRAM, `14.19 MiB` GTT delta
- **Quality & stability:** `12/12` coding+admin (`91.47 s`, `19,008 J`), `3/3` 87.5K needles (`1,269–1,272 tok/s`), `6/6` 120K needles across both 128K profiles, `3/3` mid-stream cancellations, `190/190` 10-cycle soak (`10/10` complete).

### Remaining Time Breakdown in V5 (`rocprofv3` on `gfx1201`)
- **Server prompt eval (~53% of Hermes wall):**
  - `mul_mat_q` MoE (`J=64`) + dense (`J=128`): ~45% (0 B spill, near hardware ceiling)
  - `flash_attn_ext_f16<128, 128, 16, 4>`: **15.95%** (`256 VGPR`, **100 B scratch spill**)
  - Scalar/unfused elementwise & copy hotspots: **~11% combined** (`k_bin_bcast<op_sub>` `4.14%`, `cpy_scalar<float, float>` `3.42%`, `k_bin_bcast<op_add>` `2.36%`, `situ_f32` `1.99%`, `moe_weighted_reduction_f32` `1.50%`, `k_bin_bcast<op_mul>` `1.39%`)
- **Server decode / `M=5` verification (~45% of Hermes wall):**
  - `MMVQ` MoE (`IQ4_NL` / `IQ2_S` / `IQ2_XS`): ~25%
  - `MMQ<J=16>` MoE (`IQ3_XXS` / `IQ3_S` / `IQ2_XXS`): ~18% (11 of 16 tile columns idle at `M=5`)
  - `flash_attn_tile` (`3.36%`, `32 B` spill) + `dequantize_block_q8_0_f16` (`3.14%`, 96 calls/step) + `flash_attn_ext_f16<8, 4>` (`2.08%`, `32 B` spill): ~8.6%
  - DSpark drafter (`Q8_0`, `374 MiB`): 4 sequential `M=1` steps per verification cycle
- **Host / HTTP / checkpoint overhead:** ~2.6% (`~620 ms`)

### Already Ruled Out (Do NOT Repeat)
- `D5`/`D6` draft length on current `Q8_0` DSpark (`+9.3%` step time, 0 extra accepted tokens on hard Python)
- `--ctx-checkpoints 0` (breaks `warm_append_512`: `613 ms → 9,038 ms`)
- `--cache-ram 0` vs `8192` (neutral `-0.17%`; keep `8192`)
- Tier 2B adaptive linear-turn checkpoint skipping (every Hermes turn restores prior `T - 4` checkpoint)
- `J=48` or `J=96` MMQ tile overrides at `ub1024` (stock `J=64` is unimodal optimum)
- `FA MMA (128,128,64)` `nthreads=256, occ=1` (0 B spill, but `-1.37%` regression on `pp1024 @ d65536` from halving occupancy)
- Setting `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2=4` globally (regressed Hermes `-4.29%` wall / `-11.68%` decode; also note `mmvq.cu` uses `get_mmvq_mmid_max_batch_rdna4()` at compile time to prune template instantiations, so runtime env overrides must never exceed the compile-time ceiling)
- `128K / b2048 / ub1024 (q8_0/q8_0)` (`500.9 MiB` free VRAM < `512 MiB` hard floor)

---

## 3. Phased Execution Plan for V6

Create a fresh branch `v6-exp` from `ce524843e` in `~/workspace/inkling2-optimization/wt-phase2-exp` before making any source edits. Test one variable per counterbalanced `ABBA` run (`--suite fast` for screening, `--suite full` before keeping).

### Phase 6A — Zero-Kernel Drafter & KV Operating Wins *(Est. +2–5% overall, Low Risk)*

1. **6A-1: Quantized DSpark Drafter Sweep (`Q5_K_M`, `Q4_K_M`, `Q4_0`)**
   - Build `llama-quantize` in `neon-bonsai-lab` (`-j3`), stage `dspark-Inkling-2-Mini-Q8_0.gguf` into VM (or pull `llama-quantize` to BAKI staging — simpler, avoids copying 374 MB over Tailscale; requantization is CPU-only, but prefer running `llama-quantize` in VM per host-separation if desired, or verify CPU-only policy with user).
   - Produce candidate drafters (`Q5_K_M`, `Q4_K_M`, `Q4_0`) and run counterbalanced `ABBA` (`--suite fast`) vs `Q8_0` DSpark on V5 (`96K/b2048/ub1024/D4`).
   - **Keep Gate:** `hermes_wall_s` improves `>= 1.0%` AND `short_decode_256` does not regress AND `draft_mean_len` drop `<= 0.10` AND `12/12` quality holds. (If a smaller drafter is markedly faster per step, optionally re-test `D5` ONLY for that faster drafter.)

2. **6A-2: 96K `K=q8_0, V=q4_0` Quality & `ABBA` Gate**
   - Run counterbalanced `ABBA` (`--suite full`) comparing V5 `96K/b2048/ub1024` with `q8_0/q8_0` vs `q8_0/q4_0` (plus `phase3_qualify.py --mode quality` 12-task executable suite and 87.5K 3/3 needles).
   - **Keep Gate:** Promote `V=q4_0` to 96K daily ONLY if `12/12` coding+admin AND `3/3` 87.5K needles pass AND `ABBA` shows a clear wall/energy win; otherwise keep `q8_0/q8_0` for 96K daily and `q8_0/q4_0` strictly for `v5_profile_128k_b2048_ub1024_q8q4.env`.

3. **6A-3: 64K Desktop `K=f16, V=f16` KV Check**
   - At 64K (`v5_profile_64k_b2048_ub1024_desktop.env`), `~2.5 GiB` VRAM is free. Testing `CACHE_TYPE_K=f16, CACHE_TYPE_V=f16` eliminates 96 calls/step of `dequantize_block_q8_0_f16` (`3.14%` of `M=5` decode).
   - **Keep Gate:** `min_free_vram >= 1,000 MiB` (hard floor `>= 512 MiB`), `gtt_delta <= 128 MiB`, and net `ABBA` win at 64K.

### Phase 6B — Spill-Free `FA MMA (occ=2)` & Scalar Prefill Vectorization *(Est. +2–5% prefill / +1–2.5% Hermes, Medium Effort)*

1. **6B-1: `FA MMA (128,128,64)` Spill-Free `occupancy=2` Variants (`fattn-mma-f16.cuh`)**
   - VM ELF metadata already proved two `0 B`-spill configs that preserve `occupancy=2` (`128` threads):
     - Variant A: `(128, 128, 64, 128, 2, 64, 64, 64, 64, 1, false)` (`Q_in_reg = false`, `0 B` spill)
     - Variant B: `(128, 128, 64, 128, 2, 32, 64, 64, 64, 1, true)` (`nbatch_fa = 32`, `248 VGPR`, `0 B` spill)
   - Screen both on `llama-bench` (`pp1024 @ d8192, d65536`); advance any winner to counterbalanced `ABBA` (`--suite full`).

2. **6B-2: Vectorize Top `rocprofv3` Scalar Prefill Hotspots (`~11%` of `M=1024` prefill)**
   - Inspect and add aligned `float4` fast paths (with exact scalar fallback, matching `#33507` / `loop_ctrl` style):
     - `cpy_scalar<float, float>` (`3.42%` of prefill — check `ggml/src/ggml-cuda/cpy.cu` for why contiguous/aligned `F32 -> F32` copies hit scalar path)
     - `situ_f32` (`1.99%` of prefill — in `ggml/src/ggml-cuda/inkling2.cu` or `unary.cu`)
     - `moe_weighted_reduction_f32` (`1.50%` of prefill)
     - `k_bin_bcast<op_sub/add/mul>` (`7.9%` combined — check `ggml/src/ggml-cuda/binbcast.cu` for aligned `float4` contiguous broadcast fast path)
   - Verify with `test-backend-ops` (temporarily configure a VM test build with `-DLLAMA_BUILD_TESTS=ON` or run targeted `HIP_LAUNCH_BLOCKING=1` + `llama-bench`), then run counterbalanced `ABBA` (`--suite full`).

### Phase 6C — RDNA 4 `M=5` MoE Kernel Tuning & Upstream Sync *(Est. +1–6% decode, Medium-High Effort)*

1. **6C-1: Upstream `llama.cpp` Delta Audit**
   - In `neon-bonsai-lab`: `git -C ~/workspace/inkling2-optimization/llama.cpp fetch origin master` and inspect new commits since `d4adfb478` touching `inkling2`, `ggml-cuda`, `fattn`, `mmq`, `mmvq`, and `tools/server`. Cherry-pick clean wins first.
2. **6C-2: `MMQ<IQ2_XS, J=16>` Spill Fix + Separate `IQ2_S` vs `IQ2_XS` Crossover Check**
   - Add `#pragma unroll 2` for `IQ2_XS J=16` in `ggml/src/ggml-cuda/mmq-vec-dot.cuh` (verify `256 VGPR / 16 B spill` → `0 B` spill in ELF).
   - Test `IQ2_S=4` and `IQ2_XS=4` **separately** (never bundled) on real Hermes `ABBA`, and audit `MMVQ_PARAMETERS_RDNA4` (`nwarps`/`rows_per_block`) for `IQ4_NL`, `IQ2_S`, `IQ2_XS`.
   - Also clamp `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2` in `mmvq.cu` to the compile-time ceiling `get_mmvq_mmid_max_batch_rdna4(type)` so out-of-range runtime overrides can never trigger an uninstantiated kernel fault.
3. **6C-3 (Optional Deep Track): Extend `mmq-few.cu` RDNA 4 WMMA to `IQ3_S` / `IQ3_XXS`**
   - Highest theoretical remaining decode ceiling (`~18%` of `M=5` GPU time currently uses `MMQ<J=16>` with 11/16 idle columns).
   - Only attempt after 6A–6C-2 are settled; requires `test-backend-ops` pass across all `M=1..16` and `MUL_MAT_ID` cases before running on BAKI.

### Phase 6D — Final V6 Qualification, Packaging, & GitHub Sync
- Run full counterbalanced `ABBA` (`--suite full`) of combined V6 candidate vs immutable **V5 (`ce524843e`)**.
- Run `phase3_qualify.py --mode quality` (require `12/12` or `>= V5` with 0 coding/tool regressions) and `--mode soak --cycles 10` (require `3/3` 87.5K needles, `3/3` cancellations, `190/190` tools, `10/10` complete, `0` VRAM leak).
- Re-verify 128K profiles (`3/3` 120K needles, `> 1,000 MiB` free VRAM).
- Install cleanly as `candidates/cand8_v6_*` + immutable `chmod 444` `releases/v6_*` (leaving V1–V5 untouched), add `scripts/rollback_daily_to_v5.sh`, update `config/daily_hermes_default.env` and `run-model` (`verify()` check), run live smoke test, verify BAKI returns to exact idle (`57.14 MiB` VRAM, `14.78 MiB` GTT, `:8091` closed), and push sanitized docs/patches to `anpao47/BAKI-inkling2-mini` via the verified deploy key.

---

## 4. Next-Session Pickup Prompt (Copy-Paste Ready)

```text
Read docs/V6-NEXT-STAGE-HANDOFF.md and docs/V5-PROMOTION-2026-12-03.md in /home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo (keep all V1–V5 frozen/immutable releases and live :9119 untouched; build only in neon-bonsai-lab via `ssh inkling-lab` at `-j3`; test only on BAKI with SHA-256 verification and counterbalanced ABBA).

Start with Phase 6A (6A-1 quantized DSpark drafter sweep, 6A-2 96K K=q8_0/V=q4_0 quality+ABBA gate, 6A-3 64K f16 KV check), then proceed to Phase 6B (FA occ=2 0-spill variants + rocprofv3 scalar prefill vectorization) and Phase 6C (upstream delta audit + IQ2_XS J=16 spill fix). Report results at the end of each phase before deciding on Phase 6C-3 (mmq-few IQ3_S) and Phase 6D packaging/GitHub push via the verified deploy key.
```
