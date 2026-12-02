# Separate Note: Experimental & Workspace-Only Patches (NOT Part of Frozen V3)

> **Quarantine Notice:** This note is intentionally kept separate from `../v3_release/`. None of the post-V3 or rejected experimental patches listed below were included in frozen V3 (`6117d06284e10c0c86d2379a2e600b22645bea1d`), and none are contained in `llama.cpp-v3-6117d0628-from-ec3dac264.bundle`.

---

## 1. Post-V3 Experimental Branches & Commits (Not Merged into V3)

| Branch / Patch | Commit Hash (Parent) | Files Modified | Outcome | Part of Frozen V3? |
|---|---|---|---|---|
| **`phase1b-a-rdna4-mmq-regpressure` — Phase 1B-A-R2 (Refined)** (`phase1b_a_r2.patch`, SHA-256 `b6dd2d8e...`) | `00b76822793a131c5dad2a998fa80e5ed90f23ea` (net diff vs `6117d0628`: `+88/-2`) | `ggml/src/ggml-cuda/mmq-vec-dot.cuh` | **Passed all validation & zero-regression gains** (`6/6` `test-backend-ops`, `32/32` TF KLD `0.000000`, `8/8` NoSpec & DSpark corpus). `64K ub=512`: Hermes wall `-2.18%`, 8K/16K prefill `+5.53% / +5.55%`, energy `-2.54%`, `rocprofv3` MMQ `-10.43%` (`IQ4_NL J=32 -32.27%`, `Q2_0 J=32 -21.18%`). `96K ub=256`: wall `-0.23%`, prefill `+0.41%`, `IQ2_S J=16 -8.14%..-8.22%`, zero decode regression. **Held at Campaign 5 Stop Gate awaiting merge approval.** | **No** (post-V3 candidate on isolated branch) |
| **`phase1b-a-rdna4-mmq-regpressure` — Phase 1B-A Iteration 1 (Superseded/Reverted)** (`phase1b_a.patch`, SHA-256 `af88b78d...`) | `3177f610e584f64630cb98cb61618259f928104a` (parent `6117d0628`) | `mmq.cuh`, `mmq-config-rdna4.cuh`, `mmq-vec-dot.cuh` | **Partially regressed — reverted in `00b768227`.** Eliminated `J=32` spills (`-10.55%` MMQ at `ub=512`), but `I=128, WG=256, O8` on `J=16` (`IQ4_NL/IQ3/IQ2_XXS/Q2_0`) regressed `96K ub=256` wall (`+0.54%`) and DSpark `M=5` (`+0.85%`) due to `41.2 KiB` LDS occupancy cap. | **No** (superseded & reverted) |
| **`phase1b-b-iq2-loader`** | `6117d06284e10c0c86d2379a2e600b22645bea1d` (0 commits ahead of V3) | *(none — branch untouched)* | **Pre-analysis only (held at Stop Gate).** Proved `iq2s_grid`/`iq2xs_grid` values lie in `{8, 25, 43}`, naive `int8` sub-scale folding overflows by `10.5x`, and `int32` pair-accumulator folding has `396x` headroom. No source edits made. | **No** (no edits yet) |
| **Phase 1B-C Tile Selection Study** *(workspace sweep only, no git commit)* | Tested via `GGML_CUDA_MMQ_FORCE_J_MMID` on 12-variant sweep binaries (`GGML_CUDA_DISABLE_GRAPHS=1`) | *(none in `llama.cpp` repo)* | **Analytical finding only (held at Stop Gate).** Showed that once Phase 1B-A eliminates `J=32` spills, `J=32` beats `J=16` by `-17.0%` to `-25.6%` across all 7 MoE quant types at `M=256` under real Zipfian routing. Not yet implemented in `llama.cpp`. | **No** |

---

## 2. Earlier Pre-V3 & Rejected Experimental Branches (Local Build VM Only)

| Branch / Patch | Commit Hash (Parent) | Files Modified | Outcome | Part of Frozen V3? |
|---|---|---|---|---|
| **`phase1a-iq-mmvq-moe`** (`phase1a.patch`, SHA-256 `cfbfde56...`) | `450f740221d6d4d7358319235fd462e14c04af79` (parent `ec3dac264`) | `ggml/src/ggml-cuda/mmvq.cu` | **Rejected.** Blanket low-M `mul_mat_vec_q_moe` up to `M=8` across all 5 `IQ2`/`IQ3` types regressed `IQ3_S`, `IQ3_XXS`, and `IQ2_XXS` vs WMMA `mul_mat_q<16>`. | **No** (rejected) |
| **`phase1a-r2-iq2s-iq2xs` (Initial)** (`phase1a_r2.patch`, SHA-256 `844178c6...`) | `f07c5afa40e874a935f3efe7192d8924f57788a4` (parent `ec3dac264`) | `ggml/src/ggml-cuda/mmvq.cu` | **Refined before V3.** Restricted low-M MMVQ to `IQ2_S` and `IQ2_XS` (`M <= 8`); later tightened to `IQ2_S=6 / IQ2_XS=5` in `613906fbe`. | **No** (superseded by `613906fbe` folded into V3) |
| **`phase1a-r2-iq2s-iq2xs` (Refined)** (`phase1a_r2_refined.patch`, SHA-256 `eb8f341f...`) | `613906fbe100d894994efe37604d15485def714a` (parent `f07c5afa4`) | `ggml/src/ggml-cuda/mmvq.cu` | **Adopted into V3.** Exact `mmvq.cu` file (`blob 5692c71a...`) was checked out verbatim into V3 commit `6117d0628`. Standalone branch kept locally for 4-way ablation provenance. | **Yes — `mmvq.cu` folded into `6117d0628`** |
| **`phase2-rdna4-wmma-indexed-bias-fa` (Initial & GQA Gate)** (`wmma_indexed_bias_fa.patch`, SHA-256 `959807f5...`) | `b35efefcbf5a47cf5a272b5ef31cb1f2a4c47f85` → `6611cb6dffce67c2b500bfc5b53ea3f3aee30045` (parent `ec3dac264`) | `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `ggml/src/ggml-cuda/fattn.cu` | **Refined before V3.** Initial WMMA indexed-bias FA implementation had minor short-context (`n_kv <= 2048`) and 60K decode regressions; dispatch threshold refined in `a8951da57`. | **No** (superseded by `a8951da57` folded into V3) |
| **`phase2-rdna4-wmma-indexed-bias-fa` (Refined)** (`wmma_fa_refined.patch`, SHA-256 `6286bfc9...`) | `a8951da57fb9d828b0258a3e41e5a7dfdf666cd0` (parent `6611cb6df`) | `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `ggml/src/ggml-cuda/fattn.cu` | **Adopted into V3.** Exact `fattn-mma-f16.cuh` (`blob df1ef5d6...`) and `fattn.cu` (`blob 1dba68b7...`) were checked out verbatim into V3 commit `6117d0628`. | **Yes — `fattn*.cu*` folded into `6117d0628`** |
| **`phase1b-rdna4-mmq`** | `ec3dac26499ca2d5958d4560b4d76386d361b169` (0 commits) | *(none)* | Unused placeholder branch at upstream `ec3dac264`. | **No** |

---

## 3. Out-of-Tree Diagnostic / Microbenchmark Sources (Build Workspace Only)

These standalone C++/Python harnesses live outside `llama.cpp` in the build workspace and are **not** part of commit `6117d06284e10c0c86d2379a2e600b22645bea1d`:

- `test_wmma_indexed_bias_fa.cpp` (`13,062` B) — Standalone numerical & semantics test harness for indexed-bias WMMA Flash Attention (compiled manually into the V3 validation bundle `cand4_v3_combined_val_gfx1201`, not into runtime binaries).
- `fa_wmma_crossover_bench.cpp` (`7,474` B) & `fa_m9_15_crossover_bench.cpp` (`7,471` B) — Flash Attention scalar vs WMMA crossover microbenchmarks (`M=1..256`, `M=5..16`).
- `phase1a_moe_crossover_test.cpp` (`10,155` B), `phase1a_r2_crossover_test.cpp` (`12,870` B), `phase1a_r2_capture_ids.cpp` (`6,911` B) — MoE routing ID capture and MMVQ vs MMQ crossover tests.
- `phase1b_mmq_microbench.cpp` (`7,509` B), `phase1b_a_sweep_bench.cpp` (`13,830` B), `build_phase1b_a_sweep.py` (`11,614` B) — 12-variant Phase 1B-A register-pressure sweep generator and Phase 1B-C `J=16/32/64` microbenchmark harness.
