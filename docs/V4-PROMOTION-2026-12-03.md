# BAKI Inkling 2 Mini: V4 Release Promotion & Optimization Plan

**2026-12-03 | Promoted daily reference: V4 (`v4_r2_fastckpt_gfx1201`, commit `4cb56b200`).** Frozen V3 (`6117d0628`), V2 (`ec3dac264`), V1, and archived Campaign 9 STOP records remain untouched on BAKI with an instant rollback script (`scripts/rollback_daily_to_v3.sh`).

## Summary of V4 Changes (2 Files vs Frozen V3)

Built and tested inside GYLF's isolated `neon-bonsai-lab` VM using the pinned TheRock ROCm `10.3.0a20261126` SDK and CMake `4.5.1`, then transferred to BAKI with SHA-256 verification:

1. **Operating-point geometry (`96K / b1024 / ub1024 / D4`):**
   - Frozen V3 (`96K / b512 / ub256 / D4`) left `2,326 MiB` free VRAM while spending `73.8%` of daily workflow time in prefill/TTFT.
   - Scaling to `b1024 / ub1024` runs every ~1,000-token Hermes turn in a single microbatch, elevates MoE `J_best` from `16` to `64` (0 B scratch spills across all 8 expert quant types), and retains **`1,517–1,534 MiB` free VRAM** (~1.5 GiB) even at 95K context (`14.2 MiB` GTT delta, 0 spill).
2. **R2 RDNA 4 MMQ register-pressure & spill fixes (`ggml/src/ggml-cuda/mmq-vec-dot.cuh`):**
   - Retains exact R2 (`00b768227`) `J=32` `#pragma unroll 1` spill elimination across `IQ4_NL/IQ3_XXS/IQ3_S/IQ2_XXS/Q2_0` and `IQ2_S J=16` `#pragma unroll 2` (cutting 512-token warm-append latency ~3.8% over V3).
   - Counterbalanced RDNA 4 sweeps at `ub1024` confirmed `J=64` is already the unimodal optimum (`J=48` regressed `-1.8%` prefill / `-0.4%` Hermes; `J=96` regressed `-1.7%` prefill / `-1.0%` Hermes).
3. **Non-splitting prompt-end checkpointing (`tools/server/server-context.cpp`):**
   - Root cause found via Phase 1C ablation: default checkpointing split every ~1,012-token Hermes turn into 3 batches (`~980 + ~28 + 4` tokens) with 3 checkpoint saves (`73` total per run), wasting a full 10 GB MoE forward pass on ~28 tokens plus 2 unused checkpoints per turn—even though every prefix restore only used the `prompt_len - 4` checkpoint.
   - V4 eliminates redundant mid-turn splits (`last_user_pos` within `n_batch` and `4 + n_ubatch`), preserving the `prompt_len - 4` checkpoint on every turn and `checkpoint_min_step` on long prompts. Enabled by default in V4 with instant runtime fallback `LLAMA_SERVER_FAST_CHECKPOINT=0`.

## Head-to-Head Counterbalanced `ABBA` Results vs Untouched Frozen V3

All runs executed on BAKI RX 9070 (`0000:03:00.0`, `gfx1201`), Q8/Q8 target & draft KV, ISTA GSQ-RCO IQ3_S + Q8_0 DSpark D4, profiler-off in `A1 → B1 → B2 → A2` order:

| Profile & Metric | Frozen V3 (Control) | Promoted V4 (`4cb56b200`) | Improvement |
|---|---:|---:|---:|
| **96K Daily (`b1024/ub1024/D4` vs V3 `b512/ub256/D4`)** | | | |
| Hermes 20-turn wall time (`19/19` tools, `TASK_COMPLETE`) | 30.69 s | **24.76 s** (24.56 s live daily smoke) | **-19.3% (-20.0%)** |
| Hermes ms / generated token | 26.21 ms/tok | **20.54 ms/tok** | **-21.7%** |
| Hermes cumulative TTFT (prompt + checkpoint) | 22,413 ms | **15,523 ms** | **-30.7%** |
| Hermes GPU energy / completed workflow | 5,767 J | **4,669 J** (4,552 J live smoke) | **-19.0% (-21.1%)** |
| Cold 8K / 16K prefill | 1,335 / 1,325 tok/s | **1,962 / 1,884 tok/s** | **+47.0% / +42.1%** |
| Warm append (+512 tokens) TTFT | 673 ms | **476 ms** | **-29.2%** |
| Near-full 95K prefill (94,994 tok) | 1,027 tok/s (92.8 s, 20,267 J) | **1,234 tok/s (77.2 s, 15,684 J)** | **+20.1% (-22.6% J)** |
| Minimum free VRAM / GTT delta (incl. 95K peak) | 2,326 / 14.2 MiB | **1,517–1,534 / 14.2 MiB** | **~1.5 GiB free** |
| Checkpoints created / restored | 73 / 4 | **25 / 3** | **-65.8% saves**, 100% restore kept |
| **64K Desktop (`b1024/ub1024/D4` vs V3 `b512/ub128/D4`)** | | | |
| Hermes 20-turn wall time | 36.21 s | **24.85 s** | **-31.4%** |
| Hermes cumulative TTFT | 26,699 ms | **15,584 ms** | **-41.6%** |
| Hermes GPU energy / completed workflow | 6,924 J | **4,689 J** | **-32.3%** |
| Cold 8K / 16K prefill | 1,053 / 1,051 tok/s | **1,949 / 1,873 tok/s** | **+85.2% / +78.2%** |
| Warm append (+512 tokens) TTFT | 785 ms | **479 ms** | **-39.0%** |
| Minimum free VRAM / GTT delta | 3,318 / 14.2 MiB | **2,579 / 14.2 MiB** | **~2.5 GiB free** |

## Quality, Long-Context Fidelity, & Stability Qualification

- **12-Task Executable Quality Suite (`max_tokens=2048`, 6 coding/debugging/tool-recovery + 6 unambiguous business/admin tasks, 48 total evaluations in 2×2 isolation):**
  - Frozen V3 (`ub256`): **12/12** (`6/6` coding, `6/6` admin)
  - V3 + `ub1024`: **12/12** (`6/6` coding, `6/6` admin; 10K-token `admin_6` extraction `-25.7%` faster)
  - V4 (`R2 + FAST_CKPT`) + `ub256`: **12/12** (`6/6` coding, `6/6` admin)
  - V4 (`R2 + FAST_CKPT`) + `ub1024`: **11/12** (`6/6` coding, `5/6` admin — one greedy arithmetic slip on `admin_1` from batch-boundary FP tie order; `admin_6` `-24.5%` faster)
  - Aggregate: **24/24 (100%) coding/tool-recovery** and **23/24 admin**, zero kernel or checkpoint defects.
- **87.5K Multi-Depth Needle Retrieval:** **3/3 exact passkey matches** at 10% (`QUARTZ-4819`), 50% (`COBALT-7392`), and 90% (`AMBER-6104`) inside ~87,483 prompt tokens at `1,270–1,274 tok/s` prefill (`1,526 MiB` free VRAM, `14.2 MiB` GTT delta).
- **Mid-Stream Cancellation Recovery:** **3/3 exact recoveries** (`RECOVERED_1..3`) after cancelling SSE streams mid-generation at ~32K context.
- **15-Cycle Continuous Hermes Stability Soak (300 turns, 285 tool calls):** **285/285** valid tool calls (100%), **15/15** mock tests green, **15/15** strict `TASK_COMPLETE`, median **24.44 s** (`23.56–24.88 s`), **4,582 J** mean energy, **82.3%** draft acceptance (`mean_len 4.56`), **0.00 MiB VRAM drift** across cycles 10–15 (`1,517 MiB` min free VRAM, 81 °C peak junction), exact return to `57.14 MiB` idle VRAM.
- **Speculative Depth Audit (`D4` vs `D5`/`D6`):** Fixed **`D4`** retained as Pareto-optimal; on hard non-repetitive Python decode, `D5` accepted 0 extra tokens (`148` vs `148`) while adding `+3.3 ms/step` (+9.3%).

## Next Optimization Plan (Post-V4 Tiers)

With V4 balancing daily Hermes to **50.6% prompt (`12.44 s`) / 47.2% decode (`11.60 s`) / 2.5% host (`0.61 s`)**, next work proceeds in ranked ROI order:
1. **Tier 1:** Update the separate 64K Hermes UI launcher (`run-model`) to promoted V4 + `b1024/ub1024` (already verified `-31.4%` wall time, `2.58 GiB` free VRAM).
2. **Tier 2:** Test `b2048/ub1024` and adaptive/deferred prompt-end checkpointing (targeting the remaining ~1.08 s of `offset=4` checkpoint overhead on consecutive linear tool turns while preserving `warm_append` recovery).
3. **Tier 3:** RDNA 4 (`gfx1201`) decode kernel engineering targeting the 47.2% decode half—finite `rocprofv3` roofline audit at `M=5`, MoE gate/up/SwiGLU fusion (`mmq_fusion`) check, `M=5` MMVQ/MMQ micro-tile calibration across all 8 expert types, and 64K–96K FlashAttention / KV-type audit.
4. **Tier 4:** Selective post-`b12839` upstream `llama.cpp` RDNA 4 cherry-picks and practical 128K V4 qualification.
