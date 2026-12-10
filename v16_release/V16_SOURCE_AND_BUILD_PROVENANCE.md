# V16 Source & Build Provenance (`v16_dspark_greedy_fastpath_gfx1201`)

- **Release ID:** `v16_dspark_greedy_fastpath_gfx1201`
- **Promoted Date:** `2026-12-10`
- **Upstream Base Rebased On:** `ggml-org/llama.cpp` `origin/master` commit `ebbaef190` (`ui: merge near-duplicate components and hooks (#33983)`)
- **Previous Immutable V15 Commit:** `1f49a4e6e21a4030d8699fd189ab62befca48dd8` (Build `223`, preserved untouched with tested `scripts/rollback_daily_to_v15.sh` and `run-model.v15.bak`)
- **Final Promoted V16 Commit (`16a-1+16b-2`, `PR-14` candidate):** `c8a71e247fc8642477870e7ee94617975180042f` (Build `224`)
- **Git Tree SHA:** `d70c309c50cbff11e70bad437c57199942700c6c`
- **Build Host:** `neon-bonsai-lab` (`~/workspace/upstream-pr-staging/llama.cpp`, branch `v16-opt`, Linux x86_64, GNU 13.3.0, `-j3` max parallel jobs)
- **Target GPU Architecture:** `gfx1201` (AMD Radeon RX 9070, RDNA 4, 56 CUs, Wave32, 16,304 MiB VRAM)
- **ROCm Toolchain:** `TheRock 10.3.0a20261126` (`hipcc` / `amdclang++`, CMake `4.5.1`, `-DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_BUILD_TYPE=Release`)
- **Candidate Manifest (`candidate_bin_SHA256SUMS`):** `9cd57010241797a6c06b6a1027d50915a1073db7194d467d398a2700ed63897b` (`29/29 OK` staged under `inkling2-baki-starter-kit/candidates/cand18_v16_dspark_greedy_fastpath_gfx1201/bin`)

## Track 1 Speculative Sweep Verdict (`v16_spec_sweep_summary.json`)

Before any kernel compilation, we swept `SPEC_DRAFT_N_MAX` across `{4, 5, 6, 7}` on promoted V15 (`daily96k`, `1f49a4e6e`) across `d=8K/48K/90K`, `warm_agent_16k`, `diverse_fixed_decode`, and `5` `SWE-bench` multi-turn coding replays (`minimal` and `high`):
- Verified DSpark CLI constraints from GGUF metadata (`dflash.block_size=8`, `dflash.sample_from_anchor=false`, `dflash.has_confidence_head=false`):
  - `--spec-draft-p-min > 0` fails speculative init (`DSpark draft has no confidence head: please set --spec-draft-p-min 0`); `p_min` must remain `0.00`.
  - `--spec-draft-n-max 8` clamps to `7`.
- **Decision: `KEEP_D4_DEFAULT` (`SPEC_DRAFT_N_MAX=4`, verify `M=5`).** `D5` (`M=6`) improved `coding_swebench_minimal` (`+2.48%`, `J/tok -2.24%`), `coding_swebench_high` (`+1.30%`), `warm_agent_16k` (`+1.77%`), `d48k` (`+2.26%`), and `d90k` (`+8.88%`), but failed the adoption gate on `diverse_fixed_decode` (`-0.05%`) and `d8k` (`-16.5%`, greedy tie-break shift + `+1.60..+2.96 ms/step` FA fallback penalty because Inkling-2 `gqa_ratio=3` fits `M=5` in one `16`-wide WMMA tile `5×3=15 <= 16` whereas `M=6` spills `6×3=18 > 16`). `D6`/`D7` regressed broadly.

## What Changed from Immutable V15 (`1f49a4e6e`) -> Promoted V16 (`c8a71e247`)

1. **V16 Optimization `16a-1+16b-2` (`c8a71e247`, `PR-14` candidate) — DSpark Greedy Fast Path (`common/speculative.cpp`, `src/models/dspark.cpp`, `+83 / -33`):**
   - **Root Cause (from V15 `rocprofv3` `d=71K` profile):** Even in default greedy drafting (`--spec-draft-sampling greedy`), Inkling-2 DSpark (`sample_from_anchor=false`, `has_markov_context=true`, `n_blocks=1`):
     1. Computed `lm_head` (`Q5_K`, `200K` vocab) on all `M=5` rows including the unused anchor row `0`;
     2. Executed the full probabilistic `draw()` subgraph `4` times (`4× top_k(64)` over `200K` vocab + `4× argsort` + `16× get_rows` + `16× concat_cont` + `4× pad_f32` + `permute+cont`) even though greedy mode never reads `h_nextn`;
     3. Attached `llama_sampler_init_top_k(10)` to all `5` rows (`5× top_k(10)` dispatches) even though DSpark greedy mode only consumes the argmax token ID;
     4. Emitted `20+` redundant `ggml_cont` (`__amd_rocclr_copyBuffer`) calls on views that are already contiguous when `n_blocks == 1` (including a `4 MB` `permute+cont` on `[200000, 5]`).
   - **Fix:**
     1. In `common/speculative.cpp`: Added `greedy_sampler` option (`!params.probabilistic`) to `draft_dspark` so backend sampling attaches `llama_sampler_init_greedy()` (`argmax_f32`), reads `llama_get_sampled_token_ith()` directly (avoiding `set_logits()`'s `3.2 MB` GPU->CPU logit copy), and sets `need_logits = sampled[seq_id] || sample_from_anchor || i > 0`.
     2. In `src/models/dspark.cpp`: When `!sample_from_anchor && !has_conf && n_blocks == 1 && n_outputs == block_drafts - 1` (greedy mode), slices `cur` to rows `1..block_drafts-1` before `build_logits()` (pruning unused anchor row `0`), bypasses `draw()` completely (`prev = ggml_argmax(ctx0, col)` only for `i + 1 < block_drafts`), and elides redundant `ggml_cont` copies on already-contiguous `n_blocks == 1` views (`prev`, `f_rnn`, `hidden_i`, `chunk(0..2)`, final `out`). Probabilistic drafting (`n_outputs == n_tokens`) retains the exact original `draw()` path unchanged.
   - **Verification:**
     - Live `rocprofv3` DSpark dispatches: **`328 -> 172` (`-156` dispatches/cycle, `-47.6%`)**; DSpark `top_k` `18 -> 0` (`-100%`), `copyBuffer` `48 -> 14` (`-70.8%`), `concat_cont` `33 -> 16` (`-51.5%`); DSpark GPU time **`2.457 -> 2.008 ms` (`-18.3%`)**, host/CP gap **`1.209 -> 0.691 ms` (`-42.8%`)**, total wall **`3.666 -> 2.698 ms` (`-26.4%`)**.
     - Matched `1,120`-call ABBA live DSpark draft latency: **`3.185 -> 2.527 ms/draft` (`-20.7%`)**.
     - **100% bit-exact** across all `4/4` `diverse_fixed_decode` SHAs, `3/3` `fixed_depth` SHAs, `8/8` `0.00000000` KLD & Δlp, and exact `1,502 / 4,441` matched draft tokens.

## Empirically Evaluated & Rejected V16 Experiments (Strict Single-Variable Discipline)

- **Candidate `16a-2` Option B (`Q8_0 M=5` half-scale RDNA 4 WMMA `mmq-few`, `mmq-few.cu`) — REJECTED:** `0 B` spill (`162` VGPRs), `MUL_MAT 2877/2877` PASS, `0.000000` prefill KLD, but `quantize_mmq_few_store` vs `quantize_q8_1` rounding broke `4/4` bit-exact `diverse_fixed_decode` SHAs and `3/3` `fixed_depth` SHAs while slightly slowing live DSpark (`2.545` vs `2.525 ms/draft`). Reverted cleanly.
- **Candidate `16a-2` Option A (`mmvq.cu` hoisted `Q8_0` weight/activation loads for `ncols_dst > 1`) — REJECTED (NEUTRAL):** `0 B` spill (`47` VGPRs), `MUL_MAT 2877/2877` PASS, `100%` bit-exact SHAs & KLD, but within noise on live DSpark (`2.820` vs `2.828 s` across `1,120` drafts; LLVM already CSE'd loads). Reverted cleanly.
- **Candidate `16b-1` (`inkling2.cu` `loop_ctrl_fused_f32` `n_blk = rank = 64` + `__builtin_amdgcn_s_sleep(2)`) — REJECTED (NEUTRAL):** `0 B` spill (`75` VGPRs), `100%` bit-exact SHAs & KLD, neutral across depths (`d8k 122.51` vs `122.39`, `d48k 86.15` vs `85.95`, `warm 81.28` vs `81.46`). Reverted cleanly.
- **Candidate `16c-1` (`fattn-mma-f16.cuh` `<128,128,15>` `nthreads=128, nbatch_fa=64`) — REJECTED AT GATE 4A:** `0 B` spill (`203–239` VGPRs), `FLASH_ATTN_EXT 4485/4485` PASS, `4/4` bit-exact `diverse_fixed_decode` SHAs, `0.00000000` prefill KLD, and genuine non-speculative `llama-bench pp5` speedup (`+0.75%` `d8K`, `+2.02%` `d32K`, **`+2.92%` `d65K`**). However, changing softmax block size `nbatch_fa 32 -> 64` shifted FP32 reduction rounding on long greedy sequences, causing a `-11.0%` greedy trajectory shift on `d8k` and failing Gate 4A `admin_4_contract_extraction` (`11/12 < 12/12`). Reverted cleanly under Guardrail #4.

## Artifact Inventory in `v16_release/`

- `patches/0001-dspark-greedy-fast-path.patch` — Standalone `PR-14` candidate (`c8a71e247`)
- `patches/v16_from_upstream_ebbaef190.patch` — Full V16 stack diff over `origin/master` (`ebbaef190..c8a71e247`)
- `v16_spec_sweep_summary.json` — Track 1 speculative sweep (`D4..D7`, CLI constraints, verdict)
- `v16_rocprof_summary.json` — Live Target+DSpark `rocprofv3` comparison (`V15 1f49a4e6e` vs `V16 c8a71e247`)
- `V16_SOURCE_AND_BUILD_PROVENANCE.md` — This provenance file
