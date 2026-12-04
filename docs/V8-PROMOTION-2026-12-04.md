# V8 Promotion Report (`v8_native_qkv_fa_gfx1201`) — 2026-12-04

**Status:** Promoted Daily Hermes Reference on BAKI (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, ROCm `10.3.0a20261126`).  
**Commit:** `3af2dd7afdc9bd5be4909e54a30a0ea638b967f3` (Tree: `f89aa94c84fc770e7d190dabf01c0a5924c865b6`), built in `neon-bonsai-lab` (`-j3`) directly on top of immutable V7 (`cedc509c56a1e6efe8440f1c66efef5c8fa61525`).  
**Preserved Frozen Releases:** V1, V2 (`ec3dac264`), V3 (`6117d0628`), V4 (`4cb56b200`), V5 (`ce524843e`), V6 (`c8989a86c`), and V7 (`cedc509c5`) remain untouched on disk with instant rollback scripts (`rollback_daily_to_v7.sh`, `rollback_daily_to_v6.sh`, `rollback_daily_to_v5.sh`, `rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`).

---

## 1. What Changed from V7 → V8

### Phase 8C — Native On-the-Fly `Q8_0`/`Q4_0` & `Q8_0`/`Q8_0` RDNA 4 WMMA FlashAttention Decode (Commit `3af2dd7af`)

- **Files (`11` files, `+309 / -4` lines):**
  - `ggml/src/ggml-cuda/fattn-common.cuh`
  - `ggml/src/ggml-cuda/fattn-mma-f16.cuh`
  - `ggml/src/ggml-cuda/fattn.cu`
  - `ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-q8_0-{q4_0,q8_0}-d128-ncols2_{1,2,4,8}.cu` (8 template-instance files, auto-globbed by `ggml/cmake/common.cmake`)
  - Zero edits to `src/models/inkling2.cpp` or `ggml/src/ggml-cuda/common.cuh`. Runtime escape hatch: `GGML_CUDA_FA_NATIVE_QKV_DISABLE=1`.
- **Root Bottleneck Solved:** On V7 at long context (`-p 5 -n 0 -d 65536`), `rocprofv3` showed global quantized-KV FlashAttention spent `10.321 ms/pass`: `4.662 ms/pass` (`14.5%` of total decode time) in separate `dequantize_block_q8_0` (`2.363 ms`) + `dequantize_block_q4_0` (`2.299 ms`) passes materializing full FP16 K/V scratch buffers in HBM, plus `5.659 ms/pass` reading back those FP16 K/V buffers in `flash_attn_ext_f16`.
- **Implementation:**
  - Specialized `flash_attn_load_tile_impl` in `fattn-common.cuh` to load quantized KV directly from HBM into LDS `half2` tiles on the fly:
    - `block_q8_0 -> half2`: 16 threads/row, 2-byte aligned `char2`, exact `__hmul2(make_half2(q2.x, q2.y), d2)` matching `convert.cu:85`.
    - `block_q4_0 -> half2`: 8 threads/row, 2-byte aligned `uchar2`, exact `ggml_cuda_cast<half>(d * nib + dm)` matching `convert.cu:116-117`.
  - Updated `fattn-mma-f16.cuh` with block-scaled KV pointer addressing (`K_h2`, `V_h2`), `need_f16_K = (type_K == GGML_TYPE_F16)`, `need_f16_V = (type_V == GGML_TYPE_F16)`, and full Inkling 2 `indexed_bias` + V7 `query_sinks` compatibility.
  - Scoped default dispatch (`ggml_cuda_fattn_mma_use_native_qkv`) to RDNA 4 (`gfx1201`), `D=128`, `Q->ne[1] <= 8` (decode & speculative verify), and `(Q8_0, Q4_0)` or `(Q8_0, Q8_0)`. Scoping to `M <= 8` keeps prefill (`M=1024`) on the dequant-once-and-reuse F16 path (avoiding 16× redundant dequant across Q tiles and keeping `ggml_gallocr` offsets 100% bit-exact with V7).
- **ELF & `rocprofv3` Proof (`-p 5 -n 0 -d 65536`):**
  - ELF check (`q8_0-q4_0 d128 ncols2=4`): `0 B` spill for `ncols1=4` and `indexed_bias=false`; `8 B` spill for `ncols1=8, indexed_bias=true`.
  - `dequantize_block_q8_0`: `2.363 ms -> 0.000 ms`; `dequantize_block_q4_0`: `2.299 ms -> 0.000 ms` across all 8 global layers.
  - `flash_attn_ext_f16<128,128,8,4,Q8_0,Q4_0>` total pass time: **`10.321 ms -> 3.869 ms` (2.67× faster, `-62.5%`)**.
  - `llama-bench pp5 @ d65536`: `121.39 -> 144.80 tok/s` (**`+19.29%`**); `pp5 @ d8192`: `157.90 -> 161.60 tok/s` (**`+2.34%`**).

---

## 2. Counterbalanced `ABBA` Results (V8 vs Immutable V7)

### A. Primary 96K Daily Hermes (`--suite full`, verified `build 12859 (cedc509c5)` vs `build 12860 (3af2dd7af)`, `K=q8_0, V=q4_0`)

| Metric | Frozen V3 (`b512/ub256`) | Immutable V6 (`q8_0/q4_0`) | Immutable V7 (`q8_0/q4_0`) | Promoted V8 Daily (`q8_0/q4_0`) | V8 vs V7 | V8 vs V3 |
|---|---:|---:|---:|---:|---:|---:|
| **Hermes 20-turn wall** | `30.69 s` | `22.465 s` | `22.001 s` | **`21.808 s`** *(live smoke: `21.724 s`)* | **-0.88%** | **-28.9%** |
| **Hermes ms/tok** | — | `20.135 ms` | `19.715 ms` | **`19.540 ms`** | **-0.89%** | — |
| **Hermes TTFT sum** | — | `15,008.6 ms` | `14,581.9 ms` | **`14,563.9 ms`** | **-0.12%** | — |
| **Hermes decode sum** | — | `7,454.4 ms` | `7,416.2 ms` | **`7,241.3 ms`** | **-2.36%** | — |
| **Hermes GPU energy** | `5,767 J` | `4,226.4 J` | `4,125.3 J` | **`4,078.4 J`** *(live smoke: `4,065.8 J`)* | **-1.14%** | **-29.3%** |
| **Cold 8K prefill** | `1,335 tok/s` | `2,055.7 tok/s` | `2,142.4 tok/s` | **`2,138.5 tok/s`** | `-0.18%` | **+60.2%** |
| **Cold 16K prefill** | `1,325 tok/s` | `1,989.5 tok/s` | `2,068.8 tok/s` | **`2,062.0 tok/s`** | `-0.32%` | **+55.6%** |
| **Warm append +512** | `673 ms` | `460.6 ms` | `453.1 ms` | **`452.0 ms`** | **-0.26%** | **-32.8%** |
| **Short decode 256** | — | `65.27 tok/s` | `65.52 tok/s` | **`65.39 tok/s`** | `-0.21%` | — |
| **Near-full 95K prefill** | `1,027 tok/s` | `1,259.7 tok/s` | `1,289.5 tok/s` | **`1,289.8 tok/s`** | `+0.03%` | **+25.6%** |
| **Near-full 95K decode** | — | `53.49 tok/s` | `53.625 tok/s` | **`66.645 tok/s`** | **+24.28%** | — |
| **Tokens / Tools / Draft len** | — | `1116` / `19/19` / `4.25` | `1116` / `19/19` / `4.25` | **`1116` / `19/19` / `4.25`** | **Bit-exact** | — |
| **Min free VRAM** | `~1,890 MiB` | `1,963.7 MiB` | `1,962.4 MiB` | **`1,962.0 MiB`** | `-0.4 MiB` | `>= 1,000 MiB` OK |
| **Attributable GTT delta** | `14.2 MiB` | `14.19 MiB` | `14.19 MiB` | **`14.19 MiB`** | `0.00 MiB` | `<= 128 MiB` OK |

*Arm-level consistency on 96K Hermes wall:* V7 `A1 = 21.951 s`, `A2 = 22.051 s` vs V8 `B1 = 21.797 s`, `B2 = 21.819 s` (identical `nf96k output_sha256 = e3b0c44298fc1c14` across all 4 arms).

### B. Desktop 64K Profile (`--suite fast`, verified `cedc509c5` vs `3af2dd7af`, `f16/f16` KV)

- **Hermes 20-turn wall:** `21.830 -> 21.833 s` (`-0.01%`, bit-exact `1130` tokens / `4.285` draft_len; F16 KV bypasses native QKV path cleanly)
- **Hermes GPU energy:** `4,050.7 -> 4,029.0 J` (**`-0.53%`**)
- **Cold 8K / 16K prefill:** `+0.12%` / `+0.17%`
- **Min free VRAM:** **`1,559.5 MiB`** (`>= 1,000 MiB` gate), `GTT delta = 14.19 MiB`

---

## 3. Correctness, Quality, Long-Context, & Soak Verification

- **`test-backend-ops` (`ROCm0`):** 100% PASS across all 9 touched ops: `CONCAT` (`253/253`), `CPY`, `ADD`, `SUB`, `MUL`, `DIV`, `FLASH_ATTN_EXT` (`4425/4425`), `MUL_MAT` (`2815/2815`), `MUL_MAT_ID` (`1097/1097`).
- **12-Task Executable Coding & Admin Suite:** **12/12 (100%: 6/6 coding, 6/6 admin)**, bit-exact draft acceptance (`5,981 / 9,638 = 0.62056`, `mean_len = 4.009`), `total_wall_sec` `95.321 -> 95.283 s`, `1,945.82 MiB` min free VRAM, peak junction `82 °C`.
- **87.5K Multi-Depth Needles (96K Daily):** **3/3 exact hits** (10% `QUARTZ-4819` at `1,465.1 tok/s`, 50% `COBALT-7392` at `1,451.5 tok/s`, 90% `AMBER-6104` at `1,446.2 tok/s`).
- **Mid-Stream Cancellation Recovery:** **3/3 (`RECOVERED_1..3`)**.
- **10-Cycle Continuous Hermes Soak:** **190/190** tool calls valid, **10/10** mock tests & `TASK_COMPLETE`, bit-exact draft acceptance (`9,761 / 12,642 = 0.77211`, `mean_len = 4.569`), **soak median wall `22.731 s`** (**`-2.88%`** vs V7 `23.405 s`), **mean energy `4,236.9 J`** (**`-2.74%`** vs V7 `4,356.4 J`), **`1,951.02 MiB` min free VRAM (0 VRAM leak — cycles 6–10 flat at `14,352.58–14,352.98 MiB`)**, `14.19 MiB` GTT delta, peak junction `84 °C`.
- **120K Multi-Depth Needles (128K Profiles):** **6/6 exact hits** (`120,074` tokens, `49/49` + `4/4` GPU residency):
  - `v8_profile_128k_b2048_ub512_q8q8.env`: **3/3** at `1,231.7–1,235.2 tok/s` prefill, **`55.17–59.30 tok/s` decode (`+30.1%` vs V7 `42.4–45.7 tok/s`)**, **`1,034.41 MiB`** min free VRAM, `14.19 MiB` GTT delta, peak junction `85 °C`.
  - `v8_profile_128k_b2048_ub1024_q8q4.env`: **3/3** at `1,267.7–1,279.1 tok/s` prefill, **`59.70–63.76 tok/s` decode (`+29.4%` vs V7 `45.8–49.5 tok/s`)**, **`1,063.27 MiB`** min free VRAM, `14.18 MiB` GTT delta, peak junction `86 °C`.
- **Live Promoted Smoke Test (`daily_hermes_default.env` -> `v8_profile_96k_b2048_ub1024_default.env`):** `build 12860 (3af2dd7af)`, `49/49` + `4/4` GPU residency (`10,001.18 MiB` + `374.02 MiB`), **`21.724 s`**, **`4,065.78 J`**, bit-exact `1116` tokens, `19/19` tools, `TASK_COMPLETE=True`, `draft_mean_len = 4.308`, `1,962.8 MiB` free VRAM, `14.19 MiB` GTT delta. `RUN_MODEL_VERIFY_EXACT_OK` verified on `/home/asens/.local/share/hermes-inference-ui/run-model` (V7 backed up to `run-model.v7.bak`).

---

## 4. Phase 8A & 8B Findings (Audits & Ruled-Out / Archived Directions)

- **Phase 8A-1 (Upstream Delta Audit since `59b716523`, HEAD `d293b7dad`) — REJECTED:**
  - Cherry-picked `c59af87cb` (batched CUDA `concat`) + `df636cd87` (async-signal-safe signal handler); `test-backend-ops -o CONCAT` passed `253/253`.
  - Counterbalanced `ABBA --suite full` vs V7 regressed across every major metric: `hermes_wall_s` `21.911 -> 21.983 s` (`-0.33%`), `cold_8k_pp` `2,165.1 -> 2,148.4` (`-0.77%`), `cold_16k_pp` `2,086.4 -> 2,071.2` (`-0.73%`), `short_decode` `-0.38%`, `near_full_96k_pp` `-0.12%`.
  - **Root cause:** Inkling 2 `concat_cont` uses `ne3 == 1`, so the added outer `i3` loop and stride arithmetic degrade `gfx1201` occupancy/throughput. Rejected.
- **Phase 8A-2 (Multi-Plan `ggml_gallocr` Reservation Cache to Fix `sched_graph_realloc`) — ARCHIVED / NOT KEPT:**
  - **8A-2a (`notes/v8_8a2a_multiplan_gallocr.patch`):** Implemented a 4-slot LRU `(n_nodes, n_leafs)` plan cache in `ggml/{include/ggml-alloc.h,src/ggml-alloc.c,src/ggml-backend.cpp}`. Eliminated `191/192` reallocs (`0 / 0` on Hermes & `near_full_96k`), preserved `min_free_vram = 1,962.34 MiB`, and boosted `near_full_96k_pp` **`+9.05%`** (`1,294.3 -> 1,411.5 tok/s`). However, it broke bit-exactness (`toks` `1116 -> 1167`, `draft_len` `4.25 -> 4.226`, `nf96k_tg` `53.82 -> 45.23 tok/s` `-15.96%`, `hermes_wall_s` `-4.13%`).
  - **Root cause proven:** V7 only produces `toks = 1116` because `task 59` (`short_decode_256` `tg=1`) evicts the startup `(1024, 98304)` plan, causing Hermes to run under a runtime-reallocated plan where `ggml_cuda_check_fusion_memory_ranges` fuses `depth_mix` / `fattn_sinks` on a different subset of layers (`ggml_cuda_fusion_add_alloc_deps` lacks `add_alloc_dep` for `depth_mix` and `fattn_sinks`).
  - **8A-2b (`notes/v8_8a2b_multiplan_alloc_deps.patch`):** Added batch-size-independent `add_alloc_dep` for `depth_mix` and `fattn_sinks` in `fusion.cu`. Recovered all speedups (`0 / 0` reallocs, `short_decode` `+5.1%`, `nf96k_pp` `+9.6%`, `nf96k_tg` `+7.4%`, `hermes_ms_per_tok` `19.50 ms`), **but** cost `+114 MiB` VRAM (`min_free_vram = 1,848.3 MiB < 1,900 MiB` gate, risking `< 1,000 MiB` on 128K `ub512_q8q8`) and still shifted `toks` (`1116 -> 1179`). Both patches are archived cleanly in `notes/`.
- **Phase 8B-1 (5-Seed Harness + Deterministic Greedy Parity):**
  - Built `abba_multiseed.py` (5 seeds `42..46`, leaving `abba_runner.py` untouched) + 2-prompt deterministic `--temp 0 --seed 42 -n 128` greedy SHA-256 parity check via `llama-completion`.
- **Phase 8B-2 & 8B-3 (Phase 7D RDNA 4 WMMA MoE & Conditional `IQ4_NL` `ffn_down_exps`) — REJECTED / 8B-3 SKIPPED:**
  - Applied `notes/v7_experimental_phase7d_wmma_moe.patch` on V7 (`0 B` spill across all 5 types; `2815/2815 MUL_MAT` + `1097/1097 MUL_MAT_ID` PASS; 2/2 greedy SHA-256 parity PASS).
  - 5-seed counterbalanced `ABBA` (`seeds 42..46`, `--first-seed-full`): while `hermes_ms_per_tok` improved **`+1.66%` mean** (`19.109 -> 18.791 ms/tok`) and `short_decode_256` jumped **`+13.28%`** (`65.878 -> 74.624 tok/s`), WMMA accumulation order systematically generated `+2.56%` more tokens on 4/5 seeds, causing net regressions on 5-seed mean `hermes_wall_s` (`23.103 -> 23.315 s`, **`-0.92%` mean**, worse on 4/5 seeds), `hermes_energy_j` (`4,283.4 -> 4,368.2 J`, **`-1.98%` mean**, worse on 4/5 seeds), and `near_full_96k_tg` (`53.965 -> 49.545 tok/s`, **`-8.19%`**).
  - Failed the Phase 8B-2 keep gate; rejected and Phase 8B-3 skipped per dependency gate.
