# V13 Roadmap & Execution Handoff Package — Upstream PRs, Modern-Master V13 Rebase + Parser Hardening, `rocprofv3` Kernel Push, & Containerized Coding-Agent Eval (2026-12-07)

**Starting Baseline (Verified Local `main` `bfe74c2`, 2 commits ahead of `origin/main`):**
- **Promoted Daily Runtime:** Immutable **V12 (`v12_kvfwht_copyelide_concatrms_gfx1201`, commit `25cbf7eff`, build `12878`, `96K/b2048/ub1024/D4`, `K=q8_0/V=q4_0`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, `16,304 MiB` VRAM, ROCm `10.3.0a20261126`).
- **Completed V12 Evaluation & Qualification (`16,263+` completions, `0` thermal pauses, `0` OOMs):**
  - Single-turn capability, forced think-close A/B, & Stage A budget validation: [`docs/V12-EVAL-REPORT-2026-12-06.md`](V12-EVAL-REPORT-2026-12-06.md).
  - Multi-turn agentic qualification (`1,200` `BFCL v3 Multi-Turn` sessions + `3/3` isolated live Hermes + `baki-inkling-budget` smoke): [`docs/V12-MULTITURN-AGENTIC-REPORT-2026-12-07.md`](V12-MULTITURN-AGENTIC-REPORT-2026-12-07.md).
  - Stage C upstream PR staging (`8` atomic branches on `origin/master` `ebbaef190`, `0 B` spill, `27,484/27,484` `test-backend-ops` PASS): [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md).
  - Legacy frozen-V3 Campaign 9 STOP, Campaign 10, & Cycle 408 formally closed/superseded (original records preserved untouched): [`docs/CAMPAIGN9-10-CLOSEOUT-2026-12-07.md`](CAMPAIGN9-10-CLOSEOUT-2026-12-07.md).
- **Build Host (`neon-bonsai-lab`):** `ssh inkling-lab` (`6` vCPUs, `7.7 GiB` RAM, `0` swap — cap all builds to `-j3` max), isolated upstream staging clone at `~/workspace/upstream-pr-staging/llama.cpp` + shared build dir `~/workspace/upstream-pr-staging/build-gfx1201`.
- **BAKI Operational State:** `port_8091=CLOSED`, live Hermes `port_9119=OPEN` (untouched), `hermes-inference-model.service` inactive (untouched), `card1` idle at `57.14 MiB` VRAM.

---

## Hard Operational Guardrails (All Stages D–G)

1. **Single GPU job at a time on BAKI.** Manage port `8091` strictly via `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` wrapped in `trap "$EVAL/eval_server.sh stop" EXIT`. Run all CLI `llama-bench` / `test-backend-ops` / `rocprofv3` passes only with `port_8091=CLOSED` and idle VRAM `< 300 MiB`.
2. **Never touch immutable releases or live Hermes `:9119`.** Immutable V2–V12 releases (`candidates/cand14_v12_*`, `releases/v12_*`, frozen V3 `6117d0628`), live Hermes `:9119`, and inactive `hermes-inference-model.service` stay read-only/untouched until a new V13 candidate passes every promotion gate and provides `scripts/rollback_daily_to_v12.sh`.
3. **Thermal, VRAM, & Build-Host Safety:** Keep `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on all GPU runs; enforce `min_vram_free_mib >= 1,900 MiB` (`daily96k`) and `>= 1,000 MiB` (`long128k`), post-run recovery to `~57.14 MiB`, and `-j3` max on `neon-bonsai-lab`.
4. **External Push / PR Gate:** Pushing local commits to `BAKI-inkling2-mini-repo` `origin/main` is safe once verified, **but confirm GitHub fork/auth and explicit user sign-off before opening public PRs on `ggml-org/llama.cpp`**.
5. **Repo Hygiene:** Commit docs, sanitized summaries, patch files, and harness/plugin source only — zero raw JSONL dumps, binaries, `.tar.gz` bundles, GGUF weights, or credentials.

---

## Optimal Execution Order (`Stage D -> Stage E -> Stage F -> Stage G`)

| Stage | Track | Est. Time | Why This Exact Order |
|---|---|---:|---|
| **Stage D** | Push local repo, prep **`PR-4c`** (V3 WMMA `fattn_bias_indexed` + V10 `10c2` SWA native QKV FA on `origin/master`), & open Wave 1 upstream PRs (`PR-1`, `PR-2`, `PR-4a`, `PR-5a`) | `~2–4 h` | `PR-4c` closes the exact remaining `pp1024`/`tg128` gap between Stage C `PR-6` (`2,316` / `71.05`) and V12 (`2,873` / `74.52`) — and is a direct prerequisite for Stage E's modern-master `V13-base` |
| **Stage E** | Build **`V13-base`** (modern `origin/master` + all 9 upstream PR branches) + **harden Inkling tool-call JSON parser** (eliminate `HTTP 500` on truncated tool args) + full V12 parity gate | `~2–3 h` | Establishes a zero-rebase-debt, parser-hardened modern-master baseline *before* profiling so all Stage F kernels apply directly on `master` (upstreamable as `PR-7+`) |
| **Stage F** | **V13 `rocprofv3` Kernel Optimization Push** on RX 9070 (`gfx1201`) -> promote immutable **`v13_*_gfx1201`** (with `rollback_daily_to_v12.sh`) | `~4–8 h` | Profiles the clean `V13-base` runtime to target true post-V12 bottlenecks (long-context `d=64K/90K` KV FA bandwidth, DSpark draft-step host gap, remaining un-fused Inkling 2/MoE ops) and promotes V13 before running the long coding-agent benchmark |
| **Stage G** | **Hermes Tool-Abstention Prompt A/B** + **Real-World Containerized Coding-Agent Benchmark** (`SWE-bench Verified` 50–100 task subset / sandbox repo-edit + `pytest` driven through Hermes + `baki-inkling-budget` on promoted V13) | `~4–8 h` | Benchmarks the final promoted, parser-hardened V13 runtime on realistic end-to-end software engineering instead of synthetic API state tests |

---

## Stage D — Upstream PR Submission & `PR-4c` (WMMA Indexed-Bias FA + SWA Native QKV FA)

### Objective
1. Back up local `BAKI-inkling2-mini-repo` commits (`292b54c`, `bfe74c2`, and this handoff) to `origin/main`.
2. Close the remaining upstream FlashAttention gap by building **`PR-4c` (`pr4c-rdna4-wmma-indexed-bias-swa-qkv-fa`)** on `neon-bonsai-lab` (`origin/master` `ebbaef190` + `PR-4a` base):
   - Port V3's RDNA 4 WMMA `fattn_bias_indexed` support (`fattn-mma-f16.cuh` + `fattn.cu`) and V10's `v10_phase10c2_swa_native_qkv_fa.patch` (SWA native `Q8_0/Q4_0` & `Q8_0/Q8_0` WMMA FA decode) cleanly onto upstream's `ggml_flash_attn_ext_bias_is_indexed` API.
   - Verify `#if defined(GGML_USE_HIP)` + `amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc)` guards, `0 B` spill in `gfx1201` ELF notes, `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT` (`4485/4485` PASS), and canonical `llama-bench` (`d=0, 8192, 65536`) on BAKI.
   - Update [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md) with `PR-4c` commit SHA, ELF VGPR/spill table, and before/after `llama-bench` numbers.
3. **Upstream Wave 1 Submission (with explicit user sign-off):**
   - Push the 4 standalone zero-dependency branches (`pr1-prefill-vec4`, `pr2-rdna4-mmvq-mmq-fastiq`, `pr4a-rdna4-native-qkv-fa`, `pr5a-q8-cache-rmsnorm-mul`) to the user's `llama.cpp` GitHub fork and open clean PRs against `ggml-org/llama.cpp` using the ready-to-use bodies & benchmark tables in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md).
   - Queue Wave 2 (`PR-3` on `PR-2`, `PR-4b` on `PR-1`, `PR-4c` on `PR-4a`, `PR-5b` on `PR-5a`, `PR-6` on `PR-5b`) as Wave 1 reviews/merges land.

### Stage D Exit Criteria
- `BAKI-inkling2-mini-repo` `origin/main` synced cleanly.
- `PR-4c` built, ELF-verified (`0 B` spill), `FLASH_ATTN_EXT` `100%` PASS, and `llama-bench` verified on BAKI (confirming `PR-4c` recovers the `~+20–24%` `pp1024` & `~+4–5%` `tg128` delta on `ebbaef190`).
- Wave 1 PR URLs recorded in [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md) (or staged ready if GitHub auth/sign-off is deferred).

---

## Stage E — `V13-base` Modern-Master Rebase + Inkling Tool-Call Parser Hardening

### Objective
Eliminate fork drift from V12's older `llama.cpp` base by assembling a clean **`v13-base-rebased`** branch on modern `origin/master` (`ebbaef190` or current `HEAD`) that unifies all 9 upstream-verified patches (`PR-1`, `PR-2`, `PR-3`, `PR-4a`, `PR-4b`, `PR-4c`, `PR-5a`, `PR-5b` with V12 12d barrier fix, `PR-6`) AND hardens the `llama-server` Inkling tool-call JSON parser against truncated/malformed arguments.

### Concrete Execution Plan
1. **Unify the 9 PR Branches (`v13-base-rebased`) on `neon-bonsai-lab` (`-j3` max):**
   - Create branch `v13-base-rebased` from `origin/master` (`ebbaef190` or freshly fetched `master`), cherry-picking/merging `PR-1 -> PR-2 -> PR-3 -> PR-4a -> PR-4b -> PR-4c -> PR-5a -> PR-5b -> PR-6` cleanly.
   - Build full server + bench + test targets (`llama-server`, `llama-bench`, `llama-perplexity`, `test-backend-ops`, `test-chat-parser`) with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_QUANTS=all -DCMAKE_BUILD_TYPE=Release`.
2. **Audit & Harden Inkling Tool-Call JSON Parser (`HTTP 500` Fix):**
   - Reproduce the Stage B1 `multi_turn_miss_func_80` failure (`Failed to parse tool call arguments as JSON: [json.exception.parse_error.101] ... unexpected end of input`) against `common/parsers/inkling.cpp` / `common/chat-parser.cpp` / `tools/server/server-task.cpp`.
   - Fix graceful fallback behavior (matching upstream `llama-server` non-500 fallback or partial-JSON content preservation when a tool-call payload is truncated/malformed) and add a targeted unit test in `tests/test-chat-parser.cpp`.
   - Keep this fix as a clean, atomic commit (also upstreamable as a bugfix PR to `ggml-org/llama.cpp`!).
3. **V13-Base Parity & Regression Gate vs. Immutable V12 (`25cbf7eff`) on BAKI:**
   - Verify `0 B` spill across all custom `gfx1201` kernels in `libggml-hip.so`.
   - Run full `test-backend-ops test -b ROCm0` on all touched ops (`100%` PASS) + `test-chat-parser` (`100%` PASS).
   - Run canonical `llama-bench` (`d=0, 8192, 32768, 65536`, `q8_0/q4_0` and `f16/f16`) and [`scripts/v10_bench_harness.py`](../scripts/v10_bench_harness.py) (`d8k`, `d48k`, `d90k`, `warm_agent_16k`, `diverse_fixed_decode`, CPU `mean_kl` ground truth) comparing `V13-base` directly against immutable V12 (`25cbf7eff`).
   - Confirm `V13-base` matches or exceeds V12 throughput (`pp1024 >= 2,870 tok/s`, `tg128 d=0 >= 74.5 tok/s`, `tg128 d=65536 >= 59.7 tok/s`), preserves `mean_kl <= 0.0045` / bit-exact greedy parity, and holds `>= 1,920 MiB` free VRAM on `daily96k` with `0` regressions on `reasoning_budget_tokens` + DSpark `n_max=4`.

### Stage E Exit Criteria
- `V13-base` passes 100% op/parser tests, matches/beats immutable V12 across all depths, reproduces `0` `HTTP 500` on malformed tool-call JSON test cases, and maintains `0 B` spill.

---

## Stage F — V13 `rocprofv3` Kernel Optimization Push & Promotion (`v13_*_gfx1201`)

### Objective
Push RX 9070 (`gfx1201`) Inkling 2 Mini throughput & energy efficiency beyond V12 by profiling the clean `V13-base` runtime with `rocprofv3` and landing strictly verified, `0 B`-spill, bit-exact/KL-verified kernel optimizations (each kept as a clean atomic commit ready for upstream `PR-7+`).

### Concrete Execution Plan
1. **Fresh `rocprofv3` Profiling Baseline on `V13-base` (BAKI idle, `port_8091=CLOSED`):**
   - Capture kernel & CP host-gap traces across four canonical workloads:
     1. `pp5 @ d=8192` (`q8_0/q4_0`, DSpark verification regime)
     2. `pp5 @ d=65536` (`q8_0/q4_0`, long-context verification regime)
     3. `tg1 @ d=65536` (`q8_0/q4_0`, long-context decode regime — `59.74 tok/s` baseline)
     4. `pp1024 @ d=0` (`q8_0/q4_0`, prefill regime — `2,872.9 tok/s` baseline)
   - Extract top-20 GPU kernels by cumulative time, dispatch count/step, and host CP gap (`ms` between dispatches).
2. **Data-Driven Single-Variable Candidate Optimizations (Profile First, Implement Only Top Hotspots):**
   - **Candidate 13a — Long-Context `Q8_0/Q4_0` FlashAttention Split-K / Tile Occupancy (`d=32K–96K`):** Inspect whether `d=65536` decode (`59.74 tok/s`, `-20%` vs `d=0`) is limited by KV dequant ALU, split-K workgroup count on RX 9070's 56 CUs, or `fattn_combine` reduction overhead; tune split-K heuristics / vectorized `q4_0` V-load on `gfx1201` (`0 B` spill).
   - **Candidate 13b — Remaining Dispatch Fusion / CP Host-Gap Cuts (Target + Draft Graph):** Target the top remaining un-fused small ops in `V13-base`'s decode & `pp5` traces (e.g., remaining norm/scale/copy/RoPE/head-view or DSpark draft-model `Q8_0` small-dispatch sequences) — only keep changes that measurably cut `pp5` / `tg` wall time without exceeding `0 B` spill.
   - **Candidate 13c — Prefill `pp1024` Top-Hotspot Kernel Tuning (`gfx1201`):** Target the #1 non-GEMM or MoE GEMM kernel in `pp1024` (e.g., `mmq` tile/LDS scheduling for `IQ3_S` / `IQ2_S` or remaining prefill elementwise/scatter overhead).
   - *Discipline:* Strict single-variable A/B per candidate; revert immediately any change that regresses another regime, adds register spill (`> 0 B`), or degrades `mean_kl` / top-1 parity.
3. **Full V13 Promotion Gate (Same Bar as V12 Promotion):**
   - Build immutable candidate `candidates/cand15_v13_*_gfx1201` + SHA-256 manifest `releases/v13_*_gfx1201/candidate_bin_SHA256SUMS`.
   - Pass all promotion checks vs. immutable V12 (`25cbf7eff`):
     - `v10_bench_harness.py` (`d8k`, `d48k`, `d90k`, `warm_agent_16k`, `diverse_fixed_decode`, CPU `mean_kl`) — strict win on decode/prefill/energy with bit-exact or `< 1e-4` KLD delta.
     - Legacy `96K` Daily + `64K` Desktop `f16/f16` smoke + `12/12` coding+admin + `3/3` `87.5K` needles + `3/3` cancellations + `10/10` soak cycles (`190/190` tools, `0` VRAM leak) + `6/6` `120K` needles (`>= 1,000 MiB` free VRAM on `128K`, `>= 1,900 MiB` on `96K`).
     - Stage B2 isolated Hermes + `baki-inkling-budget` live smoke (`3/3` PASS).
   - Wire `v13_profile_*.env` (retaining `--reasoning-budget 4096`), create `scripts/rollback_daily_to_v12.sh`, update symlink `daily_hermes_default.env` and `~/.local/share/hermes-inference-ui/run-model` (saving `run-model.v12.bak`), keeping immutable V2–V12 untouched.
   - Write [`docs/V13-PROMOTION-<date>.md`](.) + `v13_release/` provenance & patches, and update [`README.md`](../README.md) and [`docs/UPSTREAM-PR-PREP-V6-V12.md`](UPSTREAM-PR-PREP-V6-V12.md) (for `PR-7+`).

### Stage F Exit Criteria
- Promoted immutable V13 verified faster/cleaner than V12 with `0 B` spill, `100%` op tests, full soak/needle/cancellation pass, instant V12 rollback tested, and BAKI recovered to `57.14 MiB` idle.

---

## Stage G — Hermes Tool-Abstention A/B & Real-World Containerized Coding-Agent Eval (`SWE-bench Verified` Subset)

### Objective
Measure promoted **V13** (with `baki-inkling-budget` and hardened tool-call JSON parsing) on realistic, multi-file software-engineering workflows rather than synthetic API state machines, and validate whether a minimal prompt adjustment solves the BFCL `miss_func`/`miss_param` abstention gap without degrading proactive coding performance.

### Concrete Execution Plan
1. **G1 — Quick Tool-Abstention Prompt A/B (`~30–45 min`, `eval32k_2slot`, `concurrency=2`):**
   - Run a 50-session stratified slice (`50` `miss_func`, `50` `miss_param`, `50` `base`) at `effort="minimal"`, `temp=0.6`, `budget=2048` with a concise 2-line system instruction (*"If a required tool or required parameter is missing from the provided tools/context, ask the user directly without invoking unrelated exploratory tools."*).
   - Decision rule: Adopt into Hermes' optional system prompt *only* if `miss_func` & `miss_param` jump substantially (`>= +25 pp`) while `base` stays flat (`>= -2 pp`) and isolated coding-smoke (`S1`/`S3`) remains `100%` PASS.
2. **G2 — Real-World Containerized Coding-Agent Benchmark (`SWE-bench Verified` 50–100 Task Stratified Subset):**
   - **Environment:** Use isolated Docker containers (or isolated local git worktree sandboxes if Docker is unavailable — check `docker info` first in preflight; zero access to live host repos or `:9119`), exposing minimal realistic coding tools (`read_file`, `search_code`, `edit_file`, `run_shell` with strict command timeout & output truncation) driven through Hermes' real `baki-inkling-budget` middleware against V13 `daily96k` on port `8091`.
   - **Two-Tier Evaluation Design (Directly Tests BAKI's Escalation Policy):**
     - **Pass 1 (`minimal 0.1`, `temp=0.6`, `budget=2048`, max `25–30` steps/issue):** Measure end-to-end resolved rate (`FAIL_TO_PASS` + `PASS_TO_PASS` official test harness), mean turns, prefix-cache hit ratio (`cache_n`), DSpark acceptance, `tok/s`, GPU Joules/issue, and `min_vram_free_mib`.
     - **Pass 2 (Targeted `high 0.9` Escalation on Unresolved Issues, `budget=2048` tool / `4096` planning):** Measure incremental `+pp` recovery vs. extra GPU Joules/issue to quantify the exact ROI of `/reasoning high` on real software engineering.
   - **Comparison:** Place V13 `IQ3_S` (`3.50 bpw`, `16 GiB` RX 9070) alongside published `thinkingmachines/Inkling-2-Mini` (`79.2%` `SWE-bench Verified` at `xhigh` NVFP4/MXFP8) and `PrismML Bonsai 2.5 27B` (`75.6%`) with exact budget/effort/hardware caveats.
3. **Stage G Deliverable & Exit Criteria:**
   - Write sanitized report `docs/V13-CODING-AGENT-EVAL-REPORT-<date>.md` and update [`README.md`](../README.md).
   - Verify `0` dangling containers/sandboxes, `port_8091=CLOSED`, `port_9119=OPEN`, `card1` idle at `~57.14 MiB`.

---

## Quick-Start Checklist for Next Session

```bash
REPO=/home/asens/.gemini/antigravity/scratch/BAKI-inkling2-mini-repo
EVAL=/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval

# 1. Verify BAKI idle, Hermes plugin, Docker availability, & neon-bonsai-lab reachability
"$EVAL/eval_server.sh" status
/home/asens/.local/bin/hermes plugins list
docker info >/dev/null 2>&1 && echo "DOCKER=OK" || echo "DOCKER=UNAVAILABLE"
ssh inkling-lab 'cd ~/workspace/upstream-pr-staging/llama.cpp && git branch -v && df -h ~'

# 2. Push synced BAKI-inkling2-mini-repo commits to origin/main (Stage D step 1)
git -C "$REPO" status && git -C "$REPO" log -n 4 --oneline
# git -C "$REPO" push origin main

# 3. Execute strictly in order:
#    Stage D (PR-4c + Wave 1 upstream PRs on ggml-org/llama.cpp)
# -> Stage E (V13-base modern-master rebase + Inkling tool-parser HTTP 500 fix + V12 parity)
# -> Stage F (V13 rocprofv3 kernel push + full promotion gate + rollback_daily_to_v12.sh)
# -> Stage G (Tool-abstention A/B + containerized SWE-bench Verified coding-agent eval)
```
