# V12 Full Model Evaluation Plan & Handoff — Inkling 2 Mini on BAKI RX 9070 (2026-12-05)

**Model Under Test:** `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`, SHA-256 `8a351537...aa4cb`) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`n_max=4`, `K=q8_0 / V=q4_0`).  
**Runtime Under Test:** Promoted immutable **V12 (`v12_kvfwht_copyelide_concatrms_gfx1201`, commit `25cbf7eff86d7247110ded6dab23f74e9ab8ce87`, build `12878`)** on BAKI (`AMD Radeon RX 9070`, `gfx1201`, 16,304 MiB VRAM, ROCm `10.3.0a20261126`).  
**Benchmark Parity Alignment:** Matches the 8-phase URI / Bonsai 2.5 benchmark suite (`Phase 0 -> Phase 7`) with six verified BAKI / Inkling 2 Mini adaptations below.

---

## 1. Phase 0 Completion Record (Verified 2026-12-05)

All Phase 0 infrastructure is built, staged outside the immutable V12 release, and live-verified on BAKI:

| Component | Path / Verification | Status |
|---|---|---|
| **Isolated Python 3.12 `uv` Venv** | `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/.venv` (`CPython 3.12.16`, `uv 0.13.13`; `evalplus 0.3.1`, `datasets 5.2.0`, `httpx 0.29.0`, `openai 3.65.0`, `sympy`, `nltk`, `langdetect`, `immutabledict`, `numpy`, `scipy`, `tabulate`) | **READY** |
| **V12 `llama-perplexity` Binary** | `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/bin/llama-perplexity` (`build 12878, commit 25cbf7eff`, SHA-256 `9ebe654f...881ea9`) + `libllama-perplexity-impl.so` (`ead14ebf...67998`), linked against immutable V12 libs | **READY** |
| **Resumable Async Eval Client** | `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_client.py` (`1`/`2`-slot concurrency, atomic fsync JSONL resume, `reasoning_content`/`content`/`tool_calls` split, `timings` + per-request `draft_n`/`draft_n_accepted`, `card1` thermal guard with D3cold `EBUSY` handling) | **READY** |
| **Managed Server Wrapper** | `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/eval_server.sh` (`daily96k`, `eval32k_2slot`, `long128k` on port `8091`; never touches `:9119`) | **READY** |
| **Phase 0 Live Sanity Output** | `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/results/phase0_sanity/phase0_summary.json` | **PASS** |

### Key Empirical Findings from Phase 0 Sanity

1. **Inkling 2 Mini Reasoning-Effort Steering (Extracted Directly from GGUF `tokenizer.chat_template`):**
   - Inkling 2 Mini does **not** use a binary Qwen-style `enable_thinking` boolean. Its Jinja template defines a continuous/tiered `effort_map` injected as `Thinking effort level: <num>`:
     ```jinja
     {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
     ```
   - Per-request OpenAI `reasoning_effort` **works natively without restarting `llama-server`** (verified via prompt token counts: `52` tok for `0` vs `54` tok for `0.1/0.2/0.7/0.9`, zero spurious cache collision across effort levels) and scales reasoning depth monotonically on math (`n <= 200, 12 | n^2+3n+2`, all 6 runs answered `66` cleanly with `finish_reason="stop"`, zero greedy loops):
     - `none` (`0.0`, greedy): `1,415` reasoning chars, `728` tok (`110.1 tok/s`)
     - `minimal` (`0.1`, greedy — **BAKI daily Hermes default**): `1,617` reasoning chars, `884` tok (`109.4 tok/s`)
     - `low` (`0.2`, greedy): `1,584` reasoning chars, `797` tok (`104.6 tok/s`)
     - `medium` (`0.7`, greedy): `2,175` reasoning chars, `1,072` tok (`111.2 tok/s`)
     - `high` (`0.9`, greedy — **model default**): `2,625` reasoning chars, `1,259` tok (`111.9 tok/s`)
     - `high` (`0.9`, `temp=0.6`): `4,039` reasoning chars, `1,779` tok (`103.2 tok/s`)
   - Note: Even `"none"` (`0.0`) may emit short `<|content_thinking|>` on math, while `eval_client.py` cleanly separates `reasoning_content` from `content` so every benchmark grader scores **only `content`** (or `tool_calls`).

2. **Server Concurrency & VRAM Headroom (`card1` RX 9070, 16,304 MiB):**
   - **`daily96k` (`-c 98304 -np 1`):** `14,043 MiB` startup / `14,327 MiB` peak (`1,977 MiB` min free VRAM), **`108–116 tok/s`** single-stream with DSpark (`51.4%` math acceptance, `43.8%` tool acceptance), peak junction `68 °C`.
   - **`eval32k_2slot` (`-c 32768 -np 2`, `16K/slot`):** `12,383 MiB` startup / `12,645 MiB` peak (**`3,659 MiB` min free VRAM**), **`63.76 tok/s` per slot (~`127.5 tok/s` aggregate)**, peak junction `69 °C`.
   - **Resumption verified:** Re-running the 4-task 2-slot batch completed in `0.003 s` (`resumed_completed=4, newly_run=0`).

3. **Live `--jinja` OpenAI Tool Calling & Clean Idle Recovery:**
   - `bfcl_tool_call`: `finish_reason="tool_calls"`, exact `get_weather({"city":"Tokyo","unit":"celsius"})`, `81` reasoning chars, empty `content`.
   - `bfcl_irrelevance`: `finish_reason="stop"`, `tool_calls=null`, clean text response.
   - Clean stop verified on both profiles: `port_8091=CLOSED`, `port_9119=OPEN` (live Hermes untouched), `card1` VRAM idle at **`57.14 MiB`**.

---

## 2. Hard Operational Guardrails (All Phases 1–7)

- **Single GPU job at a time on BAKI.** Always manage port `8091` via `eval_server.sh start/stop`; never touch live Hermes `:9119`, inactive `hermes-inference-model.service`, or immutable V1–V12 releases (`candidates/cand14_v12_*` and `releases/v12_*` remain read-only).
- **Thermal guard:** `BakiGpuGuard(card_index=1, junction_pause_c=89.0, junction_resume_c=80.0, junction_abort_c=98.0, mem_pause_c=92.0)` active on every client batch.
- **Resumability:** Every phase writes one JSONL file per `(benchmark, mode)` under `/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval/results/phase<N>/` with atomic fsync per item and separate grading scripts so grading can be re-run offline without GPU time.
- **DSpark telemetry:** Keep DSpark (`Q8_0`, `n_max=4`) enabled across Phases 1–5 (lossless under greedy `temp=0.0`, `~2.5–3×` faster wall time) and log per-benchmark `dspark_acceptance_rate`, `mean_tg_tok_s`, `total_predicted_tokens`, and peak GPU temps/VRAM.
- **Dual-Mode Definition for Inkling 2 Mini:**
  - **Fast / Daily Mode (`minimal`, effort `0.1`):** Exact match to BAKI's promoted daily Hermes profile (`REASONING_EFFORT="minimal"`). *(Plus optional `none` (`0.0`) spot checks on IFEval / RULER where zero-overhead comparison is informative.)*
  - **Reasoning Mode (`high`, effort `0.9`):** Exact match to Inkling 2 Mini's native template default (`0.9`).
  - **Sampling:** Use greedy (`temperature=0.0`, `seed=42`) as the primary deterministic baseline for `minimal`, `BFCL`, `EvalPlus`, and `RULER` (Phase 0 confirmed `high` greedy did **not** loop on math). If any `high` reasoning subset shows truncation/loops (`finish_reason == "length"` rate `> 5%`), log it transparently and optionally record a `temp=0.6, top_p=0.95` sensitivity check.

---

## 3. Phased Benchmark Execution Plan (`Phase 1 -> Phase 7`)

### Phase 1 — Instruction Following & Math (`IFEval`, `GSM8K`, `MATH-500`)
- **Server profile:** `eval32k_2slot` (`-c 32768 -np 2`, `concurrency=2`).
- **Benchmarks & Modes:**
  1. **`IFEval`** (`google/IFEval`, `541` prompts):
     - Run in **`minimal` (`0.1`)** and **`high` (`0.9`)** (`max_tokens=2048` / `4096`, `temp=0.0`).
     - Grade `content` only with official Google IFEval instruction verifier (prompt-level strict/loose & instruction-level strict/loose).
  2. **`GSM8K`** (`openai/gsm8k` `main` test, `1,319` problems):
     - Run in **`minimal` (`0.1`)** and **`high` (`0.9`)** (`max_tokens=2048` / `4096`, `temp=0.0`).
     - Grade final numeric answer against gold `#### <num>` (normalized integer/decimal exact match).
  3. **`MATH-500`** (`HuggingFaceH4/MATH-500`, `500` problems across levels 1–5):
     - Run in **`minimal` (`0.1`)** and **`high` (`0.9`)** (`max_tokens=3072` / `6144`, `temp=0.0`).
     - Grade `\boxed{...}` extraction + `sympy` canonical equivalence (reporting overall + per-level 1–5 accuracy).
- **Estimated Wall Time:** `~35–60 min` total at `~125 tok/s` aggregate across 2 slots (resumable per task).

### Phase 2 — Code Generation (`HumanEval+` & `MBPP+` via Official EvalPlus)
- **Server profile:** `eval32k_2slot` (`-c 32768 -np 2`, `concurrency=2`).
- **Benchmarks & Modes:**
  1. **`HumanEval+`** (`164` problems): **`minimal` (`0.1`)** & **`high` (`0.9`)** (`max_tokens=2048` / `4096`, `temp=0.0`).
  2. **`MBPP+`** (`378` problems): **`minimal` (`0.1`)** & **`high` (`0.9`)** (`max_tokens=2048` / `4096`, `temp=0.0`).
- **Grading:** Extract Python code strictly from `content`, sanitize with `evalplus.sanitize`, and run official `evalplus.evaluate --dataset humaneval|mbpp --samples ...` to report both **Base pass@1** and **Plus pass@1**.
- **Estimated Wall Time:** `~15–25 min`.

### Phase 3 — Expert Reasoning & Broad Knowledge (`GPQA-Diamond` & `MMLU-Pro` Stratified 1,400)
- **Server profile:** `eval32k_2slot` (`-c 32768 -np 2`, `concurrency=2`).
- **Benchmarks & Modes:**
  1. **`GPQA-Diamond`** (`198` PhD-level science MCQ problems, deterministic 4-choice shuffle `seed=42`):
     - Run in **`minimal` (`0.1`)** (`max_tokens=3072`) and **`high` (`0.9`)** (`max_tokens=6144`, `temp=0.0`; record truncation rate).
     - Note: `Idavidrein/gpqa` is gated on HuggingFace—check HF auth/mirror first and log exact dataset provenance.
  2. **`MMLU-Pro` Stratified 1,400** (`TIGER-Lab/MMLU-Pro` test, stratified `100` questions × `14` categories = `1,400`, fixed `seed=42`, 10-way A–J MCQ):
     - Run in **`minimal` (`0.1`)** (`max_tokens=2048`) and **`high` (`0.9`)** (`max_tokens=4096`, `temp=0.0`).
     - Report macro + per-category (all 14 categories) accuracy and Wilson 95% confidence interval (`±~2.5%` on `n=1,400`).
- **Estimated Wall Time:** `~55–90 min`.

### Phase 4 — Function / Tool Calling (`BFCL v3` Non-Live AST + Irrelevance)
- **Server profile:** `eval32k_2slot` (`-c 32768 -np 2`, `concurrency=2`, live `--jinja` OpenAI `tools`).
- **Subsets:** Non-Live Python/generic AST categories (**Simple**, **Multiple**, **Parallel**, **Parallel-Multiple**) + **Irrelevance** detection (`gorilla-llm/Berkeley-Function-Calling-Leaderboard` v3 official JSONs).
- **Modes:** **`minimal` (`0.1`)** (exact daily Hermes tool-calling config) + **`high` (`0.9`)** comparison.
- **Grading:** Strict AST function-name, required-parameter, type, and value matching against BFCL ground truth on `tool_calls`; Irrelevance passes iff `tool_calls` is empty/null.
- **Estimated Wall Time:** `~15–25 min`.

### Phase 5 — Long-Context Recall & Reasoning (`RULER` `8K -> 88K` + Optional `120K`)
- **Server profile:** **`daily96k` (`-c 98304 -np 1`, `concurrency=1`)** — exact promoted daily configuration (`~1,942+ MiB` free VRAM).
- **Context Lengths & Modes:**
  - **URI / Bonsai 2.5 Parity Grid:**
    - **`minimal` (`0.1`):** `8K`, `16K`, `32K`, `48K`
    - **`high` (`0.9`):** `16K`, `48K`
  - **BAKI V12 Daily Long-Context Extension:**
    - **`minimal` (`0.1`):** `64K`, `88K` (inside `96K` daily window)
    - *(Optional)* `120K` spot check on `long128k` (`v12_profile_128k_b2048_ub1024_q8q4.env`, verifying `min_free_vram >= 1,000 MiB`).
- **Task Families (Canonical RULER, e.g. `25–50` samples per task × length = balanced coverage):**
  - `niah_single_1/2/3`, `niah_multikey_1/2/3`, `niah_multivalue`, `niah_multiquery`, `vt` (variable tracking), `cwe` / `fwe` (common/frequent words), `qa_1` / `qa_2`.
  - Log both accuracy and prefill `tok/s` + decode `tok/s` + DSpark acceptance + min free VRAM at every length!
- **Estimated Wall Time:** `~45–75 min`.

### Phase 6 — Canonical `llama-bench` & Full WikiText-2 Test `llama-perplexity`
- **Precondition:** Stop `eval_server.sh` (`port_8091=CLOSED`, `vram_used_mib ~57 MiB`) so V12 CLI tools own `card1` exclusively in one tight back-to-back window.
- **Runs (all using V12 `build 12878`, `25cbf7eff`, `ROCm0`, `gfx1201`):**
  1. **Canonical `llama-bench`** (`cand14_v12_.../bin/llama-bench`, `-fa 1 -b 2048 -ub 1024 -r 5`):
     - Base target (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`): `pp512`, `pp1024`, `pp2048`, `tg128`, plus depth sweep `d=0, 8192, 32768, 65536` for **both** daily KV (`-ctk q8_0 -ctv q4_0`) and reference KV (`-ctk f16 -ctv f16`).
     - Pair in final tables with V12's promoted DSpark (`n_max=4`) `llama-server` decode speeds (`92.25 tok/s` at 8K, `84.28` at 48K, `77.01` at 90K).
  2. **Full WikiText-2 Test `llama-perplexity`** (`inkling2-v12-eval/bin/llama-perplexity`, full `wikitext-2-raw/wiki.test.raw`):
     - `c=512` and `c=2048` with **daily KV (`-ctk q8_0 -ctv q4_0 -fa on`)** AND **reference KV (`-ctk f16 -ctv f16 -fa on`)** to report exact PPL ± stderr and exact KV-quantization PPL delta!
- **Post-Phase 6 BAKI Idle Verification:**
  - Verify `card1` VRAM returns to **`~57 MiB`**, `port_8091=CLOSED`, and live Hermes `:9119` remains active and untouched.
- **Estimated Wall Time:** `~10–15 min`.

### Phase 7 — Comparative Tables, Reasoning-Effort Pareto Analysis, & Repo Sync
- **Comparative Benchmark Tables (Web-Verified):**
  - Compare V12 Inkling 2 Mini (`minimal 0.1` & `high 0.9`) against URI / Bonsai 2.5 (`rc12`) and web-verified published open/closed peers in the sub-30B / local MoE / frontier-mini class (citing exact sources, quantization, and eval harness notes).
- **Reasoning-Effort Pareto Analysis:**
  - Accuracy vs. mean tokens/problem, wall latency, GPU Joules/problem, and per-benchmark DSpark draft acceptance rate (`minimal 0.1` vs `high 0.9`), identifying exactly which workloads justify `high` effort vs. keeping BAKI's `minimal` daily default.
- **Deliverable:**
  - Write sanitized report to `BAKI-inkling2-mini-repo/docs/V12-EVAL-REPORT-<date>.md` (zero raw logs, binaries, GGUFs, or credentials), update `README.md` with key V12 benchmark scores, and push to `origin/main`.

---

## 4. Quick-Start Commands for Next Session

```bash
EVAL=/home/asens/.gemini/antigravity/scratch/inkling2-v12-eval
PY="$EVAL/.venv/bin/python"

# Start 2-slot eval server for Phases 1-4 (32K total, 16K/slot, ~3.66 GiB free VRAM)
"$EVAL/eval_server.sh" start eval32k_2slot

# Switch to 1-slot promoted daily 96K server for Phase 5 (RULER 8K-88K)
"$EVAL/eval_server.sh" stop
"$EVAL/eval_server.sh" start daily96k

# Stop server before Phase 6 (llama-bench & llama-perplexity) and verify ~57 MiB idle
"$EVAL/eval_server.sh" stop
"$EVAL/eval_server.sh" status
```
