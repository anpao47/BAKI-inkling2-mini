# Formal Closeout & Supersession Record — Legacy Frozen-V3 Campaign 9 STOP, Campaign 10 & Cycle 408 (2026-12-07)

**Date:** 2026-12-07  
**Disposition:** **CLOSED — SUPERSEDED BY PROMOTED V12 (`25cbf7eff`, build `12878`)**  
**Scope:** Legacy frozen-V3 (`6117d0628`) formal campaign line only. No historical records, STOP markers, frozen V3 bundles/hashes, or Cycle 408 soak grades are deleted, overwritten, or retroactively regraded.

---

## 1. Summary of Decision

Following completion of the V4–V12 kernel promotion series and the full V12 evaluation & multi-turn agentic qualification campaign (`16,263+` completions across Phases 0–7, Forced Think-Close A/B, Stage A, Stage B, and Stage C), the operator has elected to **formally close and supersede** the legacy December 2 frozen-V3 Campaign 9 / Campaign 10 qualification line rather than execute two-host (`BAKI` + `GYLF`) re-entry on an obsolete V3 binary.

| Legacy Item | Historical Status (2026-12-02) | Final Disposition (2026-12-07) | Basis / Superseding Evidence |
|---|---|---|---|
| **Campaign 9 STOP** | Active STOP after malformed physical observer record on frozen V3 (`6117d0628`); GPU recovered cleanly, comparison & cancellation did not run ([`ASTRA-CONTINUATION.md`](ASTRA-CONTINUATION.md)). | **Closed (Superseded — Not Bypassed)** | Frozen-V3 formal campaign retired. Original STOP record preserved untouched as historical provenance; no re-entry into frozen-V3 Campaign 9/10 will occur. |
| **Campaign 10 (`High` vs. `Ultra` on frozen V3)** | Offline state model (`63` rejected transitions) & evidence accounting passed; isolated `GYLF` crash/contender proof & 3-stage physical smoke unrun ([`CAMPAIGN10-REENTRY-OFFLINE-2026-12-02.md`](CAMPAIGN10-REENTRY-OFFLINE-2026-12-02.md), [`CAMPAIGN10-RECOVERY-BOUNDARY-2026-12-02.md`](CAMPAIGN10-RECOVERY-BOUNDARY-2026-12-02.md)). | **Cancelled / Superseded by V12 Evaluation** | The operational question Campaign 10 was designed to answer (reasoning-effort policy for Hermes coding, admin, and tool workflows) has been answered directly on promoted **V12 (`25cbf7eff`)** across `15,063` capability/A-B/budget completions ([`V12-EVAL-REPORT-2026-12-06.md`](V12-EVAL-REPORT-2026-12-06.md)), `1,200` `BFCL v3 Multi-Turn` sessions, and `3/3` live Hermes + `baki-inkling-budget` middleware qualification ([`V12-MULTITURN-AGENTIC-REPORT-2026-12-07.md`](V12-MULTITURN-AGENTIC-REPORT-2026-12-07.md)). |
| **Cycle 408 (8-Hour Soak)** | `593/594` strict completion (`overall fail` due to synthetic grader literal `TASK_COMPLETE` check), `594/594` independent workflows; no production caller found in local audit ([`ASTRA-CONTINUATION.md`](ASTRA-CONTINUATION.md)). | **Archived with Frozen V3** | Historical grade remains `593/594` strict / `594/594` workflow (no retroactive regrade). Superseded for BAKI daily use by promoted V12 verification (`12/12` coding+admin, `3/3` cancellations, `10/10` soak cycles / `190/190` tools, `0` VRAM leak in [`V12-PROMOTION-2026-12-05.md`](V12-PROMOTION-2026-12-05.md), plus Stage B2 live Hermes smoke). |

---

## 2. How Promoted V12 Resolves the Original Campaign 9/10 Objectives

1. **Reasoning-Effort Policy (`minimal` vs. `high` / `xhigh`):**
   - `minimal (0.1)` + `temp=0.6, top_p=0.95` is strictly Pareto-optimal for interactive coding, admin, and multi-turn tool calling (`96.66%` GSM8K, `96.60%` MATH-500, `95.12%/90.85%` HumanEval+, `87.55%` BFCL v3 single-turn, `40.0%` BFCL multi-turn `base` / `35.5%` `long_context` up to `90.7K` tokens, beating `high` on both `miss_param` and `miss_func` at `2.0×–2.54×` lower GPU energy).
   - Elevated `high (0.9)` is paired automatically via Hermes middleware [`plugins/baki-inkling-budget/`](../plugins/baki-inkling-budget/) and server-side `--reasoning-budget 4096` with `temp=0.6, top_p=0.95` and native `reasoning_budget_tokens` (`4096` non-tool / `2048` tool-attached), delivering `91.87%` strict IFEval, `73.23%` GPQA-Diamond, and `78.79%` MMLU-Pro (`0.00%` truncations).
2. **Stability, Cancellation & Memory Recovery:**
   - V12 `daily96k` (`96K / b2048 / ub1024 / D4`, `K=q8_0 / V=q4_0`) verified **`12/12`** coding+admin (`72.47 s`), **`3/3`** cancellations, **`10/10`** soak cycles (`190/190` tools, `0` VRAM leak), **`6/6`** 120K needles, **`16,263+`** eval/multi-turn completions with **`0` thermal pauses** and **`0` OOMs**, and clean idle recovery to **`57.14 MiB`** VRAM (`port_8091=CLOSED`, live Hermes `:9119` untouched).

---

## 3. Audit Integrity & Immutable Preservation

- Frozen V3 (`v3_release/`, commit `6117d0628`, `SHA256SUMS`), immutable V2–V12 releases on disk, and all December 2 Campaign 9/10 documents (`ASTRA-CONTINUATION.md`, `CAMPAIGN10-*.md`) remain **preserved unmodified**.
- This closeout does **not** claim that Campaign 9 passed, that Campaign 10's two-host `GYLF` crash/contender protocol was executed, or that Cycle 408 was regraded; it formally retires the frozen-V3 campaign track in favor of promoted V12.
