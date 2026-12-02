# Astra continuation, through December 2, 2026

## Reference carried forward from Neon

Frozen V3 commit `6117d06284e10c0c86d2379a2e600b22645bea1d`, tree `439767d3b125a462bb88160002d1ad6c49e739fe`, upstream prerequisite `ec3dac26499ca2d5958d4560b4d76386d361b169`. The scoped Git bundle, combined patch, metadata, and original manifests are preserved byte-for-byte. The build used the pinned gfx120X TheRock nightly and CMake 4.5.1; exact flags and limits of the binary provenance are recorded in the Neon handoff. No claim of bit-for-bit rebuild reproducibility.

The retained reference uses ISTA GSQ-RCO IQ3_S, 98,304 context tokens, one slot, logical batch 512, main microbatch 256, Q8/Q8 KV, fixed DSpark D4, Q8 draft, draft microbatch 128 and 8,192 MiB configured host prefix-cache capacity. BAKI's integrated GPU drives the desktop; the RX 9070 is the inference device. The reviewed 64K desktop Hermes launcher has different defaults, including main microbatch 128; measured results should state which profile was actually used.

## Measured work and decisions

- **Matched model selection:** All four 64K quant candidates tied on the 16 unique tasks: 8/8 constrained coding and 7/8 admin each. The shared miss was an underspecified invoice field type. The suite did not grade repository repairs. Subsequent matched draft-enabled 64K runtime tests favored ISTA for the measured workflow and headroom, not a universal model-quality claim.
- **Campaign 6:** Controller-death recovery was physically qualified after the cleanup repair: the owned server exited in 149 ms, the lock released after recovery in 408 ms, and VRAM/GTT returned to idle. Exact R2 at near-full context with D4 matched all 1,024 token IDs and 8,192 top-8 scores in the archived replay. The exact-R2 J32 sensitivity test reduced M=256 operation latency by 11.93% on IQ2_XS and 13.16% on IQ2_S with the profiler off; it slowed the tested M=32/64 cases. That is a targeted kernel observation, not a general release gain.
- **Campaign 7:** Fixed D4 and D2 both passed the same five distinct held-out workflows in both orders (10/10 executions each). D4 retained the daily configuration. Simulated adaptive depth did not justify implementation.
- **Campaign 8:** Compact dual-head vocabulary was deferred: aggressive maps lacked evidence of retaining enough useful proposals, and the larger validated map's projected upside was under 0.17% on the stated assumptions. Keep V4 unfrozen.
- **Campaign 9:** The first physical observer gate failed on a malformed measurement record. The GPU recovered; the matching document/cache comparison and cancellation challenge did not run. Timing evidence from the failed observer remains forensic, not positive qualification.

## Closeout references and reproducibility

- **Qualified timing reference:** Two frozen-V3 daily replays of the same 20-turn synthetic repository task took 31.312 s and 31.323 s (mean **31.3175 s**). Each produced 1,149 tokens and made 19 valid mock tool calls. These are two repeats of one task, not two distinct workflows. The 30.885 s and 30.849 s Campaign 9 diagnostic runs failed observer qualification; neither counts toward the performance baseline.
- **Independent post-V3 source archive:** The local closeout manifest has 57 entries and verified on December 2. Its recorded fresh GYLF restore reproduced exact R2 commit `00b76822793a131c5dad2a998fa80e5ed90f23ea` and tree `b498f71b4a37f0a8aa777e4aedf382e0441be0ac`. Frozen V3 is the R2 commit’s grandparent, not its immediate parent. The Neon bundle in this GitHub repository restores V3 only. For the separate R2 bundle and its verification records, see `FINAL_CLOSEOUT/ASSETS.md` in the retained local closeout; its private operational artifacts are not mirrored here.

## Campaign 10 readiness

Goal: compare two genuinely distinct Hermes reasoning controls on the same synthetic repository and admin cases, not raw completion text. Offline request/template verification mapped UI Ultra to wire `max` / template marker 0.99; High maps to 0.9. These are prompt markers, not token budgets. The frozen plan has 12 coding tasks, 12 admin tasks, 24 matched pairs, 48 primary attempts, and separate first-attempt grading by domain.

The disposable GYLF CPU worker passed 11 isolation and disposal control groups; the 12 reference solutions passed their independent graders and 12 untouched starters retained recorded partial grades. The hard evidence ceiling is 192 MiB per attempt (64 MiB GYLF + 128 MiB BAKI, which includes 2 + 4 MiB respectively reserved for finalization). Nine offline accounting control groups passed, including refusal of one byte beyond either role’s limit, independent exhaustion and cleanup, and a corrected interruption replay. The CPU backend was canned and its runtime is not a GPU performance result.

**Next gate:** Independently reviewed three-stage unscored physical integration smoke: Ultra coding, High administration, then a fresh Ultra cancellation/recovery case. It must verify the actual two-host route and accounting, V3 receipts, thermal/VRAM guards and cleanup. Reviewed archive SHA-256: `9c977449c86c86ef684b5192e3765a79f16b36fd134867a7eac1d20c5acd19b1`. No BAKI model request or scored attempt occurred in this qualification step. The previous scoring archive is ineligible. The separate Campaign 9 STOP remains active; explicit controlled entry and local execution review are required. A physical smoke pass would not itself authorize or qualify the scored tournament.

## Cycle 408 is a separate release decision

The historical eight-hour soak keeps **593/594 strict completion, overall fail** and **594/594 independent workflows**. Only the synthetic fixture/grader is confirmed to depend on the literal `TASK_COMPLETE`. The local Hermes and orchestration audit found no production caller using it; outside callers and remote schedules were not comprehensively identified. No formal exception, new deployment, or historical regrade is implied.
