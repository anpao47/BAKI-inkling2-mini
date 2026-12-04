# BAKI Inkling 2 Mini: paused-project handoff



> **2026-12-03 V5 Promotion:** **V5 (`v5_t3_loopctrl_gfx1201`, commit `ce524843e`, `96K/b2048/ub1024/D4`, 23.53 s / 4,418 J vs V3 30.69 s / 5,767 J) superseded V4 (`4cb56b200`)** as the promoted 96K daily reference and added two qualified 128K profiles (`ub512 q8/q8`, `ub1024 q8/q4`).
> Full V5 promotion report and provenance: [V5-PROMOTION-2026-12-03.md](V5-PROMOTION-2026-12-03.md) and [../v5_release/](../v5_release/) ([V5_SOURCE_AND_BUILD_PROVENANCE.md](../v5_release/V5_SOURCE_AND_BUILD_PROVENANCE.md)).
> **Next-stage optimization handoff:** To continue into V6 optimization (quantized DSpark drafter, 96K `V=q4_0` / 64K `f16` KV checks, `FA occ=2` 0-spill variants, `rocprofv3` prefill vectorization, and RDNA 4 `M=5` MoE tuning), see [`docs/V6-NEXT-STAGE-HANDOFF.md`](V6-NEXT-STAGE-HANDOFF.md).

> **2026-12-03 Update:** **2026-12-03 optimization resumed and promoted V4 (`4cb56b200`, `96K/b1024/ub1024/D4`, 24.76 s / 4,669 J vs V3 30.69 s / 5,767 J)** as the daily reference.
> Full qualification results, post-V4 plan, and build provenance: [V4-PROMOTION-2026-12-03.md](V4-PROMOTION-2026-12-03.md) and [../v4_release/V4_SOURCE_AND_BUILD_PROVENANCE.md](../v4_release/V4_SOURCE_AND_BUILD_PROVENANCE.md).
> Frozen V3 (`6117d0628`), V2 (`ec3dac264`), and the archived Campaign 9 STOP record remain intact below.

**2026-12-02 | Do not start or replay tests.** The operator paused optimization. Frozen V3/ISTA remains the known-good reference. Campaign 9 STOP stays intact; Campaign 10 physical smoke and scored runs did not start. Preserve evidence and do not restart automation, queued jobs or old wrappers on the strength of this handoff.

## Goal and baseline
Optimize reliable completed Hermes coding and administrative work on the 16 GiB RX 9070, not token throughput alone. The Ryzen integrated GPU drives the desktop, leaving the RX 9070 at PCI `0000:03:00.0` for inference. The idle reference was 57.14 MiB VRAM and 14.79 MiB GTT while runtime-suspended; unavailable temperature/utilization readings are not zero. Reconfirm device identity, idle state, applicable safeties and service ownership before any newly approved run.

| Setting | Frozen daily campaign reference |
| --- | --- |
| Main model | ISTA-DASLab GSQ-RCO IQ3_S, frozen V3 |
| Context/parallelism | 98,304 tokens; one slot |
| Batch/main microbatch | 512/256 |
| Target KV | Q8/Q8 |
| Drafting | Q8 DSpark, fixed D4, draft microbatch 128, Q8/Q8 draft KV |
| Host prefix cache | 8,192 MiB configured |

The reviewed 64K Hermes desktop profile is distinct (including main microbatch 128); log the actual profile. The qualified V3 20-turn synthetic replay took 31.312 and 31.323 seconds (31.3175 s mean), each with 1,149 output tokens and 19 valid mock tool calls. These are two repeats of one task, not two distinct quality results. Do not use the unqualified Campaign 9 observer numbers as a baseline.

## Source, build and evidence
- [Neon source and build provenance](../v3_release/V3_SOURCE_AND_BUILD_PROVENANCE.md), [combined patch](../v3_release/v3_combined.patch), [manifest](../SHA256SUMS), and [experimental exclusion list](../notes/EXPERIMENTAL_PATCHES_NOT_IN_V3.md). Frozen V3: commit `6117d06284e10c0c86d2379a2e600b22645bea1d`, tree `439767d3b125a462bb88160002d1ad6c49e739fe`, prerequisite `ec3dac26499ca2d5958d4560b4d76386d361b169`. Pinned gfx120X TheRock nightly and CMake 4.5.1; reproducible source recovery does not imply identical rebuild binaries.
- [Astra continuation](ASTRA-CONTINUATION.md). Retained local project `9070 Inkling 2 Mini Optimization`: find `FINAL_CLOSEOUT/ASSETS.md` for the 57-entry closeout manifest and independent post-V3 source archive. Fresh GYLF restore reproduced R2 commit `00b76822793a131c5dad2a998fa80e5ed90f23ea`, tree `b498f71b4a37f0a8aa777e4aedf382e0441be0ac`. V3 is its grandparent; R2 and later experiments are not part of frozen V3. Verify archive hashes before use. Keep raw logs, model weights, executables, credentials and operational bundles out of GitHub.
- Keep development in GYLF’s isolated `neon-bonsai-lab` and any explicitly approved GPU experiments on BAKI. The GYLF Team/Hermes VM is a different environment. Preserve V1/V2/V3, operating profiles, experiment ledgers, live Hermes, model weights, driver/firmware and permissions. No host changes, new permanent runner, automatic retries, deployment or live service restart as part of resumption.

## What was learned
| Experiment | Result and interpretation |
| --- | --- |
| 64K Screen16, same 16 unique tasks per quant | ISTA, UD-Q3_K_XL and both drofn quants each 8/8 constrained coding and 7/8 admin; an underspecified invoice field produced the shared miss. No repository repairs tested. Drofn 128K variant was faster at 64K without speculation (116.9 vs 137.3 s) but with substantially less headroom than ISTA. |
| Matched draft-enabled follow-up | ISTA ~14% faster and ~16.4% less energy than drofn under the tested settings, with ~2.4 GiB more VRAM headroom. Retain ISTA; this does not resolve difficult-task quality. The proposed 160-task tournament was withdrawn, not completed. |
| Near-full 97,277-token V3 reference | Ordinary: 966.91 prefill/39.91 decode tok/s; D4: 1,005.67/48.76. Exact R2 D4 replay matched all 1,024 token IDs and 8,192 top-eight scores, 48.83 decode tok/s. Do not compare truncated vs EOS runs as identical. |
| Campaign 6 controller recovery and kernel sensitivity | Owned server stopped 149 ms after controller death, lock released after recovery at 408 ms; memory returned to idle. Exact R2 J32 reduced profiler-off M=256 op latency 11.93% (IQ2_XS) and 13.16% (IQ2_S), but slowed tested M=32/64 shapes. Not a validated daily-profile gain. |
| Campaigns 7 and 8 | Fixed D2 and D4 each passed 10/10 executions of five distinct workflows in both orders; retained D4. Adaptive-depth simulation and compact vocabulary did not justify changes. Short D4 capture showed verification was the larger cost (38.67 ms vs 9.97 ms draft), an investigation lead only. |
| Cycle 408, separate release issue | Strict soak 593/594, failed; independent workflow score 594/594. The synthetic grader is the only confirmed literal `TASK_COMPLETE` caller. Local audit did not identify a production dependency; external caller coverage is incomplete. No exception, regrade or promotion. |

## Stop boundary and restart sequence
Campaign 9 STOP digest `28582ca8affdb4d669e53c8cffdf4ae31cd9fddf52a16d77dab1102e7f98f879`; a malformed measurement record caused the hold, not a demonstrated V3 inference regression. No reset, deletion, legacy replay or general re-entry. Campaign 10 was a matched synthetic reasoning-control design (12 coding + 12 admin, 48 primary attempts); High mapped to template 0.9 and UI Ultra to wire `max`/0.99, not token budgets. CPU verification used canned inference; it is not hardware evidence. The reviewed exact unscored smoke archive digest was `9c977449c86c86ef684b5192e3765a79f16b36fd134867a7eac1d20c5acd19b1`. It is preserved historical material, not current run authorization.

- [Re-entry CPU qualification](CAMPAIGN10-REENTRY-OFFLINE-2026-12-02.md), [crash controls](CAMPAIGN10-CRASH-CONTROLS-2026-12-02.md), [recovery boundary](CAMPAIGN10-RECOVERY-BOUNDARY-2026-12-02.md), [two-host control](CAMPAIGN10-TWO-HOST-RECOVERY-CPU-2026-12-02.md), [latest remote postflight](CAMPAIGN10-REMOTE-POSTFLIGHT-CPU-2026-12-02.md). Local GPU recovery is not remote recovery. The exact CPU postflight could still emit `pass` without worker qualification/readiness evidence, and its result omitted explicit attempt/stage. Not deployed.
- **Default if the operator resumes:** follow the [simple workflow](SIMPLE-OPTIMIZATION-WORKFLOW.md). Check current live state and project rules read-only; select one short supported local A/B outside any active hold, starting from frozen V3 and changing one setting (e.g. microbatch at fixed context). Match input/seed/budget, reverse order before crediting the gain, then verify completed-task outcomes on fresh matched tasks. Capture timings, VRAM/GTT, temperatures, run disposition and cleanup. Stop on a failed check or uncertain recovery.
- **Only if the operator separately revives Campaign 10:** require the remote qualification/readiness artifacts and exact attempt/stage receipts; reproduce controller death and missing/stale/mismatched proof on CPU. Do not admit a next stage without both independent recovery receipts. Obtain current local review and explicit controlled re-entry (without lifting Campaign 9 STOP) for the three-stage unscored coding/admin/cancellation smoke. A smoke pass would not authorize 48 scored attempts. Do not carry this complexity into unrelated baseline measurements.
