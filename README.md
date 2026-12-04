# BAKI Inkling 2 Mini on RX 9070

> **Current Status (2026-12-03):** **V5 (`v5_t3_loopctrl_gfx1201`, commit `ce524843e`, `96K/b2048/ub1024/D4`)** is now the promoted daily reference (`23.53 s` Hermes wall `-5.17%` vs V4 / `-23.3%` vs V3, `4,418 J` `-23.4%` vs V3, `2,000 tok/s` cold 8K, `12/12` coding+admin, `3/3` 87.5K & `6/6` 120K needles across two qualified 128K profiles `ub512 q8/q8` and `ub1024 q8/q4`, `190/190` 10-cycle soak, `1,492 MiB` free VRAM). See [docs/V5-PROMOTION-2026-12-03.md](docs/V5-PROMOTION-2026-12-03.md) and [v5_release/V5_SOURCE_AND_BUILD_PROVENANCE.md](v5_release/V5_SOURCE_AND_BUILD_PROVENANCE.md). Preserved/immutable V4 (`4cb56b200`, [docs/V4-PROMOTION-2026-12-03.md](docs/V4-PROMOTION-2026-12-03.md), [v4_release/](v4_release/)), frozen V3 (`6117d0628`), and V2 (`ec3dac264`) remain intact on disk with instant rollback scripts (`rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`).
- **Next-Stage Handoff (V6 Roadmap):** See [`docs/V6-NEXT-STAGE-HANDOFF.md`](docs/V6-NEXT-STAGE-HANDOFF.md) for the phased V6 plan, `rocprofv3` bottleneck map, safety gates, and pickup prompt.

This repo preserves the frozen V3 source handoff from Gemini Neon and tracks subsequent Astra/Codex qualification and optimization. The goal is reliable completed Hermes coding and administrative work on a 16 GiB RX 9070 before optimizing raw throughput.

| Item | Current disposition |
| --- | --- |
| Daily campaign reference | ISTA GSQ-RCO IQ3_S on frozen V3, 96K, batch 512 / microbatch 256, Q8/Q8 target and draft KV, fixed DSpark D4 |
| Frozen V3 source | [Build provenance and exact source recovery](v3_release/V3_SOURCE_AND_BUILD_PROVENANCE.md), [patch](v3_release/v3_combined.patch), [handoff hashes](SHA256SUMS) |
| Experiments outside V3 | [Neon archive boundary](notes/EXPERIMENTAL_PATCHES_NOT_IN_V3.md) and [Astra continuation](docs/ASTRA-CONTINUATION.md) |
| Current qualification gate | Campaign 10 offline evidence accounting passed. No physical smoke or scored attempt yet. Campaign 9 STOP remains active. |
| Cycle 408 | Strict qualification 593/594, overall fail. Independent workflow score 594/594. External-caller coverage unconfirmed; formal exception pending. |

The 96K campaign reference and the separately configured 64K Hermes UI profile are not interchangeable. This repo does not assert a production deployment, permission to re-enter a stopped campaign, or that an experimental patch shipped in frozen V3. It does not contain credentials, model weights, built runtimes, raw private logs or operational handoff packages.
