# BAKI Inkling 2 Mini on RX 9070

> **Current Status (2026-12-03):** **V6 (`v6_vec4_mmvq_gfx1201`, commit `c8989a86c`, `96K/b2048/ub1024/D4`, `K=q8_0/V=q4_0`)** is now the promoted daily reference (**`22.54 s`** Hermes wall `-4.32%` vs V5 / `-26.6%` vs V3, live smoke `22.49 s`; **`4,220 J`** `-4.23%` vs V5 / `-26.8%` vs V3; `2,049 tok/s` cold 8K; `+17.8%` 95K decode at `53.40 tok/s`; `12/12` coding+admin at `87.46 tok/s`; `3/3` 87.5K needles at `1,409–1,424 tok/s`; `6/6` 120K needles across both 128K profiles; `190/190` 10-cycle soak; `1,964 MiB` free VRAM; plus 64K desktop `f16/f16` at **`22.42 s`** `-4.93%` vs V5 with `1,561 MiB` free VRAM). See [docs/V6-PROMOTION-2026-12-03.md](docs/V6-PROMOTION-2026-12-03.md) and [v6_release/V6_SOURCE_AND_BUILD_PROVENANCE.md](v6_release/V6_SOURCE_AND_BUILD_PROVENANCE.md). Preserved/immutable V5 (`ce524843e`, [docs/V5-PROMOTION-2026-12-03.md](docs/V5-PROMOTION-2026-12-03.md), [v5_release/](v5_release/)), V4 (`4cb56b200`, [docs/V4-PROMOTION-2026-12-03.md](docs/V4-PROMOTION-2026-12-03.md), [v4_release/](v4_release/)), frozen V3 (`6117d0628`), and V2 (`ec3dac264`) remain intact on disk with instant rollback scripts (`rollback_daily_to_v5.sh`, `rollback_daily_to_v4.sh`, `rollback_daily_to_v3.sh`, `rollback_daily_to_v2.sh`).
- **Next-Stage Handoff (V7 Roadmap):** See [`docs/V7-NEXT-STAGE-HANDOFF.md`](docs/V7-NEXT-STAGE-HANDOFF.md) for the phased V7 plan (`96K K=f16/V=q4_0` → `M=5 rocprofv3` audit → Inkling 2 graph fusions → `mmq-few.cu` `IQ3_S` WMMA), safety gates, and `/goal` pickup prompt. (Prior V6 handoff: [`docs/V6-NEXT-STAGE-HANDOFF.md`](docs/V6-NEXT-STAGE-HANDOFF.md).)

This repo preserves the frozen V3 source handoff from Gemini Neon and tracks subsequent Astra/Codex qualification and optimization. The goal is reliable completed Hermes coding and administrative work on a 16 GiB RX 9070 before optimizing raw throughput.

| Item | Current disposition |
| --- | --- |
| Daily campaign reference | ISTA GSQ-RCO IQ3_S on frozen V3, 96K, batch 512 / microbatch 256, Q8/Q8 target and draft KV, fixed DSpark D4 |
| Frozen V3 source | [Build provenance and exact source recovery](v3_release/V3_SOURCE_AND_BUILD_PROVENANCE.md), [patch](v3_release/v3_combined.patch), [handoff hashes](SHA256SUMS) |
| Experiments outside V3 | [Neon archive boundary](notes/EXPERIMENTAL_PATCHES_NOT_IN_V3.md) and [Astra continuation](docs/ASTRA-CONTINUATION.md) |
| Current qualification gate | Campaign 10 offline evidence accounting passed. No physical smoke or scored attempt yet. Campaign 9 STOP remains active. |
| Cycle 408 | Strict qualification 593/594, overall fail. Independent workflow score 594/594. External-caller coverage unconfirmed; formal exception pending. |

The 96K campaign reference and the separately configured 64K Hermes UI profile are not interchangeable. This repo does not assert a production deployment, permission to re-enter a stopped campaign, or that an experimental patch shipped in frozen V3. It does not contain credentials, model weights, built runtimes, raw private logs or operational handoff packages.
