# V4 Source and Build Provenance (`v4_r2_fastckpt_gfx1201`)

- **Release:** `v4_r2_fastckpt_gfx1201` (promoted daily reference on BAKI, 2026-12-03)
- **Git commit:** `4cb56b2006739b2844fc28da1d2edd73d28c2352` (branch `v4-candidate-r2-fastckpt` in `neon-bonsai-lab`)
- **Tree SHA:** `b1188d0b23c993580146eddfbefa19c50a9ebca7`
- **Ancestry:** Built directly on exact R2 (`00b76822793a131c5dad2a998fa80e5ed90f23ea`), grandchild of frozen V3 (`6117d06284e10c0c86d2379a2e600b22645bea1d`) and upstream `ec3dac26499ca2d5958d4560b4d76386d361b169` (`b12839`).
- **Modified files vs Frozen V3 (`v4_from_v3.patch`):**
  1. `ggml/src/ggml-cuda/mmq-vec-dot.cuh` (R2 `J=32` `#pragma unroll 1` spill fix + `IQ2_S J=16` `#pragma unroll 2`)
  2. `tools/server/server-context.cpp` (default-on non-splitting prompt-end checkpointing)
- **Toolchain (identical to V3):** Pinned `therock-dist-linux-gfx120X-all-10.3.0a20261126` (`amdclang++ 24.0.0git`), CMake `4.5.1`, `-DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DGGML_CUDA_FA_ALL_QUANTS=ON`.
- **Runtime fallback switches:**
  - `LLAMA_SERVER_FAST_CHECKPOINT=0` — restores upstream mid-prompt checkpoint splitting
  - `GGML_CUDA_FA_INDEXED_BIAS_FALLBACK=1` — restores V2 scalar FlashAttention
  - `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2=4` — restores V2 MMQ dispatch threshold
- **Rollback:** Frozen V3 (`6117d0628`) and V2 (`ec3dac264`) remain immutable on BAKI; `scripts/rollback_daily_to_v3.sh` and `scripts/rollback_daily_to_v2.sh` restore and hash-verify either release.

## Verified Binary & Patch SHA-256 Digests

| Artifact | SHA-256 |
|---|---|
| `bin/llama-server` | `603a2e3d2d8d9866fed3bc48e84a959780c4ede4fb624cdd3e2a40d4a5ccfa00` |
| `bin/llama-completion` | `2cac286adfb8d27ac9bff595f3b5d68bc2f9ad029ca048d71b123cab1a0dd405` |
| `bin/libggml-hip.so.1.1.1` | `417b630437004ff316c0415730805f2cec290c56bc27bd78e748021893b22d67` |
| `bin/libllama-server-impl.so` | `e2eddea12c5846139a923c859bc07b38565e432e963a44f1b9c413f33cbcbbf5` |
| `bin/libllama.so.1.1.0` | `cce6019a9d471adb46e8d4bf111f005775f8dbd0c737dc6d4126423a70052970` |
| `bin/libllama-common.so.1.1.0` | `6bd2860964a1013ed6a35dc5e95b3ac6857e8656c6ccd58ecf0b88d699354546` |
| `v4_from_v3.patch` | `7690d32c906d62f7a750a5b6746ef309415370f5d7ad4c21297e48032f23be5c` |
| `v4_from_v2.patch` | `3d2f801da64306fa5445acaea1aff74128084f59cc91593138d4adbddc76f73b` |
| `build_manifest.json` | `7bd7e905dd5ef783e3b4218151cec892db41512bcb7e5acb98510640472b838b` |
| `v4_r2_fastckpt_gfx1201_bin.tar.gz` | `a4b878e72d28f2a992e5de9bc4980dfc70e6f0a848bc04f0be9607af27390f2c` |
