# Frozen V3 Source & Build Provenance (`gfx1201` / RX 9070)

This document records the exact source commit, tree, toolchain, compiler flags, and build commands used to produce the tested frozen V3 runtime and validation binaries for **Inkling 2 Mini** on AMD Radeon RX 9070 (`gfx1201`).

> **Scope:** Source and provenance metadata only. Model weights, compiled binaries, credentials, machine-specific host paths/configs, and unrelated Git history are excluded. Experimental post-V3 patches (such as Phase 1B-A-R2) are documented separately in `../notes/EXPERIMENTAL_PATCHES_NOT_IN_V3.md` and are **not** included in frozen V3.

---

## 1. Exact Git Commit, Tree, Ancestry & Remote Reachability

| Field | Value |
|---|---|
| **Branch** | `v3-combined-wmma-fa-p1ar2` |
| **Full Commit Hash** | `6117d06284e10c0c86d2379a2e600b22645bea1d` |
| **Full Tree Hash** | `439767d3b125a462bb88160002d1ad6c49e739fe` |
| **Parent Commit (single)** | `ec3dac26499ca2d5958d4560b4d76386d361b169` (upstream `ggml-org/llama.cpp`, tag `b12839`) |
| **Commit Count (`git rev-list --count`)** | `12840` (matches embedded `build 12840, commit 6117d0628`) |
| **Author / Committer** | `neonlab <neonlab@local>` (`2026-11-28 22:44:19 -0500`) |
| **Subject** | `ggml-cuda: V3 combined candidate (refined RDNA 4 WMMA indexed-bias FA + selective Phase 1A-R2 IQ2_S=6/IQ2_XS=5)` |
| **Reachable Remotely?** | **No.** The repository's only configured remote is upstream `https://github.com/ggml-org/llama.cpp.git`. Commit `6117d06284e10c0c86d2379a2e600b22645bea1d` exists locally only. |
| **Source Delivery Artifact** | Scoped prerequisite Git bundle `llama.cpp-v3-6117d0628-from-ec3dac264.bundle` (`4,898` bytes, SHA-256 `623a2ad449fe5b1ed4fb16883ae626a8e2875c24b461001c29e9e2fa8d7f195c`), created without `--all` (`ec3dac26499ca2d5958d4560b4d76386d361b169..refs/heads/v3-combined-wmma-fa-p1ar2`). |

### Modified Files & Exact Git Blob Hashes (`ec3dac264` → `6117d0628`)
`git diff ec3dac26499ca2d5958d4560b4d76386d361b169 6117d06284e10c0c86d2379a2e600b22645bea1d` matches the frozen `v3_combined.patch` **byte-for-byte** (`SHA-256: c19a6aa2cb077139709eddad36e6da05cb131aad8798d9f6ec42405af46aadbb`, `3` files, `+286 / -56` lines):

| File | Parent Blob SHA-1 (`ec3dac264`) | V3 Blob SHA-1 (`6117d0628`) |
|---|---|---|
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | `f2118d5fe75230c35160d6cf7d10fec5af35bac5` | `df1ef5d6982aed68b80d8fbc56f6268859813f5e` |
| `ggml/src/ggml-cuda/fattn.cu` | `b1afc3387504c901abbc91d5fd3a89e9e876f2a7` | `1dba68b795ad3bf48c2e7f222511d63dd2767768` |
| `ggml/src/ggml-cuda/mmvq.cu` | `fad806d76682b9dbd1d541f1ab05975adf62236a` | `5692c71ae23b39660bd0ddafebff46b4e9de600f` |

### Restoring Exact Commit `6117d06284e10c0c86d2379a2e600b22645bea1d` From the Scoped Bundle
The bundle's reachable history above `ec3dac26499ca2d5958d4560b4d76386d361b169` consists solely of commit `6117d06284e10c0c86d2379a2e600b22645bea1d` with generic non-personal author metadata (`neonlab <neonlab@local>`) and zero secrets or machine-specific paths:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout ec3dac26499ca2d5958d4560b4d76386d361b169
git bundle verify /path/to/llama.cpp-v3-6117d0628-from-ec3dac264.bundle
git fetch /path/to/llama.cpp-v3-6117d0628-from-ec3dac264.bundle \
  refs/heads/v3-combined-wmma-fa-p1ar2:refs/heads/v3-combined-wmma-fa-p1ar2
git checkout v3-combined-wmma-fa-p1ar2
# Verify exact commit and tree hashes:
git rev-parse HEAD HEAD^{tree}
# Expected:
# 6117d06284e10c0c86d2379a2e600b22645bea1d
# 439767d3b125a462bb88160002d1ad6c49e739fe
```

### Verified Upstream Ancestors Required in `ec3dac264`
Before branching V3, the upstream base `ec3dac26499ca2d5958d4560b4d76386d361b169` was verified to contain:
- PR #33060 (Inkling 2 fusion): `0e4e925e8fa3d784b39f450050511576a0c8869b`
- PR #33063 (Indexed-bias Flash Attention): `2a335259caa98ff30013907efdf1beba484db119`
- PR #30139 (In-place recurrent / looped block support): `7b74cb92d67384373e87512f4ffd2dbef756b944`
- PR #32218 (DSpark speculative support): `33aeb17f85869279e3821f746bc645357139bc2c`

### Uncommitted Changes Assessment
- **Evidence that the built tree matched `6117d06284e10c0c86d2379a2e600b22645bea1d` cleanly:**
  1. Commit `6117d0628` was created directly from a clean `git checkout -B v3-combined-wmma-fa-p1ar2 ec3dac26499ca2d5958d4560b4d76386d361b169`, followed by `git checkout <fa_sha> -- fattn-mma-f16.cuh fattn.cu`, `git checkout <p1a_sha> -- mmvq.cu`, and `git commit` at `2026-11-28 22:44:19 -0500`.
  2. Fresh build directory `build-v3-combined-gfx1201` was wiped (`rm -rf`) and configured 1 second later (`CMakeCache.txt` mtime `2026-11-28 22:44:20.458 -0500`), completing `libggml-hip.so.1.1.1` at `22:52:52` and `llama-server` at `22:55:22`.
  3. The exact binaries in `build-v3-combined-gfx1201/bin/` match the tested V3 binaries SHA-256 for SHA-256 (`llama-server`: `2ae3c58c...`, `libggml-hip.so.1.1.1`: `ee876c16...`, `libllama-common.so.1.1.0`: `422a3f7f...`).
  4. `llama-server --version` reports `version: 1.1.0-dev (build 12840, commit 6117d0628) / built with GNU 13.3.0 for Linux x86_64`.
  5. `v3_combined.patch` captured immediately after the build via `git diff ec3dac264..HEAD` is byte-for-byte identical to `git diff ec3dac264 6117d0628`.
- **Important verification caveat:** See Section 4 (`cmake/build-info.cmake` does not execute `git diff-index` or stamp `-dirty`).

---

## 2. Exact Toolchain, Environment & Build Commands

### Toolchain Versions (Pinned)
| Component | Exact Version / Artifact | Tarball SHA-256 |
|---|---|---|
| **ROCm / TheRock** | `therock-dist-linux-gfx120X-all-10.3.0a20261126.tar.gz` (`.info/version`: `10.3.0`) | `d0b3a3c2661f71323f7d471ae448b0e750e315e19c054d7f276551f4db8821ad` |
| **HIP Runtime / Version** | `7.18.26472-0000000` | *(inside ROCm tarball)* |
| **HIP Compiler (`HIPCXX`)** | `amdclang++` — `AMD clang version 24.0.0git` (`https://github.com/ROCm/llvm-project.git` @ `d196b6e0be625ae654e4d7e06bbeba0e380b51f4`) | *(inside ROCm tarball)* |
| **CMake** | `cmake 4.5.1` (`cmake-4.5.1-linux-x86_64.tar.gz`) | `83b71181fb62b4fe8f26067a9321448572e7a43bd04ff6c7f54a24c33698f16d` |
| **Host C / C++ Compiler** | `GNU GCC / G++ 13.3.0` (`Ubuntu 13.3.0-6ubuntu2~24.04.1`) | *(Ubuntu 24.04.5 LTS package)* |
| **Build Generator / Make** | `Unix Makefiles` / `GNU Make 4.3` (`ccache`: not found / unused) | *(Ubuntu 24.04.5 LTS package)* |
| **Build OS / Kernel** | Ubuntu 24.04.5 LTS (`Linux 6.8.0-147-generic x86_64`) | — |

### Environment Setup (Sanitized Paths)
```bash
export ROCM_PATH="<ROCM_DIR>"
export HIP_PATH="<ROCM_DIR>"
export HIPCXX="<ROCM_DIR>/lib/llvm/bin/amdclang++"
export PATH="<ROCM_DIR>/bin:<ROCM_DIR>/lib/llvm/bin:<CMAKE_DIR>/bin:$PATH"
export LD_LIBRARY_PATH="<ROCM_DIR>/lib"
```

### Runtime Build Command (`llama-server`, `llama-completion`, shared libs)
```bash
cmake -S <SRC_DIR> -B <BUILD_RUNTIME_DIR> \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 \
  -DGPU_TARGETS=gfx1201 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_CURL=OFF \
  -DCMAKE_PREFIX_PATH="<ROCM_DIR>"

cmake --build <BUILD_RUNTIME_DIR> --config Release --target llama-server llama-completion -j2
```

### Validation Build Command (`test-backend-ops` + Manual Out-of-Tree Harness)
```bash
cmake -S <SRC_DIR> -B <BUILD_VAL_DIR> \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 \
  -DGPU_TARGETS=gfx1201 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_CURL=OFF \
  -DCMAKE_PREFIX_PATH="<ROCM_DIR>"

cmake --build <BUILD_VAL_DIR> --config Release --target test-backend-ops -j2
```

**Manual step NOT captured by `v3_combined.patch` (validation bundle only):**
The standalone unit test binary `test_wmma_indexed_bias_fa` (used to validate indexed-bias WMMA Flash Attention shapes, SWA wraparound, causal masking, and `Q8_0` KV numerically against scalar fallback) was compiled out-of-tree against the validation build libraries:
```bash
c++ -O2 -std=c++17 -I <SRC_DIR>/ggml/include test_wmma_indexed_bias_fa.cpp \
  -L <BUILD_VAL_DIR>/bin -Wl,-rpath,'$ORIGIN' \
  -lggml -lggml-base -lggml-hip -lggml-cpu \
  -o <BUILD_VAL_DIR>/bin/test_wmma_indexed_bias_fa
```
There were **zero** manual steps or additional patches outside `v3_combined.patch` for the **runtime binaries** (`llama-server`, `llama-completion`, `libggml*.so*`, `libllama*.so*`, `libmtmd.so*`).

### Effective `gfx1201` Compiler Flags & Notable CMake Defaults (From `CMakeCache.txt` & `compile_commands.json`)
- **Effective CMake defaults active during the build:**
  `BUILD_SHARED_LIBS=ON`, `GGML_HIP_GRAPHS=ON`, `GGML_HIP_MMQ_MFMA=ON`, `GGML_HIP_NO_VMM=ON`, `GGML_CUDA_FA=ON`, `GGML_CUDA_FA_ALL_QUANTS=ON`, `GGML_CPU=ON`, `GGML_CPU_REPACK=ON`, `GGML_OPENMP=ON`, `GGML_BLAS=OFF`, `GGML_NATIVE=ON`, `LLAMA_OPENSSL=ON`.
- **HIP device/host compilation flags (e.g. `fattn.cu`, `mmvq.cu`, `mmq-instance-*.cu`):**
  ```text
  amdclang++ -x hip -O3 -DNDEBUG -std=gnu++17 --offload-arch=gfx1201 -fPIC \
    -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_HIP \
    -DGGML_HIP_GRAPHS -DGGML_HIP_NO_VMM -DGGML_SCHED_MAX_COPIES=4 \
    -DGGML_CUDA_FA_QUANTS="all" -DGGML_CUDA_FA_*_*=1 \
    -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -DUSE_PROF_API=1
  ```
- **Host CPU backend flag (`ggml-cpu.c`):** Because `GGML_NATIVE=ON` defaulted to `ON` on the build VM (virtualized x86_64 AMD Zen 4 exposing AVX-512), `libggml-cpu.so.1.1.1` was compiled with `-O3 -DNDEBUG -std=gnu11 -fPIC -march=native -fopenmp`. Anyone rebuilding portable binaries for heterogeneous x86_64 hosts should explicitly pass `-DGGML_NATIVE=OFF` (or target a specific `-march=`).

### Runtime Fallback Controls Compiled Into V3
- `GGML_CUDA_FA_INDEXED_BIAS_FALLBACK=1`: reverts indexed-bias Flash Attention to V2 scalar `flash_attn_tile`.
- `GGML_CUDA_MMVQ_MMID_MAX_BATCH_IQ2=4`: reverts `IQ2_S` / `IQ2_XS` MoE dispatch to V2 MMQ for `M >= 5`.

---

## 3. Reference SHA-256 Manifest of Tested V3 Binaries (Metadata Only)

Binaries are excluded from this handoff; the SHA-256 digests below record the exact build outputs tested during Campaign 4 V3 qualification and the Campaign 5 8-hour soak:

| Artifact | SHA-256 |
|---|---|
| `bin/llama-server` | `2ae3c58ca880f3a49473e313c36e44bba9bc1708eaeb9b672713d2acbc3e2be0` |
| `bin/llama-completion` | `f39eb5d30d8db2678dc68a3894a476588ec289000401e287cb25dd1d3bb24b9d` |
| `bin/libggml-hip.so.1.1.1` (runtime) | `ee876c16ac69a096b1eedd40c5112ca2849e62fa1ae111759ca738c48bfd9b61` |
| `bin/libggml-cpu.so.1.1.1` (runtime) | `e44aa41558fe537cc36a07a0239d85d33e6d6acbd3f75a095b2ed2fcadc38370` |
| `bin/libggml-base.so.1.1.1` | `20b6f712da5ccd694c4b62c2f87b7bbc989b3ffcd3f9528163e4e4d73c482e5c` |
| `bin/libggml.so.1.1.1` (runtime) | `2e656482408a04b99993f4a0350890e5ff2f9f13d8fbe2b2e13840944bffe811` |
| `bin/libllama.so.1.1.0` | `db25465731baba67925b05e58edcd3df7b1f9aaaad1f19e1d92da611850e57a4` |
| `bin/libllama-common.so.1.1.0` | `422a3f7f16d00fc532502729c9600809c71afca636b0fcb04457bd4bdd677623` |
| `bin/libllama-server-impl.so` | `531b595da1a2eb948f9422fb3629abe44cc4b3eb777a60b02dd71054217cd87d` |
| `bin/libllama-completion-impl.so` | `dc46c9c70b12a9b7de27e0a235507643dbc5a4682a069fde076a3493095ba03a` |
| `bin/libmtmd.so.1.1.0` | `6ccbb74efb1d91a0d9d1ea2b42530374f3b0148d32aaa054adcfd14ed4eacd0c` |
| `bin/test-backend-ops` (validation) | `80bdb26fdba72184302941dcca96c632d80d4ef9eefbc00020ac3798fd10abe3` |
| `bin/test_wmma_indexed_bias_fa` (validation, out-of-tree) | `a2e036bbab2209eeb37d92cb8eb804266a7811df736cd855961311daa48788bd` |

---

## 4. What This Handoff Cannot Verify (Known Gaps & Missing Items)

1. **Cryptographic clean-tree attestation at compile time:** Upstream `llama.cpp`'s `cmake/build-info.cmake` populates `BUILD_COMMIT` via `git rev-parse --short HEAD` without running `git diff-index` or appending `-dirty`, and no `git status` snapshot was written into `build_manifest.json` during compilation. Clean-tree compilation is strongly evidenced by the build command script (fresh branch from `ec3dac264` → commit at `22:44:19` → fresh CMake configure at `22:44:20` → `git diff ec3dac264..HEAD` matching `6117d0628` byte-for-byte), but cannot be cryptographically proven from the ELF binary alone.
2. **Persisted compiler stdout/stderr build logs:** Unlike the earlier baseline build (`build_ec3dac264.log`), full stdout/stderr build logs for `build-v3-combined-gfx1201` and `build-v3-combined-val-gfx1201` were not redirected to files on disk. Provenance is instead reconstructed from the preserved `CMakeCache.txt`, `compile_commands.json`, binary timestamps/SHA-256 digests, and the recorded execution command.
3. **Bit-for-bit binary reproducibility:** Because this handoff is strictly read-only (no rebuilds permitted), we did not verify whether rebuilding commit `6117d06284e10c0c86d2379a2e600b22645bea1d` from scratch produces bit-identical ELF binaries (standard CMake/Clang Release builds typically embed build paths and differ unless `-ffile-prefix-map` and deterministic flags are set).
4. **Upstream availability of TheRock nightly tarball:** The ROCm toolchain used (`therock-dist-linux-gfx120X-all-10.3.0a20261126.tar.gz`) is a pinned nightly snapshot identified by exact filename and SHA-256 (`d0b3a3c2...`), not a long-term release package; long-term upstream URL retention cannot be guaranteed by this handoff.
5. **Out-of-tree validation harness source:** `test_wmma_indexed_bias_fa.cpp` (compiled manually into the validation bundle only) is an out-of-tree workspace harness and is not committed inside `6117d06284e10c0c86d2379a2e600b22645bea1d`.
6. **Implicit `-march=native` CPU coupling:** `GGML_NATIVE=ON` defaulted on the Zen 4 / AVX-512 build VM, so the tested `libggml-cpu.so.1.1.1` binary assumes AVX-512 host instructions (matching the inference host), which is not explicitly visible from the CMake command line alone.
