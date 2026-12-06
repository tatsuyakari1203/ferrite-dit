# Contributing to Ferrite-DiT

Contributions targeting correctness, kernel performance, low-VRAM efficiency, additional open-weight FLUX variants, and Windows/Linux portability are welcome.

## Build & Static Gate Requirements

Every CUDA or C++ change must satisfy all static invariants before opening a pull request:

1. **Multi-Architecture Clean Build (`0` warnings):**
   - Linux (GCC/Clang + `-Wall -Wextra`) and Windows-compatible MSVC C++17 (`/W4 /EHsc`).
   - Do not use GCC-only builtins (`__builtin_*`), VLAs, or unguarded POSIX headers (keep Windows `_WIN32` paths working).
   - Default dual-arch `CMAKE_CUDA_ARCHITECTURES="86;120"` (and verify `"80;86;120"` when touching `.cu` kernels).
2. **Exact C ABI Hygiene:**
   - Every new internal helper must live inside `namespace fdit_detail` with `FDIT_DETAIL_HIDDEN`.
   - Public C ABI changes require updating `cuda/include/ferrite_dit_api.h`, documenting alignment contracts, and keeping symbol counts synchronized with `scripts/build_windows.ps1`.
   - Check on Linux:
     ```bash
     nm -D --defined-only build/bin/libferrite_dit.so | awk '$2=="T" {print $3}'
     ```
3. **Register & Stack Spill Audit (`cuobjdump -res-usage`):**
   - **`LOCAL:0`** on 100% of kernels across all architectures.
   - **`STACK:0`** on 100% of `sm_80` and `sm_86` kernels; never introduce new stack spills on `sm_120`.
   - Inspect with:
     ```bash
     cuobjdump -res-usage build/bin/libferrite_dit.so
     ```
4. **Determinism & Atomics Discipline:**
   - Avoid non-deterministic floating-point `atomicAdd` in attention and VAE epilogues so repeat runs remain **100% bitwise identical** (`SHA-256(run1) == SHA-256(run2)`).
   - Any numerical optimization that changes rounding by even 1 ULP must:
     - Prove equal or higher quality vs BF16/FP32 reference (cosine similarity & PNG PSNR), AND
     - Provide an explicit environment-variable opt-out restoring bit-exact golden output.
5. **Memory Safety & Zero VRAM Leak:**
   - Verify repeated create → run → destroy cycles yield **`0 B` VRAM delta** on cycles `>= 2`.
   - When modifying kernel indexing, SMEM layout, or workspace sizing, run:
     ```bash
     compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 ./build/bin/test_fwht256
     ```

## Benchmarking Protocol

- Report interleaved **A/B measurements** against `master` on the same binary configuration (same prompt/seed/resolution, same thermal regime).
- Discard changes that tie within noise or regress peak VRAM without a clear throughput gain.
- Never commit build directories (`build/`), temporary `.safetensors` checkpoints, large uncompressed raw PNGs (`> 1.5 MB`), personal filesystem paths, tokens, or private hostnames.

## Pull Request Checklist

- [ ] `cmake --build` completes with `0` warnings across target architectures (`86;120`, plus `80` for kernel changes).
- [ ] `nm -D` confirms no unintended exported symbols.
- [ ] `cuobjdump -res-usage` confirms `0` `LOCAL` and no new `STACK` spills.
- [ ] `test_fwht256` passes (`max_abs_err = 0.0`, `max_qdiff = 0`, `cos = 1.0`).
- [ ] Determinism (`run1 == run2` SHA-256) and golden parity checks pass.
- [ ] Out-of-source build used (`git status` clean, no large binaries added).
