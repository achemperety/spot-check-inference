Fourth GPU session (commit 161e3d6, 2026-12-22): the kernel tests failed, so nothing was timed. Cause, found from the pattern of the
differing cases: two kinds of launches did not fit the card and were refused by the driver, and the code did not look at the error, so
old results were read back.

- Attention rows with more than 384 keys asked for more than 48 KB of shared memory per block; the T4 grants up to 64 KB, but only after
  `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.
- One matrix kernel under test (2 x 2 tiles, 16 warps per block) needed 160 registers for 512 threads, more than an SM has.

Everything that was launched was equal to the CPU reference, including all products on the FP16 tensor cores. Since then every launch is
checked, the attribute is set, the kernel that does not fit is gone, and the emulator refuses blocks that ask for too much.
