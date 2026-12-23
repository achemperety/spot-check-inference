# Session 1: first run on a GPU (commit 63e4c70)

2x Tesla T4, 2026-12-22. Correctness before any speed. 0 of 2,137,501,016 integers in 509,502 kernel cases differ from the CPU reference (`kernels_gpu*.json`, both cards
together). All 1,632 golden roots and all digests and tokens are equal (`roots_gpu*.json`). The matrix products still ran on the int8 tensor cores.
