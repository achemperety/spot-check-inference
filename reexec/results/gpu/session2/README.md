# Session 2: kernel round 1 (commit ed245ca)

2x Tesla T4, 2026-12-22. `log_digest.txt` holds the lines of the log that matter; the result files of this session were not kept. Exploratory, one measurement after the other.

| What | P | D | J |
| --- | --- | --- | --- |
| First kernels, E2 | 1.357 | 2.722 | 4.079 |
| Weights of the next 64 columns loaded ahead, a kernel shape per matrix, E2 | 1.344 | 1.558 | 2.903 |

vLLM: FlashInfer attention could not start (the linker did not find `libcuda.so`; solved in session 5), xformers attention needs a newer GPU type, 0.35.0 with its defaults took 3.58 s and
5.96 s without CUDA graphs. The final comparison was tried once from end to end ("preliminary").
