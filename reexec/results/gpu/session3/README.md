# Session 3: loads, packed cache, NVIDIA's library, hashing on the CPU (commit cf6c984)

2x Tesla T4, 2026-12-22. Seconds for the job of 32 requests, E2, medians of 5 pairs, one after the other. Exploratory.

| What | P | D | J |
| --- | --- | --- | --- |
| Loads through the library's matrix-load instruction (`speed_1_library_loads.json`) | 1.572 | 1.938 | 3.510 |
| Ordinary loads (`speed_2_cached_loads.json`) | 1.545 | 2.904 | 4.449 |
| The same, K and V cache packed to 12 and 10 bits (`speed_3_packed_cache.json`) | 1.530 | 2.855 | 4.384 |

The library loads won here. Round 1 (session 2) then made ordinary loads faster than both, with the next weights loaded ahead.

`blas_rates.json`: cuBLAS on the same shapes. FP16: 0.612 s for the prefill's products, 12.1 ms per decode step. int8 (one product, not three): 0.490 s and 7.5 ms.
`cpu_hash.json`: hashing the trace of the job on Kaggle's four CPU cores takes 1.79 s, against about 15 ms on the GPU. `roots_gpu*.json`: 1,632 of 1,632 golden roots.
