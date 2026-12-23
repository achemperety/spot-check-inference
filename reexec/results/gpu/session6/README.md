# Session 6: kernel round 3 (commit e0604d0)

2x Tesla T4, 2026-12-22. Seconds for the job of 32 requests, medians of 4 pairs, GPU 0. Exploratory.

| What | P | D | J | Clock (MHz) | Temperature |
| --- | --- | --- | --- | --- | --- |
| Before: kernels of round 2 (commit 7e579c2), E2 | 0.889 | 1.144 | 2.033 | 900 | 74 °C |
| Round 3, first settings, E2 | 1.002 | 1.132 | 2.134 | 765 | 81 °C |
| Fastest kernel per matrix, E2 | 0.921 | 1.112 | 2.034 | 810 | 78 °C |
| Chosen, E2 | 0.914 | 1.103 | 2.017 | 810 | 77 °C |
| Chosen, E0 / E1 | 0.897 / 0.898 | 1.099 / 1.097 | 1.996 / 1.995 | 825 | 77 °C |
| Same engine, int8 products only, E2 | 1.201 | 1.142 | 2.343 | 840 | 76 °C |
| Same engine, plain FP16 products that round, E0 | 0.825 | 1.401 | 2.225 | 930 | 77 °C |

**What this session taught.** The card is at its 70 W limit in both phases, and the clock it can hold falls with the chip's temperature: 900 MHz at
74 °C, 810 at 78 °C, 765 at 81 °C. Numbers taken one after the other therefore cannot be compared to a few percent, and the gain of round 3 cannot be read from this table.
From round 4 on, versions and settings take turns block by block (`gpu/ab.py`, `gpu/tune.py`).

Correctness: `kernels_gpu*.json` 0 differing integers on both cards, `roots_gpu*.json` 1,632 of 1,632 golden roots.

vLLM 0.18.1, FlashInfer attention, one-step prefill: 0.779 / 1.868 / 2.647 with CUDA graphs, 0.752 / 2.306 / 3.058 without. Its kernels fill the time: 0.780 s of
GPU work in the prefill and 2.659 s in the whole job (`busy` in `vllm_choice.json`), so R16 and R16g will be nearly equal.

`limits_gpu0.json`: tensor cores alone 22.3 T MAC/s in FP16 and 39.2 in int8, memory reads 236 GB/s, L2 reads 1.10 TB/s, all of them at the power limit; one launch
costs 2.4 µs.
