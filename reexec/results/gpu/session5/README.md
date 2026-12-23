# Session 5: kernel round 2 (commit 7e579c2)

2x Tesla T4, 2026-12-22. Seconds for the job of 32 requests, medians of 4 pairs, GPU 0. Exploratory.

| What | P | D | J |
| --- | --- | --- | --- |
| Before: kernels of round 1 (commit in `before.json`), E2 | 1.313 | 1.526 | 2.839 |
| Round 2, first settings, E2 | 0.940 | 1.233 | 2.174 |
| Fastest kernel per matrix, E2 | 0.896 | 1.195 | 2.091 |
| One warp per head group in decode attention, E2 (chosen) | 0.900 | 1.168 | 2.067 |
| Reading 0.5 to 3 MB of the next matrix ahead | 0.896 to 0.902 | 1.163 to 1.193 | 2.064 to 2.092 (not kept) |
| Chosen, E0 / E1 / E2 in one row | 0.880 / 0.880 / 0.895 | 1.157 / 1.166 / 1.163 | 2.036 / 2.046 / 2.058 |
| Same engine, int8 products only, E2 | 1.200 | 1.191 | 2.391 |

Correctness: `kernels_gpu*.json` 0 differing integers on both cards, `roots_gpu*.json` 1,632 of 1,632 golden roots.

vLLM FP16 (`vllm_choice.json`), 3 pairs each:

| Version | Settings | P | D | J |
| --- | --- | --- | --- | --- |
| 0.18.1 | FlashInfer attention, prefill in one step | 0.787 | 1.876 | **2.663** |
| 0.18.1 | FlashInfer attention, default chunks | 0.820 | 1.904 | 2.724 |
| 0.11.2 | FlashInfer, one step, async scheduling | 0.845 | 1.935 | 2.779 |
| 0.11.2 | FlashInfer, one step | 0.791 | 2.103 | 2.894 |
| 0.35.0 | default attention, one step | 1.086 | 2.639 | 3.725 |
| 0.35.0 | default attention, default chunks | 1.150 | 2.716 | 3.866 |
| 0.18.1 | Triton attention, one step | 1.148 | 2.738 | 3.886 |
