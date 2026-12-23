# Session 9: kernel round 6 (commit 785536c) against round 5

2x Tesla T4, 2026-12-22. Seconds for the job of 32 requests, E2, GPU 0, versions in turns (`ab.json`: 16 rounds of 2 pairs each, 77 °C).

| Version | Commit | P | D | J | J against the one before (median of paired ratios) | Clock, power |
| --- | --- | --- | --- | --- | --- | --- |
| Round 5 | 4ba4c21 | 0.842 | 1.032 | 1.875 | | 825 MHz, 68.6 W |
| Round 6 | 785536c | 0.793 | 1.033 | 1.826 | −2.6% (prefill −5.9%) | 870 MHz, 68.2 W |

Round 6: in the prefill, the output, gate-up and down products run in `k_long`, a kernel without int32 sums. It watches its FP32 sums (deviation 17), so a warp has registers
for 4 x 4 tiles instead of 2 x 4 and loads each weight and operand less often. For q, k and v, whose sums are often large, the ordinary kernel stays faster (81 against 86 ms).

**The kernel effort ends here, by the registered rule:** two rounds in a row, 5 and 6, gained less than 3% of J.

The kernels chosen here (`tune.json`, `set`) are the ones of the final run (`gpu/settings.json`). In prefill they are as fast as the same engine with FP16 products that
round (0.774 against 0.794 s without capture, in turns). That yardstick still works in 2 x 4 tiles per warp; the final run adds one in 4 x 4 tiles, which is faster.

The int8 timings in this session are of no use: round 4 had pushed the small int8 kernels one register over a limit that halves the threads per block. Commit 4231994 repairs that.

Correctness: `kernels_gpu*.json` 0 differing integers of 1,832,098,032 on each card, `k_long` among the kernels; `roots_gpu*.json` 1,632 of 1,632 golden roots, still with the kernels of round 5.
