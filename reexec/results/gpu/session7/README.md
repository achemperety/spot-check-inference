# Session 7: kernel round 4 (commit be0b236), and all four rounds against each other

2x Tesla T4, 2026-12-22. Seconds for the job of 32 requests, E2, GPU 0. The versions took turns, block by block (`ab.json`: 8 rounds of 2 pairs each, 77 °C, 67.5 W).

| Version | Commit | P | D | J | J against the one before (median of paired ratios) |
| --- | --- | --- | --- | --- | --- |
| Round 1 | 05ba5c9 | 1.304 | 1.519 | 2.823 | |
| Round 2 | 7e579c2 | 0.889 | 1.167 | 2.056 | −27.1% |
| Round 3 | e0604d0 | 0.904 | 1.121 | 2.025 | −1.5% (prefill +1.8%) |
| Round 4 | be0b236 | 0.858 | 1.033 | 1.890 | −6.9% |

All rounds use weights in one format only (10 bits per weight, on the card once).

Round 4 (`tune.json`, every number from candidates in turns): short block ends (four results per store, right shifts only) help the prefill; warps with two tiles of
rows help the decode (gate-up product 3.26 to 2.77 ms per step). Not kept, because they gain nothing: two or four warps per head group, other chunk sizes, reading ahead.
Configurations in turns: E2 0.853 / 1.040 / 1.893, E1 0.843 / 1.033 / 1.876, E0 0.839 / 1.032 / 1.872, E2 with int8 products only 1.119 / 1.264 / 2.383, E0 with plain FP16
products that round 0.783 / 1.329 / 2.112. Clock and power: prefill 810 MHz at 68.4 W, decode 945 MHz at 67.0 W.

Correctness: `kernels_gpu*.json` 0 differing integers on both cards, `roots_gpu*.json` 1,632 of 1,632 golden roots.
