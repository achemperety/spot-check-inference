# Session 8: kernel round 5 (commit 4ba4c21) against round 4

2x Tesla T4, 2026-12-22. Seconds for the job of 32 requests, E2, GPU 0, versions in turns (`ab.json`: 16 rounds of 2 pairs each, 77 °C, 66.3 W).

| Version | Commit | P | D | J | J against the one before (median of paired ratios) |
| --- | --- | --- | --- | --- | --- |
| Round 4 | be0b236 | 0.988 | 1.101 | 2.089 | |
| Round 5 | 4ba4c21 | 0.988 | 1.096 | 2.084 | −0.1% |

Round 5: a sixth fewer instructions in the attention, warps with four tiles of rows, and loads of whole groups without look-ahead. None of it matters.

**This card is slower than the one of session 7**: the same round 4 kernels need 0.988 / 1.101 / 2.089 here and 0.858 / 1.033 / 1.890 there, at the same temperature and
power limit, because this chip holds only 690 MHz in the prefill and that one 810. Absolute times from different sessions differ by up to 15% for that reason alone;
only ratios taken in turns on one card mean anything.

Correctness: `kernels_gpu*.json` 0 differing integers on both cards, `roots_gpu*.json` 1,632 of 1,632 golden roots.
