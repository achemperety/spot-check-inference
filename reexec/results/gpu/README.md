# Results of the GPU measurement

The files in this folder are those of the **final run** (commit `ded15b7`, session 10, 2026-12-22, 18:37 to 19:14 UTC, 2x Tesla T4). They alone decide PASS and FAIL.

| File | Content |
| --- | --- |
| `kernels_gpu*.json` | Check C1 on each card: cases, integers, differing integers per group of tests |
| `roots_gpu*.json` | Checks C2 and C3 with the kernels that were timed |
| `roots_int8_gpu*.json` | The same golden roots with the int8 matrix kernels only |
| `final_gpu*.json` | All times: `exact` and `vllm` are the alternating blocks, `vllm_busy` the profiler's sums, `extras` the comparisons outside the registration, `split` the time per kernel |
| `verdicts.json` | Written by `gpu/evaluate.py` |
| `refs.json` | Tokens and roots of the speed requests and of the "other" requests, computed on the CPU |
| `mutants.txt` | What the tests say to deliberately wrong bounds |

`session1` to `session9` are exploratory: correctness from the start, tuning rounds, choice of the baseline, limits of the card. `session11` and `session12`, after the final
run, check that its set-up did not slow vLLM down.
