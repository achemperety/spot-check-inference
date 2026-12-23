# Sessions 11 and 12: did the set-up of the final run slow vLLM down?

Exploratory, after the final run. There vLLM shared the card with the idle exact engine, had its profiler configured (not running), and `nvidia-smi` sampled the clock four times a
second. In the tuning runs that chose the baseline it had none of these, and it was faster: 2.65 to 2.66 s for the job against 2.76. `gpu/harness.py` lets the conditions take turns on one card.

Median of the paired ratios to plain vLLM, 8 to 10 rounds of 2 pairs per condition, P and J:

| Phase | Condition | Session 11 | Session 12 |
| --- | --- | --- | --- |
| vLLM alone | clock sampled | +0.2%, −0.3% | −0.2%, −0.1% |
| Two servers on the card | profiler configured | +0.1%, +0.2% | +0.3%, −0.1% |
| Two servers on the card | profiler configured, clock sampled | +1.2%, +1.1% | +0.4%, −0.1% |
| With the exact engine | profiler configured, clock sampled (as in the final run) | +0.1%, +0.3% | +0.6%, +0.3% |

**No: the set-up costs vLLM less than the noise.** The cards differ. Seconds for the job, and E2 against plain vLLM (P / D / J, median of paired ratios):

| | Card | vLLM | E2 | R16 |
| --- | --- | --- | --- | --- |
| Session 11, commit 8afa8c7 | GPU-72e44813 | 3.037 | 2.048 | 0.97 / 0.54 / 0.68 |
| Session 12, commit 2207ecb | GPU-699b7afb | 2.836 | 1.913 | 0.96 / 0.54 / 0.67 |
| Final run, for comparison | GPU-6eae8a6e | 2.759 | 1.847 | 0.96 / 0.54 / 0.67 |

Session 11 spent 40 minutes waiting for the installation of vLLM from PyPI. Since then installs have a time limit and stalled downloads are cut and resumed.
