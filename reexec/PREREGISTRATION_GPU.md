# Pre-registration 2: speed of exact serving on a T4

Written 2026-12-22 (UTC), before any code of this project ran on a GPU. This file is locked once committed:
it is never edited, amended, rebased or squashed. Every departure from it goes into `DEVIATIONS.md`, written
before the run it affects. `PREREGISTRATION.md` (stage 1) stays as it is.

Every number about speed below is a **HYPOTHESIS**. "Exact" means the integer TinyLlama-1.1B of stage 1
(recipe `C_pt_rms`), producing bit for bit the rows that `results/golden_roots.json` commits to.

## 1. What was known when this was written

None of this was measured here. Published figures for the Tesla T4 (Jia et al., arXiv 1903.07486, at 1,590 MHz):

| Quantity | Value |
| --- | --- |
| Matrix multiply, FP16 | 41.6 TFLOPS, so 20.8 T multiply-adds per second (T MAC/s); nominal peak 65 TFLOPS |
| Matrix multiply, int8 | 74.9 TOPS, so 37.5 T MAC/s; nominal peak 130 TOPS |
| Memory bandwidth | 220 GiB/s measured (236 GB/s), 320 GB/s nominal |
| Power limit | 70 W; clocks fall under sustained matrix multiplies |

Other published figures: the vLLM documentation states "up to a 1.6x" throughput gain for FP8. An H100 SXM has
989 TFLOPS in FP16 and 1,979 in FP8 and int8 (dense), so int8 runs at twice the FP16 rate on both cards.

Operation counts of the workload in section 2, computed from the model's shapes:

| Quantity | FP16 | Exact |
| --- | --- | --- |
| Prefill, 8,192 tokens | 7.94 T MAC in FP16 | 23.8 T MAC in int8 (three digit products) |
| Decode step at batch 32, weight bytes read | 2.07 GB | 1.29 GB (weights packed to 10 bits) |
| Floor of the prefill at the published rates | 0.38 s | 0.64 s |
| Floor of a decode step at the published bandwidth | 8.8 ms | 5.5 ms |
| Keccak-f permutations | none | 5.98 M for the prefill, 2.97 M for the decode |

So the hardware alone gives a ratio of 1.5 to 1.7 in prefill (compute bound) and about 0.63 in decode
(memory bound). Anything below 0.63 in decode can only come from overhead inside vLLM.

## 2. Setup fixed here

| Item | Choice |
| --- | --- |
| Hardware | Kaggle Notebooks, 2x NVIDIA T4, free quota only. Speed is decided on GPU 0; GPU 1 is a replication |
| Workload | TinyLlama-1.1B, 32 requests at once, prompts of 256 tokens (`prompt_for(tok, 288, i)`, i = 0 to 31), 128 generated tokens each, greedy, end-of-sequence ignored |
| Exact configurations | E0: no capture. E1: every row the trace needs is kept (attention outputs with exponents, last hidden rows; K and V are the cache itself). E2: E1 plus all leaves and trees of scheme v2, 32 roots delivered |
| Baseline | vLLM, FP16 weights and activations, the same card and prompts given as token ids. Prefix caching off (prompts repeat), text decoding off, context limit 512 |
| Choice of baseline | The newest vLLM release that runs unpatched on this card, up to two older ones, CUDA graphs on or off, prefill in one step or in vLLM's default chunks. The variant with the shortest whole job on tuning runs is the baseline |
| P (prefill) | Wall-clock time of a job that generates 1 token per request, from the call with token ids in host memory until all results are in host memory (tokens; in E2 also the 32 roots) |
| J (job) | The same with 128 tokens per request. Every step's 32 tokens reach the host before the next step starts |
| D (decode) | J - P: 127 steps |
| Repetitions | 2 warm-up jobs, then two blocks of 10 pairs (P, J) per system, blocks alternating between exact and vLLM. Medians decide; minimum and maximum are reported |
| **R16** | time of E2 / time of vLLM FP16, for P, D and J |
| R16g | time of E2 / GPU-busy time of vLLM (sum of its kernel durations from a profiler). Shows how much of R16 is overhead of vLLM's host code |
| Validity | A timed exact run counts only if its tokens, and in E2 its 32 roots, equal those of the CPU engine |
| Kernel effort | Ends after 8 GPU-hours of tuning, or when two rounds in a row gain less than 3% of J. Each round is logged with before and after numbers and is exploratory |
| Final run | One run on a frozen commit decides PASS or FAIL. Repeated only if the session itself is lost |
| Budget | At most 20 GPU-hours in total |

## 3. Correctness, before any speed is measured

| ID | Check | PASS if |
| --- | --- | --- |
| C1 | Every GPU kernel against the CPU reference: random operands and the extremes, for every weight shape in use, row counts 1 to 8,192 including counts that are not multiples of a tile, every padding case; the matrix products, shifts and recombination, softmax with its division, argmax with ties, the block transform, leaf packing and the hash | 0 differing integers |
| C2 | All 136 golden roots (128 prompts of 128 tokens, 8 greedy requests of 96 + 32) at batch sizes 1, 8 and 32, on both T4s, (a) in batches of golden requests only, (b) mixed with other requests of other lengths that start and end at other steps (at batch size 1: in a slot that another request used before) | 1,632 of 1,632 roots equal (136 x 3 x 2 x 2) |
| C3 | Argmax digests of the 128 prompts and the 8 x 32 generated tokens in the same runs | all equal |
| C4 | Tokens and roots of the 32 speed requests against the CPU engine | all equal |

If any root differs, speed is not measured until the cause is found and reported.

## 4. Predictions

A value outside its interval is a FAIL in either direction.

| ID | Metric | Prediction | PASS if |
| --- | --- | --- | --- |
| G1 | R16, prefill | 2.2 | 1.6 to 3.2 |
| G2 | R16, decode | 0.55 | 0.35 to 0.95 |
| G3 | R16, whole job (256 + 128) | 0.92 | 0.65 to 1.4 |
| G4 | The same ratio without hashing (E1 / vLLM), prefill and decode | 2.17 and 0.54 | 1.57 to 3.15, and 0.34 to 0.94 |
| G5 | Share of E2 time spent on hashing, (E2 - E1) / E2, prefill and decode | 1.5% and 1.2% | each at most 4% |
| G6 | Share of E1 time spent on capture, (E1 - E0) / E1, prefill and decode | 0.8% and 0.3% | each at most 2% |
| G7 | R16g, prefill and decode | 2.25 and 0.75 | 1.6 to 3.3, and 0.5 to 1.2 |
| G8 | E2: P and D | 1.4 s and 1.2 s | 1.0 to 2.0 s, and 0.9 to 1.7 s |
| G9 | vLLM FP16: P and D | 0.63 s and 2.2 s | 0.5 to 0.95 s, and 1.6 to 3.4 s |
| G10 | R16 on GPU 1 against GPU 0, for P, D and J | equal | within 10% |

How the predictions were formed: exact prefill at 75% of the published int8 rate with throttled clocks (1.13 s) plus
0.25 s for attention, norms and memory passes; exact decode step 5.5 ms of weight reads, 1 ms of cache reads, 2 ms for
the other kernels; vLLM prefill 0.48 s of matrix products plus 0.15 s; vLLM decode step 12.5 ms on the GPU plus 5 ms of
host code; hashing at 250 to 400 M permutations per second.

## 5. From R16 to the thresholds of report section 9 (HYPOTHESIS)

Section 9 defines R against vLLM in FP8 on one modern card: continue if R <= 1.5, stop if R > 1.9, in between only
decode-heavy traffic. A T4 has no FP8, so R is not measured here. The mapping is

    R8 = R16 x s,   s = (vLLM speed in FP8) / (vLLM speed in FP16) on an H100

It assumes that the ratio of exact to FP16 time carries over from the T4 to the H100, because int8 runs at twice the
FP16 rate on both. That assumption is untested. s lies between 1 and 2 (FP8 halves the bytes and doubles the rate); the
working value is s = 1.6, the figure in vLLM's documentation.

| Zone | R16 | Meaning |
| --- | --- | --- |
| Continue, for any s | up to 0.75 | R8 <= 1.5 even at s = 2 |
| Continue | 0.75 to 0.94 | R8 <= 1.5 at s = 1.6 |
| Decode-heavy only | 0.94 to 1.19 | R8 between 1.5 and 1.9 at s = 1.6 |
| Stop | 1.19 to 1.9 | R8 > 1.9 at s = 1.6 |
| Stop, for any s | above 1.9 | R8 > 1.9 even at s = 1 |

- The zone is read for prefill, decode and the whole job. The whole job decides for this traffic; prefill and decode say
  which other traffic is viable.
- To avoid crediting the exact engine with vLLM's host overhead, the zone is taken from the larger of R16 and R16g.
- Predicted: prefill in "stop, for any s"; decode at the edge of "continue, for any s" (R16g 0.75); the whole job, with
  R16g about 1.18, at the upper edge of "decode-heavy only".

A later FP8 measurement on an H100 replaces this section entirely.

## 6. What this measurement cannot show

- Speed against FP8, or on any card other than a T4.
- Determinism across GPU generations: both cards are the same type. Equal roots on two T4s and on CPUs say nothing about
  Ampere, Hopper or AMD tensor units.
- Behaviour of a serving scheduler under load: the exact engine here runs a fixed batch.
