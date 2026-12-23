# Exact integer serving against vLLM FP16 on a Tesla T4

2026-12-22 · repository `intllm-verify`, measured commit `ded15b7` · Kaggle, 2x Tesla T4, free quota, 4.8 of 20 GPU-hours used

**V** = VERIFIED: measured or tested in this repository. **H** = HYPOTHESIS. Sections 2 to 4 and 6 to 8 report measurements and tests: what is not marked there is **V**. Section 5 is **H** throughout.

## 1. Verdict

On a T4, exact serving that keeps and hashes every committed row takes **0.96 times** as long as vLLM FP16 in prefill, **0.54 times** in decode and **0.67 times** for the whole job (R16). **V**
All 1,632 golden roots match bit for bit, on both cards. **V**

The registered mapping to FP8 puts this traffic into the zone "continue, for any s", prefill alone into "decode-heavy only", decode alone into "continue, for any s"; s is the gain that vLLM gets from FP8. **H**
The mapping is kind to the exact engine, because vLLM's decode is weak on this old card. A second estimate that does not use vLLM's times gives R8 of about 1.56 for this job and 1.87 for prefill alone (section 5), where 1.5 is the limit for "continue" and 1.9 the one for "stop". **H**
**I would make the FP8 measurement on an H100, and treat its outcome as open.**

| Question | Answer | |
| --- | --- | --- |
| Do the GPU kernels compute the CPU engine's integers? | Yes. Golden roots 1,632 of 1,632 equal; 0 of 4,488,005,948 integers in 525,174 cases differ | V |
| What do capture and hashing add? | 0.3% and 0.8% of the job | V |
| Is R16 low because of vLLM's host code? | Hardly. Against the time its kernels keep the GPU busy, the ratios are 0.99, 0.55 and 0.69 | V |
| What does exactness cost? | Against the same engine with ordinary FP16 products, which round: +6% time in prefill, −23% in decode, because it reads 10 bits per weight and not 16 | V |
| What limits speed? | The card's 70 W, in both phases (section 6) | V |
| Predictions | 10 of 14 PASS, 4 FAIL: G1, G4, G7, G8 (section 3) | |
| Is determinism across GPU generations shown? | **No. Both cards are the same type, Tesla T4.** Equal roots on two of them say nothing about other generations | |

## 2. What was measured

| Item | |
| --- | --- |
| Model | TinyLlama-1.1B in integers, recipe `C_pt_rms` of stage 1, unchanged; same file, by SHA-256, as the golden roots belong to |
| Exact engine | Own CUDA kernels, `gpu/ivg.cu`; weights packed to 10 bits, 1.29 GB. E0: no capture. E1: every row the trace needs is kept. E2: E1 plus all leaves and trees of scheme v2, 32 roots delivered |
| Baseline | vLLM 0.18.1 in FP16, the fastest of 9 variants from three releases (section 8) |
| Job | 32 requests at once, 256-token prompts, 128 greedy tokens each, the same token ids for both, end-of-sequence ignored |
| P, J, D | P: job with 1 token per request. J: with 128. D = J − P: 127 decode steps. Wall clock, from the call to the results in host memory |
| Final run | One session on a frozen commit. Per card: 2 warm-ups, then two blocks of 10 pairs (P, J) per system, blocks alternating. Medians. GPU 0 decides, GPU 1 replicates |

## 3. Results against the pre-registration

`PREREGISTRATION_GPU.md`: commit `e9c3499e`, unedited, written before any code ran on a GPU. The measured values are **V**.

| ID | Metric | Predicted | PASS if | Measured | Verdict |
| --- | --- | --- | --- | --- | --- |
| C1 | Kernels against the CPU reference, both cards | 0 differing | 0 | 0 of 4,488,005,948 integers in 525,174 cases differ | PASS |
| C2 | Golden roots at batch 1, 8, 32, alone and mixed, both cards | all | 1,632 of 1,632 | 1,632 of 1,632 equal; 0 of the other requests' roots differ | PASS |
| C3 | Argmax digests and generated tokens in the same runs | all | all | 1,680 of 1,680 equal | PASS |
| C4 | Tokens and roots of every timed run | all | all | all equal (a timed run aborts otherwise) | PASS |
| G1 | R16, prefill | 2.2 | 1.6 to 3.2 | 0.96 | **FAIL** |
| G2 | R16, decode | 0.55 | 0.35 to 0.95 | 0.54 | PASS |
| G3 | R16, whole job | 0.92 | 0.65 to 1.4 | 0.67 | PASS |
| G4 | Without hashing: prefill, decode | 2.17, 0.54 | 1.57 to 3.15, 0.34 to 0.94 | 0.95, 0.54 | **FAIL** |
| G5 | Share of time spent on hashing: prefill, decode | 1.5%, 1.2% | each at most 4% | 1.5%, 0.3% | PASS |
| G6 | Share of time spent on capture: prefill, decode | 0.8%, 0.3% | each at most 2% | 0.6%, 0.0% | PASS |
| G7 | R16g (against vLLM's GPU-busy time): prefill, decode | 2.25, 0.75 | 1.6 to 3.3, 0.5 to 1.2 | 0.99, 0.55 | **FAIL** |
| G8 | Exact, E2: P, D in seconds | 1.4, 1.2 | 1.0 to 2.0, 0.9 to 1.7 | 0.817, 1.030 | **FAIL** |
| G9 | vLLM FP16: P, D in seconds | 0.63, 2.2 | 0.5 to 0.95, 1.6 to 3.4 | 0.850, 1.909 | PASS |
| G10 | R16 on GPU 1 against GPU 0: P, D, J | equal | within 10% | -4.1%, -2.7%, -2.9% | PASS |

**G1, G4, G7, G8 fail for one reason: the exact prefill is faster than I predicted.** I had counted three int8 products per matrix product, as the task describes. The FP16 tensor cores compute the same exact integers in one (deviations 16 and 17). With int8 products only, R16 would be 1.42 in prefill, 0.60 in decode and 0.85 for the job. The error is in the favourable direction; the predictions were still wrong.

## 4. All times

Seconds, median (minimum to maximum of 20 jobs).

| System | GPU 0: P | D | J | GPU 1: P | D | J |
| --- | --- | --- | --- | --- | --- | --- |
| E0 | 0.799 (0.784 to 0.846) | 1.027 | 1.826 (1.803 to 1.889) | 0.829 (0.710 to 0.887) | 1.039 | 1.868 (1.686 to 1.972) |
| E1 | 0.804 (0.788 to 0.842) | 1.027 | 1.832 (1.811 to 1.895) | 0.836 (0.712 to 0.893) | 1.037 | 1.873 (1.686 to 1.984) |
| E2 | 0.817 (0.801 to 0.853) | 1.030 | 1.847 (1.827 to 1.912) | 0.845 (0.720 to 0.913) | 1.042 | 1.887 (1.701 to 2.003) |
| vLLM FP16 | 0.850 (0.843 to 0.860) | 1.909 | 2.759 (2.743 to 2.777) | 0.917 (0.803 to 0.932) | 1.984 | 2.901 (2.758 to 2.933) |
| **R16** | **0.96** | **0.54** | **0.67** | **0.92** | **0.53** | **0.65** |

Throughput on GPU 0: E2 10,028 prompt tokens and 3,944 generated tokens per second; vLLM 9,639 and 2,129. Every block on GPU 0 ran at 77 °C (median).

**My set-up did not slow vLLM down.** In the final run vLLM needed 2.759 s for the job; in the runs that chose it as the baseline, on other cards, 2.647 and 2.663 s.
In two later sessions undisturbed vLLM took turns with vLLM as in the final run (profiler configured, clock sampled, exact engine loaded next to it). That set-up cost at most 0.6% of P and 0.3% of J, and no other condition tested more than 1.2%. The cards differ; R16 hardly does:

| T4 | vLLM, J | E2, J | R16: P | D | J |
| --- | --- | --- | --- | --- | --- |
| Final run, GPU 0 (decides) | 2.759 | 1.847 | 0.96 | 0.54 | 0.67 |
| Final run, GPU 1, second pair of blocks, 77 °C | 2.924 | 1.951 | 0.96 | 0.53 | 0.67 |
| Session 11, exploratory | 3.037 | 2.048 | 0.97 | 0.54 | 0.68 |
| Session 12, exploratory | 2.836 | 1.913 | 0.96 | 0.54 | 0.67 |

GPU 1 was still cool at first: its first exact block ran at 67 °C, vLLM's at 74 °C. That is why the medians over both pairs of blocks favour the exact engine there.

Not registered, from the same session, configurations in turns, median of 10:

| Configuration | GPU 0: P | D | J | GPU 1: P | D | J |
| --- | --- | --- | --- | --- | --- | --- |
| E2, as above | 0.817 | 1.032 | 1.848 | 0.887 | 1.071 | 1.958 |
| E0, as above | 0.801 | 1.025 | 1.826 | 0.874 | 1.064 | 1.938 |
| E2, matrix products as three int8 digit products | 1.204 | 1.139 | 2.343 | 1.334 | 1.231 | 2.565 |
| E0 with ordinary FP16 products, which round (yardstick) | 0.753 | 1.329 | 2.082 | 0.822 | 1.352 | 2.173 |
| R16 with int8 products only (that E2 over vLLM of the registered run) | 1.42 | 0.60 | 0.85 | 1.45 | 0.62 | 0.88 |

## 5. From R16 to FP8 (HYPOTHESIS)

Registered mapping: R8 = s · the larger of R16 and R16g, where s is vLLM's speed in FP8 over its speed in FP16 on an H100. It lies between 1 and 2; the working value is 1.6, from vLLM's documentation. Continue up to R8 = 1.5, stop above 1.9, in between only decode-heavy traffic.

| Phase | R16 | R16g | R8, registered mapping | Zone | R8, second estimate |
| --- | --- | --- | --- | --- | --- |
| prefill | 0.96 | 0.99 | 1.59 | decode-heavy only | 1.87 |
| decode | 0.54 | 0.55 | 0.88 | continue, for any s | 1.37 |
| whole job | 0.67 | 0.69 | 1.10 | continue, for any s | 1.56 |

**The second estimate does without vLLM's times.** The registered mapping assumes that the ratio carries over from a T4 to an H100. Two facts speak against that, both in the unfavourable direction:

- On an H100, exact FP16 products run at half the FP8 rate and read 1.25 times the bytes. On the T4 they run at the baseline's rate and read 0.63 times its bytes.
- vLLM's decode is far from what the T4 can do. My engine with ordinary FP16 products reads the same bytes as vLLM and decodes in 1.33 s; vLLM needs 1.91 s.

So I take that engine and assume that FP8 halves the time of each matrix product and changes nothing else: 0.437 s for the prefill, 0.751 s for the decode, 1.188 s for the job. E2 against it gives the last column: this job would be in the band where only decode-heavy traffic is worth pursuing. The estimate keeps my integer norms, attention and activation; a floating-point server may be quicker there.

## 6. Where the time goes, and what limits it

| Part of E2, GPU 0 | Prefill, ms | Share | Decode, ms per step | Share |
| --- | --- | --- | --- | --- |
| Matrix products | 671.6 | 82.0% | 6.52 | 74.5% |
| Attention with the K and V cache | 63.8 | 7.8% | 1.19 | 13.6% |
| Norms | 26.9 | 3.3% | 0.59 | 6.8% |
| Activation and block transform | 40.9 | 5.0% | 0.41 | 4.7% |
| Capture: last row (the rest is inside the attention) | 0.4 | 0.0% | 0.01 | 0.1% |
| Hashing: leaves and trees | 14.5 | 1.8% | 0.01 | 0.1% |
| Embedding, argmax | 0.5 | 0.1% | 0.02 | 0.3% |
| Sum | 819 |  | 8.75 |  |

For this table every kernel is followed by a wait, about 4 µs each. Without waits the prefill takes 817 ms and a decode step 8.11 ms.

**The power limit decides.** The exact engine draws 67 W in prefill and 67 W in decode, of 70 W allowed, and the clock settles at 825 and 975 MHz, of 1,590 possible. vLLM draws 67 W as well. **V**
Every joule counts, whichever unit spends it: fewer instructions and fewer loads per product helped, reading ahead to keep the memory busy did not. The prefill's products run at 11.8 T/s; NVIDIA's own FP16 library
reached 13.0 in another session. In decode, reading the weights alone takes 5.5 to 5.7 of the 8.1 ms per step. **V**

| What this card type sustains on its own | Rate | The exact engine |
| --- | --- | --- |
| FP16 tensor cores, operands in registers | 21 to 22 T products/s | 11.8 T/s in the prefill's matrix products |
| cuBLAS in FP16, the same shapes | 13.0 T products/s in prefill, 12.1 ms per decode step | 6.5 ms per decode step |
| Reading memory, nothing else | 225 to 236 GB/s | 198 GB/s of weights in the decode's matrix products |
| Starting a kernel | 2.4 to 2.9 µs | 181 kernels per decode step |
| Hashing on Kaggle's 4 CPU cores | 1.79 s per job | 15 ms on the GPU, so it stays there |

Those rates come from other sessions, and two T4s are not equally fast: the same kernels held 690 MHz on one card and 810 on another, at the same temperature. Only ratios taken in turns on one card can be trusted to a few percent.

## 7. The kernels: before and after

Seconds P / D / J of E2 on GPU 0. Every variant tried is recorded in `results/gpu/session*/`; each session has a README.

| Round | Change | Before | After | J | Session |
| --- | --- | --- | --- | --- | --- |
| 0 | K and V cache packed to 12 and 10 bits | 1.545 / 2.904 / 4.449 | 1.530 / 2.855 / 4.384 | −1.5% | 3, not in turns |
| 1 | First version on the card (int8 products); then the weights of the next 64 columns loaded ahead, and a kernel shape per matrix | 1.357 / 2.722 / 4.079 | 1.344 / 1.558 / 2.903 | −28.8% | 2, not in turns |
| 2 | Exact products on the FP16 tensor cores instead of three int8 products; small matrices split over their columns; a decode attention that keeps a row in one block | 1.304 / 1.519 / 2.823 | 0.889 / 1.167 / 2.056 | −27.1% | 7 |
| 3 | Operands of 64 columns loaded at once in decode; one 16-byte load per lane; cheaper norm | 0.889 / 1.167 / 2.056 | 0.904 / 1.121 / 2.025 | −1.5% | 7 |
| 4 | Short way out of a block: four results per store, right shifts only; two tiles of rows per warp in decode | 0.904 / 1.121 / 2.025 | 0.858 / 1.033 / 1.890 | −6.9% | 7 |
| 5 | A sixth fewer instructions in the attention; loads without look-ahead | 0.988 / 1.100 / 2.089 | 0.987 / 1.096 / 2.084 | −0.1% | 8 |
| 6 | Prefill products whose FP32 sums are watched, not emptied: twice the tiles per warp, fewer loads per product | 0.842 / 1.032 / 1.875 | 0.793 / 1.033 / 1.826 | −2.6% | 9 |

- From session 7 on, versions took turns on one card. Session 6 had shown why: the clock depends on the temperature (810 MHz at 78 °C, 765 at 81 °C).
- Tried and dropped: the library's matrix-load instruction, other chunk sizes, more warps per head group, reading the next matrix ahead, four tiles of rows per warp in decode (kept for the lm head only).
- The effort ended by the registered rule: rounds 5 and 6, two in a row, gained less than 3% of J.

**Why FP16 tensor cores give exact integers.** A 10-bit integer is an exact FP16 number. The product of two is an exact FP32 number of at most 2^18, and an FP32 sum stays exact while no partial sum passes 2^24, in any order of addition. The
Cauchy-Schwarz bound √Σw² · √Σx² over the columns ahead limits every such partial sum. The kernels take it from the weights and from each token's norm, and either empty the FP32 sums into int32 in time, or check that they are small enough
for the next columns. A CPU emulator runs the same source and stops at any product that could round in some order. With ten deliberately wrong bounds the tests failed ten times (`gpu/mutants.py`). **V**

## 8. Choice of the baseline

Registered rule: the newest release that runs unpatched and up to two older ones, CUDA graphs on or off, prefill in one step or in default chunks; the shortest whole job wins.

| vLLM | Variant | P | D | J | Session |
| --- | --- | --- | --- | --- | --- |
| 0.18.1 | FlashInfer attention, prefill in one step | 0.787 | 1.876 | 2.663 | 5 |
| 0.18.1 | FlashInfer attention, default chunks | 0.820 | 1.904 | 2.724 | 5 |
| 0.11.2 | FlashInfer attention, prefill in one step, async scheduling | 0.845 | 1.935 | 2.779 | 5 |
| 0.11.2 | FlashInfer attention, prefill in one step | 0.791 | 2.103 | 2.894 | 5 |
| 0.18.1 | FlashInfer attention, prefill in one step, CUDA graphs off | 0.752 | 2.306 | 3.058 | 6 |
| 0.35.0 | default attention, prefill in one step | 1.086 | 2.639 | 3.725 | 5 |
| 0.35.0 | default attention, default chunks | 1.150 | 2.716 | 3.866 | 5 |
| 0.18.1 | Triton attention, prefill in one step | 1.148 | 2.738 | 3.886 | 5 |
| 0.35.0 | default attention, prefill in one step, CUDA graphs off | 1.152 | 4.811 | 5.963 | 2 |

- 0.35.0 is the newest release. On this GPU type it refuses FlashInfer attention (its source calls FlashInfer broken on Turing for now) and falls back to Triton, and it runs Llama through its Transformers backend.
- In 0.18.1 FlashInfer works here: all 128 tokens equal those of the Triton variant in 28 of 32 requests and those of 0.35.0 in 29. Between any two releases or attention backends it is 26 to 30.
- vLLM ran unpatched. The linker got a folder with a link to `libcuda.so`, which Kaggle's image has only under its versioned name.
- 30 of the 32 first tokens equal those of the integer model: both systems run the same model.

## 9. What a later H100 FP8 measurement must add

| Measure | Why |  |
| --- | --- | --- |
| A new locked pre-registration | The limits of section 9 of `REPORT.md`, 1.5 and 1.9, then apply directly |  |
| All golden roots on that card, before any timing | First test on another GPU generation. The source compiles unchanged for `sm_90`; it has not run there | V: compiles. H: equal roots |
| vLLM in FP8 on the same card, newest release, same prompts | It gives R directly and replaces section 5 |  |
| A model of 7B or more, with golden roots from the CPU engine | TinyLlama would measure launches: reading its 1.29 GB takes 0.4 ms per step at 3.35 TB/s, and starting 181 kernels at 2.4 µs takes as long | H |
| Batches of 32, 128 and 512 | By data-sheet rates exact decode reads 1.25 times the bytes of FP8 up to about 185 requests at once, and needs twice the time from about 295 | H |
| Prefill and decode apart, two traffic mixes | In prefill the exact products run at half the FP8 rate at best, which alone is beyond the stop limit of 1.9. The verdict depends on the mix | H |
| A kernel round for that card | 50 MB of L2 cache instead of 4, and 700 W instead of 70, change the best shapes | H |
| int8 next to FP16 products | int8 runs at the FP8 rate there; three int8 products cost 1.5 times one in FP16 | H |
| Hashing again | It has to keep up with serving that is 10 to 20 times as fast | H |

## 10. Limits, incidents, deviations

- **Determinism across GPU generations is still untested: all cards are Tesla T4.** Kaggle gave each session two other cards; over all sessions the golden roots matched on 16 different T4s. That no step rounds is a reason to expect equal roots on other types (**H**), not evidence.
- **FP8 was not measured;** a T4 has none. Section 5 is an extrapolation.
- One model, one job shape, greedy decoding, equal prompt lengths, a fixed batch. The exact engine has no scheduler; vLLM's host code costs 3% of the job here.
- The integer model's agreement with the float model was not measured again.
- Not timed: copying the captured rows to the host, 28 MB per request, for a provider who keeps them instead of computing them again.
- **Session 4 failed and timed nothing.** The driver refused two new kernels that did not fit the card, my code did not notice, and the tests read old results. They reported the differences; now every launch is checked. Session 11 spent 40 minutes, a seventh of all GPU time, waiting for an installation from PyPI.
- Deviations of this stage: two, nos. 16 and 17 in `DEVIATIONS.md`, written before the final run: exact products on the FP16 tensor cores, and FP32 sums that are checked instead of emptied. No prediction, threshold or metric changed.
- All 15 Kaggle kernels are private: without a login their pages answer 404. No dataset was made, nothing was published, no paid service was used.

## 11. Reproducing it

| Step | Command |
| --- | --- |
| Tests without a GPU | `gpu/README.md`: build the emulator, then `gpu/test_kernels.py`, `gpu/test_roots.py --tiny`, `gpu/mutants.py` |
| A private Kaggle session | `python gpu/kaggle/build.py DIR SLUG 10_final.json --user KAGGLE_USER --gpu --internet --no-dataset --export --kernel-source intllm-verify-prepare`, then push `DIR` |
| Verdicts, tables, this report | `python gpu/evaluate.py && python gpu/tables.py && python gpu/render_report.py` |

Final run: `results/gpu/*.json`. Exploratory sessions: `results/gpu/session*/`.
