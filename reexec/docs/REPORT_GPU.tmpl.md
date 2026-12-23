# Exact integer serving against vLLM FP16 on a Tesla T4

{{DATE}} · repository `intllm-verify`, measured commit `{{COMMIT}}` · Kaggle, 2x Tesla T4, free quota, {{HOURS}} of 20 GPU-hours used

**V** = VERIFIED: measured or tested in this repository. **H** = HYPOTHESIS. Sections 2 to 4 and 6 to 8 report measurements and tests: what is not marked there is **V**. Section 5 is **H** throughout.

## 1. Verdict

{{VERDICT}}

| Question | Answer | |
| --- | --- | --- |
| Do the GPU kernels compute the CPU engine's integers? | Yes. Golden roots {{C2}}; {{C1}} | V |
| What do capture and hashing add? | {{CAPJ}} and {{HASHJ}} of the job | V |
| Is R16 low because of vLLM's host code? | Hardly. Against the time its kernels keep the GPU busy, the ratios are {{GP}}, {{GD}} and {{GJ}} | V |
| What does exactness cost? | {{EXACT}} | V |
| What limits speed? | The card's 70 W, in both phases (section 6) | V |
| Predictions | {{NPASS}} of {{NTOT}} PASS, {{NFAIL}} FAIL: {{FAILS}} (section 3) | |
| Is determinism across GPU generations shown? | **No. Both cards are the same type, Tesla T4.** Equal roots on two of them say nothing about other generations | |

## 2. What was measured

| Item | |
| --- | --- |
| Model | TinyLlama-1.1B in integers, recipe `C_pt_rms` of stage 1, unchanged; same file, by SHA-256, as the golden roots belong to |
| Exact engine | Own CUDA kernels, `gpu/ivg.cu`; weights packed to 10 bits, 1.29 GB. E0: no capture. E1: every row the trace needs is kept. E2: E1 plus all leaves and trees of scheme v2, 32 roots delivered |
| Baseline | vLLM {{VLLM}} in FP16, the fastest of {{NVARIANTS}} variants from three releases (section 8) |
| Job | 32 requests at once, 256-token prompts, 128 greedy tokens each, the same token ids for both, end-of-sequence ignored |
| P, J, D | P: job with 1 token per request. J: with 128. D = J − P: 127 decode steps. Wall clock, from the call to the results in host memory |
| Final run | One session on a frozen commit. Per card: 2 warm-ups, then two blocks of 10 pairs (P, J) per system, blocks alternating. Medians. GPU 0 decides, GPU 1 replicates |

## 3. Results against the pre-registration

`PREREGISTRATION_GPU.md`: commit `e9c3499e`, unedited, written before any code ran on a GPU. The measured values are **V**.

{{TABLE}}

{{FAILTEXT}}

## 4. All times

Seconds, median (minimum to maximum of 20 jobs).

{{TIMES}}

{{TIMESTEXT}}

Not registered, from the same session, configurations in turns, median of 10:

{{EXTRAS}}

## 5. From R16 to FP8 (HYPOTHESIS)

Registered mapping: R8 = s · the larger of R16 and R16g, where s is vLLM's speed in FP8 over its speed in FP16 on an H100. It lies between 1 and 2; the working value is 1.6, from vLLM's documentation. Continue up to R8 = 1.5, stop above 1.9, in between only decode-heavy traffic.

{{ZONES}}

{{SECOND}}

## 6. Where the time goes, and what limits it

{{SPLIT}}

{{LIMITS}}

## 7. The kernels: before and after

{{ROUNDS}}

## 8. Choice of the baseline

{{BASELINE}}

## 9. What a later H100 FP8 measurement must add

{{H100}}

## 10. Limits, incidents, deviations

{{CAVEATS}}

## 11. Reproducing it

{{REPRO}}
