# Pre-registration: zero-knowledge spot-check proofs for the integer TinyLlama-1.1B

Written 2026-12-22 (UTC), before any code of this system existed. First commit of the repository, never edited
afterwards. Every departure goes into `DEVIATIONS.md`.

## 1. What was known when this was written

**Read:** the prototype `intllm-verify` (REPORT, SPEC, pre-registration, engine, scheme v2, ERC-8535 contracts), the harness
`integer-llm-fidelity` at `ba71df9` with its published bounds and saturation counts, the READMEs of Sable (`4e77500`) and FlashProve
(`c0b9013`, v0.20.0), and section 8 of the Sable paper.

**Run on this machine** (2 cores, Intel Xeon 2.1 GHz with AVX-512 and AMX, 15 GB, no GPU): the prototype's test suite (30 passed), FlashProve's
stored example (accepted, and refused after a one-byte change).

**Known about feasibility:**

| Prover | CPU here | Kaggle T4 (sm_75, 16 GB) |
| --- | --- | --- |
| FlashProve | Verifier runs. The CPU prover asks for 20 GB of free memory; 15 GB are there | No: its Makefile compiles for `sm_90a` only |
| Sable | No CPU prover: the kernels are CUDA | Unknown. Kaggle's API has answered 429 so far |

Neither proves a single column, and neither proves this integer function. So the prover is written for this work, for the CPU, and **the target is the
full 1.1B model, not a smaller configuration**.

**Not known:** no proving time, commitment time, proof size or gas figure of this design had been measured. Every prediction below comes from operation counts and
the prototype's published timings.

## 2. Terms

| Term | Meaning |
| --- | --- |
| Column | Everything the model computes for one token position t, through all 22 layers, attention over all earlier positions included |
| Request (T) | T tokens, the last 32 generated; T − 1 columns |
| Serving time of a request | Provider time of the prototype's engine, 2 threads, no commitment, measured on the same day on the same machine |
| Serving time of a column | Serving time of the request divided by T − 1. In the prototype's report: 2.45 s and 19 ms at T = 128 (63 ms for a decoded token, 4.2 ms for a prefilled one) |
| Client profile | Proof parameters chosen for proving speed |
| Chain profile | Proof parameters chosen for size, used only when a proof has to go on-chain |

## 3. Design fixed here

A change to any line is a deviation.

| Item | Choice |
| --- | --- |
| Statement | For committed weights W and a committed request: the keys and values of column t follow from token t and the committed keys and values of columns 0..t−1, and (generated positions) token t+1 is the first argmax. Every integer exact |
| Public | Weight commitment, request commitment, t, tokens t and t+1, architecture and a few per-layer activation exponents. Hidden: weights, weight exponents, every activation, keys, values, logits |
| Field and proof | KoalaBear with its degree-4 extension; LogUp-GKR for all lookups, batched sumchecks, a hash-based polynomial commitment with Keccak-256 |
| Binding | The request commitment **is** a polynomial commitment to the key and value rows, made at serving time. No hash is computed inside the circuit |
| Weights | Committed once, hiding; opened by random linear combinations of rows |
| Zero knowledge | One-time pads on every prover message, random padding of every encoded row |
| Position 0 | The BOS column does not depend on the request. It is a constant of the model and is not proven again |
| Security target | 100 bits, counting proof of work, in the random oracle model, on proven proximity bounds only |
| Challenge | H(seed, request hash, commitment), H(seed) in the request, as in the prototype |

## 4. Predictions and thresholds

A missed threshold is reported as FAIL and is not re-run under another definition. "Reported" rows have no threshold. The verdict is taken once, on the final code.
Timings are medians of at least 3 runs with 2 threads.

### 4.1 Correctness and security tests

| ID | Metric | Prediction | PASS if |
| --- | --- | --- | --- |
| C1 | Honest columns of the 1.1B model rejected, at least 24 columns over T = 64, 128, 256, 512 | 0 | 0 |
| C2 | Keys and values recomputed by the prover against the prototype engine's | 0 differ | 0 |
| C3 | False statements, tampered witnesses and tampered proofs accepted, at least 40 kinds | 0 | 0 |
| C4 | Zero knowledge: (i) every message of the prover is masked by randomness used once; (ii) message values over at least 500 proofs of one statement are uniform (chi-square, level 0.001 after Bonferroni) | holds | holds |
| C5 | Solidity and native verifier give the same verdict on every honest and tampered proof tried | same | same |
| C6 | Columns t ≥ 1 of the 128 harness prompts (256 tokens each) that the circuit cannot express | ≤ 0.01% | ≤ 0.1% |

### 4.2 Proving time

| ID | Metric | Prediction (range) | PASS if | Reasoning |
| --- | --- | --- | --- | --- |
| P1 | One column alone in a proof, T = 128, client profile | 1.2 s (0.7 to 2.5): 62× a served column, 0.5× its request | ≤ 1.0× the serving time of its request | Two passes over 1.1 G weights at about 0.12 s each; 2.8 M lookups at 14 extension products each; 2 M committed witness values; 4 M for the folded weights |
| P2 | Each further column in the same proof (slope over 1, 2, 4, 8 columns) | 0.35 s (0.2 to 0.7): 18× a served column, 0.14× a request | ≤ 0.30× the serving time of a request | The passes over the weights are shared; lookups and witness are not |
| P3 | P1 against a decoded token; against a prefilled one | 19×; 285× | reported | |
| P4 | Peak memory of P1 | 8 GB | reported | Weights 2.2 GB, digit planes 2.2 GB, codeword on disk |
| P5 | One-time set-up of the weight commitment | 5 min | reported | |

### 4.3 Size, verification, gas

| ID | Metric | Prediction (range) | PASS if | Reasoning |
| --- | --- | --- | --- | --- |
| S1 | Proof size, client profile, one column, T = 128 | 0.7 MB (0.45 to 1.1) | ≤ 1.5 MB | Opened columns of the weight matrix dominate |
| S2 | Proof size, chain profile | 330 KB (260 to 420) | ≤ 419 KB | At 40 gas per byte, 419 KB is all that fits below the transaction cap |
| V1 | Client's verification, one thread | 40 ms (15 to 150) | ≤ 500 ms | |
| G1 | One transaction that checks one column proof of the 1.1B model through an ERC-8535 adapter | 13.5 M gas (10 to 16.8) | ≤ 16,777,216 (EIP-7825 cap) | Calldata at the EIP-7623 floor dominates |
| G2 | Same for the tiny test model | 6 M (3 to 9) | reported | |

### 4.4 Binding

| ID | Metric | Prediction (range) | PASS if |
| --- | --- | --- | --- |
| B1 | Commitment time at serving, native polynomial commitment, share of the request's serving time, T = 64, 128, 256, 512 | 1.5% (0.7 to 4) | ≤ 5% everywhere |
| B2 | Same rows under a plain Keccak tree; under a Poseidon2 tree | 0.08%; 0.6% | reported |
| B3 | Extra proving time per column at T = 128 if the root is a Poseidon2 tree; a Keccak tree | 0.5 s (0.2 to 1.5); 10 s (4 to 40) | commitment plus one proof costs least with the native form |

### 4.5 Scaling of the cost per request

Model of the cost: **C(k, T, model) = F(model) / b + k · (M₀(model) + M₁(model) · T)**, with k proven columns per request and b requests sharing one proof.

| ID | Metric | Prediction (range) | PASS if |
| --- | --- | --- | --- |
| X1 | Growth of P1 with the context: slope per context token; P1 at T = 512 divided by T = 128 | 2 ms (1 to 4); 1.6 (1.2 to 2.5) | ratio ≤ 3; linear fit over T = 64 to 512 with R² ≥ 0.95 |
| X2 | Linearity in the number of proven columns | R² ≥ 0.98 | R² ≥ 0.95 |
| X3 | P1 of the 1.1B model from a formula fitted on models of at most 0.1 G weights built the same way | within 1.5× | within 2× |
| X4 | C(1) / serving time of the request, b = 1, at T = 64, 128, 256, 512 | 0.5, 0.5, 0.5, 0.5 (each 0.3 to 1.0) | ≤ 1.0 at every T |
| X5 | The same with 8 requests per proof, T = 128 | 0.16 (0.1 to 0.35) | ≤ 0.35 |

Sampling rate: a share r of the requests is proven, so the cost per request is r · C. This is linear by construction and is not tested.

### 4.6 Detection

Per proven column drawn uniformly from the T − 1 = 127 columns at T = 128. p(k) for k columns without replacement.

| ID | Attack | Inconsistent columns | p(1) | k for 99% | PASS if |
| --- | --- | --- | --- | --- | --- |
| D1 | Another model; 4-bit weights; one layer swapped; only Q, K, V of one layer swapped | all | 1.00 | 1 | measured p(1) ≥ 0.99 |
| D2 | One generated token changed | 1 | 0.0079 | 126 | within 0.01 of the prediction |
| D3 | One attention output altered | 1 | 0.0079 | 126 | within 0.01 |
| D4 | Float or 4-bit draft, then an honest pass | 3 to 9% of the 32 generated columns | 0.008 to 0.023 | about 90 | inside the range |

- **Break-even against proving everything.** With the same prover, k columns cost less than all of them for every k < T − 1. Prediction: the cost of a 99% detection of a single changed token is at least
  0.9× that of the full proof, so for that attack spot checks save nothing and only the bond or a sampling rate helps.
- **Against a published full prover.** Sable costs 41 to 50× its own serving. Prediction: one proven column per request costs at least 40 times less than that, measured in units of serving.

### 4.7 GPU

No GPU was available when this was written. If Kaggle becomes reachable, at most 8 GPU-hours: whether Sable's tiny test runs on a T4 (prediction: yes); whether a
random model of TinyLlama's shape can be proven whole at 128 tokens in 16 GB (prediction: yes, 20 to 90 s). Reported, no threshold.

## 5. Kill criteria fixed in advance

| Stop the line if | Because |
| --- | --- |
| P1 stays above 3× the request's serving time at T = 128 after optimisation | Even one unbatched proof per request would dominate the service |
| P2 stays above 0.5× the request's serving time | Batching then does not rescue it |
| The commitment costs more than 10% of serving at any T | It is paid on every request, proven or not |
| The binding needs an unproven assumption beyond a collision-resistant hash and the random oracle model | The point of the design is a sound link between proof and commitment |
| C3 or C5 fails and the cause is in the protocol, not in the code | |

## 6. Reporting rules

Every row above appears in the results table with its prediction and verdict. Every claim in the report is labelled VERIFIED (measured, tested or read in an opened source) or
HYPOTHESIS. Extrapolations to 7B, 32B, 70B and a 500B-class model are HYPOTHESIS by definition.
