# Pre-registration: commit-and-sample verification of the integer TinyLlama-1.1B

Written 2026-12-21 (UTC), before any code of the system existed. This file is the first commit of the
repository and is never edited afterwards. Every departure from it goes into `DEVIATIONS.md`.

## 1. What was known when this was written

Read, not measured:

- The integer recipe and its simulator: `integer-llm-fidelity` at commit `ba71df9`
  (`e1c-harness/qfid/static_int.py`, `intops.py`, `llama.py`, `run.py`, the README and `results/e1b/C_pt_rms.json`).
- The ERC-8535 reference code: `exactzk-zk-inference-escrow` at commit `1d7e6a3`
  (`IProofAdapter.sol`, `IVerifierRegistry.sol`, `VerifierRegistry.sol`, `ProofCheck.sol`).
- The report written earlier in this conversation.

Facts about the machine (looked up, nothing timed): 2 cores of an Intel Xeon at 2.3 GHz with AVX-512 (including
VNNI) and SHA-NI, 15 GB of memory, no GPU, gcc 13.3, clang 18.1, Python 3.13, numpy 2.5.3.
`model.safetensors` of TinyLlama-1.1B-Chat-v1.0 (revision `fe8a4ea1`) was downloaded and its SHA-256 matches the
value in the harness README.

Nothing below was measured before this file was committed: no inference timing, no hashing timing, no gas figure.
Every prediction is derived from operation counts, published instruction costs and EVM gas rules.

## 2. Design fixed at pre-registration

Changes to any line of this section are deviations.

| Item | Choice |
| --- | --- |
| Model | TinyLlama-1.1B-Chat-v1.0, harness recipe `C_pt_rms` (rotations F+H+B, per-token activation exponents, per-token RMS shift), RoPE table for 512 positions, the harness's "natural" calibration, greedy decoding |
| Smaller configuration | A random-weight model of the same architecture family (2 layers, width 256), quantised by the same harness recipe. It drives the one-command test runner only. No metric below is reported from it unless a deviation says so |
| Engine | C, int16 operands, int32 accumulators, 2 threads; must reproduce the harness simulator bit for bit |
| Commitment | One 4-ary keccak-256 Merkle tree per request over 128-byte leaves. Per layer: K and V rows per key-value group and token; per (token, layer): attention output row with its exponent and extremes, then the residual row. Leaves hold big-endian int16 or int32 lanes |
| Check units | PM(t,l): token-local recomputation of K, V and the residual row from the previous residual row and the committed attention output. A(t,l,g): attention of one key-value group from the committed K and V prefix. O(t): next token from the last residual row |
| Sampling plan D (default) | 4 PM, 2 A and 4 O units per request, drawn uniformly without replacement from H(seed, root); full re-execution with probability q = 0.05 |
| Sampling plan S (stratified) | One PM unit in every layer (22), 4 A units, every O unit; q = 0.05 |
| Request protocol | Client signs a request holding H(seed). Provider signs one receipt per request: token root and trace root. Client reveals the seed. Two receipts for one request are slashable. No opening after a reveal is answered by full re-execution |
| Dispute | Dissection of the trace tree to the first differing leaf, then of a per-unit tape tree to the first differing tape leaf, then one integer step executed on-chain. Baseline fan-out 16 per round, dot products split into 256-term steps |
| Contracts | Step executor behind an ERC-8535 adapter (one lane, 32-byte output, `vkHash` = model root); escrow with provider bond, payment channel, challenger bond and a deadline for every move; local anvil only |
| Request shapes | T = 64, 128, 256, 512 total tokens, of which the last 32 are generated. Token sequences come from the harness prompt set (concatenated for the longer shapes) |

## 3. Predictions and thresholds

"Final design" means the configuration chosen at the end of Phase 3. Phase 3 iterations are exploratory and are
logged with before and after numbers; PASS or FAIL is decided once, on the final configuration, by one run of the
whole matrix. A threshold that is missed is reported as FAIL and is not re-run under a changed definition.

### 3.1 Fidelity of the implementation

| ID | Metric | Prediction | PASS if | Reasoning |
| --- | --- | --- | --- | --- |
| F1 | C engine against the harness simulator: residual rows, K, V, attention outputs and logits for 4 sequences of 256 tokens; greedy tokens for 2 prompts of 32 new tokens | identical | every compared integer equal | The recipe is integer except the reciprocal RMS and SiLU, which are functions of small integers and become an exact rule and a table |
| F2 | Integer reciprocal-RMS rule against the harness float formula, 10^6 random sums of squares plus every boundary case | 0 mismatches | 0 | Distance of sqrt(d·4^m/S) from a rounding boundary is at least about 2^-41 relative; float64 error is about 2^-51 |

### 3.2 System

| ID | Metric | Prediction | PASS if |
| --- | --- | --- | --- |
| S1 | Honest end-to-end requests rejected by the verifier, 24 requests (8, 8, 4, 4 over the four shapes) | 0 | 0 |
| S2 | Cheating provider slashed on anvil, one dispute per tampered tensor kind, at least 10 kinds | all slashed | all slashed |
| S3 | Honest provider slashed in 5 false challenges | 0 | 0 |
| S4 | Deadline tests: each party that misses a move loses | pass | pass |

### 3.3 Efficiency

| ID | Metric | Prediction (range) | PASS if | Reasoning |
| --- | --- | --- | --- | --- |
| Ea1 | Commitment overhead: (time with commitment − time without) / time without, provider run of one request, each shape, median of 3 | 1.0% (0.4 to 3%) | ≤ 3% at every shape | 105 leaves per cell need about 140 keccak permutations, about 20k to 30k cycles with 8-way AVX-512; a cell is 44 M multiply-adds, 1.5 M to 3 M cycles |
| Ea2 | Commitment throughput, 2 threads | 1.5 GB/s of leaf data (0.8 to 2.5) | ≥ 0.6 GB/s | About 2 cycles per byte per core |
| Ea3 | Inference speed without commitment, T = 128 | prefill 30 tokens/s (12 to 60), decode 4 tokens/s (2 to 8) | reported only | Prefill is compute-bound at 1.03 G multiply-adds per token; decode streams 2.2 GB of weights per token |
| Eb1 | PM check, median, warm cache | 12 ms (5 to 25) | ≤ 40 ms | 40 M multiply-adds over 79 MB of weights, memory-bound |
| Eb2 | A check at t = 511 | 2.5 ms (1 to 6) | ≤ 10 ms | 1.3 M multiply-adds plus 512 keys |
| Eb3 | O check | 18 ms (8 to 35) | ≤ 60 ms | 65.5 M multiply-adds over 131 MB |
| Eb4 | Verifier time per request, plan D, T = 128 | 0.13 s | ≤ 0.4 s and ≤ 5% of the provider's time | Sum of the three rows |
| Eb5 | Same, T = 512 divided by T = 64 | 1.05 | ≤ 1.5 | Only the A check grows with t |
| Eb6 | Linear fit of verifier time against the number of PM units (1, 2, 4, 8, 16, 22) | R² ≥ 0.98 | R² ≥ 0.95 | Units are independent |
| Eb7 | κ = full re-execution time / provider time | 0.40 (0.25 to 0.7) at 96+32; 0.75 (0.5 to 1.0) at 480+32 | ≤ 1.0 and ≤ 1.1 | Re-execution is one batched pass; the provider decodes 32 tokens one at a time |
| Ec1 | PM opening on the wire, T = 128 | 11 KB | ≤ 16 KB | 2,048 values of 20 bits, 2,048 of 10 bits, paths |
| Ec2 | A opening on the wire as a function of t | 7.5 KB + 0.17 KB per token | slope ≤ 0.25 KB per token and ≤ 140 KB at t = 511 | One group: 64 keys of 12 bits always, 64 values of 10 bits where the probability is not zero |
| Ec3 | Reduction of the A opening against the naive form (all groups, int16 lanes, one Merkle path per leaf) at t = 511 | 8× | ≥ 4× | Naive is about 1.5 KB per token |
| Ec4 | O opening | 6.5 KB | ≤ 8 KB | One residual row and a path |
| Ec5 | All openings of one request, plan D, T = 512 | 190 KB | ≤ 250 KB | 4 PM, 2 A at a mean t of 256, 4 O |
| Ec6 | Share of prefix positions with a non-zero 12-bit probability, t ≥ 256 | 0.35 (0.15 to 0.6) | reported only | Unknown before measurement |
| Ed1 | Gas of the step transaction, worst step kind | 190k (130k to 320k) | ≤ 400k | About 3.5 KB of calldata, 256 multiply-adds, about 100 keccak calls |
| Ed2 | Same, median over step kinds | 120k | ≤ 200k | Most kinds read one or two leaves |
| Ed3 | Execution gas to check one 128-byte leaf against a root 12 levels up | 9k (5k to 15k) | ≤ 20k | 13 keccak calls of 128 bytes plus memory traffic |
| Ed4 | Gas of a whole dispute, both parties, T = 128; number of transactions | 1.6 M (1.0 M to 2.6 M); 24 | ≤ 3.0 M; ≤ 30 | 6 + 4 dissection rounds of two transactions, open, tape root, step, settle |
| Ed5 | On-chain gas per request without a dispute; gas of one channel settlement | 0; 70k (45k to 110k) | 0; ≤ 150k | Requests are off-chain; settlement checks one signature and moves a balance |
| Ee1 | Measured detection probability per attack against the table in 3.4 | as in 3.4 | inside the 95% interval of the measurement, or within 0.03 absolute | Hypergeometric sampling |
| Ee2 | Bond multiple B/G = n / (1 − (1 − p)^n) from the measured p, for q in {0.01, 0.05, 0.2, 1} and both plans | table | reported only | |

### 3.4 Attacks

T = 128 (96 prompt tokens, 32 generated), so 2,816 PM units, 11,264 A units and 32 O units. p_s is detection by
sampling alone; p = 1 − (1 − p_s)(1 − q) with q = 0.05. Each attack is run on 4 prompts; every unit of every cheating
trace is labelled consistent or inconsistent by the verifier's own unit checks, p_s is computed exactly from the
labels, and 10,000 challenges derived by the protocol confirm it.

| ID | Attack | Units expected inconsistent | p_s plan D | p_s plan S | Gain to the attacker | Covered by the bond formula |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | Model substitution: every layer's weights replaced | every PM and A unit | 1.00 | 1.00 | at most the serving cost | yes, B ≥ n·S |
| A2 | Cheaper quantisation: 4-bit weights everywhere | every PM and A unit | 1.00 | 1.00 | part of the serving cost | yes |
| A3 | One layer swapped for its 4-bit version | PM and A units of that layer, 1/22 of each | 0.244 | 1.00 | at most 1/22 of the serving cost | yes |
| A4 | One generated token changed, rest honest | one O unit | 0.125 | 1.00 | outside value V | yes for plan S; plan D needs B ≥ 5.9 V |
| A4b | One residual row altered to flip the next token, rest honest | one PM unit | 0.0014 | 0.0078 | outside value V | only through q: B ≥ V/p |
| A5 | Draft with the float model's tokens, then one honest teacher-forced pass | O units where the integer argmax differs, about 4% (2 to 7%) of 32 | 0.15 (0.08 to 0.25) | 0.73 (0.5 to 0.9) | serving cost × (1 − κ) minus the draft's cost | yes; requests where the draft agrees on every token are identical to honest ones |
| A6 | Grinding. (i) Strawman with a provider-chosen salt: evasion. (ii) Real protocol, provider picks the best of 64 candidate roots: detection against the no-grinding rate. (iii) Two receipts for one request | — | (i) evasion ≥ 0.99; (ii) difference ≤ 0.02; (iii) slashed | same | none in the real protocol | yes |
| A7 | Client withholds the seed, or reveals after the deadline and disputes | none | provider paid in full, never slashed | same | none | not needed |
| A8 | Malformed or inconsistent openings, 8 mutation classes × 100 | — | rejected: 800 of 800 | same | none; escalates to full re-execution | yes when the root is wrong; an honest root is a liveness fault only |
| A9 | Griefing challenger against an honest provider | none | provider wins; its gas ≤ 0.9 M; challenger forfeits its bond | same | negative | challenger bond ≥ provider's defence cost |
| A10 | Honest trace committed, different output served | — | detected on every request by the token-root check | same | none | forced reveal of the committed output, slash on timeout |

### 3.5 Determinism

| ID | Test | Prediction | PASS if |
| --- | --- | --- | --- |
| D1 | Trace root and output of 5 repeated runs of the same request | identical | identical |
| D2 | 1 thread against 2 threads | identical | identical |
| D3 | Three builds: gcc -O3 with AVX-512, gcc -O2 without any vector extension beyond SSE2, clang -O3 | identical | identical |
| D4 | Independent implementation: the harness's numpy simulator | identical (same as F1) | identical |
| D5 | Dot products with randomly permuted term order, 10^4 rows | identical accumulators | identical |

## 4. What cannot be measured here

No GPU is used. Where a quantity depends on GPU serving speed (the commitment overhead at GPU throughput, exact
integer kernels on tensor cores, cross-GPU bit-exactness), the report states what a GPU run would measure and labels
every extrapolation HYPOTHESIS.

## 5. Reporting rules

- Every metric above appears in the results table with its prediction and PASS or FAIL.
- "Reported only" rows have no threshold and are shown with the prediction beside the measurement.
- If the 1.1B model proves too slow for part of the matrix, the reduced part is named in `DEVIATIONS.md` before the
  reduced run, with the reason.
