# Commit-and-sample verification of integer TinyLlama-1.1B: prototype and measurements

2026-12-22 · repository `intllm-verify` · two CPU cores, no GPU, local devnet only

**V** = VERIFIED: measured or tested in this repository, or read in a source opened for it. **H** = HYPOTHESIS.

## 1. Verdict

The design works end to end on the 1.1B model. On this CPU, committing, the client's sampled checks and re-executing 5% of requests together
cost 4.3% of the provider's time at 128 tokens and 4.9% at 512. **V** It does not yet show that exact integer serving
itself is cheap enough on a GPU. That one ratio decides the 2x goal. I recommend making the measurement in section 9 next, and building
nothing more before it.

| Question | Answer | |
| --- | --- | --- |
| Is the engine the function we claim? | 136,779,840 integers equal to the harness simulator, 0 differ; one root across 5 runs, 1 and 2 threads, 3 builds, 4 weight layouts | V |
| Do honest requests pass? | 48 of 48 (24 per scheme) | V |
| What does committing cost? | 0.18% to 0.51% of inference time at T = 64 to 512; 3,284 bytes hashed per token and layer | V |
| What does a client pay? | 65 ms and 77 KB per request at T = 128 (135 KB at T = 512); 7.2 ms per token column when 32 requests share a pass | V |
| Does it catch cheap cheating? | Another model, 4-bit weights, one swapped layer: always, on every request | V |
| Does it catch one changed value? | Only with the re-execution rate q. The bond for that is 22 times the value at risk at q = 5% | V |
| Can a dispute be settled on Ethereum? | 1.06 M gas in 21 transactions from a bare root mismatch; the last step costs at most 154k. 56 of 56 tampered tapes slashed, 0 of 5 false challenges succeeded | V |
| Do the parts work together? | Eight kinds of cheating provider, each played from the signed order to the slash against a client who only knows what a real one would know (section 4) | V |
| Is it safe to use? | No. The first version passed every test and still let anyone slash an honest provider. That is fixed, and so are 15 other faults that two reviews found, but nobody has audited the code professionally (section 6) | V |
| Predictions | 58 of 62 verdicts PASS, 4 FAIL (section 3) | |

## 2. What was built

| Part | Content |
| --- | --- |
| Engine (C) | Bit-exact integer inference; int16 kernels, 10-bit packed rows, int8 digit planes on AMX; 8-way Keccak |
| Scheme v1 | The design registered in advance: residual rows committed, single-cell checks |
| Scheme v2 (final) | No residual rows, whole-token-column checks, packed leaves, Rice-coded openings. `SPEC.md` has the protocol, threat model and bond formula |
| Protocol | Seed hash in the request, one signed receipt, sampled checks, full re-execution, payment channel |
| Dispute | Two dissections down to one integer step; a model-agnostic step executor behind an ERC-8535 adapter; escrow with a deadline for every party |
| Tests | `make test`: 30 tests on a tiny model of the same family, about a minute, no download |

**The change that mattered most** (deviation 3): v1 commits the residual row of every token and layer, 61% of its leaves. Those rows
are redundant, because the token id and the committed attention outputs determine them. Without them the commitment hashes
4.1 times fewer bytes, and one check covers a token through all layers, so a swapped layer is caught with certainty instead of
24% of the time, with a smaller opening at T = 128 and 512 than v1's default plan. **V**

## 3. Results against the pre-registration

The pre-registration is commit `75e4b656`, unedited. Its section 2 describes v1; the final design is v2. Both ran the whole matrix
(deviation 6). v1 has no contracts (deviation 7). KB = 1,000 bytes. Every measured value is **V**.

The matrix ran twice from start to end, because reviews after the first run changed the code (deviation 15). The table shows the second
run. No verdict differs between the two. Detection probabilities are the same; a whole dispute costs 1.06 M gas, before 1.06 M. The first run is in `results/first_run/`.

| ID | Metric | Prediction | PASS if | v1 measured | v1 | v2 measured | v2 | Note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1 | Engine against the harness simulator, 1.1B | identical | every integer equal | 0 of 136,779,840 differ | PASS | 0 of 136,779,840 differ | PASS |  |
| F2 | Reciprocal-RMS rule against the float formula | 0 mismatches | 0 | 0 of 1,015,637 | PASS | same rule | PASS |  |
| S1 | Honest requests rejected (both plans and full re-execution) | 0 | 0 | 0 of 24 | PASS | 0 of 24 | PASS |  |
| S2 | Cheating provider slashed, one dispute per tampered tensor | all | all, at least 10 kinds | no contracts |  | 56 of 56, 53 tensors, 25 step kinds | PASS |  |
| S3 | Honest provider slashed in 5 false challenges | 0 | 0 | no contracts |  | 0 of 5 | PASS |  |
| S4 | Deadlines: the party that misses its move loses | pass | pass | no contracts |  | 6 of 6 waiting states | PASS |  |
| Ea1 | Commitment overhead at T = 64 / 128 / 256 / 512, within a run | 1.0% (0.4 to 3) | ≤ 3% everywhere | 0.68 / 0.93 / 1.37 / 1.73 % | PASS | 0.18 / 0.30 / 0.34 / 0.51 % | PASS | separate runs: v1 3.48 / 7.54 / 1.96 / -12.84 %; v2 -1.16 / 3.86 / -0.78 / -3.34 % |
| Ea2 | Commitment throughput, 2 threads | 1.5 GB/s (0.8 to 2.5) | ≥ 0.6 | 1.09 | PASS | 1.51 | PASS | bytes hashed per cell: 13,440 against 3,284 |
| Ea3 | Speed without commitment, T = 128: prefill; decode, tokens/s | 30 (12 to 60); 4 (2 to 8) | reported | 123; 10.1 |  | 236; 15.7 |  |  |
| Eb1 | PM check, warm; v2: whole column of 22 cells | 12 ms (5 to 25) | ≤ 40 ms | 3.3 ms | PASS | 55.9 ms; 2.5 ms per cell | **FAIL** | v2 literal reading, see DEVIATIONS no. 8 |
| Eb2 | A check at t = 510 | 2.5 ms (1 to 6) | ≤ 10 ms | 1.8 ms | PASS | 1.9 ms | PASS |  |
| Eb3 | O check | 18 ms (8 to 35) | ≤ 60 ms | 4.3 ms | PASS | 4.1 ms | PASS |  |
| Eb4 | Verifier time per request, default plan, T = 128 | 0.13 s | ≤ 0.4 s and ≤ 5% of the provider's time | 0.038 s, 1.0% | PASS | 0.065 s, 2.6% | PASS |  |
| Eb5 | Same, T = 512 divided by T = 64 | 1.05 | ≤ 1.5 | 1.03 | PASS | 1.03 | PASS |  |
| Eb6 | Linear fit of verifier time against PM units; v2: columns | R² ≥ 0.98 | R² ≥ 0.95 | 0.9975 | PASS | 0.9985 | PASS |  |
| Eb7 | κ, re-execution / provider time, at 96+32; 480+32 | 0.40 (0.25 to 0.7); 0.75 (0.5 to 1.0) | ≤ 1.0; ≤ 1.1 | 0.30; 0.70 | PASS | 0.25; 0.59 | PASS |  |
| Ec1 | PM opening, T = 128; v2: whole column | 11 KB | ≤ 16 KB | 11.2 KB | PASS | 46.4 KB; 2.1 KB per cell | **FAIL** | v2 literal reading, see DEVIATIONS no. 8 |
| Ec2 | A opening as a function of t | 7.5 KB + 0.17 KB per token | ≤ 0.25 KB per token, ≤ 140 KB at the end | 9.2 KB + 0.151 KB per token; 96 KB max at t = 510 | PASS | 1.3 KB + 0.125 KB per token; 75 KB max at t = 510 | PASS |  |
| Ec3 | Reduction of the A opening against the naive form, t = 510 | 8× | ≥ 4× | 8.5× | PASS | 12.1× | PASS | with one path per leaf: 61× and 87× |
| Ec4 | O opening | 6.5 KB | ≤ 8 KB | 5.6 KB | PASS | 2.8 KB | PASS |  |
| Ec5 | All openings of one request, default plan, T = 512 | 190 KB | ≤ 250 KB | 185 KB | PASS | 135 KB | PASS |  |
| Ec6 | Share of prefix keys with a non-zero probability, t ≥ 256 | 0.35 (0.15 to 0.6) | reported | 0.46 per head; 0.80 for any of the group's 8 heads |  | same function |  |  |
| Ed1 | Gas of the step transaction, worst kind | 190k (130k to 320k) | ≤ 400k | no contracts |  | 154k (DOT) | PASS |  |
| Ed2 | Same, median over step kinds | 120k | ≤ 200k | no contracts |  | 129k | PASS |  |
| Ed3 | Execution gas, one 128-byte leaf 12 levels up | 9k (5k to 15k) | ≤ 20k | same check |  | 2.8k | PASS |  |
| Ed4 | Whole dispute, both parties, T = 128; transactions | 1.6 M (1.0 to 2.6 M); 24 | ≤ 3.0 M; ≤ 30 | no contracts |  | 1.06 M (max 1.12 M); 21 | PASS | with the cell already named by a sample: 0.66 M, 11 transactions |
| Ed5 | Gas per request without a dispute; one channel settlement | 0; 70k (45k to 110k) | 0; ≤ 150k | no contracts |  | 0; 44k | PASS |  |
| Ee1 | Detection per attack against its prediction, 8 attacks × 2 plans | tables below | inside the 95% interval or within 0.03 | 15 of 16; off: A5 | **FAIL** | 15 of 16; off: A5 | **FAIL** | A5 under the default plans is caught more often than predicted |
| Ee2 | Bond multiple | table | reported | below |  | below |  |  |
| A6 | Grinding: (i) evasion with a provider-chosen salt; (ii) best of 64 roots against no grinding; (iii) two receipts | ≥ 0.99; ≤ 0.02; slashed | as predicted | 1.00; 0.010; slashed | PASS | 1.00; 0.002; slashed | PASS |  |
| A7 | Client withholds the seed or disputes late | provider paid, never slashed | as predicted | no contracts |  | paid in full, not slashed, client's bond lost | PASS |  |
| A8 | Malformed openings rejected, 8 classes × 100 | 800 of 800 | 800 of 800 | 800 of 800 | PASS | 800 of 800 | PASS |  |
| A9 | False challenge: provider wins; its gas; challenger loses the bond | ≤ 0.9 M | as predicted | no contracts |  | 5 of 5; 0.48 M max; bond lost | PASS |  |
| A10 | Other output served than committed | detected every time; forced reveal | as predicted | 1000 of 1000 off-chain | PASS | 1000 of 1000 off-chain; reveal recovers the output, silence is slashed | PASS |  |
| D1 | Five repeated runs: tokens and roots | identical | identical | identical | PASS | identical | PASS |  |
| D2 | 1 thread against 2: tokens and roots | identical | identical | identical | PASS | identical | PASS |  |
| D3 | gcc AVX-512, gcc SSE2 only, clang: tokens and roots | identical | identical | identical | PASS | identical | PASS |  |
| D4 | Independent implementation (numpy simulator) | identical | identical | same as F1 | PASS | same as F1 | PASS |  |
| D5 | Dot products in random term order, 10,000 rows | identical | identical | 0 differ | PASS | 0 differ | PASS |  |

**The FAILs.**

- **Eb1, Ec1 (v2).** The registered thresholds are for one cell. v2 has no check that small: its smallest covers 22 cells, so it exceeds both limits. Per cell it is below them. v1 passes both.
- **Ee1 (v1 and v2).** Only attack A5 is off. I took over an assumed 4% disagreement between the float draft and the integer model; the four registered prompts show 8.6%, sixteen prompts 6.1%. The cheat is caught more often than predicted (0.29 against 0.15 by four output checks), so the error is in the safe direction, but the prediction was wrong.
- **Reported-only rows that missed their range.** Ea3: prefill is 4.1 and 7.9 times and decode 2.5 and 3.9 times as fast as guessed (v1's engine and v2's). Ec6: 80% of keys have a non-zero probability for some head of a group, not 35%, so leaving out unused values saves little.

**Ea1 by separate runs** gives −13% to +8%, which is the noise of inference on this shared machine and says nothing about a 0.3% effect. The verdict rests on the time measured inside each run (deviation 10).

## 4. Attacks

p_s is the detection probability of the sampled checks alone, T = 128, mean of four prompts, exact from the labels of every unit;
40,000 protocol-derived challenges per row agree with it. Full re-execution was tried on one prompt and rejected all 16 traces. **V**

| Attack | What the provider does | v1 D: predicted | measured | v1 S: predicted | measured | v2 D2: predicted | measured | v2 S2: predicted | measured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | model substitution | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A2 | 4-bit weights everywhere | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| A3 | one layer swapped for 4-bit | 0.244 | 0.2436 | 1 | 1 | 1 | 1 | 1 | 1 |
| A3q | extra: Q, K, V of one layer swapped | 0.244 | 0.2436 | 1 | 1 | 0.089 | 0.08934 | 0.173 | 0.1726 |
| A4 | one token changed | 0.125 | 0.125 | 1 | 1 | 0.125 | 0.125 | 1 | 1 |
| A4b | last local row altered to flip a token | 0.0014 | 0.001432 | 0.0078 | 0.007874 | 0.0079 | 0.007874 | 0.0079 | 0.007874 |
| A4c | extra: one attention output altered to flip a token | 0.0002 | 0.000179 | 0.0004 | 0.0003579 | 0.0002 | 0.000179 | 0.0004 | 0.0003579 |
| A5 | float draft, then replay | 0.15 | 0.2904 **FAIL** | 0.73 | 0.75 | 0.15 | 0.2904 **FAIL** | 0.73 | 0.75 |

| Attack | Cost and gain for the attacker | Covered by the bond formula? |
| --- | --- | --- |
| A1, A2, A3 | Saves at most the serving cost S (A3: S/22); caught on the first request | Yes, B ≥ n·S |
| A3q | Saves at most 0.54% of S; caught with 13% per request (D2, q = 5%) | Yes, 0.04 S for n = 1 |
| A4, A4b, A4c | Costs a normal run plus a few extra passes; gains an outside value V | Only through q: B ≥ 22 V at q = 5%, 5.6 V at 20% |
| A5 | Saves decoding: at most (1 − κ)·S minus the draft; pays one full pass | Yes, about 4.3 times that gain for n = 1 |
| A6 grinding | Hashing only; no gain, since the seed is unknown and a second receipt is slashed | Yes |
| A7 seed withheld or late | Client loses his sample, and his bond if he disputes | Not needed |
| A8 malformed openings | Leads to full re-execution; 1,600 of 1,600 rejected | Yes if the root is wrong; an honest root is only a liveness fault |
| A9 griefing challenger | Loses his bond; the provider spends at most 0.48 M gas | Challenger bond ≥ that gas |
| A10 other output served | No gain: seen by the client before anything else, forced on-chain otherwise | Yes |

**Whole requests.** A client orders, checks the receipt, reveals the seed and follows the claim rules of the specification. Each cheater met one client
who relied on samples, with a fresh seed per request, and one who audited at once. Honest providers were paid both times. A5 drafts with the
4-bit model here. **V**

| Attack | Request in which a sample found it | Claim; first wrong step; gas | Found by an audit: claim; gas |
| --- | --- | --- | --- |
| A1 another model | 1 | cell; DOT; 0.68 M | root; 1.10 M |
| A2 4-bit weights | 1 | cell; DOT; 0.68 M | root; 1.10 M |
| A3 one layer swapped | 1 | cell; DOT; 0.69 M | root; 1.10 M |
| A3q Q, K, V of one layer | 1 | cell; DOT; 0.70 M | root; 1.10 M |
| A4 one token | 5 | token; TOK; 0.62 M | token; 0.62 M |
| A4b final row altered | 85 | cell; MAP; 0.69 M | root; 1.08 M |
| A4c attention output altered | none of 400 | none | root; 1.12 M |
| A5 4-bit draft, replay | 1 | token; TOK; 0.62 M | token; 0.62 M |

**Bond multiples** φ·B/G for one request (n = 1), p = 1 − (1 − p_s)(1 − q), plans D2; S2. **V** (computed from the measured p_s)

| Attack | q = 1% | q = 5% | q = 20% | q = 100% |
| --- | --- | --- | --- | --- |
| A1, A2 | 1.0; 1.0 | 1.0; 1.0 | 1.0; 1.0 | 1.0; 1.0 |
| A3 | 1.0; 1.0 | 1.0; 1.0 | 1.0; 1.0 | 1.0; 1.0 |
| A3q | 10.2; 5.5 | 7.4; 4.7 | 3.7; 3.0 | 1.0; 1.0 |
| A4 | 7.5; 1.0 | 5.9; 1.0 | 3.3; 1.0 | 1.0; 1.0 |
| A4b | 56.2; 56.2 | 17.4; 17.4 | 4.8; 4.8 | 1.0; 1.0 |
| A4c | 98.3; 96.6 | 19.9; 19.9 | 5.0; 5.0 | 1.0; 1.0 |
| A5 | 3.4; 1.3 | 3.1; 1.3 | 2.3; 1.2 | 1.0; 1.0 |

- **Divide by φ = 0.9 for the bond itself.** φ is the burned share of a slashed bond. A cheater can slash himself first, through a friend, and keep the 10% reward, so only the burned part deters.
- **More than one request.** If n requests can be cheated before the slash, the multiple is n/(1 − (1 − p)^n), which approaches n. A client cannot see n.

## 5. Efficiency

| No. | Change | Metric | Before | After | Decision |
| --- | --- | --- | --- | --- | --- |
| 1 | Drop residual rows, pack leaves at true width, one leaf per natural row (v1 → v2) | Bytes hashed per cell; commitment time at T = 128; 512 | 13,440; 47 ms; 118 ms | 3,284; 4.3 ms; 22 ms | kept |
| 1 | Same: check whole token columns instead of single cells | Opening when every layer and every output is checked (S → S2), T = 128; 512 | 465 KB; 631 KB | 195 KB; 302 KB | kept |
| 1 | Same | Detection of one swapped layer by the default plan | 0.244 | 1.000 | kept |
| 2 | Rice code per head on the wire | One column; default plan T = 128; 512 | 65 KB; 100 KB; 155 KB | 44 KB; 74 KB; 115 KB | kept |
| 3 | 10-bit packed weight rows for one to four vectors | Decode per token; one column check | 93 ms; 86 ms | 63 ms; 53 ms | kept |
| 4 | int8 digit planes on AMX, three products per matrix product | Prefill of 480; re-execution T = 128; 512 | 4867 ms; 839 ms; 5273 ms | 2173 ms; 622 ms; 2709 ms | kept |
| 5 | One pass over the weights for the columns of many requests | Time per column, 1 → 8 → 32 requests | 59 ms | 19 ms; 7.2 ms | kept, optional |
| 6 | Eight-way AVX-512 Keccak instead of scalar (measured with the SSE2 build) | Commitment time, T = 128 | 31 ms | 4.3 ms | kept |
| 7 | Freivalds check of raw accumulators (light client) | State; opening of a column; check | 2.33 GB; 46 KB; 60 ms | 2.25 MB; 934 KB; 15 ms | optional only: 21× the traffic |
| 8 | Dissection fan-out 4 → 16 | Gas of a dispute; transactions | 1.59 M; 37 | 1.08 M; 21 | kept |
| 8 | Fan-out 16 → 64 | Same | 1.08 M; 21 | 1.13 M; 15 | rejected on gas; 6 fewer moves |
| 8 | Fan-out 16 → 256 | Same | 1.08 M; 21 | 1.97 M; 13 | rejected |
| 9 | Dot-product step of 256 → 128 terms | Same; DOT step | 1.08 M; 21; 175k | 1.14 M; 23; 162k | rejected |
| 9 | Dot-product step of 256 → 512 terms | Same | 1.08 M; 21; 175k | 1.08 M; 21; 202k | rejected: same total, dearer step |

`results/ITERATIONS.md` has the smaller steps and the ideas I rejected.

**What limits it now.** (**V** at T ≤ 512)

- **One column alone is bound by memory.** It reads 1.1 GB of packed weights in 56 ms. Shared between 32 requests it costs 7.2 ms.
- **Attention openings grow with the context,** by 0.125 KB per token and unit. At 4,096 tokens they would dominate everything else (section 8).
- **Dispute gas is mostly calldata.** 83% of it is the base fee per transaction and calldata at the EIP-7623 floor price. Hash reveals cost exactly the floor, so only fewer bytes make them cheaper. The final step is 25% above it. **V**

## 6. On-chain

| Item | Gas | |
| --- | --- | --- |
| Open a dispute; reveal 16 hashes; pick one | 86k; 44k; 40k | V |
| Post a tape with its first round | 85k | V |
| Final step: worst rule; median rule | 154k (DOT); 129k | V |
| Whole dispute from a root mismatch; from a failed sample | 1.06 M, 21 transactions; 0.66 M, 11 transactions | V |
| Channel settlement; two-receipt slash; forced output reveal | 44k; 63k; 59k | V |
| Honest request | 0 | V |

**What the reviews found.** In the first complete matrix every contract and safety check passed. Then I read the code again, and there was a
review by a separate AI agent. Together that gave 16 entries, all fixed, most with a test of their own (deviations 14 and 15). The serious ones:

| Fault | What it allowed | Why the tests had missed it |
| --- | --- | --- |
| The step's lane argument was 256 bits wide and spilled into the slot field | **Anyone could slash an honest provider** (reproduced) | False challenges in the tests were well-formed |
| A provider could post a tape leaf of the wrong length | A cheater could not be convicted: no step can be proven on such a leaf | Tampered leaves had the right shape |
| The simulated challenger took Merkle paths from the provider's memory | It hid that one kind of claim, a named attention output, can be lost by an honest challenger | Both parties lived in one process |
| Provider data was accepted from an account that delegates to code, or in odd encodings | Hidden or unreadable moves; an honest challenger times out and loses his bond (reproduced) | The provider in the tests was cooperative |
| Half of the slashed bond was a reward | A cheater could keep half by slashing himself first | An economic fault, not a functional one |
| Two receipts that differ only in time were slashable | An honest provider who restarts could be slashed (reproduced) | No test restarted anything |

The lesson for a next version: write the hostile party first, as a separate process with its own knowledge.

## 7. Determinism

**On the CPU.** Tokens and roots are identical across five runs, one and two threads, gcc with AVX-512, gcc with SSE2 only and clang,
and across the int16, packed and digit kernels. 10,000 dot products in random term order give identical sums. **V** The clang build ran on one
thread, because clang's OpenMP runtime is not installed on this machine and I did not work around that.

**Why order should not matter on a GPU either.** Integer addition is associative and commutative, so any split into tiles, any batch and
any reduction order gives the same sum as long as nothing overflows or saturates. Here a sum has at most 5,632 terms of at most 2^18, below 2^30.46, so
int32 is safe for every input. **V** (arithmetic) Float kernels lack this property because each addition rounds.

**How the 10-bit operands fit an int8 unit.** Split w = 32·w1 + w0 and x = 32·x1 + x0. Three int8 products (w1·x1, w0·x0 and
(w1 + w0)·(x1 + x0)) give the exact int32 result. This ran on AMX int8 tiles for all of F1 without a differing bit. **V** Each digit sum stays below
2^23, so the same three products should also be exact on fp16 units that accumulate in fp32. **H** Wider MLPs (above 16,384 terms)
would need two partial sums there.

**What a GPU test must verify.**

1. Each kernel against a CPU reference on random operands and on the extremes ±512, for every shape, padding and batch size in use. A library bug here has been reported before: int8 `cublasGemmEx` on an H100 ([NVIDIA developer forum](https://forums.developer.nvidia.com/t/inaccurate-results-for-int8-in-cublasgemmex/287123)).
2. The digit recombination and all shifts in int32, never through a float; queries and keys have 12 bits, so attention scores need digits too.
3. Integer division in the softmax, table look-ups, saturation, and ties in argmax going to the lowest index.
4. The end result: the trace roots in `results/golden_roots.json` (128 prompts and 8 greedy requests), on at least two GPU generations, at batch sizes 1, 8 and 32, alone and mixed with other requests.

## 8. Extrapolation to 7B, 32B and 70B

Every value in this table is a **HYPOTHESIS**. The model keeps this recipe's bit widths; shapes are Qwen2.5-7B, 32B and 72B; T = 4,096 tokens.

| Quantity | 7B | 32B | 70B class (72B) |
| --- | --- | --- | --- |
| Committed bytes per cell; per token | 5,908; 0.17 MB | 9,256; 0.60 MB | 13,096; 1.06 MB |
| Column opening | 94 KB | 289 KB | 547 KB |
| One attention unit at mean t = 2,048 | 514 KB | 514 KB | 514 KB |
| Default plan, whole request | 1.1 MB | 1.3 MB | 1.6 MB |
| Column work; CPU time alone; in a batch of 32 | 6 G products; 0.40 s; 0.05 s | 29 G products; 1.89 s; 0.24 s | 64 G products; 4.16 s; 0.54 s |
| Weights a verifier holds, 10-bit packed | 8 GB | 39 GB | 88 GB |
| Dispute from a root mismatch; transactions | 1.23 M gas; 25 | 1.32 M gas; 27 | 1.32 M gas; 27 |

| Quantity | Formula |
| --- | --- |
| Committed bytes per cell | KV·hd·(12 + 10)/8 + d·10/8 + 5·KV |
| Column opening | L·d·6.0 bits + (L + 1)·(3τ + 2)·32 bytes; 6.0 bits per value is the coded width measured on TinyLlama |
| Attention unit | 1.96 bytes · hd · (t + 1), at the mean t = T/2 |
| Column work | L·(d² + 3·d·f) products; CPU time from the measured 19 GB/s (alone) and 118 GMAC/s (batch of 32) |
| Gas | 86k + r₁·84k + 125k + (r₂ − 1)·84k + 44k + 132k, with r₁ = ⌈trace bits/4⌉ and r₂ = ⌈(tape bits − 2)/4⌉; gives 1.06 M for TinyLlama at T = 128, measured 1.06 M |
| Total cost against float serving | ρ·(1 + β + c + q·κ): ρ exact serving against float serving, β commitment, c sampled checks |

- **Good news.** Gas grows with the logarithm of the model. Committed data is 0.6 MB per token at 32B.
- **Bad news.** At 4,096 tokens two attention units cost about 1 MB per request at any size. Drawing them in one request out of four would cut that by four. Their only job is to catch cheating confined to attention, which saves little per layer.

## 9. Kill criteria and the one GPU measurement

| Criterion | Stop if | Now |
| --- | --- | --- |
| Exact serving speed | R > 1.9, after a serious kernel effort, for the target traffic | Unknown for this recipe. 1.3 in decode and 2.7 in prefill for another 8-bit integer function, Qwen2.5-32B at batch 32 ([Sable](https://arxiv.org/abs/2611.14083), Table 17) |
| Bit-exactness across GPUs | Any golden root differs and the cause is not a fixable kernel or library bug | CPU only |
| Commitment at GPU speed | Capturing and hashing 3.3 KB per cell costs more than 10% of throughput | 0.18% to 0.51% on a CPU |
| Verification share | c + q·κ > 15% of serving | 3.9% at T = 128, 4.4% at T = 512, on a CPU |
| Context length | Openings above about 2 MB per request at the target context, after thinning attention units | 135 KB at 512 tokens |
| Bond | Providers cannot post V/(φ·q) for one answer of value V, or n·V/φ when many answers are at risk together | 22 V for one answer at q = 5%; 112 V for 100 |
| Fidelity | The integer model is not acceptable to users | 96.1% teacher-forced agreement (harness result, not re-measured) |

**The measurement.** One number, R = ρ·(1 + β) = (time of exact integer serving with row capture and hashing) / (time of FP8 serving in vLLM), same card, TinyLlama,
batch 32, prompts of 256 tokens, 128 generated, prefill and decode reported separately, valid only if all golden roots match.

- **Continue** if R ≤ 1.5. **Stop** if R > 1.9, since 1.9 × 1.05 ≈ 2. In between, only decode-heavy traffic is worth pursuing.
- **Cost: $10 to $30 (H).** About eight hours on one card and two on a second type for the roots, at $0.5 to $3 per hour. Porting the three digit products and the softmax is the real effort, not the rent.

## 10. Limits

- **Greedy decoding only.** Sampling needs an integer sampler and one more step rule.
- **One machine, noisy timings.** Two shared cores. Between the two complete runs single timings differ by up to 50%, the total of section 1 by 0.2 percentage points. Ratios are safer than absolute times.
- **Provider and verifier ran on the same CPU.** With a GPU provider and a CPU client the shares of section 1 change; κ and the batch figures carry over best.
- **Positions.** The dispute program has room for 512 tokens, the length of the position table. More positions enlarge one tape tensor linearly.
- **The contracts are a prototype.** Section 6 shows what two readings found. Assume that a third would find more. They never left the local devnet.
- **The bond has to cover all requests at risk together,** and a client cannot see how many there are.
- **Providers need a plain account.** One that delegates to code (EIP-7702) has to remove the delegation before it can answer in a dispute.
- **First-mover risk.** Payment channels leave one request of exposure to whoever moves first.
- **The two extra attacks were my choice.** A4c shows the floor of any sampling plan: a single altered attention value is sampled with probability 0.0002.

## 11. Reproducing it

`make test` runs everything on the tiny model. `make export-real` and `make matrix` repeat the 1.1B results (about 35 minutes, 2.2 GB download, 15 GB of memory).
`README.md` has the set-up, `DEVIATIONS.md` every departure from the pre-registration with its reason, `results/final/*.json` the raw numbers.
