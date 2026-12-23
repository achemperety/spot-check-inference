# Commit-and-sample verification of integer TinyLlama-1.1B: prototype and measurements

{{DATE}} · repository `intllm-verify` · two CPU cores, no GPU, local devnet only

**V** = VERIFIED: measured or tested in this repository, or read in a source opened for it. **H** = HYPOTHESIS.

## 1. Verdict

The design works end to end on the 1.1B model. On this CPU, committing, the client's sampled checks and re-executing 5% of requests together
cost {{TOTAL128}} of the provider's time at 128 tokens and {{TOTAL512}} at 512. **V** It does not yet show that exact integer serving
itself is cheap enough on a GPU. That one ratio decides the 2x goal. I recommend making the measurement in section 9 next, and building
nothing more before it.

| Question | Answer | |
| --- | --- | --- |
| Is the engine the function we claim? | {{F1N}} integers equal to the harness simulator, 0 differ; one root across 5 runs, 1 and 2 threads, 3 builds, 4 weight layouts | V |
| Do honest requests pass? | {{S1OK}} of {{S1N}} ({{S1H}} per scheme) | V |
| What does committing cost? | {{EA1}} of inference time at T = 64 to 512; 3,284 bytes hashed per token and layer | V |
| What does a client pay? | {{VT}} ms and {{OP128}} KB per request at T = 128 ({{OP512}} KB at T = 512); {{B32}} ms per token column when 32 requests share a pass | V |
| Does it catch cheap cheating? | Another model, 4-bit weights, one swapped layer: always, on every request | V |
| Does it catch one changed value? | Only with the re-execution rate q. The bond for that is {{BQ5}} times the value at risk at q = 5% | V |
| Can a dispute be settled on Ethereum? | {{GAS}} M gas in {{TXS}} transactions from a bare root mismatch; the last step costs at most {{STEP}}k. {{S2OK}} of {{S2N}} tampered tapes slashed, {{S3BAD}} of 5 false challenges succeeded | V |
| Do the parts work together? | Eight kinds of cheating provider, each played from the signed order to the slash against a client who only knows what a real one would know (section 4) | V |
| Is it safe to use? | No. The first version passed every test and still let anyone slash an honest provider. That is fixed, and so are 15 other faults that two reviews found, but nobody has audited the code professionally (section 6) | V |
| Predictions | {{NPASS}} of {{NTOT}} verdicts PASS, {{NFAIL}} FAIL (section 3) | |

## 2. What was built

| Part | Content |
| --- | --- |
| Engine (C) | Bit-exact integer inference; int16 kernels, 10-bit packed rows, int8 digit planes on AMX; 8-way Keccak |
| Scheme v1 | The design registered in advance: residual rows committed, single-cell checks |
| Scheme v2 (final) | No residual rows, whole-token-column checks, packed leaves, Rice-coded openings. `SPEC.md` has the protocol, threat model and bond formula |
| Protocol | Seed hash in the request, one signed receipt, sampled checks, full re-execution, payment channel |
| Dispute | Two dissections down to one integer step; a model-agnostic step executor behind an ERC-8535 adapter; escrow with a deadline for every party |
| Tests | `make test`: {{NTESTS}} tests on a tiny model of the same family, about a minute, no download |

**The change that mattered most** (deviation 3): v1 commits the residual row of every token and layer, 61% of its leaves. Those rows
are redundant, because the token id and the committed attention outputs determine them. Without them the commitment hashes
4.1 times fewer bytes, and one check covers a token through all layers, so a swapped layer is caught with certainty instead of
24% of the time, with a smaller opening at T = 128 and 512 than v1's default plan. **V**

## 3. Results against the pre-registration

The pre-registration is commit `75e4b656`, unedited. Its section 2 describes v1; the final design is v2. Both ran the whole matrix
(deviation 6). v1 has no contracts (deviation 7). KB = 1,000 bytes. Every measured value is **V**.

The matrix ran twice from start to end, because reviews after the first run changed the code (deviation 15). The table shows the second
run. {{CHANGED}} The first run is in `results/first_run/`.

{{TABLE}}

**The FAILs.**

- **Eb1, Ec1 (v2).** The registered thresholds are for one cell. v2 has no check that small: its smallest covers 22 cells, so it exceeds both limits. Per cell it is below them. v1 passes both.
- **Ee1 (v1 and v2).** Only attack A5 is off. I took over an assumed 4% disagreement between the float draft and the integer model; the four registered prompts show {{A5FOUR}}%, sixteen prompts {{A5RATE}}%. The cheat is caught more often than predicted ({{A5PS}} against 0.15 by four output checks), so the error is in the safe direction, but the prediction was wrong.
- **Reported-only rows that missed their range.** Ea3: prefill is {{PRE1}} and {{PRE2}} times and decode {{DEC1}} and {{DEC2}} times as fast as guessed (v1's engine and v2's). Ec6: {{GRP}}% of keys have a non-zero probability for some head of a group, not 35%, so leaving out unused values saves little.

**Ea1 by separate runs** gives {{SEPMIN}}% to {{SEPMAX}}%, which is the noise of inference on this shared machine and says nothing about a 0.3% effect. The verdict rests on the time measured inside each run (deviation 10).

## 4. Attacks

p_s is the detection probability of the sampled checks alone, T = 128, mean of four prompts, exact from the labels of every unit;
40,000 protocol-derived challenges per row agree with it. Full re-execution was tried on one prompt and rejected all 16 traces. **V**

{{ATTACKS}}

| Attack | Cost and gain for the attacker | Covered by the bond formula? |
| --- | --- | --- |
| A1, A2, A3 | Saves at most the serving cost S (A3: S/22); caught on the first request | Yes, B ≥ n·S |
| A3q | Saves at most 0.54% of S; caught with 13% per request (D2, q = 5%) | Yes, 0.04 S for n = 1 |
| A4, A4b, A4c | Costs a normal run plus a few extra passes; gains an outside value V | Only through q: B ≥ {{BQ5}} V at q = 5%, {{BQ20}} V at 20% |
| A5 | Saves decoding: at most (1 − κ)·S minus the draft; pays one full pass | Yes, about {{A5B}} times that gain for n = 1 |
| A6 grinding | Hashing only; no gain, since the seed is unknown and a second receipt is slashed | Yes |
| A7 seed withheld or late | Client loses his sample, and his bond if he disputes | Not needed |
| A8 malformed openings | Leads to full re-execution; {{A8N}} of {{A8N}} rejected | Yes if the root is wrong; an honest root is only a liveness fault |
| A9 griefing challenger | Loses his bond; the provider spends at most {{A9}} M gas | Challenger bond ≥ that gas |
| A10 other output served | No gain: seen by the client before anything else, forced on-chain otherwise | Yes |

**Whole requests.** A client orders, checks the receipt, reveals the seed and follows the claim rules of the specification. Each cheater met one client
who relied on samples, with a fresh seed per request, and one who audited at once. Honest providers were paid both times. A5 drafts with the
4-bit model here. **V**

{{E2E}}

**Bond multiples** φ·B/G for one request (n = 1), p = 1 − (1 − p_s)(1 − q), plans D2; S2. **V** (computed from the measured p_s)

{{BOND}}

- **Divide by φ = 0.9 for the bond itself.** φ is the burned share of a slashed bond. A cheater can slash himself first, through a friend, and keep the 10% reward, so only the burned part deters.
- **More than one request.** If n requests can be cheated before the slash, the multiple is n/(1 − (1 − p)^n), which approaches n. A client cannot see n.

## 5. Efficiency

{{ITER}}

`results/ITERATIONS.md` has the smaller steps and the ideas I rejected.

**What limits it now.** (**V** at T ≤ 512)

- **One column alone is bound by memory.** It reads 1.1 GB of packed weights in {{EB1V2}} ms. Shared between 32 requests it costs {{B32}} ms.
- **Attention openings grow with the context,** by 0.125 KB per token and unit. At 4,096 tokens they would dominate everything else (section 8).
- **Dispute gas is mostly calldata.** {{FLOOR}}% of it is the base fee per transaction and calldata at the EIP-7623 floor price. Hash reveals cost exactly the floor, so only fewer bytes make them cheaper. The final step is {{STEPFLOOR}}% above it. **V**

## 6. On-chain

| Item | Gas | |
| --- | --- | --- |
| Open a dispute; reveal 16 hashes; pick one | {{GOPEN}}k; {{GREV}}k; {{GDESC}}k | V |
| Post a tape with its first round | {{GTAPE}}k | V |
| Final step: worst rule; median rule | {{STEP}}k ({{STEPK}}); {{STEPM}}k | V |
| Whole dispute from a root mismatch; from a failed sample | {{GAS}} M, {{TXS}} transactions; {{GASC}} M, 11 transactions | V |
| Channel settlement; two-receipt slash; forced output reveal | {{SETTLE}}k; {{EQ}}k; {{REV}}k | V |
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

{{EXTRA}}

| Quantity | Formula |
| --- | --- |
| Committed bytes per cell | KV·hd·(12 + 10)/8 + d·10/8 + 5·KV |
| Column opening | L·d·{{OBITS}} bits + (L + 1)·(3τ + 2)·32 bytes; {{OBITS}} bits per value is the coded width measured on TinyLlama |
| Attention unit | {{KEYB}} bytes · hd · (t + 1), at the mean t = T/2 |
| Column work | L·(d² + 3·d·f) products; CPU time from the measured {{BW}} GB/s (alone) and {{MACS}} GMAC/s (batch of 32) |
| Gas | {{GOPEN}}k + r₁·{{GROUND}}k + {{GTAPED}}k + (r₂ − 1)·{{GROUND}}k + {{GLEAF}}k + {{GSTEP}}k, with r₁ = ⌈trace bits/4⌉ and r₂ = ⌈(tape bits − 2)/4⌉; gives {{GCHECK}} M for TinyLlama at T = 128, measured {{GAS}} M |
| Total cost against float serving | ρ·(1 + β + c + q·κ): ρ exact serving against float serving, β commitment, c sampled checks |

- **Good news.** Gas grows with the logarithm of the model. Committed data is {{MB32}} MB per token at 32B.
- **Bad news.** At 4,096 tokens two attention units cost about 1 MB per request at any size. Drawing them in one request out of four would cut that by four. Their only job is to catch cheating confined to attention, which saves little per layer.

## 9. Kill criteria and the one GPU measurement

| Criterion | Stop if | Now |
| --- | --- | --- |
| Exact serving speed | R > 1.9, after a serious kernel effort, for the target traffic | Unknown for this recipe. 1.3 in decode and 2.7 in prefill for another 8-bit integer function, Qwen2.5-32B at batch 32 ([Sable](https://arxiv.org/abs/2611.14083), Table 17) |
| Bit-exactness across GPUs | Any golden root differs and the cause is not a fixable kernel or library bug | CPU only |
| Commitment at GPU speed | Capturing and hashing 3.3 KB per cell costs more than 10% of throughput | {{EA1}} on a CPU |
| Verification share | c + q·κ > 15% of serving | {{CQ128}} at T = 128, {{CQ512}} at T = 512, on a CPU |
| Context length | Openings above about 2 MB per request at the target context, after thinning attention units | {{OP512}} KB at 512 tokens |
| Bond | Providers cannot post V/(φ·q) for one answer of value V, or n·V/φ when many answers are at risk together | {{BQ5}} V for one answer at q = 5%; {{BN100}} V for 100 |
| Fidelity | The integer model is not acceptable to users | 96.1% teacher-forced agreement (harness result, not re-measured) |

**The measurement.** One number, R = ρ·(1 + β) = (time of exact integer serving with row capture and hashing) / (time of FP8 serving in vLLM), same card, TinyLlama,
batch 32, prompts of 256 tokens, 128 generated, prefill and decode reported separately, valid only if all golden roots match.

- **Continue** if R ≤ 1.5. **Stop** if R > 1.9, since 1.9 × 1.05 ≈ 2. In between, only decode-heavy traffic is worth pursuing.
- **Cost: $10 to $30 (H).** About eight hours on one card and two on a second type for the roots, at $0.5 to $3 per hour. Porting the three digit products and the softmax is the real effort, not the rent.

## 10. Limits

- **Greedy decoding only.** Sampling needs an integer sampler and one more step rule.
- **One machine, noisy timings.** Two shared cores. Between the two complete runs single timings differ by up to {{NOISE}}%, the total of section 1 by {{NOISET}} percentage points. Ratios are safer than absolute times.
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
