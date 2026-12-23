# Zero-knowledge spot-check proofs for integer LLM inference: report

Work of 2026-12-22 and 23 (UTC) on one machine: 2 cores of an Intel Xeon at 2.1 GHz (AVX-512, AMX), 15 GB of memory, no GPU. Kaggle T4
GPUs were used only for the feasibility runs of section 2. Repository: this one (`spotzk`); predictions in `PREREGISTRATION.md` (first
commit, never edited, sha256 `1cc22dc1…606da8`), departures in `DEVIATIONS.md` (25 entries), the protocol in `PROTOCOL.md`, the
review by a separate AI agent in `docs/REVIEW.md`.

**Labels.** VERIFIED: measured, tested, or read in a source opened during this work (the file is named). HYPOTHESIS: argued,
estimated or extrapolated, not shown. Every number in a results table is VERIFIED unless the table says otherwise; every number in
section 7 is HYPOTHESIS.

---

## 1. Summary

- **What exists.** A prover (C++, AVX-512 and AMX, CPU) and two verifiers (native, and Solidity behind an ERC-8535 adapter) for the
  statement "column t of this request follows from the committed weights, token t and the committed keys and values of positions
  0..t−1, and the served next token is the first argmax", for the **full bit-exact integer TinyLlama-1.1B**: all 22 layers, attention
  over every earlier position, no smaller configuration. The proof is bound to a request commitment made while serving and to a hiding
  weight commitment; the weights, activations, keys, values and logits stay hidden. VERIFIED (`make test`: 159 tests pass).
- **Cost.** One column at T = 128 proves in 0.677 s, **0.28× the serving time of its request** (2.38 s, the prototype's engine on the
  same 2 cores); each further column in the same proof adds 0.276 s (0.12×); eight requests sharing one proof cost 0.39 s each (0.16×).
  The commitment made while serving costs 0.6–2.0% of serving. Proof 379 KB, checked by the client in 7.6 ms on one thread. VERIFIED.
- **On chain.** One column proof of the 1.1B model (chain profile, 312 KB) is checked through an ERC-8535 adapter on a local anvil
  devnet in **16.14–16.19 M gas**, 96% of the 16,777,216 that EIP-7825 allows a transaction. VERIFIED. Under Glamsterdam's calldata floor
  of 64 gas per byte (EIP-7976) the same transaction would need about 20 M gas and no longer fit. HYPOTHESIS (arithmetic for a fork not on
  mainnet yet).
- **Against the pre-registration.** 23 rows with a threshold: **22 PASS, 1 FAIL** (D4: a 4-bit draft followed by an honest pass is caught
  at 0.079 per proven column, ten times the predicted 0.008–0.023). 5 rows are reported without a threshold. No kill criterion is met.
- **Sampling.** Another model, 4-bit weights, one swapped layer, or Q, K, V of one layer swapped make every column inconsistent: **one
  proven column per request detects them with probability 1** (VERIFIED on 4 × 126 columns each). One edited token makes one column of
  126 inconsistent: 99% needs 125 columns, which costs 0.99 of proving all columns (14.9× serving): **for single-token edits spot checks
  save nothing**, as pre-registered. They save at least half the cost of a full proof at 99% only when at least 7 of the 126 columns (5.6%)
  are inconsistent.
- **Soundness review.** A review by a separate AI agent of the first complete version demonstrated three accepted false statements (two critical,
  one major) caused by missing range checks in the circuit. All three were fixed and turned into regression tests before any registered
  measurement (PROTOCOL 11). The uniqueness argument remains HYPOTHESIS.
- **Larger models (HYPOTHESIS).** On the same CPU, one column would cost 0.19× serving at 7B, 0.16× at 32B, 0.15× at 70B and 0.14× at a
  0.49 T-weight model (T = 128). Time is not the limit; memory (about 5 bytes per weight, 351 GB at 70B), the weight codeword on disk
  (about 34 bytes per weight, 2.4 TB at 70B) and the chain are: from 7B on, one column proof no longer fits one Ethereum transaction.

---

## 2. Feasibility: Sable and FlashProve on a T4 or on this CPU

| Prover | This CPU (15 GB) | Kaggle T4 (compute capability 7.5, 16 GB) | Label |
| --- | --- | --- | --- |
| FlashProve (Apache-2.0, `c0b9013`) | The verifier builds and runs: the stored example is accepted, and refused after a one-byte change. The CPU prover asks for 20 GB of free memory | Not run: the GPU prover's Makefile compiles for `sm_90a` (Hopper) only | VERIFIED |
| Sable (MIT, `4e77500`) | No CPU prover (CUDA kernels only) | Runs with two shims in my Kaggle script, not changes to Sable: products in fp32 instead of bf16, and a software `__reduce_max_sync` (deviation 12). Tiny test: 896 s including kernel compilation, verified in 3.4 s, two tampered proofs refused. TinyLlama widths (d = 2048, d_ff = 5632, V = 32000, 22 layers, random weights) with 16 heads of 128 because Sable needs 128-wide heads (deviation 20): 128 tokens (16 generated) proven whole in **29.6 s**, proof 21.6 MiB, peak 10.6 GB, verified in 11.8 s; the same with 2 layers took 1,026 s; most of that was compiling kernels, which the 22-layer run reused (HYPOTHESIS, inferred from the 22-layer time) | VERIFIED unless marked |

Neither prover proves one column, and neither proves this integer function (Sable proves its own integer function of a whole sequence
and is not zero-knowledge; FlashProve cannot run here). So the prover was written for this work, and since it proves a TinyLlama-1.1B
column on this CPU, **no smaller configuration was needed**: every registered measurement is on the real 1.1B model. A 4.6 MB test model
(`data/tiny/`) serves only the fast tests, and five random-weight models of at most 0.1 G weights serve only the scaling fit X3. Both GPU
predictions of the pre-registration (4.7) held: Sable's tiny test runs on a T4 (predicted yes), and a TinyLlama-shaped random model is
proven whole at 128 tokens in 16 GB (predicted yes, 20–90 s; measured 29.6 s). GPU time used: about 67 minutes over six private kernel
sessions (53 minutes inside the scripts), of the 8 hours allowed.

---

## 3. Results against the pre-registration

All rows VERIFIED from `bench/results/*.json` (table built by `tools/report_tables.py`; `make tables`). Timings are medians of at least
three runs with 2 threads; serving is the prototype's engine on the same machine on the same day (the faster of its two weight layouts).

| ID | Metric | Prediction | PASS if | Measured | Verdict |
| --- | --- | --- | --- | --- | --- |
| C1 | Honest columns of the 1.1B model rejected (T = 64, 128, 256, 512) | 0 | 0 | 0 of 100 | PASS |
| C2 | Keys and values recomputed by the prover against the engine's | 0 differ | 0 | 0 of 367,656,960 rows differ (all honest columns of C6 and C1) | PASS |
| C3 | False statements, tampered witnesses and proofs accepted, ≥ 40 kinds | 0 | 0 | 0 accepted, 104 kinds, 104 cases | PASS |
| C4 | Zero knowledge: (i) fresh mask per message; (ii) uniform values over ≥ 500 proofs | holds | holds | (i) holds; (ii) holds | PASS |
| C5 | Solidity and native verifier agree on every proof tried | same | same | 215 of 215 agree (192 honest and tampered proofs, 23 chain tests) | PASS |
| C6 | Columns t ≥ 1 of 128 prompts × 256 tokens the circuit cannot express | ≤ 0.01% | ≤ 0.1% | 3 of 32,640 = 0.0092% | PASS |
| P1 | One column alone in a proof, T = 128, client profile | 1.2 s; 0.5× its request | ≤ 1.0× request | 0.677 s = 0.284× the request (2.38 s) | PASS |
| P2 | Each further column in the same proof (slope over 1, 2, 4, 8) | 0.35 s; 0.14× a request | ≤ 0.30× request | 0.276 s = 0.116× the request | PASS |
| P3 | P1 against a decoded token; against a prefilled one | 19×; 285× | reported | 11×; 117× | reported |
| P4 | Peak memory of P1 | 8 GB | reported | 5.5 GB (whole process: model, packed weights, prover) | reported |
| P5 | One-time weight commitment | 5 min | reported | 128 s, 36.8 GB on disk; registration proof 5.03 MB in 6.5–7.1 s, checked in 41–51 ms | reported |
| S1 | Proof size, client profile, one column, T = 128 | 0.7 MB | ≤ 1.5 MB | 379 KB | PASS |
| S2 | Proof size, chain profile | 330 KB | ≤ 419 KB | 312.3 KB (native); with key, rotary path and statement see G1 | PASS |
| V1 | Client's verification, one thread | 40 ms | ≤ 500 ms | 7.6 ms (T = 128; all T: 6.5–9.4 ms) | PASS |
| G1 | One transaction checking one column proof of the 1.1B model through ERC-8535 | 13.5 M | ≤ 16,777,216 | 16.14–16.19 M (4 proofs) | PASS |
| G2 | Same for the tiny test model (T = 64) | 6 M | reported | 11.14–11.17 M | reported |
| B1 | Commitment while serving, native form, share of the request's serving time | 1.5% | ≤ 5% at every T | T=64: 0.63%, T=128: 1.96%, T=256: 1.15%, T=512: 1.78% | PASS |
| B2 | Same under a plain Keccak tree; under a Poseidon2 tree | 0.08%; 0.6% | reported | T=64: 0.040%; 0.12%, T=128: 0.045%; 0.16%, T=256: 0.052%; 0.25%, T=512: 0.075%; 0.31% | reported |
| B3 | Extra proving per column if the root is a Poseidon2 tree; a Keccak tree (lower bounds) | 0.5 s; 10 s | commitment + 1 proof cheapest natively | +0.10 s; +17.7 s. Commitment + proof: native 0.724 s, Poseidon2 ≥ 0.779 s, Keccak ≥ 18.36 s | PASS |
| X1 | Growth of P1 with the context: slope; P1(512) / P1(128) | 2 ms per token; 1.6 | ratio ≤ 3, R² ≥ 0.95 | 0.69 ms per token; ratio 1.39; R² 0.978 | PASS |
| X2 | Linearity in the number of proven columns | R² ≥ 0.98 | R² ≥ 0.95 | R² 0.9777 (intercept 0.336 s, slope 0.276 s) | PASS |
| X3 | P1 of the 1.1B model from a formula fitted on models ≤ 0.1 G weights | within 1.5× | within 2× | predicted 0.884 s, measured 0.677 s: factor 1.30 | PASS |
| X4 | C(1) / serving time of the request, b = 1 | 0.5 at every T | ≤ 1.0 at every T | T=64: 0.313, T=128: 0.284, T=256: 0.190, T=512: 0.146 | PASS |
| X5 | The same with 8 requests per proof, T = 128 | 0.16 | ≤ 0.35 | 0.164 (3.12 s per proof of 8) | PASS |
| D1 | Another model; 4-bit weights; one layer swapped; Q, K, V of one layer swapped: p(1) | 1.00 | ≥ 0.99 | 1.000, 1.000, 1.000, 1.000 | PASS |
| D2 | One generated token changed: p(1) | 0.0079 | within 0.01 | 0.0079 over 16 requests | PASS |
| D3 | One attention output altered: p(1) | 0.0079 | within 0.01 | 0.0079 over 16 requests | PASS |
| D4 | Float or 4-bit draft, then an honest pass: p(1) | 0.008–0.023 | inside | 4-bit: 0.0789; float: 0.0150 (16 requests each) | **FAIL** (4-bit outside, float inside; deviation 24) |

**The FAIL.** The 4-bit draft disagrees with the honest argmax at 3 to 22 of the 32 generated positions (mean 9.9), not at the
predicted 1 to 3 (VERIFIED). The prediction assumed a draft model far closer to the full one than this integer model's 4-bit variant is;
why the variant disagrees this often was not investigated. The miss is in the safe direction (the attack is caught more often), but the
prediction was wrong and the row is FAIL.

**Predictions outside their ranges in rows that passed or are reported.** Faster or smaller than predicted: P1 (0.677 s, range 0.7–2.5),
S1 (379 KB, range 0.45–1.1 MB), V1 (7.6 ms, range 15–150), X1's slope (0.69 ms per token, range 1–4), X4 at T ≥ 128, B1 at T = 64,
B2, B3's Poseidon2 bound (0.10 s, range 0.2–1.5), P3, P4, P5. Larger than predicted: G2 (11.2 M, range 3–9: the tiny model's proof has
nearly as many queries and inner levels as the large one's). Just below the predicted value but above the threshold: X2 (R² 0.978
against a predicted ≥ 0.98).

**Where the 0.677 s of P1 go** (medians of the prover's own timers, T = 128, VERIFIED): weight pass over all 1.1 G weights (AMX) 0.075,
witness of the column 0.065, commitment to the folded weights 0.135, LogUp-GKR over 3.1 M leaves 0.081, stage 1 0.121, stage 2 without
the pass 0.039, commitment to the witness 0.065, opening the request commitment 0.047, row fold 0.021, functional 0.041 s.

---

## 4. Protocol and threat model (summary of PROTOCOL.md)

**Flow** (VERIFIED end to end in `tests/test_chain.py`). (1) The client sends the request with H(seed). (2) The provider serves, keeps the
keys and values of every position, and commits to them while serving: the request commitment is a Reed–Solomon codeword matrix of the
key and value rows under a Keccak Merkle tree (26-byte nodes), with random cells and two random rows for zero knowledge. (3) The client
reveals the seed; the k challenged positions are drawn from keccak("spot challenge" ‖ seed ‖ request ‖ root ‖ tokens). (4) The provider
proves those columns, one proof or several, each consuming one of the request's two random rows. (5) The client verifies; on disagreement
either side sends one column proof to the chain (`SpotCheck` → ERC-8535 `ProofCheck` → `SpotAdapter`), which answers Valid, Invalid or
Unverifiable.

**Proof system** (VERIFIED by the tests; soundness HYPOTHESIS as stated). KoalaBear (p = 2^31 − 2^24 + 1) with its degree-4 extension;
every range check and table function is a lookup into 11 tables, proven with LogUp-GKR; two batched sumcheck stages reduce lookups and
matrix products to claims about committed cells; one weight pass folds every 512 × 512 tile of the model; all claims become one linear
claim about the committed matrices, opened by a Ligero/Brakedown-style row fold and WHIR-like inner levels; Keccak-256 everywhere so
the EVM can follow. 63 witness families, 2.67 M cells and 2.94 M lookups per column at T = 128.

**Zero knowledge** (HYPOTHESIS as a whole; its counting and rank conditions VERIFIED in `tests/test_zk.py`, uniformity tested, C4).
Every prover message carries a one-time pad committed in the witness; products of pads are proven by a pad-product sumcheck with three
dummy pairs; opened codeword positions are hidden by random cells (4,096 per witness row, npD per request row, 65,536 per weight row);
the folded vector by a random row used once. Revealed on purpose: the architecture, the per-layer static shifts (a few bits per layer),
xtmax, the statement (n, t, tokens t and t+1), and which random row a proof consumes.

**Soundness** (HYPOTHESIS: application of published theorems, round by round, unique-decoding radius throughout, `security()` in
`py/spotzk/core.py`): at least 100.0 bits for the client profile and 100.09 for the chain profile, counting proof of work. Every
rounding step of the circuit must have exactly one solution modulo p for any committed model (PROTOCOL 7.3, a table of ten step
types with the reason each is unique); five gaps in that table were found and closed during the work, three of them by the review.

**Threat model.** Adversaries: a cheating provider (another model, cheaper quantisation, a swapped layer, edited tokens, drafts followed
by an honest pass, its own model in any form that passes registration; it may refuse, grind its own randomness, choose which random row
to use); a curious client, verifier or chain observer who wants the weights and may collect every proof; a malicious client who wants
an honest provider punished. Assumptions: A1 Keccak-256 as a random oracle and 26-byte truncations collision resistant (2^104);
A2 the seed is unpredictable until revealed after the commitment; A3 the key is the one the client agreed to and its weight commitment
passed the registration check (off chain); A4 the provider's randomness is uniform and secret (zero knowledge only); A5 public integers in
the enforced ranges. Guarantees: soundness for the unique function the committed model defines; zero knowledge within the randomness
budgets; detection as in 5.4; no false punishment except for the 0.0092% of honest columns the circuit cannot express. Not covered:
collusion of client and provider, whether the committed model is any good (fidelity is `integer-llm-fidelity`'s subject), privacy of
the conversation in a dispute, availability, side channels, and the escrow (deadlines, bonds, slashing).

---

## 5. The five design questions

### 5.1 Binding: the request commitment as a polynomial commitment, a Poseidon2 tree, or Keccak paths

**Built: the request commitment is itself a polynomial commitment** (PROTOCOL 2.4, 7.4). The provider encodes the key and value rows
(22 layers × 512 values per position) as Reed–Solomon codewords and hashes them into a Keccak Merkle tree while serving; the proof opens
that matrix exactly like its own witness matrices, so nothing is hashed inside the circuit. The statement (root, n, t, tokens) is
absorbed into the transcript before any challenge; the prefix the column reads and the rows it writes are cells of that matrix
(claims 26, 27, lookup family LR2). Binding needs only the collision resistance of the 26-byte tree and the proven proximity bounds
(VERIFIED by tests that a proof of another request, other rows, or other statement is refused; HYPOTHESIS that nothing else is needed).

The two alternatives were measured on data of the right size with `bench/hash_in_circuit.cpp` (lower bounds for the in-proof part:
only the sumchecks of a layered argument for the hash, without committing the hashed values or wiring them):

| T | Native commitment while serving | Poseidon2 tree (KoalaBear, width 16) | Keccak tree (prototype) | Poseidon2 inside the proof | Keccak inside the proof |
| --- | --- | --- | --- | --- | --- |
| 64 | 12.6 ms (0.63%) | 2.4 ms (0.12%) | 0.8 ms (0.04%) | ≥ 0.057 s | ≥ 11.6 s |
| 128 | 46.6 ms (1.96%) | 3.7 ms (0.16%) | 1.1 ms (0.045%) | ≥ 0.098 s | ≥ 17.7 s |
| 256 | 43.9 ms (1.15%) | 9.5 ms (0.25%) | 2.0 ms (0.05%) | ≥ 0.222 s | ≥ 44.3 s |
| 512 | 114.8 ms (1.78%) | 19.8 ms (0.31%) | 4.8 ms (0.08%) | ≥ 0.476 s | ≥ 87.3 s |

(VERIFIED, `hashes.json`, `proving.json`; percentages of the request's serving time.)

- **Commitment plus one proof** at T = 128: native 0.724 s; Poseidon2 at least 0.779 s (at least 0.732 s even if the Poseidon2 variant
  saved the whole 0.047 s the native proof spends opening the request matrix); Keccak at least 18.4 s, 26× a native proof. The native
  form is cheapest (B3 PASS, VERIFIED as a comparison with lower bounds).
- **Effect on the provider's commitment cost.** The native commitment costs the provider 13× more than a Poseidon2 tree and about 40× more
  than a Keccak tree, but at most 2% of serving (VERIFIED). It is paid on every request, proven or not; the proof only on proven ones.
  With a share r of requests proven, a Poseidon2 root costs less per request when r is below roughly 0.4 (if its in-proof part is the
  lower bound plus committing the hashed values, about as much as the native commitment) to 0.8 (bare lower bound); the most it could
  save is 0.043 s per request, 1.8% of serving (HYPOTHESIS: arithmetic on the bounds). A Poseidon2 root would also add an assumption
  about a younger algebraic hash. Keccak inside the proof is out.

### 5.2 Attention: how the earlier keys and values are committed and opened, and how cost grows with the context

Keys and values of positions 0..t−1 are not copied into the witness. The scores q · K[s] and the mix Σ P_s V[s] become, after the
sumchecks, linear claims about cells of the request matrix D weighted by eq over positions and dimensions, with public masks for s > t
(claims 26 and 27); the rows column t writes for itself enter a lookup (rotated value, committed cell) ∈ T_C12, which forces the
committed cell to equal the saturated rotated value (PROTOCOL 3.5, VERIFIED by `test_attacks.py`: request rows that differ from the
committed ones, a committed row that is wrong, and a prefix of another request are all refused). The prover pays one pass over D per
proof; the verifier pays a few field operations per row of D. Position 0 (BOS) is a model constant held in the weight commitment
(claim 58).

Growth with the context (VERIFIED, T = 64, 128, 256, 512): P1 0.632, 0.677, 0.725, 0.944 s, a linear fit of
**P1(T) ≈ 0.58 s + 0.69 ms · T** (R² 0.978); proof 381, 379, 393, 412 KB; verification 7.4, 7.7, 6.5, 7.5 ms; witness 2.67 M cells per
column at T = 128 and 4.32 M at T = 512 (scores and softmax: L · H · T cells); request matrix n · 11,264 cells. Serving grows faster
(2.02 → 6.45 s), so the proof's share of serving falls from 0.31 to 0.15. The weight pass, the largest fixed cost, does not depend on T.

**Limit:** a column may attend to at most 509 positions (t ≤ 508). Beyond that the uniqueness argument for the softmax numerators
(7.3) no longer excludes a wrap modulo p; longer contexts need another argument, for example limbs for TOT · P or a second modulus
(HYPOTHESIS that either suffices; not built).

### 5.3 Hidden weights: what is committed, and what the client and the chain hold

- **Weight commitment** (made once, VERIFIED `p5_weights.json`): every weight matrix, the model vectors (weight exponents as powers of
  two, SiLU tables, the BOS keys and values) and the public lookup tables, cut into 4,212 tiles of 512 × 512, form one matrix of 528
  rows (512 + 16 random rows) × 2,222,080 coefficients (65,536 of them random per row), encoded with a code of length 2^24 and hashed
  under a Keccak tree: 128 s, 36.8 GB on disk, root `86674791…`.
- **Registration proof** (once, VERIFIED): 5.03 MB, made in 6.5–7.1 s, checked in 41–51 ms. It shows that all 528 rows are within
  relative distance 0.029 of codewords of the right degree, and it ties the public tables to the root; without it, 33 opened weight
  positions would give about 2^−43 soundness for the weights (deviation 2) and every range check would be void (review F4).
- **Per proof:** one pass folds every tile with the eq vector of the lookup point (AMX); the folded vector is committed and tied to the
  weight commitment at 33 random positions (28 on chain), each a masked combination of all 528 rows. The 65,536 random coefficients per
  row are a budget: about 1,860 client proofs (2,200 chain proofs) with two registrations, then the commitment must be renewed with fresh
  randomness (about 2 minutes, 37 GB of writes, new registrations; HYPOTHESIS that this is the only budget).
- **The client holds** the verifier key, about 650 bytes: about 146 public integers (architecture, code and query parameters, the
  per-layer static shifts), the 32-byte weight root and the 32-byte root of the rotary table. It checks the registration proof once and
  each proof in 7–9 ms. It never sees a weight.
- **The chain holds** the ERC-8535 registry entry (proof system id, vkHash = keccak256(key)), and the adapter code (`SpotAdapter`,
  `SpotAlgebra`, `SpotAlgebra2`, `SpotShape`, each below the 24,576-byte limit); the key travels in the proof and is checked against
  vkHash. The registration proof is **not** checked on chain (5 MB), so a registry entry must only be trusted once its registration proof
  was checked off chain (assumption A3). Who vouches that a weight root is "TinyLlama-1.1B" is outside the protocol.

### 5.4 Sampling with proofs: columns per request, cost, and the break-even with full proving

A request of T = 128 tokens has 126 challengeable columns (deviation 15). An attack that makes b of them inconsistent is caught by k
columns drawn without replacement with p(k) = 1 − C(126 − b, k) / C(126, k). Measured inconsistent columns per request and what follows
(VERIFIED counts from `detection.json`; k and costs by `tools/sampling.py` with F = P1 − M = 0.401 s per proof, M = 0.276 s per column,
at most 64 columns per proof):

| Attack | requests | inconsistent columns per request (range, mean) | p(1) | k for 50% | k for 90% | k for 99% | cost at 99% / serving | cost at 99% / all columns | requests until 99% at k = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Another model (layers shifted by one) | 4 | 126–126 | 1.000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| 4-bit weights everywhere | 4 | 126–126 | 1.000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| One layer swapped (4-bit) | 4 | 126–126 | 1.000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| Q, K, V of one layer swapped (4-bit) | 4 | 126–126 | 1.000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| One generated token changed | 16 | 1–1 | 0.0079 | 63 | 114 | 125 | 14.81 | 0.99 | 578 |
| One attention output altered | 16 | 1–1 | 0.0079 | 63 | 114 | 125 | 14.81 | 0.99 | 578 |
| 4-bit draft, then an honest pass | 16 | 3–22, 9.9 | 0.0789 | 9 | 33 | 69 | 8.33 | 0.56 | 57 |
| Float draft, then an honest pass (T = 256, 158 columns) | 16 | 0–5, 2.4 | 0.0150 | 45 | 138 | not reached | — | — | 305 |

(The float draft's average cannot reach 99% because on one request the draft reproduced the honest tokens exactly: there was nothing
to catch.)

- **Substitution, cheaper quantisation, a swapped layer:** one column per request, for any target probability (up to the 2^−100
  soundness error). Cost per request at T = 128: 0.677 s proving + 0.047 s commitment = **30% of serving** with one request per proof;
  0.39 + 0.047 s = **18%** with eight requests per proof (X5); with a share r of requests proven, 0.047 + r · 0.677 s, for example
  4.8% of serving at r = 0.1 (VERIFIED arithmetic on measured costs; the cost is linear in r by construction).
- **Single-token edits:** p(k) = k/126. 99% needs 125 columns in two proofs: 35.3 s, 14.8× serving, 0.99 of proving every column.
  **Break-even:** the table below gives, for an attack that makes a share of the columns inconsistent, the columns needed for 99% and
  their cost; spot checks save at least half of a full proof only from 7 inconsistent columns of 126 (5.6%) on (0.48 of the full cost;
  6 columns give 0.54).

| Inconsistent columns | k for 99% | cost / serving | cost / all 126 columns |
| --- | --- | --- | --- |
| 126 of 126 | 1 | 0.28 | 0.02 |
| 63 | 7 | 0.98 | 0.07 |
| 25 | 20 | 2.48 | 0.17 |
| 13 | 36 | 4.34 | 0.29 |
| 6 | 67 | 8.09 | 0.54 |
| 3 | 99 | 11.80 | 0.79 |
| 1 | 125 | 14.81 | 0.99 |

- **Repeated requests** (HYPOTHESIS: an economic argument, the escrow is not built): a provider that edits one token in every request is
  caught within 578 requests with probability 99% at one column per request; with a bond B slashed on detection, editing does not pay
  when B ≥ 126 × the gain per edited request.
- **Full zero-knowledge proving of the whole inference, same prover:** all 126 columns in two proofs of 63: about 35.5 s, **14.9×
  serving** (HYPOTHESIS: the line through 1, 2, 4, 8 columns extrapolated to 63, memory not measured there; a full proof uses both random
  rows of the request commitment). Spot checks are 52× cheaper than that for whole-model attacks and no cheaper for single-token edits,
  as pre-registered ("at least 0.9×": measured 0.99).
- **Against a published full prover:** Sable reports full proofs at 41 to 50 times its own serving engine (its paper's abstract, read
  in this work); one proven column here costs 0.28× serving, **145 to 175 times less in units of serving** (pre-registered: at least 40
  times). On the T4, Sable proved all 128 positions of a TinyLlama-width random model in 29.6 s; this prover would need about 35.5 s on
  2 CPU cores for all 126 columns (HYPOTHESIS, as above), with a 0.38 MB proof against 21.6 MiB, 7.6 ms verification against 11.8 s,
  and zero knowledge, which Sable does not offer. The two serving baselines (GPU engine for Sable, this CPU engine here) differ, so the
  serving-unit comparison is indicative only.
- **Unprovable columns:** 0.0092% of honest columns hit a limit of the circuit (C6). Treating a refusal as a failed check would punish an
  honest provider with probability 9.2 · 10^−5 per challenged column. Recommended rule (PROTOCOL 8.4, not built): the provider lists such
  columns in its commitment, before the seed is revealed, and they are not challenged; an honest rate is about 10^−4 of columns, so hiding
  edits this way shows up as a rate near 1/126 per edited token.

### 5.5 On chain: one column proof through an ERC-8535 adapter on a local anvil devnet

- **Built** (VERIFIED, `tests/test_chain.py`, 23 tests, anvil with `--hardfork osaka --enable-tx-gas-limit`): the ERC-8535 reference
  registry (unmodified, CC0) with an entry `proofSystem = keccak256("spot-check/koalabear4-keccak/1")`, vkHash = keccak256(key); the
  adapter `SpotAdapter` (transcript, openings, inner levels) with `SpotAlgebra`, `SpotAlgebra2` (claim arithmetic, equal to the native
  verifier claim by claim) and `SpotShape` (layout from the public integers); the consumer `SpotCheck` (commit, open the seed, prove a
  drawn position, record the consumed random row and refuse a second proof with the same one). The commitment is keccak256 of the
  52-byte statement; the output is the next token.
- **Gas** (VERIFIED, `gas.json`): 16,144,332 to 16,193,269 for four proofs of the 1.1B model (calldata 312–314 KB; the adapter call itself
  10.8 M), 11.14–11.17 M for the tiny model; the transaction cap is 16,777,216. At 16 gas per calldata byte plus about 11.1 M of
  execution, the transaction is above the EIP-7623 floor of 40 gas per byte (12.6 M), so execution, not the floor, sets the cost.
- **Verdicts:** an honest proof is Valid; flipped bits and other statements are Invalid; unsupported shapes and running out of gas
  revert, which ERC-8535 reports as Unverifiable. C5: the Solidity and native verifiers agree on all 215 proofs tried (VERIFIED).
- **Limits** (VERIFIED by construction): one column of one request per proof, T ≤ 512, t ≤ 508, at most two proofs per request
  commitment. A dispute publishes all tokens of the request (a Merkle commitment to the tokens would publish only tokens t and t + 1;
  not built). With 96% of the cap used, a defect found only at the very end can come back Unverifiable rather than Invalid.
- **Prototype for comparison:** its recompute-based dispute cost 1.06 M gas; the zero-knowledge proof costs about 15 times as much and
  reveals no weights.
- **Glamsterdam** (HYPOTHESIS for the outcome; facts from the sources below): EIP-7976 raises the calldata floor to 64 gas per byte for
  zero and non-zero bytes alike, from 10 and 40. Glamsterdam has run on Sepolia since 2026-10-06; one
  source gives 2027-01-26 as the mainnet target, while ethereum.org says the mainnet date is not set. At 64 gas per byte the 313 KB
  transaction would cost about 20 M gas, above the cap; one transaction then needs at most 261.8 KB of calldata. Options: fewer queries at
  a lower rate, a list-decoding analysis, or splitting the check over two transactions with stored intermediate state; none built. The
  draft EIP-8311 (96 gas per byte, for a later fork) would make this worse.

---

## 6. Cost per request: the model and its measured parameters

Pre-registered model, with the commitment added because every request pays it:

**cost per request = B1(T) + r · ( F / b + k · M(T) )**, with r the share of requests proven, k columns per proven request, b
requests per proof.

| Parameter | Value | Label |
| --- | --- | --- |
| B1 (commitment while serving) | 12.6, 46.6, 43.9, 114.8 ms at T = 64, 128, 256, 512 (0.6–2.0% of serving) | VERIFIED |
| F (per proof) and M (per column), T = 128 | F = 0.401 s, M = 0.276 s (M: slope over 1, 2, 4, 8 columns, R² 0.978; F = P1 − M) | VERIFIED |
| Each further request in a shared proof, one column each, T = 128 | 0.349 s (X5: 3.12 s for 8 requests, against 0.677 s for one) | VERIFIED |
| P1(T) | 0.58 s + 0.69 ms · T over T = 64..512 | VERIFIED fit |
| Renewal of the weight commitment, per client proof | about 0.076 s (128 s + two registrations every ~1,860 proofs), 11% of P1 | HYPOTHESIS |
| Chain profile proof (disputes only) | 24.5–71.8 s (median 39.2 s; 28 bits of grinding dominate) | VERIFIED |
| Client verification | 6.5–9.4 ms, one thread | VERIFIED |

Sequence length enters through B1(T) and M(T) (section 5.2); the sampling rate linearly; model size as in section 7. Examples at
T = 128: one column of every request, one request per proof, 30% of serving; eight requests per proof, 18%; one request in ten, 4.8%
(about the 4.3–4.9% recompute overhead the prototype measured, now without revealing the weights to the verifier).

---

## 7. Extrapolation to 7B, 32B, 70B and a 500B-class model (HYPOTHESIS)

Everything in this section is HYPOTHESIS by the pre-registration's own rule. Models: dense, TinyLlama's family with 64-wide heads,
u = 512 (deviation 25): 7B = 32 layers × 4096 (d_ff 14,336, 8 KV heads, 7.1 G weights); 32B = 44 × 8192 (22,528, 8, 32.7 G);
70B = 80 × 8192 (28,672, 8, 69.9 G); 500B-class = 128 × 16,384 (65,536, 16, 0.49 T). `tools/extrapolate.py`, output in
`bench/results/extrapolation.md` and `x3_fit.json`.

**Formulas.**

- Proving time: P1(model, T) = Σ over the parts of the prover of a_part · size_part(model, T), with the sizes from the circuit's own
  shape function (`shape_only`) and the coefficients fitted on the five random models and the real one (the fit that predicted the real
  model within 1.30×, X3): per weight 7.1 · 10^−11 s (pass) + 5.9 · 10^−11 s (witness); per folded-weight coefficient 6.1 · 10^−8 s; per
  lookup leaf 2.6 · 10^−8 s; per column cell 3.1 · 10^−8 s; per witness row 1.4 ms; per committed row 0.9 ms; per request cell
  3.1 · 10^−8 s; 0.041 s constant.
- Per-column cost M(model, T) = 0.276 s × (per-column parts of the model) / (per-column parts of the 1.1B model); F = P1 − M.
- Serving: the 1.1B model's measured serving time × weights / 1.1 G (the same CPU engine, batch 1).
- Weight code length 2^lnw with lnw = ⌈log2 K⌉ + 2 (K = coefficients per weight row ≈ weights / 512 + 65,536); qw raised until the
  weight queries give 100 bits; the registration's degree check gives 123.9 − ⌈log2 K⌉ bits, and the shortfall below 100 bits is made up by grinding.
- Disk: 36.8 GB × 2^(lnw − 24); commitment time 128 s × 2^(lnw − 24); prover memory 5.5 GB × weights / 1.1 G.
- Proof size: the measured 1.1B proof plus the opened rows that grow: q_s · (4 · ΔR_A + 16 · ΔR_A2) + q_D · 4 · ΔR_D, plus the weight
  queries' leaves and longer paths (rows from `shape_only` with the 1.1B model's row width of 2^17 cells).
- Chain gas: at least max(40 · calldata, 21,000 + 16 · calldata + 11.1 M), the last term being the 1.1B proof's execution, which grows
  with the opened rows.

**Time** (T = 128 and 512):

| Model | weights | T | P1 (s) | serving (s) | P1 / serving | F (s) | M per column (s) | all columns / serving | 99% on one edit / all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1B (measured P1) | 1.1 G | 128 | 0.68 | 2.4 | 0.284 | 0.40 | 0.276 | 14.9 | 0.99 |
| 1.1B (measured P1) | 1.1 G | 512 | 0.94 | 6.4 | 0.146 | 0.54 | 0.399 | 32.2 | 0.99 |
| 7B | 7.1 G | 128 | 3.0 | 15.4 | 0.193 | 1.99 | 0.99 | 8.3 | 0.99 |
| 7B | 7.1 G | 512 | 3.9 | 41.6 | 0.093 | 2.53 | 1.35 | 16.9 | 0.99 |
| 32B | 32.7 G | 128 | 11.1 | 70.9 | 0.156 | 7.98 | 3.08 | 5.7 | 0.99 |
| 32B | 32.7 G | 512 | 13.0 | 191.8 | 0.068 | 8.91 | 4.07 | 11.1 | 0.99 |
| 70B | 69.9 G | 128 | 23.2 | 151.3 | 0.153 | 16.85 | 6.37 | 5.5 | 0.99 |
| 70B | 69.9 G | 512 | 26.7 | 409.5 | 0.065 | 18.55 | 8.17 | 10.5 | 0.99 |
| 500B-class | 489.5 G | 128 | 145 | 1,060 | 0.137 | 111.9 | 33.1 | 4.1 | 0.99 |
| 500B-class | 489.5 G | 512 | 156 | 2,869 | 0.054 | 117.3 | 38.9 | 7.2 | 0.99 |

(At T = 512 "all columns" means 508 columns in eight proofs, which needs eight random rows per request commitment instead of two.)

**Storage, memory, security parameters** (T = 128):

| Model | weight code | qw (client, chain) | registration degree check | codeword on disk | commitment | renewal after | renewal per proof (commitment only) | prover memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1B | 2^24 | 33, 28 | 102.0 bits | 37 GB (measured) | 128 s (measured) | 1,864 proofs | 0.07 s | 5.5 GB (measured) |
| 7B | 2^26 | 41, 35 | 100.0 (+1 bit of grinding) | 0.15 TB | 0.14 h | 1,500 | 0.34 s | 36 GB |
| 32B | 2^28 | 45, 38 | 98.0 (+3) | 0.59 TB | 0.57 h | 1,367 | 1.50 s | 165 GB |
| 70B | 2^30 | 33, 28 | 96.0 (+5) | 2.35 TB | 2.3 h | 1,864 | 4.41 s | 351 GB |
| 500B-class | 2^32 | 43, 37 | 94.0 (+7) | 9.4 TB | 9.1 h | 1,431 | 23 s | 2.5 TB |

**Proof size and chain** (T = 128):

| Model | rows of A, A2, D | client proof | chain proof | floor at 40 gas/byte (EIP-7623) | at 64 gas/byte (EIP-7976) | 16 gas/byte + execution of 1.1B | one transaction? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1B | 27, 18, 26 | 379 KB (measured) | 312 KB (measured) | 12.5 M | 20.0 M | 16.1 M (measured 16.14–16.19 M) | yes, until EIP-7976 |
| 7B | 77, 110, 43 | 618 KB | 472 KB | 18.9 M | 30.2 M | ≥ 18.7 M | no |
| 32B | 182, 505, 26 | 1.46 MB | 1.01 MB | 40.3 M | 64.5 M | ≥ 27.3 M | no |
| 70B | 368, 1076, 43 | 2.66 MB | 1.77 MB | 70.8 M | 113 M | ≥ 39.5 M | no |
| 500B-class | 1253, 7532, 43 | 15.9 MB | 10.2 MB | 410 M | 655 M | ≥ 175 M | no |

**Reading** (HYPOTHESIS):

- The proof's share of serving falls slowly with model size (0.28 → 0.14 at T = 128), because the weight pass and the witness grow with
  the weights as serving does, while the lookup and sumcheck parts grow with a column's cells, about L · (d + d_ff + H · T). For the same
  reason a full proof of every column gets relatively cheaper (14.9× serving at 1.1B, 4–6× from 32B on), but single-token edits still
  need 99% of the columns.
- Time does not stop the approach; memory, disk and the chain do. The prover holds the weights and their digit planes (about 5 bytes per
  weight; streaming layer by layer, as Sable does, would cut that, not built), the codeword takes about 34 bytes per weight on disk, and
  the renewal of the weight commitment every ~1,400–1,900 proofs costs up to 15–20% of a proof's time from 70B on (a larger padw would
  stretch the budget at little cost for large models: K is then 137 M or more per row).
- Proof size grows linearly at a fixed row width, mostly through the opened columns of the folded weights (A2); re-balancing the row
  width with the model would keep it smaller (not built). From 7B on, one column proof does not fit one Ethereum transaction even at
  today's prices; a split verifier or a recursive compression would be needed.
- Security parameters need adjusting: up to 45 weight queries, and 1 to 7 bits of grinding for the registration's degree check.
- All of this compares CPU proving with CPU serving at batch 1. A provider serving on GPUs at large batch spends far less per request,
  so unless the prover is ported to GPUs (Sable shows that its kind of prover runs there), the ratios would be much worse.

---

## 8. Kill criteria (fixed in advance)

| Stop the line if | Measured | Met? |
| --- | --- | --- |
| P1 stays above 3× the request's serving time at T = 128 | 0.28× | no (VERIFIED) |
| P2 stays above 0.5× the request's serving time | 0.12× | no (VERIFIED) |
| The commitment costs more than 10% of serving at any T | at most 1.96% (T = 128) | no (VERIFIED) |
| The binding needs an unproven assumption beyond a collision-resistant hash and the random oracle model | Request and weight binding rest on the 26-byte Keccak tree's collision resistance, the Fiat–Shamir transform in the random oracle model, and proven proximity bounds (BCIKS20, Diamond–Gruen 2024) at the unique-decoding radius. Two caveats: that those theorems apply to these codes exactly as `security()` assumes is not checked by a third party, and the registration is checked off chain (A3, an assumption about which key is trusted, not a cryptographic one) | no (HYPOTHESIS) |
| C3 or C5 fails and the cause is in the protocol, not in the code | 0 of 104 attack kinds accepted; 215 of 215 agree on the final code. Before the review's fixes, three protocol-level gaps (missing range checks) did let false statements through | no on the final code (VERIFIED); residual risk in the uniqueness table (HYPOTHESIS) |

---

## 9. Costs and limits that the headline numbers hide

1. **Weight codeword:** 36.8 GB on disk for a 1.1B model, renewed every ~1,860 client proofs (about 0.076 s per proof, 11% of P1;
   HYPOTHESIS that the randomness budget is the only one).
2. **Two proofs per request commitment** (mD = 2): a full proof of a T = 128 request, or a client proof plus a dispute, uses both. More
   need more random rows at commitment time.
3. **Disputes are slow to prove:** a chain-profile proof takes 24.5–71.8 s (28 bits of grinding), against 0.68 s for a client proof.
4. **Context:** columns attend to at most 509 positions (t ≤ 508).
5. **Unprovable columns:** 0.0092% of honest columns (C6); the rule that avoids false punishment is recommended, not built.
6. **Privacy in a dispute:** the whole token sequence goes into calldata.
7. **The chain margin is thin:** 96% of the transaction cap today; EIP-7976 would break the single transaction.
8. **The registration proof is not on chain:** an unregistered key voids every range check (A3).
9. **Public shifts:** a few bits per layer of information about the model are public (a, srq, srk, sidx, xtmax).
10. **Serving baseline:** all ratios are against the prototype's CPU engine at batch 1, as pre-registered, not against a GPU server.
11. **Arguments, not proofs:** the zero-knowledge argument (PROTOCOL 6.2) and the uniqueness table (7.3) are not machine-checked; the
    review found three gaps in a table the author believed complete.
12. **Full proofs are extrapolated:** at most 8 columns per proof were measured; 63 columns per proof (time and memory) are HYPOTHESIS.
13. **The 4-bit attack uses this integer model's own 4-bit variant:** its high disagreement rate (D4) need not carry over to other 4-bit
    formats (HYPOTHESIS).

---

## 10. Review by a separate AI agent

A separate AI agent that had not seen the work reviewed PROTOCOL.md and the code at commit `429012c` (`docs/REVIEW.md`). It demonstrated three
accepted false statements natively and through the contract on a local chain, and six smaller findings (VERIFIED: the attacks are now
regression tests and are refused):

| Finding | Severity | Fix |
| --- | --- | --- |
| F1 softmax numerators unconstrained (served token 435 accepted instead of 267) | critical | numerators below 2^13, their sum per head within the rounding window, public exponential table, t ≤ 508 |
| F2 rescaled residual unbounded (token 282 instead of 576 accepted on chain) | critical | two 10-bit limbs |
| F3 normalisation at shift kN − 1 had two outputs per element | major | shift ≥ kN + 1; kN, kP range-checked |
| F4 tables rest on the registration | minor | documented (A3) |
| F5 contract checked fewer shapes than the native verifier | minor | same checks in `Shape.read` |
| F6 accounting: (a) repeated query positions, (b) registration line challenge without grinding | minor | (a) no loss, argued; (b) second proof of work |
| F7 a dispute flow could ask for a third proof on a request | minor | `SpotCheck.usedRows` |
| F8 rotary root not absorbed into the transcript | note | documented; the key is fixed by its hash |
| F9 no tests with coordinated alternative witnesses | note | the three attacks are tests |

---

## 11. Compute, constraints and provenance

- No paid compute. CPU work on this machine; GPU only on Kaggle, private kernels, about 67 GPU-minutes of the 8 hours.
- Nothing had been published when this report was written.
- Two sub-agents: the first was lost in a session restart before it reported (deviation 13), the second did the review.
- Every result file records the commit it ran on (`_meta`); deviation 23 explains the two runs made between commits.

## 12. Reproducing

```
make test      # library, contracts, all 159 tests (tiny model and fixtures; minutes)
make bench     # every measurement (needs data/real: the integer TinyLlama-1.1B and about 40 GB of disk; hours)
make tables    # the tables of this report from bench/results/*.json
```

## Sources

- Prototype and harness: [../reexec/REPORT.md](../reexec/REPORT.md) and [../reexec/SPEC.md](../reexec/SPEC.md); `zk/third_party/intllm-verify` is the
  vendored subset; https://github.com/achemperety/integer-llm-fidelity
- Sable: https://github.com/moonmath-ai/Sable (commit `4e77500`, README and paper)
- FlashProve: https://github.com/anthropics/FlashProve (commit `c0b9013`)
- ERC-8535: https://ethereum-magicians.org/t/erc-8535-content-addressed-proof-verifier-registry/30598
- EIP-7623 (calldata floor 10/40), EIP-7825 (transaction gas cap 2^24), EIP-170 (contract size): https://eips.ethereum.org
- EIP-7976 and Glamsterdam: https://docs.chainstack.com/docs/ethereum-glamsterdam-upgrade, https://eips.ethereum.org/EIPS/eip-7773,
  https://ethereum.org/roadmap/glamsterdam/, https://eips.ethereum.org/EIPS/eip-8311
- Proximity bounds: Ben-Sasson, Carmon, Ishai, Kopparty, Saraf, "Proximity Gaps for Reed–Solomon Codes" (2020), Theorems I.2 and I.4;
  Diamond and Gruen, "Proximity Gaps in Interleaved Codes" (2024), Theorem 3.1 and Corollary 3.7
