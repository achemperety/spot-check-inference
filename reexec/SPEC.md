# Protocol specification (final design, scheme v2)

Verifiable inference of an integer Llama-type model: the provider commits to what it computed, a client recomputes a few
samples, a share of requests is recomputed in full, and a disagreement ends in one integer step that a contract executes.

Labels: **V** = VERIFIED in this repository (test or measurement named), **H** = HYPOTHESIS. Rendered from
`docs/SPEC.tmpl.md`; measured values come from `results/final/`.

## 1. Roles and threat model

| Party | Trusted for | Not trusted for |
| --- | --- | --- |
| Provider | nothing; rational, has a bond | output, trace, openings, tapes, timing |
| Client or auditor | nothing towards the provider; must hold the weights and see the request | truthful claims, revealing the seed, answering in time |
| Chain | liveness within a move time, correct execution | |

- **Goal 1.** A provider who deviates is caught with the probabilities of section 6, and each kind of deviation costs him more than it earns (section 7).
- **Goal 2.** An honest provider cannot lose his bond, whatever a challenger does.
- **Assumptions.** Keccak-256 is collision resistant; weights are public; the function is bit-exact on every machine that serves or checks it; the client or an auditor samples and audits at the stated rates; the slash ends the provider's business.
- **Outside the model.** Privacy of requests; whether the integer model is good enough; a provider who refuses service; closed weights.

## 2. The function

TinyLlama-1.1B, harness recipe `C_pt_rms`: 10-bit activations and weights, 20-bit residual, 12-bit rotated queries and
keys, 12-bit probabilities, a Hadamard transform of the gated MLP product in blocks of 512, every rescale a shift, greedy
decoding with ties to the lowest index. Four float expressions of the harness are replaced: SiLU, the exponential and the
cosine and sine are tables; the reciprocal RMS is the integer rule below. **V** (F1: 136,779,840 integers equal to the harness
simulator; F2: 1,015,637 sums × 12 shifts, 0 mismatches)

> With S = max(1, Σ rs(x_i, sh)²) and d the width: j is the integer with 4^j·S ≤ d < 4^(j+1)·S, and mant is the largest m
> with (2m − 1)²·S ≤ d·4^(9−j). The exponent of the normalised row is j − 8 − sh + s.

Every accumulator is a sum of at most 5,632 products of 10-bit numbers, below 2^30.46, so int32 never overflows and the
order of summation cannot matter. **V** (arithmetic; D5)

## 3. Commitment

One 4-ary keccak-256 tree per request. With n rows (all tokens but the last), τ = max(1, ⌈log4 n⌉), λ = ⌈log4(L + 1)⌉:

| Item | Slot | Leaf |
| --- | --- | --- |
| Rotated key, layer l, group g, token t | ((4l + 0)·4 + g)·4^τ + t | 64 × 12 bits = 96 bytes |
| Value | ((4l + 1)·4 + g)·4^τ + t | 64 × 10 bits = 80 bytes |
| Attention output, group g | (4l + 2)·4^(τ+1) + 4t + g | 512 × 10 bits, then s_o, g*, 0, 0 (10 bits each) = 645 bytes |
| Final normalised row, part p | (4L + 2)·4^(τ+1) + 4t + p | same form, zero tail |

- Fields are signed, big-endian, most significant bit first. Depth is λ + τ + 2. A node is keccak of its four children. An unused slot is 32 zero bytes; an empty subtree is the matching constant.
- s_o is the shift of the attention output row. g* is the lowest group whose extremes need that shift (0 if s_o = 0). Together they let a check of one group confirm its part of the row-wide minimum.
- **Residual rows are not committed.** Token id plus attention outputs determine them.
- **Order.** Everything a leaf depends on lies to its left, which the dispute needs: K and V of a layer, then its attention outputs, then the next layer.
- Committed per cell: 3,284 bytes in 12 leaves, 32 keccak permutations including tree nodes (v1: 13,440 bytes, 140 permutations). **V**
- Token ids sit in a second 4-ary tree: 32 ids of 4 bytes per leaf, depth ⌈log4⌈(n + 1)/32⌉⌉.

## 4. Request protocol

1. **Request.** The client draws a secret seed and signs: model root, prompt root and length, output length, H(seed), nonce, expiry.
2. **Serve and sign.** The provider returns the tokens and one signed receipt: request hash, model root, token root, trace root, n, prompt length, time.
3. **Accept.** The client checks the signature and that the signer's bond is large enough, not slashed and not being withdrawn; that the time is now; that the receipt names his request, with n within the position limit; and that the token root is the root of exactly the tokens he got, all of them inside the vocabulary. Otherwise there is no payment.
4. **Reveal.** The client reveals the seed. The challenge is χ = H(seed ‖ request hash ‖ trace root ‖ token root); draw i is H(χ ‖ i) mod N, repeated draws are skipped. The provider derives the units himself.
5. **Open.** The provider sends the committed rows the units need, Rice-coded, the digests of the final row for each column, and one multiproof. Nothing on the wire describes itself. The decoder rejects a value outside its bit range, because it would alias to another value in the packed leaf.
6. **Check** (section 5). With probability q the client also re-executes the request in full.
7. **Pay.** Vouchers in a payment channel, cumulative per channel epoch, settled by the provider when he likes.

**The provider's own rules.** Check the request's signature, expiry, length and token ids; check that the channel is funded and
not closing, and that no more than one request is unpaid. Store request, tokens, receipt and signature (about 1 KB) before the
receipt leaves. The trace need not be stored: it follows from the tokens. **V** (`server_rules`: after a restart with
nothing but that record he answers a sample and wins a dispute)

| Attempt | Why it fails |
| --- | --- |
| Provider grinds roots | He signs before he can know the seed, and a second receipt with other contents for the same request is slashable. Best of 64 roots gains nothing: detection differs by 0.002 (v2) and 0.010 (v1) from no grinding. With a provider-chosen salt instead of a seed the same cheat escapes every time. **V** (A6) |
| Provider withholds or damages the opening | The client re-executes the request in full: detection becomes 1. A damaged opening never passes (1,600 of 1,600). **V** (A8) |
| Provider serves another output than he committed | Step 3 fails (1,000 of 1,000). If he sends no output, `demandOutput` forces the committed tokens on-chain or a slash. **V** (A10) |
| Client withholds or delays the seed | He loses his sample; payment does not depend on it. A dispute without a wrong trace costs him his bond. **V** (A7) |

Whoever moves first in step 7 carries one request of exposure. This is a bounded loss, not a solved problem.

## 5. Checks

| Unit | What is recomputed | Compared with committed data |
| --- | --- | --- |
| C(t) | Token t through all layers from its committed attention outputs: output projection, residual adds, MLP, final norm | digests of the final row of t |
| (l, g) at C(t) | k and v of group g; scores against all keys 0..t; softmax; mix; shift rule | key and value row of t, attention output of group g |
| O(t) | Logits of the committed final row; argmax | token t + 1 |
| Full | Teacher-forced pass over all rows | trace root; every generated token |

Default plan D2: one random token column, two random (l, g) at it, four random O units. Strict plan S2: one column, four
(l, g), every O unit. A single verification pass over the weights can serve many requests at once.

**A failed check is evidence.** An opening holds only committed data, so its multiproof is checked first. If that is right and a
unit fails, the signed receipt and the opening prove the fault to anyone who has the weights, without a chain. **V**
(`test_every_failed_unit_names_its_cell`)

**Optional light client.** For each of the matrices Wo, Wg, Wu, Wd it keeps a secret random vector r over F_p, p = 2^61 − 1,
and r·W: 2.25 MB, plus 1.4 MB of row constants, instead of 2.33 GB. The provider adds the raw accumulators; a wrong one
passes with probability 2^-61. Opening 0.93 MB instead of 0.046 MB, check 15 ms instead of 60 ms. **V** The prototype
reads the embedding row from its table; a real light client would have it opened against the model root (about 6 KB, **H**).
The check convinces only the holder of r, so a failure must be handed to a client with the weights.

## 6. Detection

For b inconsistent units among N and k drawn without replacement: p_s = 1 − C(N − b, k)/C(N, k). With audits,
p = 1 − (1 − p_s)(1 − q). Measured values for eight attacks and both plans are in `results/RESULTS.md`; 40,000 derived
challenges per row agree with the exact counts. **V**

**What sampling cannot do.** One altered attention output is one bad unit: p_s = 0.0002 (D2). No plan that recomputes a
fraction c of the work can do better than c against a provider who needs one bad value. Only q protects a single value.

## 7. Bond

> **B ≥ (1/φ) · max over deviations of G · n / (1 − (1 − p)^n)**

G is the gain per cheated request, p its detection probability, n the number of requests he can cheat before the slash takes
effect, φ the share of a slashed bond that is burned (0.9). Only φ·B deters: a cheater who sees a dispute coming can slash
himself first through a friend, with two receipts for one request, and collect the reward. **V** (63k gas)

| Deviation | G | p (D2, q = 0.05) | B/G for n = 1 | B/G for n = 100 |
| --- | --- | --- | --- | --- |
| Another model, coarser weights, a swapped layer | ≤ serving cost S | 1.00 | 1.1 | 111 |
| Q, K, V of one layer from coarser weights | ≤ 0.54% of S | 0.13 | 8.2 | 111 |
| Float draft, then replay | ≤ (1 − κ)·S − draft | 0.33 (0.26 on 16 prompts) | 4.3 | 111 |
| One token or one value changed for outside gain V | V | 0.05 | 22 | 112 |

- **The last row sets the bond.** For n = 1 it falls only with q: 111 V at q = 1%, 22 V at 5%, 5.6 V at 20%, 1.1 V at 100%. Each step costs q·κ of the serving cost.
- **Many cheated requests need a bond for all of them.** For n far above 1/p the bond is n·G/φ. A client sees the bond and open disputes, but not n. A serial number in every receipt would make n visible to clients who compare notes; it is not built.
- **The reward is not a business model.** It is 10% of the bond and can be lost to a cheater who slashes himself first. The honest challenger then gets his own bond back and has paid his gas.
- **Challenger bond** ≥ the provider's worst defence, 0.48 M gas. **V** (A9)
- **Unbonding time** ≥ dispute window + 64 move times; the escrow's constructor refuses anything shorter.

## 8. Dispute

**Program.** A tape is the list of all intermediate values of one unit, in one binary keccak tree (depth 18, up to 148,743
leaves for TinyLlama). A directory of 1,004 entries of 96 bytes says for every tape tensor which rule computes it, from
which slots, with which static shifts, and gives the root of the weight or table subtree it reads.
Model root = H(directory root ‖ parameters) = `vkHash` of the ERC-8535 entry.

| Unit | Produces | Tape |
| --- | --- | --- |
| KV(l, g, t) | key leaf, value leaf | column of t up to layer l, norm, k, v |
| AO(l, t) | four attention output leaves | column of t up to layer l, norm, q, scores, softmax, mix |
| HF(t) | final row | whole column, norm |
| OUT(t) | token t + 1 | logits of HF(t), running argmax |

**Moves.** Every move has a deadline; whoever misses it loses.

| Step | Who | What |
| --- | --- | --- |
| 1 | Challenger | Posts his bond and one claim: *root* (full re-execution differs), *cell* (names a committed leaf that does not follow from the others) or *token* |
| 2 | Both, root claim only | Provider reveals 16 hashes below the node in dispute, challenger picks the first that differs, until one trace leaf is left (5 rounds at T = 128) |
| 3 | Provider | Posts the root of his tape, shows that it ends in the disputed leaf, and gives the first 16 hashes |
| 4 | Both | Same dissection in the tape (4 rounds) |
| 5 | Provider | Publishes the last four leaves |
| 6 | Challenger | Names one element, its true value and the operands with their paths. The contract runs `ProofCheck` on the step executor |

**Which claim to make.** A failed K, V or final-row check can be named as a cell: its tape reads only the column of t, which the
opening contains. A failed attention output cannot. Its tape also reads the keys and values of the groups that were not
sampled, and a wrong row among them would be an input the challenger is unable to open. He re-executes the request and claims the
root, as he does after an audit or an unusable opening. **V** (`parties.Buyer.claim`, whole requests with eight cheaters)

**What the challenger needs to know.** Model, tokens, his own trace and tape, and the calldata of the provider's moves. To the left
of the first difference his nodes equal the provider's; the siblings on the way up are in the calldata. **V** (the simulated
challenger has nothing else) The game takes a provider's data only from an account without code, so that it is ordinary transaction calldata
and not hidden in an internal call. A provider with an EIP-7702 delegation has to remove it before he can answer.

**Decision.** *Valid* and a value other than the provider's: the provider is slashed. *Valid* and the same value: the
challenger loses his bond. *Invalid* or *Unverifiable*: revert, nothing is decided, he may try again until the deadline.
The special lane LENGTH asks how long a leaf must be: a leaf of another length, a missing leaf and a leaf in an unused
slot are faults by themselves, since no step could be proven on them.

**Why a wrong leaf always loses.** All operands of a rule lie to the left of its result. At the first difference the
operands agree with the honest values, so the rule returns the honest value. **V** by test: 56 of 56 disputes, faults in
53 tensors, decided by 25 of the 26 rules (the first run covered LMSH too); malformed leaves 5 of 5.

**Why an honest provider never loses.** Operands are read from his own tape, trace and the model root. On a consistent
tape every rule returns what the tape says. This needs the contract to compute the same function as the engine: 900
random real tapes, 400 of them for prompts nobody would write, end in the committed rows, and 4,632 steps on extreme operands agree with the
reference. **V** The engine shifts 64-bit numbers and the contract 256-bit ones; publishing a model checks that no
shift can reach the point where they differ.

**ERC-8535 mapping.** One lane; `commitments[0]` = H(trace root, tape root, token root, context, disputed leaf hash);
`outputs` = the element as a 32-byte integer; `proof` = directory entry, disputed leaf and operand leaves with paths. The
"proof" is the data itself; checking is recomputation. A definite defect returns false; running out of gas reverts.

| Rule | Computes |
| --- | --- |
| COPYO, EMB, LAST | copy from a trace leaf, the embedding table, the last partial sum |
| DOT | partial sum plus 256 products of 10-bit weights and activations |
| REQ, ADD, MAP | shift with rounding and saturation; residual add; scaling of a row |
| MM, SQ, NP, SH | running extremes, running sum of squares, normalisation parameters, minimal shift |
| LUT, HADA, HADB | SiLU table times gate; Hadamard transform in two stages (32 and 16 terms) |
| ROPE, SCORE, MX, EXP, TT, PROB, MIX | rotary embedding, one query-key product, running maximum, exponential table, running sum, probability, four keys of the mix |
| SOG, OUTO | row shift and its witness group; output leaf in the trace's format |
| LMSH, AM, TOK | aligned logit, running argmax, chosen token |

## 9. Escrow

| Function | Rule |
| --- | --- |
| Bond | Slashed in full, once: 10% to whoever proved the fault, 90% burned. Withdrawal after the unbonding time |
| Payment channel | One per client and provider, cumulative vouchers bound to an epoch, so a voucher of a closed channel is worth nothing in the next |
| `equivocation` | Two signed receipts for one request with different contents. A copy that differs only in its time is no fault |
| `demandOutput`, `revealOutput`, `outputTimeout` | Within the dispute window, once per receipt and provider. The client deposits what publishing may cost; the provider gets back his base fee and no more, so neither side gains by making the other use the chain. The client's account gets 10,000 gas to take the rest of the deposit; if that is not enough, the rest is burned. 58,592 gas for 32 tokens |

Nothing is posted per request.

## 10. Parameters of the prototype

q = 0.05; plan D2; fan-out 16 (4 bits per round); four leaves in the last round; leaves of at most 2,048 bytes; move time 1 h;
dispute window 1 day; unbonding 14 days; bond 10 ether; challenger bond 0.1 ether; reward 10%; reimbursement up to 100 gwei.
The time and money values are placeholders for a devnet, not recommendations.
