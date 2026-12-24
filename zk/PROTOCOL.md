# Spot-check proofs for integer LLM inference: protocol and threat model

This document describes the protocol exactly as built in this repository (from commit `5fbbfbd` on, which contains the fixes of the
review by a separate AI agent, section 11). Labels: **VERIFIED** means a
test or a measurement in this repository shows it (the test is named); **HYPOTHESIS** means it is argued here but not shown by a
test or an external proof. Security arguments that apply published theorems to this protocol are HYPOTHESIS: they have not been
checked by anyone but the author and one review by a separate AI agent (section 11).

Section numbers are referenced from the code: section 3 from `circuit.h` and `Shape.sol`, section 4 from `SpotAdapter.sol`,
section 5 from `SpotAlgebra.sol`, section 6 from `tests/test_zk.py`, section 7.3 from `circuit.h`.

---

## 1. Statement, roles, flow

**The computation.** The model is the bit-exact integer TinyLlama-1.1B of `intllm-verify` / `integer-llm-fidelity`: int16
weights with one power-of-two exponent per output row, 10-bit activations, 20-bit residual stream, integer RMS normalisation with
a table-driven reciprocal square root, integer rotary embedding, softmax from a fixed exponential table with integer
normalisation, SiLU from a per-layer table, every rescaling a rounding right shift, the next token the first argmax of the
logits. A **column** t is everything the model computes for position t through all 22 layers, attention over positions 0..t
included.

**What one proof states** (VERIFIED by `tests/test_proofs.py`, `tests/test_attacks.py`): for a verifier key vk = (public
integers, weight root, rotary-table root), a request commitment `root` to the keys and values of n positions, and public
(t, tok, next, out) with 1 ≤ t < n and t ≤ 508:

> the key and value rows that `root` holds for position t are what the model committed in vk computes from token tok at
> position t and the key and value rows that `root` holds for positions 0..t−1; and if out = 1, `next` is the first
> argmax of the logits of column t.

Position 0 is always the fixed first token (BOS); its keys and values are constants of the model, held in the weight
commitment, and the proof checks that `root` holds exactly them (claim 58). Columns attend to at most 509 positions (t ≤ 508):
beyond that the softmax argument of 7.3 no longer excludes a wrap-around modulo p. Several columns of several requests can share
one proof (B ≤ 64 columns, ≤ 64 requests); the chain verifier takes one column of one request.

**Roles.**

| Party | Holds | Does |
| --- | --- | --- |
| Model owner / provider P | weights, weight commitment (codeword 36.8 GB on disk), per request: tokens, keys, values, 32-byte seed | commits to the weights once and publishes a registration proof; serves requests, commits to every request while serving; proves challenged columns |
| Client C | its request, the served tokens, vk (≈ 650 bytes of integers and two roots) | sends H(seed) with the request, reveals seed after P's commitment, checks proofs (about 50 ms for the registration proof once, 7–9 ms per proof, one thread) |
| Chain | ERC-8535 registry entry for vk (content-addressed by keccak256(key)), adapter, an escrow/consumer | checks one column proof in one transaction when C and P disagree |

**Flow of one request** (VERIFIED end to end in `tests/test_chain.py` and `contracts/src/SpotCheck.sol`):

1. C → P: request, containing `seedHash = keccak256(seed)` for a 32-byte secret seed.
2. P serves: runs the engine, keeps the keys and values of all n positions, and builds the request commitment `root`
   (section 2.4) at serving time (B1 in REPORT). P returns the tokens and (root, n, tokens hash).
3. C reveals `seed`. The k challenged columns are k distinct positions in 1..n−1 drawn from
   `keccak256("spot challenge" ‖ seed ‖ request ‖ root ‖ tokens)` in counter mode with rejection
   (`SpotCheck.positions`, `protocol.challenge`). P cannot predict them when it commits (A2 in section 8).
4. P proves the k columns, in one proof or several (each proof on a request consumes one of its mD = 2 random rows).
5. C verifies; on disagreement either side takes the column to the chain (`SpotCheck.prove` → `ProofCheck.checkOne`
   → `SpotAdapter.verify`), which returns Valid / Invalid / Unverifiable as ERC-8535 defines them.

---

## 2. Primitives and commitments

### 2.1 Field and hash

- Base field KoalaBear, p = 2^31 − 2^24 + 1; extension F = F_p[X]/(X^4 − 3), |F| ≈ 2^123.9. Every challenge lives in F.
- Hash: Keccak-256 everywhere (transcript, Merkle trees, proof of work), so that the EVM can follow at 30 + 6 gas per word.
  Merkle nodes are cut to 26 bytes (collisions cost 2^104); leaves are hashed whole.
- Field elements are hashed as canonical 4-byte big-endian integers; an extension element as its four coefficients c0..c3.

### 2.2 Transcript (Fiat–Shamir)

State st (32 bytes, initially zero) and a byte buffer. Absorbing appends to the buffer. Squeezing sets st ← keccak(st ‖ buffer) and
clears the buffer. A challenge in F is one squeeze; its coefficient k is the k-th 8-byte big-endian chunk of st modulo p.
Proof of work with b bits: squeeze (only if something waits in the buffer), absorb an 8-byte nonce, squeeze, and require b
leading zero bits of st. Query positions: 4-byte big-endian chunks of st masked to the domain, eight per squeeze, then sorted and
deduplicated. Every prover message that is not a Merkle opening is absorbed before the next challenge; opened leaves are bound
by roots absorbed earlier and are not absorbed again.

### 2.3 Code and Merkle commitment

A committed **matrix** has R rows of 2^lc cells (coefficients). Each row is encoded as a Reed–Solomon codeword of length 2^ln
(evaluations on a coset structure of the 2^ln-th roots of unity, `rs_point`), the codeword matrix is hashed column by column
(one leaf = one position of all rows), and a Merkle tree with a multiproof opens any set of positions. Rows over the extension
field are stored two to a 32-byte word (`wide_at`); the last vector of the inner levels uses the same layout.

### 2.4 The request commitment (made while serving)

For a request with n positions the matrix D holds, row after row, the key and value rows of position 0, 1, .., n−1 (layer by
layer, 22 · 512 values per position for TinyLlama: 4 key-value heads × 64 × 2), as int16 values in the field. A row holds
whole positions (`req_w`): at least padD units of each row stay for **random cells** (npD of them per row), from AES-128-CTR
keyed by keccak(seed of the request), so the provider can drop the codeword and rebuild it from the 32-byte seed. After the
R data rows come mD = 2 **random rows over the extension** (8 base rows), one consumed by each proof that opens this
commitment. lc is the smallest that keeps R ≤ maxD = 63; the code has rate 2^−exD = 1/4. The root of this matrix is the request
commitment: it is a polynomial commitment, so no hash has to be evaluated inside the proof (section 9.1).

### 2.5 The weight commitment (made once) and its registration

Everything model-specific is cut into u × u **tiles** (u = 512): every weight matrix (q, k, v, gate, up, o, down for each layer;
the LM head with its per-row exponent folded in; the embedding, transposed), the **model vectors** (powers 2^c of the weight
exponents, per-layer SiLU tables, the exponential table, the keys and values of BOS, and two unused vectors kept for layout), and
the **public lookup tables** (five columns). Tile i gives rows 0..u−1 of a matrix W, coefficients iu..iu+u−1; then padw = 65,536
random coefficients per row, then 16 random rows (four over the extension, one per registration proof). K = 4,212 · 512 + 65,536 =
2,222,080 coefficients per row, code length 2^24, one leaf = one position of all 528 rows (2,112 bytes). Building it takes
about 2 minutes and writes 36.8 GB (VERIFIED, `bench/results/p5_weights.json`).

**Registration proof** (one-time, `register.h`): after the root, a random combination of all rows — eq(zl) over the u rows
(ub = 9 variables), times β, plus one of the four random rows — is shown to be the codeword of a polynomial of degree < K: its
coefficients from K on are zero (powers of θ), its part on the public-table tiles equals what the checker computes itself (powers
of λ), and it agrees with the opened weight columns at qr = 2,000 positions, through the inner levels of section 4. About 5.03 MB,
6–7 s to make, 40–50 ms to check (VERIFIED, same file). It shows that all 528 rows are within relative distance
δ_r = 1 − 2^(−84/2000) ≈ 0.029 of codewords of degree < K, except with probability 2^−100 (section 7). It is checked off chain
by the client or anyone; it is not checked on chain (section 12).

### 2.6 Per-proof matrices

- **A, the witness matrix** (src 0): rows of 2^lc = 131,072 cells (real model): DU · u = 126,976 data cells and padU · u = 4,096
  random cells. Data: the witness of every column (UA units each), the multiplicities of the tables, a copy of the model vectors,
  and the one-time pads of all messages (section 6). Rate 1/4 (client profile) or 1/16 (chain profile).
- **A2, the folded weights** (src 1): the vector V2 of all tiles folded over their rows (rows2 rows over the extension), then one
  random row over the extension; each row with 4,096 random cells. Same code as A.
- **Inner levels**: the folded vector of section 4.7, committed again and again at rate 1/16 while it is folded.

---

## 3. The circuit

The statement in numbers lives in `prover/circuit.h` (and is recomputed by `contracts/src/Shape.sol` from the public integers).

### 3.1 Public integers (in vk, absorbed first)

ub, L, d, f, H, KV, V, T (context capacity, a power of two), kP, kN, xtmax, bos, the code and query parameters (lc, ln, padU,
maxD, mD, exD, qD, qs, qw, qi, gs, gi, ga, m1, kf, li, mf, Tw, lnw, padw, jw, qr, padD, al), then the **static shifts**: residual
rescale a[2L], rotary q and k shifts srq[L], srk[L], softmax index sidx[L]. These shifts are public; they are a few bits per layer of
information about the model. Prover, verifier and contract refuse a key with a > 10, srq or srk outside 0..17, sidx outside 5..11,
xtmax outside 1..507, or kN, kP outside 1..14 (section 7.3), keys above the sizes of section 7.3, and keys whose shape they cannot handle (d, f and 2·KV·64 multiples of
u, H · 64 = d, KV a divisor of H, T a power of two, enough random cells for the queries); VERIFIED for the native side by
`test_parameters_outside_the_unique_range` and `test_no_key_stops_the_verifier`, for KV in the contract by
`test_key_value_heads_that_do_not_divide_the_heads_are_refused_by_the_contract`, for the rest of it by reading (`Shape.read`). The contract
refuses many more shapes (section 10).

**Ranges.** A client gets the key from the provider. So prover and verifier check every integer before they compute with it, since commit
`cc5494b` (`Pub::ints` and `Pub::relations` in `prover/circuit.h`, `key_sizes` in `prover/commit.h`). The rules above and section 7.3 are
tighter for some of them.

| Integers | Range |
| --- | --- |
| ub, L | 6..14, 1..128 |
| d, f | 64..2^14, 64..2^16; d/u a power of two |
| H, KV | 1..256 |
| V, bos | 1..2^20, 0..V − 1 |
| T, Tw | powers of two from 2 to 2^13, T ≤ Tw, H · T a multiple of u |
| m1, lc, ln | ub ≤ m1 ≤ lc ≤ ln ≤ 24, lc ≤ m1 + 10 |
| padU, padD | 1..2^18; padU · u ≥ qs + 16, padD · u ≥ mD · qD; 2^(lc − ub) − padU a positive multiple of al |
| maxD, mD, qD, qs, qw, qi, qr | 1..2^12 |
| exD, li, kf, mf | 0..18, 0..18, 1..10, 4..16 |
| gs, gi, ga | 0..64 |
| lnw, padw, jw, al | 6..24, a multiple of u up to 2^24, 0..8, 1..64 |

No code has more than 2^24 positions: this also limits the longest request and the folded row of the registration proof.

T is also at most the number of positions of the model, because the key holds T rows of the model's rotary tables. Only the prover sees the
model, so only the prover checks this. It refuses a larger T since commit `dbeb43d`; before, the missing rows were filled with what follows the
tables in the model file, weights among it.

**Work.** Ranges alone do not limit what a key costs its verifier. Over all its columns a proof has at most 2^22 units of witness cells and
2^22 units of lookups, and it has at most 2^16 rows. Its requests hold at most 2^23 units of keys and values, and so do the requests of its
columns, counted once for each column. The number of weight tiles, times one plus the tiles per table column, is at most 2^24. With 64
columns at T = 512 the 1.1B model uses 13%, 14%, 3%, 9% and 0.05% of these. VERIFIED by a search with random keys that hang together, random
proofs, and the cryptographic checks left out: the costliest statement took less than 5 s and 1.1 GB on 2 CPU cores.

A key within these rules can still be a weak one. The number of queries and the bits of proof of work are the provider's choice, and the
verifier does not judge them. `security` in `py/spotzk/core.py` computes what they are worth.

### 3.2 Witness of a column

63 families of cells (`enum AF`), per column 2.67 M cells at T = 128 (4.32 M at T = 512): the residual stream at the 45 normalisations
(XS), its truncation (XT) and normalised output (HH, HLO), projections before and after saturation (PY, Py, PLO), SiLU (SIL), rotated
q and k (RP, RQ), attention scores in digits (JJ, FI, EX), softmax numerators and digits (PP, QH, QK), attention output and its
remainder (OO, ORM), gated product (PQ, PRM), rounded residuals (XSP), logit distances (DLO, DHI), the one-hot selections that
witness minimal shifts (E1A..E2P), maxima and sums (MX, TOT), 29 scalar families with one value per normalisation or rescaling (shifts, their
powers of two, mantissas, thresholds, sums of squares and their range limbs), and the high limb of the rescaled residual (XSH).

### 3.3 Lookups and tables

Every range check and every table function is a lookup of a tuple of up to four cells (or virtual values that are linear in
cells) and a tag into 11 tables (`enum TF`); 48 families of lookups (`enum LF`), 2.94 M lookups per column at T = 128.

| Table | Entries | Tuple | Used for |
| --- | --- | --- | --- |
| T_R | 2^(SR+1) | (v, 2^s), 0 ≤ v < 2^s, 1 ≤ s ≤ SR; two special entries (¼, ½) and (½, 1) | remainders of rounding shifts, range limbs; the special entries encode shifts −1 and 0 (no rounding) |
| T_XT | 11 · 1024 | (v + 512, 2^sh), sh ≤ 10, \|v\| ≤ xtmax at sh = 10 | truncated residual |
| T_C10 | NC · 4096 | (Y, sat(Y), 2^c) | projection outputs and their saturation |
| T_C12 | 8192 | (R, clamp(R)) | rotated values; the committed key and value rows |
| T_S | L · 1024 | (y, silu_l(y), l) | SiLU (model column) |
| T_X | 65,536 | (j, is-max, exp(j)) | softmax exponentials; **public**: the table round(e^(i/256) · 4096) is the same for every model of the family (`exptab.h`), and a model with another one is refused |
| T_Z | 2^(KZ+1) | (r, is-max, 2^k) | score remainders |
| T_P | 2^(2 kp) | (hi digit, lo digit) | softmax normalisation digits |
| T_Q | 4096 | (256 + mi, jn, lo, hi) | reciprocal square root: S ∈ [lo, hi] ⇔ mantissa 256 + mi at exponent −(jn+2); **public** (depends on d only) |
| T_M | 129 | (s, 2^s, sign, threshold), (v, 2^v) | minimal shifts and exponents |
| T_RX | 4096 | (v, 2^s), s ≤ 11, tag 12 | remainders of the two residual additions per layer only |

The model column of T_S (SiLU per layer) comes from the model vectors; all other entries are public. In the weight commitment the
tables are stored at capacity Tw; a proof at T ≤ Tw uses a prefix of each.

Range checks added after the review (section 11): every softmax numerator P < 2^13 (family LA7); per head, u = 2 Σ_{s≤t} P_s − 8192 + t
and 2t + 1 − u below 2^10 (LA8, LA9: their tuples are linear forms over the numerators, like the count of maxima LA6); the rescaled
residual as two 10-bit limbs of XSP + 2^19 (LX3, LX4); the normalisation output shift minus kN − 1 below 2^5 (C11).

### 3.4 Matrix products and the weights

A column computes about 1.1 G multiply-adds. None is a lookup. After the lookups are reduced (section 4), every matrix product
appears as a sum over output rows of (row weight) × (row of W) · (input vector). The prover makes one **weight pass**
(`pass.h`, AMX on this machine): every tile folded over its u rows with the eq vector of the lookup point, VT_i[j] = Σ_r ez[r] ·
tile_i[r][j]. VT is the folded-weight vector V2 that is committed as A2. Stage 2 turns the products into one claim about V2 (claim
61) and one about the input vectors (claim 21); qw random positions of the weight code then tie V2 to the weight commitment (4.5).
The same pass serves the model vectors and the public tables (they are tiles too).

### 3.5 Attention and the prefix

Scores are q · K[s] for all positions s ≤ t, with the keys K[s] read **directly from the request commitment D**: claims 26 and 27
are claims about cells of D (src 2 + request), with weights eq(point) over positions s < n and over the 64 dimensions; positions
s > t get weight 0 through public masks that depend on t only. The keys and values that column t itself produces enter the lookups of
family LR2 as committed cells of D: the tuple (rotated value, committed cell) must be in T_C12, which forces the committed cell to
be the saturated rotated value. So the column is bound to `root` on both sides: the prefix it reads and the rows it writes.

---

## 4. The proof, step by step

Order of everything the prover sends and every challenge (`Arg::run`, `Proto::run`; the same order in `SpotAdapter._script`).

1. **Absorb** the tag "spot-check proof v1\0" (20 bytes), the public integers, the weight root, the number of requests and of
   columns, per request (root, n, use), per column (rq, t, tok, next, out).
2. **Commit A** (root), proof of work ga = 10 bits.
3. **Lookups.** Challenges α, γ (γ² .. γ⁴ derived). Every lookup leaf is 1/(α − tuple(γ)) with numerator 1 for active leaves
   (activity is public: it depends on t and the layout only); table leaves have numerator −multiplicity. **LogUp-GKR** over
   n = log2(leaves · u) variables (22 at T = 128): six masked messages at the root (p0, p1, q0, q1, q0·q1 and its inverse: the
   fractions add up to 0 over a non-zero denominator), a line challenge; then for each layer k = 1..n−1 a challenge λ, k sumcheck
   rounds of a cubic (three masked coefficients each, one challenge each), four masked values, a line challenge. Output: claims Pc,
   Qc about the leaves at a point z.
4. **Stage 1** (challenge κ): the leaf claims become linear forms in cells, except products of one scalar per normalisation or
   rescaling with a linear form of its cells. Kt — the public part of the table side, a number that depends only on public tables and
   challenges — is sent in the clear; two masked sums; a batched sumcheck of degree 2 over n1 variables (two masked coefficients per
   round); 14 masked values at its point. Challenge ω; five masked values (sums of squares and largest elements).
5. **Stage 2** (challenge β): nine groups of products over cells, batched: matrix products (folded weights × inputs), gated product,
   attention mix (softmax × values of the prefix), scores (rotated q × keys of the prefix), projections, residual steps,
   normalisations, and the two selections of rescalings. Degree 4, n2 rounds (four masked coefficients per round); then 30 masked
   values of the arrays at its point, and four products of them.
6. **Facts of the statement**: challenge ch (first column, served token, model vectors), one masked value (the model vectors), challenge θ
   (combines tiles, model vectors and tables into claim 61).
7. **Commit A2** (folded weights V2 and one random row).
8. **Weight positions**: proof of work gs, qw positions of the weight code; the opened leaves (528 values each) and one multiproof.
   Each gives a claim "the polynomial with coefficients V2 takes the opened, folded value at this point".
9. **Products of pads**: every product of two masked messages that the verifier uses brings a third pad that must equal the product
   of their pads. Three dummy pairs; challenges for k3 = log2(#products) variables; a sumcheck of degree 3 over them (masked
   coefficients); three values in the clear.
10. **Batching**: challenge ζ (weights of the 16 masking cells per row), the mask sum in the clear, challenge τ. All claims and
    equations become one linear claim about the cells of A, A2 and every D, with factors τ, τ², …
11. **Row fold**: K0 sumcheck rounds over the rows of all matrices (two values in the clear per round, one challenge), which
    leaves one folded row per code: a vector v of length R·2^m1.
12. **Inner levels** (`levels.h`): commit v (rows of 2^m, rate 1/16); proof of work; open qs positions of A and A2, qD positions of
    every D (level 0) or qi positions of the previous level, each with one multiproof, each giving one linear claim about v; a challenge
    combines them; a sumcheck over the rows of v; fold by 2^kf = 16; repeat until v has at most 2^mf entries in one row, which are
    sent in the clear; final check: claim = f(final point) · <eq(final point), v>.

Sizes: S1 and S2 in REPORT (chain profile 311–314 KB for one column of the real model, VERIFIED by the fixtures).

---

## 5. Claims and equations

Each claim is "a linear form in committed cells equals a value"; the value is a public number plus a linear form in pads. Claim c
enters the batched claim with factor τ^c, c = 1, 2, …:

1 multiplicities; 2 direct terms (all lookups whose tuple is linear in cells); 3–8 the scalars PWSH, MANT, PWS, EH, ES, PWSP at
the stage-1 point; 9 tot; 10 tot = Σ exp; 11 U1; 12 U2; 13 U3; 14 U6; 15 U8; 16 sums of squares; 17, 18 largest residual
elements (two selections); 19 largest attention output; 20 largest gated product; 21 matrix inputs; 22 SiLU; 23 up projection;
24 softmax numerators; 25 rotated q; 26 keys of the prefix; 27 values of the prefix; 28 PW (projection exponents); 29 PWA
(residual exponents); 30 Y; 31 residual step; 32 xt; 33 x; 34 o; 35 o remainder; 36 pq; 37 pq remainder; 38–57 the four
selections, each: high part, low part, high sums to 1, low sums to 1, sign; 58 first column = keys and values of BOS;
59 served token (only if out = 1): its logit distance is 0; 60 model vectors; 61 weights (tiles, model vectors, tables);
then one claim per opened weight position; then the n + 12 equations between messages (GKR layers, stage sums, products,
pad products).

The arithmetic contracts recompute every claim's value at the final point, every pad weight and the total; `dbg2.py` compares them
with the native verifier claim by claim (VERIFIED for tiny and real fixtures after the last format change).

---

## 6. Zero knowledge

Goal: honest-verifier zero knowledge in the random-oracle model — a proof reveals nothing about the weights, the model vectors,
the activations, keys, values or logits beyond the statement. **HYPOTHESIS** as a whole (argued here, not proven formally); the
counting conditions and the rank conditions are VERIFIED (`tests/test_zk.py`), and the uniformity of message values is tested
empirically (C4).

### 6.1 What the verifier sees, and what hides it

| Seen | Hidden by | Condition |
| --- | --- | --- |
| Every masked message (GKR, stages 1–2, values, products, pad-product rounds) | its own one-time pad: a uniform extension element stored as four cells of A and used once | fresh pad per message, none reused, none left over — VERIFIED `test_every_message_has_its_own_mask` |
| Kt | nothing to hide: a function of public tables and public challenges | — |
| Three values of the pad-product sumcheck | three dummy pairs of pads | the first two are uniform; the third follows from the first two and the transcript |
| Mask sum, 2 K0 row-fold messages | 16 masking cells per row (4 extension elements, weights ζ_m^(i+1)) | the masking cells enter the sum and the 2 K0 messages through 2 K0 + 1 independent linear forms — VERIFIED `test_row_sumcheck_is_hidden` |
| Opened columns of A and A2 (qs positions) | padU · u = 4,096 random coefficients per row | random coefficients ≥ opened positions + masking cells — VERIFIED `test_random_cells_suffice` |
| Opened columns of a request matrix (qD positions per proof) | npD random cells per row | npD ≥ mD · qD: all proofs a commitment allows — VERIFIED same test |
| Opened weight columns (qw per proof, qr = 2,000 per registration) | padw = 65,536 random coefficients per weight row | distinct opened positions over the commitment's life ≤ padw: with two registrations (65,536 − 4,000) / 33 ≈ 1,860 client proofs or 2,200 chain proofs, with all four (65,536 − 8,000) / 33 ≈ 1,740 or 2,050; then the commitment must be renewed (HYPOTHESIS that this is the only budget). Forced disputes consume it too |
| The folded vector v and everything after it (inner roots, openings, rounds, last vector) | the random row of A2 and of each D enters v with a non-zero weight | each random row used by one proof only: A2 per proof; D has mD = 2 and `use` selects one; `SpotCheck` records consumed rows and refuses a second proof with the same row (VERIFIED, `test_dispute_in_one_transaction`) |
| Merkle paths | sibling hashes of leaves that contain random coefficients | random oracle |

### 6.2 Argument (HYPOTHESIS)

Every value the verifier sees is either (i) a masked message, uniform and independent of everything else because its pad is
used nowhere else except in the batched linear claim; (ii) a public function of public data; or (iii) part of the opening of
the batched linear claim Σ_c τ^c ⟨w_c, cells⟩ + Σ_i π_i pad_i = total, where total is a public function of masked messages.
For (iii) the opening is a Ligero/Brakedown-style opening with three kinds of randomness: random coefficients in every row
(opened positions are uniform), masking cells (the row-fold messages are uniform given the sum), and a random row in every folded
combination (the folded vector is uniform given its inner product with the public functional). A simulator therefore samples
uniform values for (i), computes (ii), and for (iii) samples a uniform folded vector subject to the one linear relation the
verifier checks, uniform opened columns, and row-fold messages satisfying the sumcheck relations; the joint distribution matches
the real one when the rank conditions of 6.1 hold for every challenge — they are checked for the actual shapes, not for all
possible challenges, and they could fail on a set of challenges of probability ≤ (degree)/|F| (HYPOTHESIS that this is the only
failure).

### 6.3 What is revealed on purpose or unavoidably

- The public integers: architecture, vocabulary size, and the static shifts (a, srq, srk, sidx) of every layer, xtmax.
- The statement: n, t, tok, next, out, and which `use` of the request commitment the proof consumes.
- Proof size depends only on public values (n, T, B).
- **Unprovable columns**: 0.0092% of honest columns hit a limit the circuit cannot express (C6, REPORT). If such a column is
  challenged, P cannot prove it; refusing reveals that some value of that column is near a limit.
- **On chain**: `SpotCheck.prove` takes all n + 1 tokens as calldata to check their hash, so a dispute publishes the conversation.
  A Merkle commitment to the tokens would publish only tokens t and t + 1 (not built).
- Timing side channels are not addressed.

---

## 7. Soundness

### 7.1 Per-step error (round-by-round, grinding counted)

`security()` in `py/spotzk/core.py`; error of each step in bits (−log2), real model. Unique-decoding radius throughout.

| Step | Client T=128 | Client T=512 | Chain T=128 | Chain T=512 | Source of the bound |
| --- | --- | --- | --- | --- | --- |
| lookup challenge α (with ga = 10) | 112.4 | 111.9 | 112.4 | 111.9 | leaves/\|F\|; γ adds ≤ log2 5 = 2.3 bits more (≥ 109.6) |
| one sumcheck round | 122.0 | 122.0 | 122.0 | 122.0 | degree ≤ 4 |
| batching (τ, ≤ 400 claims and equations) | 115.3 | 115.3 | 115.3 | 115.3 | Schwartz–Zippel |
| folding, main code | 105.0 | 105.0 | 103.0 | 103.0 | 2^ln/\|F\| per challenge, BCIKS20 Thm I.4 (lines), Diamond–Gruen 2024 Cor 3.7 (tensors) |
| folding, inner levels | 107.0 | 107.0 | 107.0 | 107.0 | same |
| queries, main code (with gs) | 100.1 | 100.1 | 100.1 | 100.1 | qs · log2(1/(1 − δ)), δ = (1 − ρ)/2 |
| queries, request code | 100.1 | 100.1 | 100.6 | 100.6 | same, ρ = 1/4 |
| queries, weight code | 101.8 | 101.8 | 100.8 | 100.8 | per query K'/2^24 + δ_r (two polynomials of degree < K' agree there; δ_r from registration) |
| queries, inner levels (with gi) | 100.9 | 100.9 | 100.1 | 100.1 | ρ = 1/16 |
| hash collisions (26-byte nodes) | 104.0 | 104.0 | 104.0 | 104.0 | birthday |
| registration, folding | 112.8 | 112.8 | 124.8 | 124.8 | tensor over 9 variables, after the first proof of work |
| registration, line β | 115.9 | 115.9 | 127.9 | 127.9 | 2^24/\|F\|, after a second proof of work (added after the review: β follows a clear value) |
| registration, queries | 100.0 | 100.0 | 112.0 | 112.0 | 2,000 queries define δ_r |
| registration, degree check | 102.0 | 102.0 | 102.0 | 102.0 | 2^22/\|F\| |

Minimum: 100.0 bits (client), 100.09 bits (chain), the pre-registered target. Query positions are drawn independently and repeated
ones are opened once; that does not weaken the bound, because all q draws land in an agreement set of relative size ≤ 1 − δ with
probability ≤ (1 − δ)^q either way (the review's F6(a) counts distinct positions instead). An adversary that makes Q random-oracle queries
succeeds with probability at most about Q · 2^−100 (round-by-round soundness of the Fiat–Shamir transform). HYPOTHESIS: that the
cited theorems apply to these codes and combinations as stated in `security()`, and that no step is missing from the table.

### 7.2 Tests

VERIFIED (`tests/test_attacks.py`, C3 in REPORT): every witness family off by one cell, 300 random cells, multiplicities, the model-vector
copy, products of pads, folded tiles, committed folded weights, request rows that differ from the committed ones, the inner vector, words
that are no codewords (witness and folded weights), the statement moved away from the witness (next, token, position), a committed
row that is wrong, other weights, a wrong token, residual steps looked up in the general remainder table, the review's three coordinated alternative witnesses (numerators moved by ½,
a non-integer rescaled residual, a normalisation at shift kN − 1, each with a request committed to agree with it), other statements,
other public parameters, a proof of another request, flipped bits, malformed proofs: none accepted. The Solidity verifier gives the same
verdict as the native one on every honest and tampered proof tried (C5), all of them for the two shipped shapes. For other shapes it did not
(section 10).

### 7.3 Every rounding step has one solution, for any committed model

A proof binds the output only if the circuit is a function: for every committed model and input exactly one witness satisfies it.
The weights, the weight exponents and the tables of the model are hidden, so this must hold whatever they are. Residual values
are bounded by the truncation lookups of the next normalisation: |x| ≤ xtmax · 1024 + 511 ≤ 519,679 at the largest shift (486,911
for the real model's xtmax = 475), |x| ≤ 512 · 2^9 + 2^9 below it.

| Step | Relation in the field | Ranges enforced | Unique because |
| --- | --- | --- | --- |
| projection | acc = 2^s Y + r | \|Y\| ≤ R(s), 0 ≤ r < 2^s, s < 22 (T_C10) | 2 R(s) 2^s < p for every s, whatever acc is (`yrange`) |
| residual addition | acc = 2^s (x_new − x′) + r − 2^(s−1) | 0 ≤ r < 2^s, s ≤ 11 (T_RX), \|x_new\| ≤ 519,679 | two solutions would differ by δ with \|δ\| · 2^s ≥ p − 2^s, i.e. \|δ\| ≥ 1,040,383 > 2 · 519,679 |
| residual rescale | x = 2^a x′ + r | 0 ≤ r < 2^a, a ≤ 10 (public), \|x′\| < 2^19 (LX3, LX4) | two solutions would differ by δ with \|δ\| · 2^a ≥ p − 2^a > 2^20 · 2^a |
| normalisation | x · mant = 2^s q + r, r = lo + 2^kN hi | \|q\| ≤ 512, s minimal (one-hot witness), s ≥ kN + 1 (C11), mantissa from T_Q | minimal s ≤ 19 for \|x · mant\| < 2^28; 2^(10+s) < p; s ≥ kN + 1 keeps hi off the special entries of T_R (at s = kN − 1 there were two outputs per element); T_Q is public and its intervals do not overlap, **up to the sizes named below** |
| attention output, gated product | v = 2^s o + r | \|o\| ≤ 512, s minimal, s ≤ 20 | 2^(10+s) < p |
| rotary | t = 2^sh R + r | \|R\| < 4096, sh ≤ 17 (public) | 2^(13+sh) < p |
| softmax: scores | max, distances < 2^26, digits | T_Z, T_X | all ranges < p |
| softmax: numerators | 2 TOT P + a = 8192 EX + TOT, a + b = 2 TOT − 1 | a, b < 2^(SR+kp) (digits), P < 2^13 (LA7), EX ∈ [0, 4096] (public T_X), TOT = Σ EX, per head 2 Σ P − 8192 + t ∈ [0, 2t + 1] (LA8, LA9), t ≤ 508 | a ∈ [0, 2 TOT) over the integers; another solution must wrap: 2 TOT P′ = 8192 EX + TOT − a′ + k p with k ≥ 1, which raises Σ P by K p/(2 TOT) − (less than n) with K = Σ k ≥ 1; with TOT ≤ 4096 n that leaves the window of width n unless n² > p/8192, i.e. n ≥ 510 attended positions |
| served token | D_v = L_next − L_v ∈ [0, 2^27), D_v ≥ 1 for v < next | T_R limbs | two candidates u, u′ would need L_u − L_u′ ∈ [0, 2^27) and its negative too, so L_u = L_u′, and the first index wins |

Five rows were not enforced in the first complete version. Two were found while writing this table (deviation 6, commit `d35c3f9`):
residual additions could use shifts up to SR = 14 (two to eight solutions modulo p for s from 12 to 14; the real model never
exceeded 11 in 276 M residual steps measured over 12 prompts), and the bounds of the reciprocal square root were model vectors that a
provider could have made overlap. Three were found by the review by a separate AI agent (section 11, deviation 18, commit `5fbbfbd`), each with
a demonstrated accepted false statement: softmax numerators were not range-checked at all (they could move by ½), the rescaled
residual was unbounded, and a normalisation at shift kN − 1 had two outputs per element. VERIFIED: the new checks exist and the
coordinated alternative witnesses are refused (`test_softmax_numerators_moved_by_half`, `test_rescaled_residual_with_another_remainder`,
`test_normalisation_below_kN_plus_one`, `test_residual_steps_use_their_own_table`, `test_parameters_outside_the_unique_range`). The
table as a whole remains HYPOTHESIS: the review found three gaps in a table the author believed complete, and follow-up work after
publication found one more (next paragraph), so this one may still miss one.

**Sizes for which the row on the normalisation was wrong.** Up to commit `9b9f7ac` prover, verifier and contract accepted keys for which
that check proves nothing:

- *T ≥ 1,024.* The range limbs have SR = max(14, 6 + log2 T) bits. From SR = 16 on, two limbs cover 2^32, more than p = 2,130,706,433,
  so every field element is a sum of two limbs. The interval check of the sum of squares (C5, C6) then accepts any mantissa, and the other
  checks made of two limbs (C7, C8, C10) accept any shift. A false statement was accepted: a random two-layer model at T = 1,024, with one
  wrong mantissa and another served token.
- *d = 4,096 at T = 512, and every d ≥ 8,192.* The sum of d squares can reach d · 2^18. Together with the reach of two limbs, 2^(2 SR), it
  must stay below p. Otherwise one sum fits two entries of T_Q.

Since commit `f94b429` all three refuse a key with d · 2^18 + 2^(2 SR) > p: `Pub::derive` in `prover/circuit.h` for prover and verifier,
`Shape.read` for the contract (VERIFIED, `tests/test_regressions.py`). What remains is T ≤ 256 with d ≤ 4,096, and T = 512 with
d ≤ 2,048. Every key that was shipped or measured has T ≤ 512 and d ≤ 2,048. The tables may still be stored for a capacity of Tw = 2,048:
that is no context, and the checks of a proof depend on T alone.

**Fidelity is a separate matter.** The circuit computes over the field; it equals the integer engine when every accumulator stays
below p/2 in absolute value. For the real model this holds by a wide margin (largest residual accumulator 2^21.9, largest logit
2^23.9, measured over 12 prompts), and for every input by a bound from the weights alone (largest accumulator 2^27.7 < p/2,
largest logit 2^28.0 < p/4, VERIFIED, `bench/weight_audit.py`); the honest proofs pass (C1, C2). For a hidden model nobody can check this, but it does
not matter for soundness: whatever is committed defines the function the proofs certify.

### 7.4 Binding to the commitments

- To the request: the prefix's keys and values and the column's own rows are cells of D (claims 26, 27 and family LR2); D is
  opened at qD positions and folded with the other matrices. Binding needs only collision resistance of the 26-byte tree and the
  proximity bounds above.
- To the weights: V2 is tied to the weight commitment at qw positions of a code of rate ≈ 0.136, given that the registration showed
  the committed rows are δ_r-close to codewords.
- To the statement: everything in it is absorbed first; vk is fixed by its hash in the ERC-8535 entry.

---

## 8. Threat model

### 8.1 Adversaries

- **Cheating provider** — wants to serve tokens that the committed model did not produce, or to spend less compute:
  another model, cheaper quantisation, a swapped layer, edits of single tokens, drafts from a cheaper model followed by an honest pass,
  or steering outputs; may refuse proofs, claim columns are unprovable, grind its own randomness, choose `use`, and commit its own
  model (weights and tables) in any form that passes registration.
- **Curious client, chain observer or verifier** — wants the weights; may choose prompts, seeds and challenges, and may collect
  every proof ever made for the model.
- **Malicious client** — wants a provider punished without cause: false disputes, bad seeds.

### 8.2 Assumptions

- **A1** Keccak-256 behaves as a random oracle (Fiat–Shamir, proof of work, challenge positions); 26-byte truncations are collision
  resistant at 2^104.
- **A2** The seed is unpredictable to the provider until it is revealed, and it is revealed only after the provider's commitment
  (H(seed) in the request, `SpotCheck.open`).
- **A3** vk is the key the client agreed to, and its weight commitment passed the registration check. The registration ties not only
  the weights but also the public lookup tables to the weight root: the verifier takes the tables' part Kt from the proof and checks it
  only through the weight commitment, so for an unregistered key every range check is void (review F4). On chain nothing marks a
  weight root as registered; an ERC-8535 entry must only be trusted after its registration proof was checked off chain. Who vouches
  that a weight root is "TinyLlama-1.1B" (for instance the model's publisher signing it) is outside this protocol.
- **A4** The provider's randomness (pads, random cells and rows) is uniform and secret (for zero knowledge only).
- **A5** Public integers are in the ranges of 3.1 (enforced by prover, verifier and contract).

### 8.3 Guarantees (HYPOTHESIS beyond the tests of 7.2)

- **Soundness.** An accepted proof establishes the statement of section 1 for the unique function the committed model defines
  (7.3), except with probability about Q · 2^−100.
- **Zero knowledge.** Section 6, within the budgets of 6.1.
- **Detection.** If a share b/(n−1) of a request's columns is inconsistent with the committed model, k challenged columns catch at least
  one with probability 1 − C(n−1−b, k)/C(n−1, k) (section 9.4).
- **No false punishment.** An honest provider can prove every column it served except the 0.0092% the circuit cannot express (C6).

### 8.4 Not covered

Collusion of client and provider; whether the committed model is any good (fidelity of the integer model is the subject of
`integer-llm-fidelity`); privacy of the conversation on chain (6.3); availability; denial of service; side channels; the escrow
around `SpotCheck` (deadlines, bonds, slashing).

**Rule for unprovable columns (not implemented).** Treating a refused column as a failed check punishes honest providers with
probability 9.2 · 10^−5 per challenged column; letting the provider name unprovable columns would let a cheater hide one edited
token per request. The recommended rule: the provider lists such columns in its commitment, before the seed is revealed; the
challenge skips them; their rate is public and an honest rate is about 10^−4 of columns, so a cheater that hides edits this way shows a
rate near 1/(n−1) per edited token.

---

## 9. Design questions at the protocol level

Measured costs are in REPORT.md; this section gives the mechanisms.

### 9.1 Binding: native polynomial commitment versus a field-friendly hash versus Keccak paths

The request commitment is itself the polynomial commitment of section 2.4, so the proof opens it like its own matrices: nothing is
hashed inside the circuit. The two alternatives measured in `bench/hash_in_circuit.cpp` (B1–B3): re-committing the keys and values
with a Poseidon2 Merkle tree over KoalaBear (the provider's commitment costs more, and the proof must recompute Poseidon2 paths for the rows it reads), or proving the
Keccak paths of the prototype's tree inside the proof (Keccak's 64-bit and bitwise operations cost many field constraints each).
REPORT has the measured numbers (B1–B3).

### 9.2 Attention: how earlier keys and values are opened, and how cost grows with context

Column t reads the keys and values of all positions s ≤ t. They are not copied into the witness: claims 26 and 27 are linear claims
about cells of D, weighted by eq over positions and dimensions, so they cost the prover a pass over D (n · 22 · 512 cells) and the
verifier a few field operations per row of D. Growth with T: the witness grows by the score and softmax families (L · H · T cells),
the request matrix by n · 11,264 cells, the lookup tree by one level per doubling of the leaves, and the verifier by
O(log T) rounds. The weight pass, the largest fixed cost, does not depend on T.

### 9.3 Hidden weights: what the client and the chain hold

The client holds vk: about 146 public integers, the 32-byte weight root and the 32-byte root of the rotary table (≈ 650 bytes,
whose keccak256 is the ERC-8535 vkHash). It checks the 5 MB registration proof once (41–51 ms, VERIFIED, `p5_weights.json`). The chain holds the same vk in the registry
entry and the adapter code; the proof carries the rotary row for position t with a Merkle path to its root. Nobody but the
provider holds the weights; every proof opens 33 positions of the weight code (28 on chain), each a masked combination of all
528 rows.

### 9.4 Sampling

A request has n − 1 challengeable columns. An attack that makes b columns inconsistent is caught by k uniformly drawn columns with
p(k) = 1 − C(n−1−b, k)/C(n−1, k). Every attack that changes the model or the arithmetic (another model, 4-bit weights, a swapped
layer, Q, K, V of one layer swapped) makes every column inconsistent: b = n − 1 and p(1) = 1. Editing one generated token makes
exactly one column inconsistent (the one whose argmax it is): p(k) = k/(n−1), and 99% needs k = ⌈0.99 (n − 1)⌉ — almost
the full proof. A draft-and-verify provider makes inconsistent the columns where the draft's token differs from the argmax.
The cost per request of k proven columns that share one proof with b requests is C = F/b + k (M₀ + M₁ T) (pre-registered
model); REPORT gives F, M₀, M₁ and the break-even against proving every column.

---

## 10. On chain: ERC-8535

- **Verifier entry**: `proofSystem = keccak256("spot-check/koalabear4-keccak/1")`, `vkHash = keccak256(key)`, key = public
  integers (4 bytes each) ‖ weight root ‖ rotary root. The target code (`SpotAlgebra`) embeds the addresses of `SpotShape` and
  `SpotAlgebra2`; deploying those with CREATE2 makes the code hash portable.
- **Commitments**: exactly one, keccak256(statement), statement = root ‖ n ‖ use ‖ t ‖ tok ‖ out (52 bytes).
- **Outputs**: one, the next token as 4 big-endian bytes.
- **Proof**: key ‖ rotary row (256 bytes) and its path ‖ statement ‖ native proof (chain profile).
- **Verdicts**: definite defects of the proof return false (Invalid); unsupported shapes and running out of gas revert, which
  ERC-8535's `ProofCheck` reports as Unverifiable when the call had less than 1/16 of its gas to spare. One real column proof
  needs 16.14–16.19 M gas of the 16,777,216 that EIP-7825 allows a transaction (VERIFIED, `tests/test_chain.py`), so a defect
  found only at the very end can come back Unverifiable instead of Invalid.
- **Limits of the chain verifier**: one column of one request per proof, t ≤ 508, only the keys listed below; at most
  mD = 2 proofs per request commitment, which `SpotCheck` enforces by recording each consumed random row (`usedRows`); requests of
  at most 509 positions.
- **Rotary table**: its root is in the key and the row for t is checked against it by a Merkle path; the root is not absorbed into the
  transcript (native or contract). No attack is known (review F8: the key is fixed by its hash before any challenge).
- **Next fork**: EIP-7976 (in Glamsterdam, EIP-7773) raises the calldata floor to 64 gas per byte; a 313 KB proof then costs
  about 20 M gas, above the cap. Options: proofs ≤ ~260 KB (fewer queries at a lower rate, or a list-decoding analysis), or two
  transactions (HYPOTHESIS; see REPORT).

### Keys the contracts can judge

The contracts add up tables that are cut for the shipped shape. `Shape.read` refuses every key outside this list with `Unsupported`, and
`ProofCheck` reports that as Unverifiable. u = 2^ub cells make a unit; du = d/u, fu = f/u, au = H · T/u; p = 2,130,706,433.

| Condition | In words | Where the contracts rely on it |
| --- | --- | --- |
| du = 4 | u is a quarter of the width: d = 256, 512, 1,024, 2,048 or 4,096 | `SpotAlgebra2._stage2`: runs that start 2 du units apart must agree modulo 8, so du ≥ 4. With du = 8 and the next row a layer would need 64 units |
| 9 ≤ fu ≤ 16 | the MLP is 2.25 to 4 times as wide as the model, in steps of a quarter | `SpotAlgebra2._selections`: one layer to a unit; `_stage2`, `_tiles`: a layer padded to 32 units |
| 2 ≤ L ≤ (u − 1)/2 | at least two layers | `SpotAlgebra2._layers8`, `_projectionWeights`: tables with two halves, blocks of 32 units |
| L · au a multiple of 8 | an even number of layers at T = 64; from T = 128 on no restriction | `SpotAlgebra2._heads`: attention in blocks of 8 units |
| T = 64, 128, 256 or 512, T ≤ u, d · 2^18 + 2^(2 SR) ≤ p | contexts up to a quarter of the width; at T = 512 only d = 2,048 | section 7.3 |
| H = d/64, KV a divisor of H, 128 KV a multiple of u | heads of 64 dimensions, and every key-value head serves the same number of them. A KV that does not divide H is refused since commit `cc5494b`, by the native verifier too | layout |
| 5 ≤ lc − ub ≤ 8 | rows of the main matrices of 32 to 256 units | `SpotAlgebra._matrices`: 1 to 8 blocks of 32 units |
| m1 ≥ ub + 3 | rows of a request of at least 8 units | `SpotAlgebra._matrices`: `F.eqSplit` needs three variables |
| mf ≥ 4 | a last vector of at least 16 elements. Prover and native verifier ask for it too, since commit `839863b` | `SpotAdapter._last` |
| kf ≤ mf + 1 | no inner level shorter than the step that folds it | `SpotAdapter._levels` |
| padU = 8, al = 8, jw = 0, at least 1 bit in each proof of work | as shipped | layout, `SpotAdapter._pow` |

A request can still be refused under a key of this list, with the same answer: a row of its matrix must hold a whole position (L · KV · 128
cells) and must not be longer than a row of the main matrices.

**Up to commit `9b9f7ac` the contracts called honest proofs Invalid for model shapes and settings that were never shipped.** `Shape.read`
let these keys through, and the sums then took wrong entries of the tables. An escrow that trusts such a verdict takes the deposit of an
honest provider. Since commit `98c099f` the answer is Unverifiable.

VERIFIED by a search over random models and random settings. 357 admitted keys got an answer (353 shapes: every T, width, fu and
lc − ub of the list, 2 to 63 layers): 864 honest and 1,465 false proofs, and not one verdict that differs from the native
verifier's. For 66 more admitted keys no request that was tried fitted a row or could be proven. 248 keys outside the list were all
refused. At widths 2,048 and 4,096 the search used an engine changed for more key-value heads and longer rows (the engine here has room for
more than 16 key-value heads since commit `1e1524a`). A small version of the search is a regression test
(`test_no_honest_proof_is_called_invalid`).

Whether a **false** proof could have passed for the shapes refused now was only tested in a simple way: 516 altered proofs under
100 such keys (another next token, one flipped bit, one wrong cell), none accepted by the contracts of `9b9f7ac`. Nobody tried to build a
proof that makes use of the wrong entries, so this is not ruled out.

---

## 11. Review by a separate AI agent, and what changed

A separate AI agent that had not seen the work reviewed this document and the code at commit `429012c` (its report is in
`docs/REVIEW.md`). It demonstrated three accepted false statements, natively and through the contract on a local chain:

| Finding | Severity | What it did | Fixed by |
| --- | --- | --- | --- |
| F1 softmax numerators unconstrained | critical | moved numerators by ½ on positions whose value rows sum to an even vector; served token 435 instead of the engine's 267 accepted | LA7, LA8, LA9, public T_X, t ≤ 508 (7.3) |
| F2 rescaled residual unbounded | critical | another remainder for a rescale step; served token 282 instead of 576 accepted on chain | LX3, LX4 |
| F3 normalisation at shift kN − 1 | major | a provider's own model (embedding / 256) with two different witnesses for one column, both accepted | C11, kN and kP checked |
| F4 tables rest on registration | minor | — | documented in A3 |
| F5 contract checked fewer parameters | minor | — | `Shape.read` now refuses the same shapes as the native verifier |
| F6 accounting | minor | (a) duplicates: no loss (7.1); (b) registration line challenge without grinding | (b) second proof of work |
| F7 budgets | minor | a dispute flow could ask for a third proof on a request | `SpotCheck.usedRows`; budgets restated (6.1) |
| F8 rotary root not absorbed | note | — | documented (10) |
| F9 no coordinated-witness tests | note | — | the three attacks are regression tests |

The review's warning applies to the rest as well: it found three holes in a uniqueness table the author believed complete, and it did
not check the algebra contracts line by line, the proximity theorems for these exact codes, or a formal zero-knowledge simulator.

## 12. Limits and open items

1. The zero-knowledge argument (6.2) and the uniqueness table (7.3) are arguments, not machine-checked proofs.
2. The registration proof is checked off chain only (5 MB); an unregistered key voids every range check (A3).
3. The weight commitment must be renewed after about 1,740–1,860 client proofs (6.1); renewal costs about 2 minutes and 37 GB of
   writes, plus new registration proofs.
4. At most two proofs per request commitment (mD = 2); more need a larger mD at commitment time.
5. Columns attend to at most 509 positions (t ≤ 508); longer contexts need a different softmax argument (for example limbs for
   TOT · P, or a second modulus).
6. The rule for unprovable columns (8.4) is not built into `SpotCheck`.
7. A dispute publishes the token sequence (6.3).
8. Glamsterdam pricing (10).
9. Sizes: T ≤ 512, and d ≤ 4,096, at T = 512 only d ≤ 2,048 (7.3). Larger models need range checks with other limbs. The contracts judge
   only the keys listed in section 10. The integer engine itself takes no matrix row longer than 8,192, and only heads of 64 values: so at
   most 128 key-value heads.
10. The proof for the chain has 312 KB. go-ethereum's transaction pool refuses transactions above 128 KB (`txMaxSize` in
    `core/txpool/legacypool`, read in v1.17.1), so this proof cannot travel through a default public mempool. The check was only ever run
    on a local devnet.
