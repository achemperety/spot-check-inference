# Review of spotzk at 429012c: soundness and zero knowledge

Scope: PROTOCOL.md, the prover/verifier sources (`prover/*.h`, `capi.cpp`), the contracts (`contracts/src`), `py/spotzk/core.py`, the tests.
I worked read-only on the repository. I tried attacks in `~/work/review/scratch`, which holds a patched copy of the prover, the
scripts and the saved proofs. Every "accepted" below means one of two checks. The first is the **unmodified** `~/spotzk/prover/libspot.so`,
run in a separate process (`scratch/py/check.py`). The second is the repository's compiled contracts on a local anvil (`scratch/py/chain_check.py`, which
copies `contracts/` so that nothing in the repository is written).

## Summary

| # | Severity | Finding | Demonstrated |
| --- | --- | --- | --- |
| F1 | critical | Softmax numerators P are never range-checked. P can move by fractions, which shifts attention outputs, so false keys/values and false served tokens get accepted proofs | yes: native and on chain, real-model shape applies |
| F2 | critical | The rescaled residual x′ (XSP, steps with a > 0) is never range-checked, so the residual stream is not unique and false statements get accepted proofs | yes: native and on chain; the real model has a > 0 at steps 3, 5, 15 |
| F3 | major | Normalisation output shift s = kN−1 gives two solutions for every element, and s = kN gives floor instead of round. Nothing enforces s ≥ kN+1 and nothing validates kN | yes: provider-built model, two different witnesses for the same column, both accepted |
| F4 | minor | On chain, the lookup tables themselves (Kt), not only the weights, rest on the off-chain registration. An unregistered key breaks every range check | by reading |
| F5 | minor | Parameter checks differ between native verifier, contract and PROTOCOL 3.1 (xtmax ≥ 1, shape divisibility, padding, kN/kP) | by reading |
| F6 | minor | Accounting: deduplicated queries are counted as distinct (chain inner levels ≈ 99.7 bits, not 100.05). The registration line challenge β is credited with grinding it does not have. The special T_R entries are undocumented | by reading/arithmetic |
| F7 | minor | ZK budgets: the dispute flow can demand more than mD = 2 proofs per request, and SpotCheck does not track `use`. The padw budget can be drained by forced disputes | by reading |
| F8 | note | The rotary table root is not absorbed in the transcript (native or contract) | by reading |
| F9 | note | No test builds a coordinated alternative witness, which is why F1–F3 were missed | — |

---

## F1 (critical): softmax numerators are not constrained to be integers

**Where.** `prover/witness.h:147` computes `P_ = nm / (2*tot)` with remainder `a`, `b = 2tot−1−a`. The lookups are LA3 `(a mod 2^SR, 2^SR)`, LA4
`(b mod 2^SR, 2^SR)`, LA5 `(a>>SR, b>>SR) ∈ T_P` (`witness.h:196-197`). The verifier side is `run.h:51-53` (LA3/LA4/LA5 terms), `run.h:153`
(stage-1 group TOT × (… PP …)), `run.h:171` (claim U8), `run.h:212` (stage-2 attention mix uses PP) and `run.h:270` (claim "p"). PROTOCOL.md:342, row
"softmax" of the 7.3 table, lists only max, distances and digits.

**What is enforced.** With a := 8192·EX + TOT − 2·TOT·P and b := 2·TOT − 1 − a, the circuit checks only a ∈ [0, 2^(SR+kp)) and b ∈ [0, 2^(SR+kp)).
**P itself is never looked up.** For any integer a′ ∈ [0, 2·TOT−1], the field element P′ = (8192·EX + TOT − a′)·(2·TOT)^−1 satisfies every
constraint. P′ is a non-integer unless a′ is the true remainder.

**Exploit (constructive).** For a head with positions 0..t, pick a non-empty set S of positions whose value vectors V_s sum to 0 mod 2
componentwise. Such a set exists whenever t ≥ 64 (64 parity bits), and at layer 0 any repeated token gives one, because V depends only on the token
there. For s ∈ S, replace P[s] by P[s] ± ½ and a[s] by a[s] ∓ TOT. The sign is forced: + if a[s] ≥ TOT, otherwise −. All digits stay in range.
The attention output Σ_s P[s]·V_s moves by (Σ_{s∈S} ±V_s)/2, which is an integer vector, so the attention-output fit, the projections and every
later step are recomputed honestly and pass. More general shifts also work: any Δ ∈ (−2TOT, 2TOT)^(t+1) with Σ Δ_s V_s ≡ 0 (mod 2·TOT) moves the
output by Σ Δ_s V_s / (2TOT). That gives a large lattice of perturbations at every layer and head.

**Demonstrated** (`scratch/prover/witness.h`, mode `CH_SOFT`; scripts `scratch/py/attack.py`, `search.py`, `chain_attack.py`):
- Tiny model, client preset, T = 128. Two committed rows changed: with one 2-element set in layer 0, head 0 (t = 101), 102 keys and 75 values of
  position t at layer 1 differ from the engine's. `sz_check` (direct table check) returns 0 and the unmodified verifier accepts
  (`scratch/soft_0_0_101.npz`).
- Served token changed: a random combination of such sets over all heads of both layers gives the statement (t = 104, tok = 551,
  **next = 435**, out = 1), which is accepted. The engine's token after position 104 is 267 (`scratch/softsteer_t104.npz`).
- Chain preset (tiny-chain, T = 64): the statement (t = 45, tok = 125, **next = 453**) is accepted by the native verifier and by
  `SpotAdapter.verify` on anvil, while the engine produced 727. The same proof with next = 727 is rejected by both, and an honest fixture is
  accepted by both (`scratch/chain_soft.npz`, `scratch/py/chain_check2.py`).

A cheating provider can therefore serve a computation that differs from the committed model (steering) and prove every challenged
column. Spot checks cannot detect it.

**Fix.** Range-check P (honest 0 ≤ P ≤ 4096) and EX (the exp table is a hidden model vector, so its entries are arbitrary field elements). A range
check on P is **not sufficient by itself**. TOT goes up to T·4096 = 2^21, so 2·TOT·P can exceed p. For TOT ≳ 2^18 (about 64 positions at
the maximum) there is a wrap-around solution: the integer P′ = (8192·EX + TOT − a′ + p)/(2·TOT) ≤ 4096, with the a′ ∈ [0, 2·TOT) that makes the
division exact, also satisfies the field relation. The identity 2·TOT·P + a = 8192·EX + TOT must hold over the integers. Ways to get that:
- limb-split TOT or P so that every partial product and carry stays below p;
- bound T so that 2·T·4096·4097 < p;
- or compute 1/TOT with a mantissa table as in the normalisation.

Then add the corresponding row to 7.3.

## F2 (critical): the rescaled residual x′ = XSP is not range-checked

**Where.** `witness.h:87` (XSP and its LX2 remainder) and `witness.h:212` (LX2 tuple `(XS + 2^(a−1) − 2^a·XSP, 2^a)`). Verifier side: `run.h:88`
(LX2 terms), `run.h:146-147` and `run.h:215` (U5 and stage-2 group 5 use XSP as x′), `run.h:279` (claim "residual step"). PROTOCOL.md:338 (7.3 row
"residual rescale: same argument with 2^a").

**What is enforced.** XS + 2^(a−1) − 2^a·XSP ∈ [0, 2^a). XS is bounded, but XSP is not, so for each remainder r ∈ [0, 2^a),
XSP = (XS + 2^(a−1) − r)·2^−a is a valid field element. The following residual addition, acc = 2^s·(x_new − XSP) + r′ − 2^(s−1) with r′ ∈ [0, 2^s),
then accepts x_new = honest ± 1 whenever s ≥ a. For s < a it does so when 2^(a−s) divides the remainder change. The 7.3 uniqueness argument for the
residual addition (|δ| ≥ 1,040,383 > 2·519,679) assumes x′ is bounded. That holds for a ≤ 0 (x′ = 2^−a·XS) but not for a > 0.

**Applies to the real model.** Its key (fixture `real0.npz`) has a = 1, 5, 1 at residual steps 3, 5 and 15. The tiny model has a = 3, 1, 0, 1.

**Demonstrated** (mode `CH_XSP`; `scratch/py/search_xsp.py`, `chain_repro.py`):
- Client preset, t = 98: 100 residual elements of step 0 are moved by ±1. 87 committed key/value entries of position t differ from the engine's,
  and the unmodified verifier accepts (`scratch/xspsteer_0_t98.npz`).
- Chain preset, T = 64: the statement (t = 36, tok = 612, **next = 282**) is accepted natively and by `SpotAdapter.verify`. The engine produced 576.
  93 residual elements were moved and 118 committed entries of position t differ (`scratch/chain_xsp_token.npz`).

**Fix.** Range-check XSP. |XSP| < 2^19 via T_R limbs is enough, since two solutions then need 2^(a+1)·2^19 ≥ p − 2^a, which is false for a ≤ 10.
Then restate the 7.3 row.

## F3 (major): normalisation shift s = kN − 1 is ambiguous, and nothing enforces s ≥ kN + 1

**Where.** LN4 tuple `(hi, PWS·2^−kN)` (`witness.h:201`, `226`; verifier `run.h:62-64`). T_R entries 0 and 1 are (¼, ½) and (½, 1)
(`circuit.h:118`). The only guard `s > kN` is in the honest prover (`witness.h:47`). PROTOCOL.md:339 (7.3 row "normalisation"); 3.3 describes T_R
without the two special entries.

**Mechanism.** C2 allows any s ∈ 0..21. At s = kN − 1 the second component is ½, which matches entry (¼, ½), so hi = ¼ and
MANT·XS = 2^(kN−1)·HH + HLO with HLO ∈ [0, 2^kN). Then HH ∈ {⌊v/2^(kN−1)⌋, ⌊v/2^(kN−1)⌋ − 1} for **every** element. Neither LN5 nor the
minimality check (C8, which only looks at the selected element and the threshold of shift s − 1) excludes either value. At s = kN the entry (½, 1)
gives floor rounding: unique, but not the engine's function.

**Demonstrated** (mode `CH_NORM9`, `scratch/py/norm9.py`). The provider's own model is the tiny model with its embedding divided by 256. Its weight
commitment was made with the repository code in `scratch/w_small`, so it would pass registration. Normalisation 0 then has s = 9 = kN − 1, and the
honest prover refuses ("norm shift out of range"). Two cheating witnesses for the same column (t = 101, tok = 119) choose HH = floor or floor − 1 per
element. The resulting committed rows of position t differ in 189 keys and 134 values, and **both proofs are accepted** by the unmodified verifier
(`scratch/norm9_seed1.npz`, `norm9_seed2.npz`). This contradicts 7.3 ("exactly one witness for every committed model").

**Exploitability.** Two routes:
- any committed model whose normalisation inputs are small enough at some layer (the provider controls the scales);
- any key with a different kN. kN is a free public integer: 3.1 does not list it, and neither `derive()` nor `Shape.read` bounds it, so a key with
  kN = s_typical + 1 makes the real weights ambiguous wherever s = kN − 1.

I saw no instance with the real TinyLlama weights at kN = 10.

**Fix.** Enforce s ≥ kN + 1 in the circuit: for example, look up (S_S − kN − 1, 2^5) in T_R, or give LN4 its own table without the special entries.
Validate kN (and kP) in `Pub::derive` and `Shape.read`.

## F4 (minor): on chain, the public tables (Kt) also depend on the off-chain registration

`Kt = S.clear(Kt)` (`run.h:121`; contract `SpotAlgebra._unpack` → `g.Kt`) is the prover's value. Only claim 61 ties it to the table tiles of the
weight commitment, and only the registration (`register.h:18`, "own") ties those tiles to the public tables. The contract cannot check the
registration (5 MB). For a registry entry whose weight commitment was never registered, or fails registration, the provider defines its own
T_R/T_XT/T_RX/… (for example, extra (v, 2^s) entries) and every range check is void. DEVIATIONS 2 and PROTOCOL 2.5/11.2 describe the gap as
2^−43 weight binding, which understates it.

ERC-8535 entries are content-addressed by keccak(key) and anyone can register one. Nothing on chain marks a weight root as registered. Possible fixes:
- state this in A3/10;
- compute the closed-form MLEs of the structured tables (T_R, T_RX, T_XT, T_C10, T_C12, T_Z, T_P, T_M) in the verifier, and handle T_Q (4096
  entries) separately;
- or bind a registration attestation to the entry.

## F5 (minor): parameter checks are not the same in native verifier, contract and documentation

- `Shape.sol:86` checks `xtmax ≤ 507` but not `xtmax ≥ 1`. The native side checks both (`circuit.h:35`), and PROTOCOL 3.1/A5 says all three refuse.
  This is harmless for soundness (xtmax = 0 only empties sh = 10), but the documented equivalence is wrong.
- The contract does not check the following, all of which the native `derive()`, `sz_vnew` or `Arg` constructor do:
  - d % u = f % u = (2·KV·64) % u = 0, H·64 = d, and T a power of two. The contract uses integer division and `clog2`, so a key the native verifier
    refuses can be registered and checked on chain under a truncated shape.
  - padD ≥ 1, m1 ≥ ub, lc ≥ m1, padw % u = 0.
  - padU·u ≥ qs + 16 and padD·u ≥ mD·qD (the ZK conditions).
- Neither side constrains kN or kP (F3).

## F6 (minor): accounting in `security()` and PROTOCOL 7

- (a) Query positions are sorted and deduplicated (`code.h:51`, `SpotAdapter._indices`), but `security()` counts q distinct queries. In the last
  committed inner level of the real model (m = 9, li = 4, so 8192 positions), the 79 (chain) or 93 (client) draws give ≈ 0.38 / 0.53 expected
  duplicates. The chain's 100.05-bit inner-level bound becomes ≈ 99.7 bits in expectation, below the pre-registered 100. The effect is negligible
  for the other domains. Fix: draw until q positions are distinct (on both sides), or add a query.
- (b) Registration: β and θ are drawn after the clear value `mu` (`register.h:20`). The proof of work at the start does not cover them, and grinding
  `mu` costs one hash per attempt. The β line combination therefore gives ≈ 2^lnw/|F| = 2^−100 per attempt, not the 112.8 bits that
  "registration, folding" (`core.py:70`) credits with +gs.
- (c) The 7.3 table and 3.3 omit the T_R entries (¼, ½) and (½, 1). Every family with a variable second component can reach them: LN1, LN4, LP2,
  LO1, LG1, LX1/T_RX. F3 is one consequence; LP2 at c = 0 (floor) and LO1/LN1 at shift 0 are others, and those are correct but should be listed.
- (d) PROTOCOL 2.2 says proof of work squeezes "only if something waits". The native `Tr::check`/`grind` always squeeze (`code.h:27,47`); the
  contract follows the documented rule. The two agree today only because every proof of work follows an absorbed root.

## F7 (minor): ZK budgets and reuse of randomness

- (a) mD = 2 random rows per request, but the chain verifier takes one column per proof, and `SpotCheck.prove` accepts any of the k drawn positions
  (k ≤ 64). A client can therefore require a third proof about the same request. The provider must then refuse, having no row left, or reuse
  a row. Reuse removes the mask that 6.1/6.2 rely on, because v_D = Σ er_j·D_j + er_nd·mk_use then carries the same mk_use in two proofs.
  Concretely: when two such proofs also share a level-0 inner query position, the two openings of the D-block rows at that position combine into
  an unmasked linear functional of the committed keys and values. With the real sizes (2^17 positions, 79–93 queries) that happens about 5% of the
  time per pair of proofs. `SpotCheck` does not record which `use` values were consumed. Fix: choose mD for the largest
  number of disputes, batch disputes, and record `use` on chain.
- (b) The padw budget (≈ 1,860 client or 2,200 chain proofs) can be consumed by forced disputes, each costing qw positions. Four registration
  proofs (the four mask rows allow four) cost 8,000 positions, not the 4,000 in the 6.1 formula.
- Checked and fine: one fresh pad per message; Kt is a function of public data; the three pad-product values; the row-fold masking (rank test);
  one random row of A2 and of D per proof; opened positions versus random cells per row.

## F8 (note): the rotary root is not absorbed

The native `Arg::absorb` (`open.h:17-20`) and `SpotAdapter._open` absorb the integers and the weight root, but not the rotary root. Natively, the
verifier trusts the `cs`/`sn` arrays it is given, and nothing checks them against the key's rotary root. On chain the row is bound through its
Merkle path to vkHash. I found no attack. For hygiene, absorb the rotary root and have the native API check `cs`/`sn` against it.

## F9 (note): tests

`tests/test_attacks.py` changes one cell, or runs the honest witness generator against a wrong statement or commitment. No test builds a
*coordinated* alternative witness, which F1–F3 all are. `sz_check` (the direct table check) accepts all three cheating witnesses, so it cannot detect
them either. The patches in `scratch/prover/witness.h` (`CH_SOFT`, `CH_XSP`, `CH_NORM9`, plus a record mode that writes the column's own
key/value rows) can become regression tests once F1–F3 are fixed.

---

## Checked and found sound (as far as reading and the tests above go)

- **Lookup activity.** Leaf activity is public (`Nn`) and matches the prover's numerators family by family: LA1–LA5 only for s ≤ t, LA6 for x < LH,
  LL1/LL2 for v < V, scalar families per instance count. Positions s > t are inactive and are masked out of the attention mix. Denominators are
  non-zero through the root inverse.
- **Uniqueness of the other rounding steps.**
  - Projections: 2·R(s)·2^s ≤ p − 1 for every s.
  - Rotary: RP ∈ [−4096, 4096), sh ≤ 17.
  - Residual addition when a ≤ 0, with T_RX limited to shifts ≤ 11; the bound 1,039,358 < 1,040,383 checks.
  - XT shift with minimality; attention-output and gated-product fits; the max/distance/digit decomposition in attention; first argmax of the
    logits.
  - T_Q intervals: no overlaps and no gaps, checked numerically for d = 256, 1024, 2048.
  - The signed one-hot selections: bits, sums, sign, and the same index for SOUT and SREM.
- **Binding to the request.** LR2 (D[t] = clamp(RP), values pass through), claims 26/27 (prefix keys and values from D with the right eq
  weights), and the first-column claim (D[pos 0] = KV0 for every request).
- **Model vectors.** The model-vector copy in A is tied to the weight commitment by claims 60/61 after A is committed. The served-token claim.
  The embedding is tied to tok through a public one-hot.
- **Fiat–Shamir order.** Statement, integers and roots come first; every masked or clear value is absorbed before the next challenge. V2 is
  committed after z, but its query positions come after its root. The contract's `_open` reproduces the native absorption byte for byte. Proof of
  work comes before α, before the weight queries and before every inner-level query phase.
- **PCS.** Query counts, rates and domains in `security()` match the code, apart from F6. The power claims tie V2 at qw positions; the weight
  bound uses K′ = rows2·w. The Merkle multiproof verifier checks sorted indices from the verifier at a fixed depth. Leaves and messages are checked
  canonical: native `Rd::f` and `opened`; contract BAD/BP and `_unpack`. Both sides check the proof length exactly.
- **Masked messages and pad products.** The Aff bookkeeping, the triple sumcheck, the batching signs, and the row-fold round formula.

## Not checked (time)

- `SpotAlgebra.sol`, `SpotAlgebra2.sol` and `AlgebraBase.sol` line by line. I relied on the repository's C5 tests and on the contract agreeing with
  the native verifier on my three chain-profile cases: two attacks plus one negative control.
- Whether Diamond–Gruen (tensor) and BCIKS20 (line) proximity gaps apply to these exact codes and coset domains, and the registration's inner levels
  on the 2^22 vector in detail.
- A formal ZK simulator. I checked the budgets and the reuse questions, not the joint distribution.
- `pass.h` and `fastpass.h` (prover-only weight pass), the integer engine itself, the B > 1 and multi-request paths beyond their structure, and the
  T > u code paths (no preset uses them).

## Reproduction

`cd ~/work/review/scratch && . ~/venv/bin/activate`. The scratch library is `prover/libspot_atk.so`, built with the Makefile's
g++ line from `scratch/prover`.

- F1 client: `SPOT_LIB=$PWD/prover/libspot_atk.so python py/search.py 3`, then `python py/check.py softsteer_t104.npz`
  (without SPOT_LIB; prints `accepted: True`).
- F1 chain: `SPOT_LIB=… python py/chain_attack.py soft`, then
  `env -u SPOT_LIB PYTHONPATH=$HOME/spotzk/third_party/intllm-verify/py python py/chain_check.py chain_soft.npz`.
- F2: `SPOT_LIB=… python py/search_xsp.py 0` for the client case; `SPOT_LIB=… python py/chain_repro.py 0 7 36 5` plus `chain_check.py
  chain_xsp_token.npz` for the chain case.
- F3: `PYTHONPATH=…/intllm-verify/py SPOT_LIB=… python py/norm9.py`, then `check.py norm9_seed1.npz` and `norm9_seed2.npz`.
