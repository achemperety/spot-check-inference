# Deviations from PREREGISTRATION.md

`PREREGISTRATION.md` itself is never edited. Every entry was written before the first run it affects, with one exception,
no. 14, which explains itself. "Written" is not always "committed": nos. 1 to 3 were committed in one step together with
the first v1 code, so for them the git history alone does not prove the order.

| No. | Date (UTC) | What differs | Why | Runs affected |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-21 | Machine: 2 cores of an Intel Xeon at a nominal 2.1 GHz (model 207), not 2.3 GHz. Same instruction sets, 15 GB of memory, gcc 13.3, clang 18.1, Python 3.13, numpy 2.5.3. | The first workspace was recycled; the new one is a different host. | Every timing |
| 2 | 2026-12-21 | A trace has T − 1 rows, not T: the last generated token is returned but never fed back into the model. At T = 128 that is 127 × 22 = 2,794 PM units and 11,176 A units instead of the 2,816 and 11,264 written in section 3.4. O units stay at 32. | Section 3.4 counted a row that greedy decoding never computes. Predicted probabilities change by less than 1% of their value and are not restated. | All sampling and attack runs |
| 3 | 2026-12-21 | Phase 3 candidate "v2", explored beside the pre-registered design ("v1"). (a) Residual rows are no longer committed: token id plus committed attention outputs determine them. (b) The token-local unit becomes a whole token column C(t): recompute all layers of token t from its committed attention outputs and compare the final normalised row HF(t). (c) Attention units are drawn at the token of a sampled column, whose residual rows the verifier then already has. (d) O(t) starts from HF(t) (10-bit) instead of the last residual row (20-bit). (e) Leaves are natural rows, bit-packed at their true widths (K 96 bytes, V 80, attention output of one group 645, HF part 645) instead of 128-byte leaves of int16/int32 lanes. The tree stays one 4-ary keccak-256 tree per request. | 61% of v1's committed leaves are residual rows that add no information. One column check covers every layer, where v1's plan D covers 4 random cells. | Phase 3 iterations. If v2 becomes the final design, the full matrix is run on v1 as well, so that every pre-registered metric is also decided on the design it was written for |
| 4 | 2026-12-21 | Attack A5 uses the float model's greedy continuation of the same 96-token prompts, computed with the vendored float reference, not the stored `gen_ref`. | `gen_ref` continues 128-token prompts, so it does not fit the registered shape of 96 + 32 tokens. | A5 |
| 5 | 2026-12-21 | Engine gains two optional weight layouts beside int16: (a) 10-bit packed rows, unpacked to int16 on the fly, for one to four rows at a time; (b) two int8 digit planes on AMX tiles for batches, operands split as w = 32 w1 + w0 and x = 32 x1 + x0, three int8 products per matrix product, recombined in int32. Section 2 fixed "int16 operands". Results must stay bit-identical (F1, D3 and D5 cover both paths). | Single-token work is limited by memory traffic, batches by int16 throughput. The digit path is the CPU analogue of what a GPU's int8 tensor cores would run. | Every timing of the final design; baseline timings without them are logged as the "before" values |

## Second registration: detection predictions for scheme v2

Written 2026-12-21 (UTC), after v2's commitment, openings and disputes worked, and **before any attack was run on
either scheme**. The table in section 3.4 of the pre-registration was derived for v1's units and stays the yardstick for
v1. For v2 the plans are:

- **D2** (default): 1 column C(t), 2 attention units (l, g) at that column, 4 O units, q = 0.05.
- **S2** (strict): 1 column, 4 attention units at that column, every O unit, q = 0.05.

PASS rule as in the pre-registration: prediction inside the 95% interval of the measurement or within 0.03 absolute.

| ID | Attack | Inconsistent v2 units | p_s D2 | p_s S2 |
| --- | --- | --- | --- | --- |
| A1 | every layer's weights replaced | every column | 1.00 | 1.00 |
| A2 | 4-bit weights everywhere | every column | 1.00 | 1.00 |
| A3 | one layer swapped for its 4-bit version | every column | 1.00 | 1.00 |
| A3q | extra: only Wq, Wk, Wv of one layer swapped | the 4 attention units of that layer at every token | 0.089 | 0.173 |
| A4 | one generated token changed | one O unit | 0.125 | 1.00 |
| A4b | HF row of one token altered so that the next token flips | one column | 0.0079 | 0.0079 |
| A4c | extra: attention output of one group altered at the last layer so that the next token flips | one attention unit | 0.0002 | 0.0004 |
| A5 | float draft, then an honest teacher-forced pass | O units where the integer argmax differs, 2 to 7% of 32 | 0.15 (0.08 to 0.25) | 0.73 (0.5 to 0.9) |

A3q and A4c are also run on v1, where the predictions are: A3q 0.244 (plan D), 1.00 (plan S); A4c 0.0002 and 0.0004.
A4c shows that no cell-sampling plan protects a single value: only the re-execution rate q does.


## Final design and how the pre-registered metrics are applied to it

Written before the final matrix run. The final design is scheme **v2** with plan D2 (default) or S2 (strict), q = 0.05,
Rice-coded openings, packed and int8-digit weight layouts, dissection fan-out 16, four leaves in the last tape round.

| No. | Rule |
| --- | --- |
| 6 | The whole matrix is run twice: on **v1 as registered** (section 2 of the pre-registration, int16 engine only) and on **v2, the final design**. Both verdicts are shown side by side. v1 decides whether the registered predictions were right; v2 shows what the optimised design does against the same thresholds. |
| 7 | v1 has no contracts of its own. The dispute program, step executor and game were built for v2 only, so S2 to S4 and Ed1 to Ed5 exist for v2 only. |
| 8 | v2 has no PM unit. Eb1 and Ec1 are applied literally to its column check (a whole column against the threshold for one cell) **and** per cell (column / 22). Both numbers are shown. The verdict uses the literal reading, so it may be FAIL. Eb6 is fitted on the number of columns (1, 2, 4, 8, 16) verified one after another. |
| 9 | A trace of T tokens has T − 1 rows (entry 2), so "t = 511" means t = 510. |
| 10 | Ea1 is computed in two ways: (a) within one run, time to the last token against time to the signed root; (b) separate runs with and without commitment, three each, interleaved. The registered text fits both. (b) carries the run-to-run noise of inference, which is far larger than the effect; the verdict requires (a) ≤ 3% and shows (b). |
| 11 | Ec3: the registered text gives two incompatible descriptions of the naive opening ("one Merkle path per leaf" and "about 1.5 KB per token"). The verdict uses the smaller one, 1.5 KB per token. |
| 12 | The four attack prompts are numbers 0, 20, 50 and 90 of the harness set (two prose, one chat, one code), first 96 tokens. A5 is also run on 16 prompts for a better estimate; the verdict uses the four. |
| 13 | Extra attacks A3q and A4c (second registration) are run on both schemes. |

## After the first final matrix: reviews and what they changed

| No. | Date (UTC) | What differs | Why | Runs affected |
| --- | --- | --- | --- | --- |
| 14 | 2026-12-21 | The chain section of the final matrix (S2 to S4, Ed1 to Ed5, A7, A9, A10) was run twice. After the first run a review of the contracts found that a provider could commit a tape leaf of the wrong length, on which no step can be proven, and so escape. The "is this slot used" query became "which length must this leaf have"; the escrow now publishes a demanded output once per receipt, and the game's constructor checks the unbonding time and tolerates a pre-registered verifier. The second run is the one reported; the first is kept in `results/chain_before_length_fix.json`. | A soundness bug, not a metric that came out badly: all thresholds had passed in the first run. | S2 to S4, Ed1 to Ed5, A7, A9, A10 |
| 15 | 2026-12-21 | My second reading of the code and an independent review by a sub-agent, both after the first complete matrix, found the faults listed below. They are fixed, and **the whole matrix is run again on the fixed code with `make matrix`. That run decides PASS and FAIL.** The first run stays in `results/first_run/`, and the report names every verdict that differs between the two. No threshold, prediction or metric definition changes. | The pre-registration asks for one run of the whole matrix on the final configuration. The configuration changed, for soundness and not for a number. | All |

What no. 15 changes (a to i and k: my reading; the reviewer found a, d, e, f and part of h as well, and j and l to o alone):

| | Fault | Consequence | Change |
| --- | --- | --- | --- |
| a | `DisputeGame.step` took the lane as a 256-bit number and combined it with the context by a bitwise or | Any challenger could move the context to another tape slot, prove a true value there and slash an **honest** provider. Reproduced on anvil | The lane is a `uint32`; test `test_challenger_cannot_forge_the_context` fails on the old contract |
| b | The simulated challenger took Merkle paths from the provider's memory | The tests did not show that a real challenger has what he needs. He does for a claim about the root, a token, and a named K, V or final-row cell. He does **not** for a named attention output, whose tape also reads the groups he has not sampled | The challenger now uses calldata, authentic openings and his own data only. A failed attention output leads to full re-execution and a claim about the root |
| c | A column opening held no digests of the committed final row | A failed column showed that something was wrong, but proved nothing about the provider's commitment | 128 more bytes per column. A failed unit under a valid multiproof is now evidence for anyone |
| d | An attention unit skipped the value row of its own token if no head read it | No sample would have covered such a row. It never happened on the real model (0 of 15,136 units) | The row is always opened |
| e | Half of a slashed bond went to whoever proved the fault | A cheater can slash himself first, through a friend, and keep that half, so only half of the bond deterred | Reward 10%, 90% burned; the bond formula divides by the burned share |
| f | Vouchers of a closed payment channel stayed valid if the same client opened a new one | The provider could be paid twice | Channels and vouchers carry an epoch |
| g | `demandOutput` had no time limit | An honest provider had to keep every output for ever | Limited to the dispute window |
| h | Token ids and header fields from the provider were not range-checked; receipts were not checked for time; a provider about to withdraw his bond looked like any other | Crashes or misleading acceptance on the client's side | Checks added in `Client.accept`, `Buyer.accept`, `Escrow.accepting` |
| i | Tape leaves could be up to 65,535 bytes | The challenger has to repeat a faulty leaf, at his own cost | 2,048 bytes at most |
| j | A provider's account can delegate to code (EIP-7702) that unmasks his calldata on chain and passes it on in an internal call | Only a tracing node sees what he published. A challenger without one misses his move and loses his bond | The game takes a provider's data only from an account without code, so it is the calldata of the transaction itself |
| k | The simulated challenger read that calldata with a strict ABI decoder, which refuses encodings a contract accepts | Same as j | It reads calldata as the contract does; a scenario with odd encodings is part of the tests |
| l | Two receipts for one request that differ only in their time counted as equivocation | An honest provider who loses his records and answers a repeated request would be slashed | Only different contents count. The provider also keeps a record of about 1 KB per request, from which he can compute the trace again |
| m | Output demands were keyed by the receipt alone, rewarded whoever called first, and made the provider pay up to 3.5 times what the client paid | A stranger could sign the same receipt and block the client; reward sniping; cheap harassment | Keyed by provider too; the reward goes to the client who demanded; his deposit pays back the provider's base fee and no more; one proof for all leaves (198k to 112k gas for 510 tokens) |
| n | The provider did not check token ids of a prompt, served any number of unpaid requests, and a bond of 1 wei passed as a bond | A client could crash him or use him for free; a client could rely on nothing | Checks in `Server.handle` and `Buyer.accept` |
| o | Small ones: the light client could read past a short buffer; money refused by its own claimant was burned; a game the escrow does not know took challenger bonds; the owner could name the game after deposits; closing a channel made no event; no bound on shift constants when a model is published | Low | Fixed |

New with this entry, not registered in advance: whole requests between a client and providers who cheat as in A1 to A5, each played
from the order to the slash, once found by a sample and once by an audit (`py/ivl/parties.py`, `bench/chain.py`, reported as "E2E").
Also the share of calldata in a dispute's gas (`bench/calldata.py`), run on its own after the final matrix.

## Stage 2: the GPU measurement (`PREREGISTRATION_GPU.md`)

| No. | Date (UTC) | What differs | Why | Runs affected |
| --- | --- | --- | --- | --- |
| 16 | 2026-12-22 | The exact matrix products run on the FP16 tensor cores. The task, and the operation counts behind the predictions, assume three int8 products of digit planes with int32 accumulation. A 10-bit integer is an exact FP16 number and the product of two an exact FP32 number of at most 2^18; the FP32 accumulators are emptied into int32 so often that no partial sum can pass 2^24, so nothing rounds in any order of addition (`gpu/ivg.cu`, header comment). It is the same integer function. | One product instead of three. Measured in session 5: the prefill is 25% faster than with int8 products only, the decode 2%. | All speed runs. No prediction, threshold or metric changes; G1 to G8 were predicted for int8 products and are judged as they stand. C1 to C4 are made with the kernels that are timed. The int8 kernels stay in the engine: they pass C1, repeat all golden roots in the final session (`roots_int8_gpu*.json`), and are timed next to the others (`E2int8`, outside the registered comparison). |
| 17 | 2026-12-22 | In the prefill, the products of the output, gate-up and down matrices use a kernel (`k_long`) that differs from what no. 16 says about the accumulators. It does not empty the FP32 sums into int32. It checks them before every window of columns: if none is above 2^24 minus the Cauchy-Schwarz bound of the window, nothing inside the window can round. Larger sums, which are rare, move to a list of exact integers; if the list is full, the block starts again with the kernel of no. 16. | A warp holds twice as many results and loads less per product. Measured in session 9 in turns with the kernels before it; see the kernel log in the report. | As no. 16: same integer function, all correctness checks are made with the kernels that are timed, no prediction, threshold or metric changes. The bounds are tested with deliberately wrong ones (`gpu/mutants.py`): every one is noticed. |
