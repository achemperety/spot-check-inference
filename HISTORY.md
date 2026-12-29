# History

This repository starts with a fresh git history. Its contents come from two private prototypes, developed in separate repositories:

| Here | Prototype | Last commit | Commits |
| --- | --- | --- | --- |
| `reexec/` | intllm-verify | `6b06274` | 83 |
| `zk/` | spotzk | `4f3074f` | 31 |

**The times below come from my own commit history. They have no independent timestamp**, so they show the order in which I recorded the work, not proof of when it was done. Commit hashes in the reports and result files refer to those two repositories, not to this one.

## Pre-registrations

| File | Added in | UTC | SHA-256 |
| --- | --- | --- | --- |
| `reexec/PREREGISTRATION.md` | intllm-verify `75e4b65` | 2026-12-21 20:56:36 | `81ef2c1447dcde80dfa8e8d9657506e1384f964396a770b5cf3b7d72d1e1f827` |
| `reexec/PREREGISTRATION_GPU.md` | intllm-verify `e9c3499` | 2026-12-22 08:00:23 | `0d733168778376c05490b54a624028cf504deef7ca5693152d8a9a671aefa4a5` |
| `zk/PREREGISTRATION.md` | spotzk `a66c4a0` | 2026-12-22 14:33:21 | `1cc22dc10ffa009a0c65986eec115b2c640dca51a079a77f06a8ac57dd606da8` |

The three files are byte-identical to the originals.

## What changed on the way here

- Working notes of intllm-verify were left out, and references to them removed.
- A Kaggle account name was redacted from one input path in each of two result files, `reexec/results/gpu/session11/harness.json` and `reexec/results/gpu/session12/harness.json`. No measurement changed. `reexec/gpu/kaggle/build.py` now takes the account name as an argument.
- Sandbox home paths were shortened in two `zk/bench/` scripts and in `zk/docs/REVIEW.md`.
- Reviews by an AI sub-agent, called "independent" in the originals, are now called reviews by a separate AI agent. The commit subjects below and two code comments keep the old wording.
- All other result files, fixtures and proofs are byte-identical to the originals.
- `reexec/gpu/kaggle/jobs/7_round4.json`, `8_round5.json` and `9_round6.json` compare engine versions by their old commits, which this repository does not contain. Those three jobs cannot be repeated from here.

## Changes after publication

### 2026-12-24 and 29: eighteen defects fixed

AI agents (Claude) found these defects during follow-up work on the published commit `9b9f7ac`. The first eleven were fixed on 24 December 2026, the last seven on 29 December. Each fix has a regression test, in `reexec/tests/test_regressions.py` or `zk/tests/test_regressions.py`, that fails on `9b9f7ac`. The test for the third defect needs a CPU with AMX, AVX-512 VBMI and AVX-512 VNNI. Elsewhere the defect cannot show, and the test says that it was skipped. The test for the sixteenth needs g++ but no GPU: it builds the CPU emulator of the GPU code.

| Commit | Defect | Files changed, besides tests |
| --- | --- | --- |
| `f94b429` | Prover, verifier and contract of `zk/` accepted keys for which the check of the normalisation proves nothing: T ≥ 1,024, d = 4,096 at T = 512, d ≥ 8,192. False statements were accepted. | `zk/prover/circuit.h`, `zk/prover/capi.cpp`, `zk/contracts/src/Shape.sol`, `zk/py/spotzk/core.py`, `zk/tools/extrapolate.py` |
| `f0b9a1f` | `signer()` accepted signatures that `Receipts.recover` refuses: v of 0, 1 or 35 to 38, and the larger of the two s. | `reexec/py/ivl/game.py` and its copy |
| `e85f981` | The engine could compute a model with the packed weights of another one that had been dropped. | `reexec/engine/engine.c`, `reexec/py/ivl/engine.py` and their copies |
| `5879ae4` | `libivl.so`, loaded after `libspot.so`, called functions of `libspot.so`. | `reexec/engine/engine.c`, `commit.c`, `keccak.h` and their copies, `zk/prover/keccak.h`, `zk/py/spotzk/core.py` |
| `095ca1a` | In `revealOutput`, a client contract could burn the provider's gas. | `reexec/contracts/src/Escrow.sol` |
| `98c099f` | The contracts of `zk/` called honest proofs invalid for model shapes and settings that were never shipped. | `zk/contracts/src/Shape.sol` |
| `1e1524a` | The engine wrote past the end of an array for models with more than 16 key-value heads, and in the commitment of scheme v2 for models with more than 13 heads to one key-value head. | `reexec/engine/engine.c`, `commit.c`, `reexec/py/ivl/engine.py` and their copies |
| `cc5494b` | The verifier of `zk/` computed with the integers of a key before it checked them. Some keys made it crash, never answer, or ask for more than 12 GB of memory; others made no sense and were accepted, such as a number of key-value heads that does not divide the heads. | `capi.cpp`, `circuit.h`, `code.h`, `commit.h`, `levels.h`, `open.h` and `setup.h` in `zk/prover/`, `zk/py/spotzk/core.py`, `zk/contracts/src/Shape.sol` |
| `839863b` | With `mf` below 4 the prover of `zk/` wrote past the end of its arrays and crashed. The contract refused such a key, the prover and the native verifier accepted it. | `zk/prover/circuit.h` |
| `dbeb43d` | The prover of `zk/` accepted a T above the number of positions of the model. The rotary tables in the key, which every client gets, then held what follows them in the model file. So hidden weights could reach the public key. | `zk/prover/capi.cpp`, `zk/py/spotzk/core.py` |
| `f9fc435` | The tree of scheme v1 of `reexec/` has no room for rows of more than 4,096 values. For wider models leaves shared a slot, and the root did not cover all of them. | `reexec/py/ivl/v1.py` and its copy |
| `2666f64` | `zk/` gave the token numbers of a client's prompt to the engine unchecked, and the engine uses them as rows of its embedding table. With numbers outside the vocabulary it read outside that table, with an empty prompt in front of a buffer. | `reexec/engine/engine.c`, `reexec/py/ivl/engine.py` and their copies, `zk/prover/capi.cpp`, `chain.py`, `core.py` and `protocol.py` in `zk/py/spotzk/` |
| `e73a94d` | The tree of scheme v1 of `reexec/` has room for 64 layers. The root did not cover any layer after them. | `reexec/py/ivl/v1.py` and its copy |
| `f16c46d` | The loader gave the engine the sizes in the header of a model file and pointers to the tensors, and nobody compared the two. With a header that did not fit, the engine read outside the tensors. | `reexec/py/ivl/engine.py` and its copy |
| `038d7ae` | Checks of outside input were asserts, which `python -O` leaves out: the limit of four key-value heads in scheme v2, the first bytes of a model file, the checksums of two downloads, and others. | `chain.py`, `engine.py`, `program.py`, `tape.py`, `v1.py` and `v2.py` in `reexec/py/ivl/`, `reexec/tools/export_model.py`, and the copies of these seven; `ivg.py`, `pack_model.py`, `vllm_setup.py` and `kaggle/job.py` in `reexec/gpu/`; `core.py` and `protocol.py` in `zk/py/spotzk/` |
| `3c30c09` | To the GPU kernels the token number −1 means the last greedy token of a slot. `reexec/gpu/ivg.py` passed the numbers of a prompt on unchecked, so −1 in a prompt stood for the last token of the request that had the slot before. Numbers of more than 32 bits were cut, and so were fractions. | `ivg.cu`, `ivg.py` and `README.md` in `reexec/gpu/`, `reexec/README.md` |
| `0cda11d` | `protocol.challenge` of `zk/` never came back when it was asked for more positions than there are, and divided by zero where there are none. | `zk/py/spotzk/protocol.py` |
| `81974c6` | The loader gave the engine the other numbers of the header unchecked: the block of the Hadamard transform, the widths of the number formats, the static shifts. With some of them the engine read behind a row, or computed another model than the file describes. | `reexec/py/ivl/engine.py` and its copy |

**A key made before `dbeb43d` can hold weights of the model.** This can only be if its T is above the number of positions in the model file (`N` in the header of the file; the exporter writes 512 unless `--npos` says otherwise). At `9b9f7ac` a key of the 1.1B model held 57,344 bytes of the first weight matrix at T = 1,024 and 311,296 bytes at T = 2,048. No published key is affected, see point 10 below.

**What a client could do before `2666f64`.** This concerns providers who answered prompts from other people with `zk/`. The engine turned a token number into a place in the model file. The embedding table comes first there, then the output matrix, and further on all other weights. With a number above the vocabulary a client could pick a piece of the hidden weights, the engine used it in place of the token's embedding, and he got the greedy answer computed from it. This was tried on the tiny model at `9b9f7ac`, with pieces of the output matrix and of three other matrices. How much of the weights can be worked out from such answers was not tried. A number beyond the end of the file ended the provider's process; 2,000,000,000 did, and so did negative numbers such as −2,000,000,000. A provider who kept his prompts can search them for numbers outside 0 to V − 1.

**What a client could learn before `3c30c09`.** This concerns whoever answered prompts from other people with the GPU code, through `serve` or `Gpu.job` in `reexec/gpu/ivg.py`. This repository only has tests and measurements for it. The provider in `reexec/`, `Server` in `parties.py`, refuses such prompts himself, but he computes on the CPU. The prompt [−1] got exactly the answer to the last token that the request before it had computed in the same slot, which is the end of somebody else's answer. In [5, −1] the second token was that one, and an empty prompt started from it too. Comparing with the answers to [0], [1], [2] and so on shows which token it was. On the tiny model three generated tokens are enough for 993 of 1,000 tokens, and the commitment to the run tells all 1,000 apart. So a prompt that came into a slot right after another client's request could give away one token of that client's answer. Nothing else of the request before was used: serving starts every request at position 0, and all other values in a slot are written anew before they are read. In a slot that nobody had used, the prompt ended the process. All this was tried at `9b9f7ac` on the emulator, not on a GPU. A provider who kept his prompts can search them for negative numbers, for numbers of 2^31 and more, which were cut to 32 bits, and for empty prompts.

**The copy of intllm-verify in `zk/third_party/intllm-verify/` is no longer unchanged.** Eleven files are different now: `engine/engine.c`, `engine/commit.c`, `engine/keccak.h`, `tools/export_model.py`, and `chain.py`, `engine.py`, `game.py`, `program.py`, `tape.py`, `v1.py` and `v2.py` in `py/ivl/`. Each is identical to its counterpart in `reexec/`.

**Two contracts have new code.**

- `SpotShape` grows from 6,303 to 6,539 bytes. Each proof check on chain costs 596 gas more: 522 for the first and the sixth defect, 74 for the eighth. Its code hash was `0xb8c8e9e85dfe7dc0e49464b7b6ac953f69d9f5f995f99af09221e8bb6ee4bbff` and is now `0x7a7c7f5437375237476fde4e8b7d44641f21a184a9d78a61c13fd37514917357`. Deployed with CREATE2 it gets another address, so `SpotAlgebra`, which holds that address, gets another code hash too, and every verifier another id.
- `Escrow` grows from 9,756 to 9,798 bytes. With an ordinary account as the client, a forced reveal costs 23 gas less, and 9 less for each leaf of 32 tokens after the first. A client contract now gets 10,000 gas to take the rest of its deposit; if that is not enough, the rest is burned.

**Compared with `9b9f7ac` and unchanged:** the three pre-registrations, all recorded results, the saved proofs byte for byte, and all other text of this file. A weight commitment made before the fixes stays valid: the new prover proves from it, and the old and the new verifier both accept.

#### Are published numbers affected?

**One measurement has a wrong label, because of the third defect.** `zk/bench/serving.py` loads the model with packed weights, drops it, and loads the same file again to time the engine without them. The second copy came to lie where the first had been, so the engine used the packed weights again. The rows `plain T=…` of `zk/bench/results/serving.json` therefore show the packed engine a second time. For the recorded run this follows from its equal times only. Running the script again shows it directly (same type of CPU, 2 threads; seconds per generated token, packed / plain):

| | T = 64 | T = 128 | T = 256 | T = 512 |
| --- | --- | --- | --- | --- |
| recorded | 0.0571 / 0.0578 | 0.0591 / 0.0589 | 0.0641 / 0.0654 | 0.0644 / 0.0621 |
| run again at `9b9f7ac` | 0.0590 / 0.0586 | 0.0736 / 0.0568 | 0.0585 / 0.0598 | 0.0680 / 0.0691 |
| run again with the fix | 0.0654 / 0.0987 | 0.0596 / 0.0983 | 0.0706 / 0.0945 | 0.0662 / 0.1114 |

The report compares proofs with the faster of the two rows, so it always used a real time of the packed engine. Up to T = 256 the time of a request came from the first row, so the README's numbers stand. At T = 512 it came from the second one, 6.45 s against 6.96 s. With the first row alone some numbers of `zk/REPORT.md` would differ. At T = 512: B1 1.65% instead of 1.78%, B2 0.069% and 0.28% instead of 0.075% and 0.31%, X4 0.136 instead of 0.146, and in the extrapolation a proof's share of serving about 7% smaller. At T = 128: P3 115× instead of 117× a prefilled token. So the published numbers make proofs look a little more expensive, not cheaper. No verdict changes. The recorded files and the report stay as they are.

**All other numbers stand.** Defect by defect:

1. *Sizes.* The first defect needs T ≥ 1,024, or d = 4,096 at T = 512, or d ≥ 8,192. No published proof comes near:

   | Where | T | Width d |
   | --- | --- | --- |
   | `zk/bench/`: `serving.py`, `proving.py`, `verify1.py`, `hashes.py` | 64, 128, 256, 512 | 2,048 |
   | `zk/bench/`: `p5_weights.py`; `detection.py`; `coverage.py` | 128; 128 and 256; 256 | 2,048 |
   | `zk/bench/weight_audit.py` | none, it reads weights only | 2,048 |
   | `zk/bench/x3_random.py` | 128 | 512, 512, 1,024, 1,024, 2,048 |
   | `zk/tests/fixtures/`, used by `zk/bench/gas.py` and `agree.py`, made by `zk/tools/chain_fixtures.py` | 64; 128 | 256; 2,048 |
   | `zk/tests/` | 64, 128, 256 | 256 |
   | `reexec/`, which has no zero-knowledge proofs | 64, 128, 256, 512; an extrapolation goes to 4,096 | 256, 2,048; the extrapolation goes to 8,192 |

   The extrapolation in `zk/REPORT.md` is different. It computes costs from formulas for models that are 4,096 (7B), 8,192 (32B, 70B) and 16,384 (500B) wide, at T = 128 and 512, and says so (HYPOTHESIS). No such proof was ever made. Of these keys only 7B at T = 128 is still accepted. A circuit for the others needs other range checks, and the estimates do not contain their cost.
2. *Signatures.* Every recorded run signs with `sign()`, which makes the one form that both sides accept.
3. *Packed weights.* Two scripts load a model after dropping another one. The first is `serving.py`, see above. The second is `zk/bench/x3_random.py` with its five random models, and its numbers stand. Its loading was repeated at `9b9f7ac`: no matrix came to lie where one of the same shape had been, and every model gave the same rows with and without packed weights. A mix-up would also have shown: with another model's weights the prover finds a contradiction and stops (tried on the tiny model), but all 15 recorded proofs were made and accepted. `zk/bench/detection.py`, `reexec/bench/chain.py` and `reexec/bench/attacks.py` hold two models at the same time, so the two have different addresses. All other scripts load one model.
4. *Libraries.* No script loads both `libspot.so` and `libivl.so`. Besides, both held the same code, so a mixed call gave the right result.
5. *Reveal.* The recorded 58,592 gas are for an ordinary account as the client and for the old code.
6. *Shapes.* Only the two shipped keys were ever checked on chain, tiny at T = 64 and 1.1B at T = 128. Both meet all conditions of the new check. With 596 gas more, a check still costs 16.14 to 16.19 M gas.
7. *Key-value heads.* Every model that was measured has 2 or 4 key-value heads, each shared by 2 to 8 heads. The engine had room for all of them. The GPU engine refuses more than 4 by itself.
8. *Keys.* Every key in the measurements was made by the prover of this repository, and all of them are still accepted. The verifier takes as long as before. `make tables` gives the same tables from the recorded results, the extrapolation included.
9. *The setting `mf`.* The presets have 5, 8 and 9.
10. *Positions.* The scripts of this repository give every model 512 positions, and no key in the measurements has a T above 512. All 35 keys in this repository were checked number by number, 8 in `zk/tests/fixtures/` and 27 in `zk/bench/results/proofs/`. Each row of both rotary tables is what the formula gives for its position. Every other number is a size or a static shift of the model, a setting of a preset, or the root of the weight commitment. None of them holds weights.
11. *Scheme v1.* No run used a model wider than 2,048. `extrapolation.json` in `reexec/results/` also counts v1's bytes per cell for widths of 5,120 and 8,192. That count follows from the length of the rows; v1 as built cannot commit to them. The report extrapolates v2 only.
12. *Token numbers.* The measurements used the prompts of the harness, with numbers from 1 to 29,999 in a vocabulary of 32,000. For smaller models the numbers were reduced modulo the vocabulary or drawn inside it. None of the 35 saved proofs is about a token outside it. The new check takes about a millionth of a second for each pass of the engine.
13. *Layers.* No run used a model of more than 22 layers. The count of v1's bytes per cell in `extrapolation.json` includes a model of 80 layers, to which v1 as built cannot commit either.
14. *Model files.* All of them were written by the exporter. Every tensor of the shipped tiny models and of the 1.1B model, exported again, fits its header.
15. *Asserts.* No script runs Python with `-O`, and with it the published code could not load any model file. The extrapolation in `reexec/REPORT.md` counts scheme v2 for three models with heads of 128 values, two of them with 8 key-value heads. v2 as built takes neither, and never did. The report calls these values a HYPOTHESIS.
16. *The last token of a slot.* No prompt of the measurements holds a negative number, see point 12, and the tokens and roots that the exact engine gave on the GPU were compared with the CPU engine's. **No GPU was available, so the GPU measurements were not repeated after the change in `3c30c09`.** The code for the card is the same: from the old and the new `ivg.cu`, NVIDIA's compiler makes the same PTX for all 191 kernels, byte for byte (nvcc 12.5.82, the version that `reexec/gpu/kaggle/job.py` fetches for the measurements, and 13.0.88; target sm_75). Only the host does more. The new lines took about 25 microseconds on a CPU here for a job like the measured one, which took 1.85 s. On the emulator, `test_roots.py` and `test_kernels.py` give what they gave before.
17. *Drawing positions.* No measuring script calls this function. For every number of positions that exist it returns what it returned before.
18. *Header numbers.* Every measured model was exported with the one recipe of this repository. Their widths are 10, 20, 12, 12 and 12 bits, their blocks 64 or 512, and their shifts lie between −1 and 11. The 1.1B model still gives the recorded roots of both schemes. The five random models of `zk/bench/x3_random.py` were made again and load.

## Commits of intllm-verify (`reexec/`)

4 of 83 commits are not listed, because their subject lines name material that is not published here.

| Commit | UTC | Subject |
| --- | --- | --- |
| `75e4b65` | 2026-12-21 20:56:36 | Phase 0: pre-registration (locked; never edited) |
| `fe119a3` | 2026-12-21 21:38:21 | Integer engine, Keccak, sparse tree; F1 and F2 pass (tiny and 1.1B) |
| `5fc3c55` | 2026-12-21 21:42:56 | Pre-registered scheme v1 off-chain; deviations 1-3 logged before the runs they affect |
| `6611bf6` | 2026-12-21 21:45:00 | Scheme v2 off-chain (exploratory) |
| `4ca605a` | 2026-12-21 21:51:39 | Rice wire coding for scheme v2 |
| `e2802e9` | 2026-12-21 21:55:53 | Dispute program, tapes with fault injection, Python step reference |
| `0da9afc` | 2026-12-21 22:00:04 | StepVM and ERC-8535 adapter; equal to the Python reference on all kinds |
| `780c7a5` | 2026-12-21 22:01:24 | Escrow and dispute game |
| `24d11a9` | 2026-12-21 22:01:51 | Dispute agents; one dispute per tampered tape tensor on anvil |
| `6dd1596` | 2026-12-21 22:06:19 | Cheaper step loops; fan-out sweep |
| `49672ef` | 2026-12-21 22:07:37 | Request protocol, plans, full re-execution; v2 detection predictions registered before any attack run |
| `c75e152` | 2026-12-21 22:11:14 | Attacks and unit labelling; labels agree with the real verifier |
| `99ccb37` | 2026-12-21 22:12:27 | Deviation 5: packed and int8-digit weight layouts |
| `a9f8775` | 2026-12-21 22:17:38 | Packed and int8-digit kernels, bit-identical to int16 (F1 repeated); one-pass re-execution |
| `2d34c73` | 2026-12-21 22:21:07 | Optional Freivalds light verifier |
| `fcdea88` | 2026-12-21 22:22:26 | Commitment padding in place; final design frozen and metric rules fixed before the final run |
| `1018973` | 2026-12-21 22:37:30 | Final matrix: system, units and chain sections with results |
| `e8d918e` | 2026-12-21 22:45:57 | Fix: a tape leaf of the wrong length is a fault by itself; test suite; attack matrix results |
| `379ece4` | 2026-12-21 22:47:27 | Malformed-leaf scenario: garbage in an unused slot is now the first difference |
| `21d5d6e` | 2026-12-21 22:52:13 | Safety checks for honest providers: engine against tapes, executor on extreme operands |
| `755fe01` | 2026-12-21 22:56:50 | Iterations re-measured in one session; results table generated from JSON |
| `25f1646` | 2026-12-21 23:22:37 | Deviation 15: faults found after the first final matrix, fixed with tests; strict challenger; whole requests end to end; first run kept |
| `579d7d6` | 2026-12-22 05:47:41 | Chain bench plays whole cheating requests on the 1.1B model |
| `07435b2` | 2026-12-22 05:58:07 | Independent review: plain calldata only, demands per provider with cost-covering deposit, time-only copies are no equivocation, provider records and per-epoch accounts; tests for all shapes and depths |
| `5263efb` | 2026-12-22 06:08:07 | Deviation 15 completed with the independent review; challenger reads calldata like the contract; complete matrix target |
| `b91830c` | 2026-12-22 06:39:13 | Final matrix on the fixed code (make matrix, one pass); report and specification rendered from it |
| `a8629c1` | 2026-12-22 06:42:28 | Calldata bench, longest-output test, corrected wording in report and specification |
| `6e4aca8` | 2026-12-22 06:43:40 | README: where the tools are looked up |
| `74e628f` | 2026-12-22 06:46:33 | Engine refuses models with rows wider than its buffers |
| `a288f45` | 2026-12-22 06:49:48 | Report: the clang build ran single-threaded |
| `e9c3499` | 2026-12-22 08:00:23 | Pre-registration 2: speed of exact serving on a T4 (locked, nothing run on a GPU yet) |
| `f813f94` | 2026-12-22 08:22:19 | CUDA port of the engine and the trace commitment, with a CPU emulator and tests; CPU references for the GPU checks |
| `14e8c83` | 2026-12-22 08:25:33 | Kaggle job runner, lossless model packing |
| `82dd8f2` | 2026-12-22 08:31:35 | GPU port: cached tile loads as a variant, hash state in registers, speed scripts |
| `912d59c` | 2026-12-22 08:33:08 | Scripts for the final speed run, the choice of the vLLM baseline and BLAS reference rates |
| `2149dae` | 2026-12-22 08:42:18 | Evaluation script for pre-registration 2, written before any speed was measured; CPU hashing reference |
| `9f4f041` | 2026-12-22 08:43:56 | Direct GPU tests for leaf packing and the hash tree |
| `356d278` | 2026-12-22 08:50:23 | Kaggle job: export from the public checkpoint with a hash check, compiler download, vLLM install check |
| `9802577` | 2026-12-22 08:54:27 | Kernel tests: full row counts for the kernels in use, short list for variants |
| `784afb3` | 2026-12-22 09:26:06 | Per-matrix kernel variants, selectable attention block size |
| `60b37fc` | 2026-12-22 09:26:28 | Kaggle jobs: prepare, first GPU session, vLLM selection |
| `b99f9b7` | 2026-12-22 09:26:46 | R16g uses the sum of kernel durations, as registered (nothing measured yet) |
| `2aed001` | 2026-12-22 09:32:46 | Packed K, V cache (12 and 10 bits) as a build option, both builds in the first GPU job |
| `3a957f6` | 2026-12-22 09:35:12 | Speed scripts: dry-run support, profiler options |
| `5387bc6` | 2026-12-22 10:44:10 | vLLM job: profiler test and sanity check of the chosen variant |
| `ed245ca` | 2026-12-22 10:55:03 | Unattended tuning round and full-chain job; workers with time limits |
| `667b579` | 2026-12-22 10:56:47 | Clock and power by phase |
| `cf6c984` | 2026-12-22 11:18:02 | First GPU run: all kernels and all golden roots equal on both T4s. Side steps no longer stop a session; results also go into the log |
| `cace097` | 2026-12-22 11:18:16 | Evidence of the first GPU session |
| `05ba5c9` | 2026-12-22 11:52:06 | Evidence of GPU sessions 2 and 3: tuning round 1, choice of the vLLM variant, before/after of the kernel loads |
| `161e3d6` | 2026-12-22 12:21:56 | Kernel round 2: exact integer products on the FP16 tensor cores, column parts for small matrices, attention without the int8 fragment detour; one settings file for tests and measurements |
| `a11a2ab` | 2026-12-22 12:49:04 | Kernel round 3 (not yet measured): longer accumulation windows by the token's norm, read-ahead of weights in short kernels, activation table in shared memory; limits.cu |
| `c16de9a` | 2026-12-22 13:00:21 | Fix launches that did not fit the card (shared memory above 48 KB, a kernel with too many registers); every launch is checked; evidence of session 4 |
| `7e579c2` | 2026-12-22 13:00:21 | Round 2 job measures the card's limits as well |
| `18a324d` | 2026-12-22 13:04:35 | Interval thresholds for every 16 rows instead of one per matrix |
| `8de3715` | 2026-12-22 13:11:40 | Yardstick: the same engine with plain FP16 products, to measure the price of exactness without vLLM's overhead |
| `7509b69` | 2026-12-22 13:20:59 | Final run: extra comparisons in a process of their own, after the registered ones |
| `e0604d0` | 2026-12-22 13:45:12 | Kernel round 3: operands of a whole group loaded at once in small kernels, one 16-byte load per operand tile, leaner block ends with 32-bit shifts, cheaper norm, no unused reductions in decode steps |
| `dd2cf80` | 2026-12-22 13:51:36 | Evidence of session 5: round 2 kernels, golden roots, vLLM variants |
| `0bad588` | 2026-12-22 14:03:13 | Root check with int8-only kernels as a step of its own; draft of the final job |
| `f4ea63e` | 2026-12-22 14:31:57 | Evidence of session 6 (round 3). Round 4: short block ends, two row tiles per warp for few rows, leaner reductions; tuning and comparisons now take turns |
| `be0b236` | 2026-12-22 14:38:04 | Round 4 job: tuning in turns, all four rounds against each other |
| `deba4f2` | 2026-12-22 14:43:30 | Deviation 16: exact products on the FP16 tensor cores, written before the final run |
| `5c2718b` | 2026-12-22 14:45:33 | Tables for the GPU report beyond the registered verdicts; E0 joins the extra comparison |
| `ead707b` | 2026-12-22 15:43:22 | Evidence of session 7: round 4 gains 6.9%, round 3 gained 1.5% |
| `4ba4c21` | 2026-12-22 15:47:11 | Kernel round 5: softmax with fewer instructions, warps with four tiles of rows and loads of whole groups for few rows; settings of round 4 |
| `8df2ae3` | 2026-12-22 16:29:05 | Kernel round 6: exact FP16 products whose sums stay in FP32 and are watched, so that a warp holds twice as many tiles; bounds from window norms of each token; precise rounding check in the emulator; tests for full lists |
| `785536c` | 2026-12-22 16:49:16 | Evidence of session 8: round 5 gains 0.1%; job for round 6 |
| `4231994` | 2026-12-22 16:53:30 | Small int8 kernels stay within 96 registers again (round 4 had pushed them to 97, which halved the warps that fit); only the int8-only comparison is affected |
| `e9af123` | 2026-12-22 16:56:23 | Report text for the GPU measurement (no final numbers yet) |
| `e64f0a3` | 2026-12-22 16:56:35 | Report text: agreement between the vLLM variants |
| `ded15b7` | 2026-12-22 18:07:11 | Final kernels: session 9 ends the kernel effort by the registered rule (rounds 5 and 6 gained 0.1% and 2.6%); deviation 17 for the watched FP32 sums; check of the tests with wrong bounds; yardstick without exactness also in 4 x 4 tiles |
| `8c2872a` | 2026-12-22 18:41:56 | Record of the wrong bounds on the frozen code; shorter GPU report text; README points to the GPU report |
| `93c1fd6` | 2026-12-22 19:14:34 | Raw results of the final GPU session (measured commit ded15b7) |
| `8afa8c7` | 2026-12-22 19:18:16 | Verdicts of the final run; check whether its set-up slowed vLLM down (exploratory session) |
| `2207ecb` | 2026-12-22 20:05:50 | Downloads of the checkpoint are cut and resumed when they stall, installs have time limits (one download blocked the first check session) |
| `be302a7` | 2026-12-22 20:38:11 | REPORT_GPU.md: final run against the second pre-registration; check that its set-up did not slow vLLM down (sessions 11 and 12); READMEs for all sessions |
| `9b2aeaf` | 2026-12-22 20:41:56 | GPU report: decode step without the waits of the profile |
| `6b06274` | 2026-12-22 20:50:07 | GPU report: how the kernels' privacy was checked |

## Commits of spotzk (`zk/`)

All 31 commits are listed.

| Commit | UTC | Subject |
| --- | --- | --- |
| `a66c4a0` | 2026-12-22 14:33:21 | Pre-registration (locked) |
| `398679b` | 2026-12-22 15:09:15 | Field, code, circuit description and witness generator; lookups hold on real columns |
| `707bb36` | 2026-12-22 15:20:29 | Argument about columns: lookups by GKR, two batched sumchecks, 61 linear claims; checked claim by claim on three models |
| `4a42692` | 2026-12-22 15:42:52 | Complete proof: weight and request commitments, batched opening, separate verifier |
| `a2f2e03` | 2026-12-22 15:49:04 | Weight pass on AMX |
| `2e3532d` | 2026-12-22 15:49:24 | wip |
| `bef08c0` | 2026-12-22 15:59:54 | Heap settings, staggered arrays |
| `016a484` | 2026-12-22 16:11:40 | Row fold on slot arrays, parts folded separately |
| `db0e399` | 2026-12-22 16:14:33 | GKR on interleaved arrays |
| `4153c39` | 2026-12-22 16:23:33 | Stage 2 on unit rows; claim-level debug mode |
| `cb15251` | 2026-12-22 16:25:29 | Random rows in request commitments mask the folded keys and values |
| `a35878b` | 2026-12-22 16:27:26 | Inner levels as a reusable routine |
| `62bdb6d` | 2026-12-22 16:34:03 | Weight commitment: random rows, one-time registration proof, optional stacks of tiles |
| `24c181b` | 2026-12-22 16:41:27 | Public lookup tables stored with the weights at fixed capacity; 26-byte hash nodes |
| `bb6a746` | 2026-12-22 16:51:35 | Chain parameter set over the same commitments; unique quotients for any weights; security calculator |
| `d08c21a` | 2026-12-22 16:52:52 | Requests, challenge, statement; saved cases |
| `493ccd6` | 2026-12-22 16:58:27 | Tests: honest proofs, attacks; hooks for a cheating prover |
| `886dc5b` | 2026-12-22 17:04:38 | Zero-knowledge tests; blind prover for attacks |
| `cdbf3f2` | 2026-12-22 17:11:40 | Registration grinds before its folding challenge; coverage scan; cost of hashing inside the circuit |
| `9781acf` | 2026-12-22 17:45:33 | On-chain verifier: arithmetic half, claim by claim equal to the native one; path-ordered multiproofs, fixed order of products |
| `5c27364` | 2026-12-22 18:18:18 | Layout for cheap on-chain sums: families in steps of 8 units, separate padding for requests, column-major tiles, power-of-two strides |
| `a2a0044` | 2026-12-22 18:55:10 | Request rows hold whole positions; contracts for the new layout, a third cheaper, equal to the native verifier claim by claim |
| `71e689a` | 2026-12-22 20:32:26 | ERC-8535 adapter, consumer, chain driver; extension rows two to a word, large lookup families at multiples of 32 units, 28 bits of grinding for disputes (work in progress: small model fails on chain) |
| `f96e31f` | 2026-12-22 20:48:32 | One column of the real model verified through ERC-8535 in one transaction, 16.1 M gas: chain tests, fixtures, consumer; adapter and arithmetic a third cheaper |
| `d35c3f9` | 2026-12-22 21:34:46 | Every rounding step has one solution for any committed model: residual steps look up a table of their own (shifts up to 11), the bounds of the root table are public, public shifts and xtmax range-checked by prover, verifier and contract; new fixtures; weight commitment rebuilt (P5) |
| `429012c` | 2026-12-22 21:39:31 | PROTOCOL.md: protocol, threat model, soundness and zero-knowledge arguments as built |
| `e3cf1e4` | 2026-12-22 22:27:32 | Benchmarks (serving, proving, one-thread verification, hashes, gas, agreement, detection, weight audit, random models), results table tool, README, make test / make bench, deviations 6-17; detection, agreement and weight-audit results |
| `5fbbfbd` | 2026-12-22 23:13:21 | Fixes from the independent review: softmax numerators below 2^13 and their sum per head within the rounding window (positions <= 508), public exponential table; rescaled residual bounded by two limbs; normalisation shift above kN; kN, kP and shape checks in contract and native verifier; registration grinds before its line challenge; consumer records consumed random rows; the review's three coordinated witnesses as regression tests; new fixtures and weight commitment |
| `ac38b2f` | 2026-12-22 23:34:31 | Prover: product pairs of pads cached per context (a static cache keyed by address returned a freed context's pairs to a new one of another shape); test; protocol and deviations updated for the review |
| `c761f2e` | 2026-12-23 00:39:28 | Final measurements on ac38b2f (proving re-run after the pad-cache fix, X3 on random models, detection, coverage, tests); extrapolation and sampling tools; REPORT.md; deviations 21-25; protocol numbers brought up to date |
| `4f3074f` | 2026-12-23 00:44:02 | README: test time from a clean checkout |
