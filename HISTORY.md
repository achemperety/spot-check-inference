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
