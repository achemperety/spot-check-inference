| ID | Metric | Prediction | PASS if | Measured | Verdict |
| --- | --- | --- | --- | --- | --- |
| C1 | Honest columns of the 1.1B model rejected (T = 64, 128, 256, 512) | 0 | 0 | 0 of 100 | PASS |
| C2 | Keys and values recomputed by the prover against the engine's | 0 differ | 0 | 0 of 367,656,960 rows differ (all honest columns of C6 and C1) | PASS |
| C3 | False statements, tampered witnesses and proofs accepted, ≥ 40 kinds | 0 | 0 | 0 accepted, 104 kinds, 104 cases | PASS |
| C4 | Zero knowledge: (i) fresh mask per message; (ii) uniform values over ≥ 500 proofs | holds | holds | (i) holds; (ii) holds | PASS |
| C5 | Solidity and native verifier agree on every proof tried | same | same | 215 of 215 agree | PASS |
| C6 | Columns t ≥ 1 of 128 prompts × 256 tokens the circuit cannot express | ≤ 0.01% | ≤ 0.1% | 3 of 32,640 = 0.0092% | PASS |
| P1 | One column alone in a proof, T = 128, client profile | 1.2 s; 0.5× its request | ≤ 1.0× request | 0.677 s = 0.284× the request (2.38 s) | PASS |
| P2 | Each further column in the same proof (slope over 1, 2, 4, 8) | 0.35 s; 0.14× a request | ≤ 0.30× request | 0.276 s = 0.116× the request | PASS |
| P3 | P1 against a decoded token; against a prefilled one | 19×; 285× | reported | 11×; 117× | reported |
| P4 | Peak memory of P1 | 8 GB | reported | 5.5 GB (whole process: model, packed weights, prover) | reported |
| P5 | One-time weight commitment | 5 min | reported | 128 s, 36.8 GB on disk; registration proof 5.03 MB in 6.5 s, checked in 41 ms | reported |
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
| X4 | C(1) / serving time of the request, b = 1 | 0.5 at every T | ≤ 1.0 at every T | T=64: 0.313, T=128: 0.284, T=256: 0.190, T=512: 0.146 | PASS |
| X5 | The same with 8 requests per proof, T = 128 | 0.16 | ≤ 0.35 | 0.164 (3.12 s per proof of 8) | PASS |
| X3 | P1 of the 1.1B model from a formula fitted on models ≤ 0.1 G weights | within 1.5× | within 2× | predicted 0.884 s, measured 0.677 s: factor 1.30 | PASS |
| D1 | Another model; 4-bit weights; one layer swapped; Q, K, V of one layer swapped: p(1) | 1.00 | ≥ 0.99 | 1.000, 1.000, 1.000, 1.000 | PASS |
| D2 | One generated token changed: p(1) | 0.0079 | within 0.01 | 0.0079 over 16 requests | PASS |
| D3 | One attention output altered: p(1) | 0.0079 | within 0.01 | 0.0079 over 16 requests | PASS |
| D4 | 4-bit draft, honest pass: p(1) | 0.008–0.023 | inside | 0.0789 over 16 requests | FAIL |
| D4 | float draft, honest pass: p(1) | 0.008–0.023 | inside | 0.0150 over 16 requests | PASS |
