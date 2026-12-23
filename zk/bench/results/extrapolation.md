### X3

| Part | scales with | predicted for 1.1B (s) | measured (s) |
| --- | --- | --- | --- |
| pass | weights | 0.204 | 0.075 |
| witness | weights | 0.064 | 0.065 |
| commit A2 | K | 0.227 | 0.135 |
| gkr | leaves | 0.087 | 0.081 |
| stage1 | cells | 0.146 | 0.121 |
| stage2 w/o pass | cells | 0.035 | 0.039 |
| commit A | rowsA | 0.021 | 0.065 |
| row fold | rows | 0.007 | 0.021 |
| functional | rows | 0.008 | 0.041 |
| requests | request_cells | 0.041 | 0.047 |
| rest | one | 0.043 | -0.024 |
| total | | 0.884 | 0.677 |

### Extrapolation (HYPOTHESIS)

| Model | weights | T | P1 (s) | serving (s) | P1 / serving | F (s) | M per column (s) | all columns / serving | 99% on one edit / all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1B | 1.1 G | 128 | 0.7 | 2.4 | 0.284 | 0.40 | 0.276 | 14.92 | 0.992 |
| 1.1B | 1.1 G | 512 | 0.9 | 6.4 | 0.146 | 0.54 | 0.399 | 32.15 | 0.990 |
| 7B | 7.1 G | 128 | 3.0 | 15.4 | 0.193 | 1.99 | 0.986 | 8.33 | 0.992 |
| 7B | 7.1 G | 512 | 3.9 | 41.6 | 0.093 | 2.53 | 1.346 | 16.91 | 0.990 |
| 32B | 32.7 G | 128 | 11.1 | 70.9 | 0.156 | 7.98 | 3.077 | 5.69 | 0.992 |
| 32B | 32.7 G | 512 | 13.0 | 191.8 | 0.068 | 8.91 | 4.066 | 11.14 | 0.990 |
| 70B | 69.9 G | 128 | 23.2 | 151.3 | 0.153 | 16.85 | 6.373 | 5.53 | 0.992 |
| 70B | 69.9 G | 512 | 26.7 | 409.5 | 0.065 | 18.55 | 8.169 | 10.50 | 0.990 |
| 500B | 489.5 G | 128 | 145.0 | 1059.9 | 0.137 | 111.85 | 33.102 | 4.15 | 0.992 |
| 500B | 489.5 G | 512 | 156.1 | 2868.6 | 0.054 | 117.28 | 38.853 | 7.21 | 0.991 |

| Model | weight code 2^lnw | qw (client, chain) | registration degree check (bits) | codeword on disk | commitment (one-time) | renewal after | renewal per proof | prover memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1B | 2^24 | 33, 28 | 102.0 (+0 bits of grinding) | 0.04 TB | 0.04 h | 1864 proofs | 0.07 s | 6 GB |
| 7B | 2^26 | 41, 35 | 100.0 (+1 bits of grinding) | 0.15 TB | 0.14 h | 1500 proofs | 0.34 s | 36 GB |
| 32B | 2^28 | 45, 38 | 98.0 (+3 bits of grinding) | 0.59 TB | 0.57 h | 1367 proofs | 1.50 s | 165 GB |
| 70B | 2^30 | 33, 28 | 96.0 (+5 bits of grinding) | 2.35 TB | 2.28 h | 1864 proofs | 4.41 s | 351 GB |
| 500B | 2^32 | 43, 37 | 94.0 (+7 bits of grinding) | 9.42 TB | 9.13 h | 1431 proofs | 22.98 s | 2460 GB |

| Model | rows of A, A2, D | client proof | chain proof | calldata floor, EIP-7623 (40/byte) | EIP-7976 (64/byte) | 16/byte + execution of 1.1B | one transaction? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.1B | 27, 18, 26 | 379 KB | 312 KB | 12.5 M | 20.0 M | ≥ 16.1 M | yes |
| 7B | 77, 110, 43 | 618 KB | 472 KB | 18.9 M | 30.2 M | ≥ 18.7 M | no |
| 32B | 182, 505, 26 | 1459 KB | 1008 KB | 40.3 M | 64.5 M | ≥ 27.3 M | no |
| 70B | 368, 1076, 43 | 2661 KB | 1769 KB | 70.8 M | 113.2 M | ≥ 39.5 M | no |
| 500B | 1253, 7532, 43 | 15940 KB | 10238 KB | 409.5 M | 655.2 M | ≥ 175.0 M | no |
