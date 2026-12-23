F = 0.401 s per proof, M = 0.276 s per column (T = 128); serving of the request 2.38 s; all 126 columns 35.5 s = 14.9x serving

| Attack | requests | inconsistent columns per request (min-max, mean) | p(1) | k for 50% | k for 90% | k for 99% | cost at 99% / serving | cost at 99% / all columns | requests until 99% at k = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 another model (layers shifted by one) | 4 | 126–126, 126.0 | 1.0000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| A2 4-bit weights | 4 | 126–126, 126.0 | 1.0000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| A3 one layer 4-bit | 4 | 126–126, 126.0 | 1.0000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| A3q Q, K, V of one layer 4-bit | 4 | 126–126, 126.0 | 1.0000 | 1 | 1 | 1 | 0.28 | 0.02 | 1 |
| A4 one generated token changed | 16 | 1–1, 1.0 | 0.0079 | 63 | 114 | 125 | 14.81 | 0.99 | 578 |
| A4c one attention output altered | 16 | 1–1, 1.0 | 0.0079 | 63 | 114 | 125 | 14.81 | 0.99 | 578 |
| A5 4-bit draft, honest pass | 16 | 3–22, 9.9 | 0.0789 | 9 | 33 | 69 | 8.33 | 0.56 | 57 |
| A5f float draft, honest pass | 16 | 0–5, 2.4 | 0.0150 | 45 | 138 | — | — | — | 305 |

| Share of inconsistent columns | k for 99% (c = 126) | cost / serving | cost / all columns |
| --- | --- | --- | --- |
| 126/126 | 1 | 0.28 | 0.02 |
| 63/126 | 7 | 0.98 | 0.07 |
| 25/126 | 20 | 2.48 | 0.17 |
| 13/126 | 36 | 4.34 | 0.29 |
| 6/126 | 67 | 8.09 | 0.54 |
| 3/126 | 99 | 11.80 | 0.79 |
| 1/126 | 125 | 14.81 | 0.99 |
