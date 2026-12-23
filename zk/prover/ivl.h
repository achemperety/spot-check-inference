/* Integer engine for the shift-only recipe C_pt_rms: shared types.
 * Operands are int16, accumulators int32 (every dot product of the recipe is below 2^31 for any input). */
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const int16_t *wq, *wk, *wv, *wo, *wg, *wu, *wd, *silu;
    const int32_t *c_q, *c_k, *c_v, *c_o, *c_g, *c_u, *c_d; /* per-row static part of each requantisation shift */
    int32_t sh_a1, sh_a2, sh_rq, sh_rk, sh_idx, pad;
} Layer;

typedef struct {
    int32_t L, d, f, H, KV, hd, V, N, hb;
    int32_t act, resid, qk, prob, idxb;
    const int32_t *E;
    const int16_t *lm;
    const int32_t *c_lm;
    const int16_t *cos_, *sin_, *exp_tab;
    Layer *lay;
} Model;

typedef struct { /* everything one request leaves behind; any pointer except K, V may be NULL if not wanted */
    int32_t Tmax, pos;
    int16_t *K, *V;   /* [L][KV][Tmax][hd] */
    int16_t *O;       /* [L][Tmax][d]  attention output (requantised) */
    int32_t *SO;      /* [L][Tmax]     its shift */
    int32_t *GS;      /* [L][Tmax]     lowest group whose extremes do not fit at shift SO - 1 (0 if SO = 0) */
    int32_t *EXT;     /* [L][Tmax][KV][2]  max, min of the unshifted mix, per key-value group */
    int32_t *X;       /* [L][Tmax][d]  residual row after layer l */
    int16_t *HF;      /* [Tmax][d]     final normalised row */
    int32_t *ARG;     /* [Tmax]        greedy token */
    int64_t *LOGITS;  /* [Tmax][V]     aligned logits */
} State;

/* flags for ivl_forward */
#define F_LM_ALL 1   /* logits/argmax at every new position (else only the last one) */
#define F_NO_LM 2
#define F_TIME 4
