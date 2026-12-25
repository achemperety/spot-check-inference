/* Leaf encodings and the sparse uniform-depth Merkle tree. */
#include "keccak.h"
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512VBMI__
#include <immintrin.h>
#endif
#pragma GCC visibility push(protected) /* see engine.c */

/* ---- big-endian lanes: the pre-registered leaf format (128-byte leaves of int16 or int32) ---- */
void cm_be_lanes(const void *src, int lane, size_t nbytes, uint8_t *out) {
    if (lane == 2) { const uint16_t *s = src; uint16_t *o = (uint16_t *)out; for (size_t i = 0; i < nbytes / 2; i++) o[i] = __builtin_bswap16(s[i]); }
    else { const uint32_t *s = src; uint32_t *o = (uint32_t *)out; for (size_t i = 0; i < nbytes / 4; i++) o[i] = __builtin_bswap32(s[i]); }
}
/* hash n consecutive 128-byte leaves of native lanes */
void cm_leaves128(const void *src, int lane, size_t n, uint8_t *out) {
    const long blocks = (long)((n + 31) / 32);
#pragma omp parallel for schedule(static) if (n > 256)
    for (long b = 0; b < blocks; b++) {
        uint8_t buf[32 * 128] __attribute__((aligned(64)));
        size_t i = (size_t)b * 32, c = n - i < 32 ? n - i : 32;
        cm_be_lanes((const uint8_t *)src + i * 128, lane, c * 128, buf);
        kk_many(buf, 128, 128, c, out + 32 * i, 0);
    }
}

/* ---- packed big-endian bit fields: element i of a row occupies bits [b*i, b*(i+1)) from the start ---- */
#ifdef __AVX512VBMI__
/* 16 values of b <= 20 bits in 32-bit lanes -> two per 64-bit lane -> big-endian bytes */
static inline __m512i pair_be(__m512i v32, int b) { /* lane k holds v[2k] << b | v[2k+1], left-aligned to 64 bits, byte-reversed */
    __m512i lo = _mm512_and_si512(v32, _mm512_set1_epi64(0xffffffff)), hi = _mm512_srli_epi64(v32, 32);
    __m512i x = _mm512_or_si512(_mm512_sll_epi64(lo, _mm_cvtsi32_si128(b)), hi); /* 2b bits */
    x = _mm512_sll_epi64(x, _mm_cvtsi32_si128(64 - 2 * b));
    return _mm512_shuffle_epi8(x, _mm512_set_epi8(56, 57, 58, 59, 60, 61, 62, 63, 48, 49, 50, 51, 52, 53, 54, 55, 40, 41, 42, 43, 44, 45, 46, 47, 32, 33, 34, 35, 36, 37, 38, 39,
                                                 24, 25, 26, 27, 28, 29, 30, 31, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7));
}
#endif
void cm_pack16(const int16_t *in, long n, int bits, uint8_t *out) { /* n * bits must be a multiple of 8 */
    long i = 0;
#ifdef __AVX512VBMI__
    if (bits == 10 || bits == 12) {
        const __m512i mask = _mm512_set1_epi16((short)((1 << bits) - 1)), mul = _mm512_set1_epi32((1 << 16) | (1 << bits)); /* v0 << bits | v1 */
        const int nb = 4 * bits / 8; /* bytes per 64-bit lane: 5 or 6 */
        static const uint8_t ix[2][64] = {
            {0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 16, 17, 18, 19, 20, 24, 25, 26, 27, 28, 32, 33, 34, 35, 36, 40, 41, 42, 43, 44, 48, 49, 50, 51, 52, 56, 57, 58, 59, 60},
            {0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29, 32, 33, 34, 35, 36, 37, 40, 41, 42, 43, 44, 45, 48, 49, 50, 51, 52, 53, 56, 57, 58, 59, 60, 61}};
        const __m512i perm = _mm512_loadu_si512(ix[bits == 12]);
        const __mmask64 st = ((__mmask64)1 << (8 * nb)) - 1;
        for (; i + 32 <= n; i += 32) {
            __m512i v = _mm512_and_si512(_mm512_loadu_si512(in + i), mask);
            __m512i p = _mm512_madd_epi16(v, mul); /* 2 * bits per 32-bit lane */
            _mm512_mask_storeu_epi8(out, st, _mm512_permutexvar_epi8(perm, pair_be(p, 2 * bits)));
            out += 8 * nb;
        }
    }
#endif
    uint64_t acc = 0; int na = 0;
    for (; i < n; i++) {
        acc = (acc << bits) | ((uint64_t)(uint16_t)in[i] & ((1u << bits) - 1)); na += bits;
        while (na >= 8) { na -= 8; *out++ = (uint8_t)(acc >> na); }
    }
    if (na) *out = (uint8_t)(acc << (8 - na));
}
void cm_pack32(const int32_t *in, long n, int bits, uint8_t *out) {
    uint64_t acc = 0; int na = 0;
    for (long i = 0; i < n; i++) {
        acc = (acc << bits) | ((uint64_t)(uint32_t)in[i] & (((uint64_t)1 << bits) - 1)); na += bits;
        while (na >= 8) { na -= 8; *out++ = (uint8_t)(acc >> na); }
    }
    if (na) *out = (uint8_t)(acc << (8 - na));
}
void cm_unpack16(const uint8_t *in, long n, int bits, int16_t *out) {
    uint64_t acc = 0; int na = 0;
    for (long i = 0; i < n; i++) {
        while (na < bits) { acc = (acc << 8) | *in++; na += 8; }
        na -= bits;
        uint32_t v = (uint32_t)(acc >> na) & ((1u << bits) - 1);
        out[i] = (int16_t)((int32_t)(v ^ (1u << (bits - 1))) - (1 << (bits - 1)));
    }
}
void cm_unpack32(const uint8_t *in, long n, int bits, int32_t *out) {
    uint64_t acc = 0; int na = 0;
    for (long i = 0; i < n; i++) {
        while (na < bits) { acc = (acc << 8) | *in++; na += 8; }
        na -= bits;
        uint64_t v = (acc >> na) & (((uint64_t)1 << bits) - 1);
        out[i] = (int32_t)((int64_t)(v ^ ((uint64_t)1 << (bits - 1))) - ((int64_t)1 << (bits - 1)));
    }
}
/* Packed rows wait in a buffer, 8 at a time, to be hashed. The longest is 8,192 values of 10 bits (the widest row that the loader admits, all heads sharing
 * one key-value head) with a tail of 5 bytes, and kk_rows8 pads a row to whole blocks of 136 bytes. Rows that fit into 1,088 bytes lie that far apart. */
#define ROW_MAX 10368
#define ROW_STEP(bytes) ((size_t)((bytes) < 1088 ? 1088 : ROW_MAX))
/* n rows of `cnt` int16 values, each packed to one leaf of `bytes` bytes (rest zero), optionally followed by a tail of
 * `tail_n` extra 16-bit values packed at the same width (the o leaves carry s_o and the attaining group there). */
void cm_packed_leaves(const int16_t *rows, size_t stride, size_t n, long cnt, int bits, const int16_t *tails, long tail_n, size_t bytes, uint8_t *out) {
    const long blocks = (long)((n + 7) / 8);
    const size_t st = ROW_STEP(bytes);
#pragma omp parallel for schedule(static) if (n * bytes > 65536)
    for (long b = 0; b < blocks; b++) {
        uint8_t buf[8 * ROW_MAX] __attribute__((aligned(64)));
        size_t i = (size_t)b * 8, c = n - i < 8 ? n - i : 8;
        for (size_t j = 0; j < c; j++) {
            size_t body = (size_t)(cnt * bits / 8);
            cm_pack16(rows + (i + j) * stride, cnt, bits, buf + j * st);
            if (tail_n) cm_pack16(tails + (i + j) * (size_t)tail_n, tail_n, bits, buf + j * st + body);
        }
        kk_many(buf, st, bytes, c, out + 32 * i, 0);
    }
}

/* ---- one level of a sparse tree of arity 2^a: sorted node slots and hashes in, parents out. zero = hash of an
 * empty subtree at this level. Returns the number of parents. ---- */
long cm_tree_level(int a, long n, const uint64_t *slot, const uint8_t *h, const uint8_t *zero, uint64_t *pslot, uint8_t *ph) {
    const int ar = 1 << a;
    long np = 0;
    long *first = malloc((size_t)(n + 1) * sizeof(long));
    for (long i = 0; i < n; i++)
        if (!i || (slot[i] >> a) != (slot[i - 1] >> a)) { pslot[np] = slot[i] >> a; first[np++] = i; }
    first[np] = n;
#pragma omp parallel for schedule(static) if (np > 512)
    for (long b = 0; b < (np + 31) / 32; b++) {
        uint8_t buf[32][128];
        long p0 = b * 32, p1 = p0 + 32 < np ? p0 + 32 : np;
        for (long p = p0; p < p1; p++) {
            uint8_t *q = buf[p - p0];
            if (first[p + 1] - first[p] == ar) memcpy(q, h + 32 * first[p], (size_t)ar * 32);
            else {
                for (int j = 0; j < ar; j++) memcpy(q + 32 * j, zero, 32);
                for (long i = first[p]; i < first[p + 1]; i++) memcpy(q + 32 * (slot[i] & (uint64_t)(ar - 1)), h + 32 * i, 32);
            }
        }
        kk_many(buf[0], 128, (size_t)ar * 32, (size_t)(p1 - p0), ph + 32 * p0, 0);
    }
    free(first);
    return np;
}

/* ---- scheme v2: all leaves of a trace, in slot order (per layer K[g][t], V[g][t], O[t][part]; then HF[t][part]).
 * K: hd x 12 bits, V: hd x 10 bits, O part: gd x 10 bits then s_o, g*, 0, 0 at 10 bits, HF part: same form, zero tail. */
void cm_v2_leaves(int L, int KV, int hd, int gd, long n, long TM, const int16_t *K, const int16_t *V, const int16_t *O,
                  const int32_t *SO, const int32_t *GS, const int16_t *HF, uint8_t *out) {
    const size_t bk = (size_t)hd * 12 / 8, bv = (size_t)hd * 10 / 8, body = (size_t)gd * 10 / 8, bo = body + 5, st = ROW_STEP(bo);
    const long per = 3 * KV * n;
#pragma omp parallel for schedule(dynamic, 1)
    for (int job = 0; job < 4 * (L + 1); job++) { /* quarter layers: finer balance between two threads */
        const int l = job / 4, part = job % 4;
        uint8_t buf[8 * ROW_MAX] __attribute__((aligned(64)));
        uint8_t *dst = out + 32 * per * l;
        if (l < L && part < 2) {
            for (int g = 0; g < KV; g++)
                for (long t = 0; t < n; t += 8) {
                    long c = n - t < 8 ? n - t : 8;
                    const int16_t *src = (part ? V : K) + (((long)l * KV + g) * TM + t) * hd;
                    for (long j = 0; j < c; j++) cm_pack16(src + j * hd, hd, part ? 10 : 12, buf + (size_t)j * st);
                    kk_rows8(buf, st, part ? bv : bk, (size_t)c, dst + 32 * ((part * KV + g) * n + t));
                }
            continue;
        }
        long i0, i1, tot = n * KV; /* leaves of O or HF handled by this job */
        const int16_t *row = l < L ? O + (long)l * TM * KV * gd : HF;
        uint8_t *d2 = l < L ? dst + 32 * 2 * KV * n : dst;
        if (l < L) { i0 = part == 2 ? 0 : (tot / 2) & ~7L; i1 = part == 2 ? (tot / 2) & ~7L : tot; }
        else { i0 = (tot * part / 4) & ~7L; i1 = part == 3 ? tot : (tot * (part + 1) / 4) & ~7L; }
        for (long i = i0; i < i1; i += 8) {
            long c = i1 - i < 8 ? i1 - i : 8;
            for (long j = 0; j < c; j++) {
                const long t = (i + j) / KV;
                int16_t tail[4] = {0, 0, 0, 0};
                if (l < L) { tail[0] = (int16_t)SO[l * TM + t]; tail[1] = (int16_t)GS[l * TM + t]; }
                cm_pack16(row + (i + j) * gd, gd, 10, buf + (size_t)j * st);
                cm_pack16(tail, 4, 10, buf + (size_t)j * st + body);
            }
            kk_rows8(buf, st, bo, (size_t)c, d2 + 32 * i);
        }
    }
}

/* ---- wire coding of rows: Rice code per block of 64 values, 4-bit parameter k (15 = raw fixed width).
 * Only the wire is variable-length; the hashed leaves stay fixed-width. The decoder rejects any value that does not fit
 * in `bits` signed bits: such a value would alias to another one when the leaf is packed and hashed. ---- */
typedef struct { uint8_t *p, *e; uint64_t acc; int na; } BW;
static inline void bw_put(BW *w, uint64_t v, int b) {
    w->acc = (w->acc << b) | v; w->na += b;
    while (w->na >= 8) { w->na -= 8; if (w->p < w->e) *w->p = (uint8_t)(w->acc >> w->na); w->p++; }
}
long cm_rice_enc(const int32_t *in, long n, int bits, uint8_t *out, long cap) {
    BW w = {out, out + cap, 0, 0};
    for (long b = 0; b < n; b += 64) {
        long c = n - b < 64 ? n - b : 64, best = c * bits;
        uint32_t z[64];
        int k = 15;
        for (long i = 0; i < c; i++) z[i] = in[b + i] >= 0 ? 2u * (uint32_t)in[b + i] : 2u * (uint32_t)(-(in[b + i] + 1)) + 1u;
        for (int j = 0; j < 15; j++) {
            long s = c * (1 + j);
            for (long i = 0; i < c; i++) s += z[i] >> j;
            if (s < best) { best = s; k = j; }
        }
        bw_put(&w, (uint64_t)k, 4);
        for (long i = 0; i < c; i++) {
            if (k == 15) { bw_put(&w, (uint32_t)in[b + i] & ((1u << bits) - 1), bits); continue; }
            uint32_t q = z[i] >> k;
            while (q >= 24) { bw_put(&w, 0xffffff, 24); q -= 24; }
            bw_put(&w, ((((uint64_t)1 << q) - 1) << 1), (int)q + 1);
            if (k) bw_put(&w, z[i] & ((1u << k) - 1), k);
        }
    }
    if (w.na) bw_put(&w, 0, 8 - w.na);
    return w.p - out;
}
long cm_rice_dec(const uint8_t *in, long avail, long n, int bits, int32_t *out) { /* bytes used, or -1 */
    const int64_t hi = ((int64_t)1 << (bits - 1)) - 1;
    uint64_t acc = 0; int na = 0; long pos = 0;
#define NEED(b) while (na < (b)) { if (pos >= avail + 8) return -1; acc = (acc << 8) | (pos < avail ? in[pos] : 0); pos++; na += 8; }
#define TAKE(b) ((acc >> (na -= (b))) & (((uint64_t)1 << (b)) - 1))
    for (long b = 0; b < n; b += 64) {
        long c = n - b < 64 ? n - b : 64;
        NEED(4);
        int k = (int)TAKE(4);
        for (long i = 0; i < c; i++) {
            int64_t v;
            if (k == 15) {
                NEED(bits);
                uint64_t r = TAKE(bits);
                v = (int64_t)(r ^ ((uint64_t)1 << (bits - 1))) - ((int64_t)1 << (bits - 1));
            } else {
                uint64_t q = 0;
                for (;;) { NEED(1); if (!TAKE(1)) break; if (++q > ((uint64_t)1 << bits)) return -1; }
                uint64_t z = q << k;
                if (k) { NEED(k); z |= TAKE(k); }
                v = z & 1 ? -(int64_t)(z >> 1) - 1 : (int64_t)(z >> 1);
            }
            if (v > hi || v < -hi - 1) return -1;
            out[b + i] = (int32_t)v;
        }
    }
    pos -= na / 8;
    return pos > avail ? -1 : pos;
}

/* Tape helper: running partial sums of W x, one lane per `chunk` columns, rows padded to Cp lanes. */
void tp_dot(const int16_t *W, long rows, long cols, long chunk, long Cp, const int16_t *x, int32_t *out) {
    const long C = cols / chunk;
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++) {
        int32_t acc = 0;
        for (long c = 0; c < Cp; c++) {
            if (c < C) {
                const int16_t *w = W + r * cols + c * chunk, *v = x + c * chunk;
                int32_t s = 0;
                for (long j = 0; j < chunk; j++) s += (int32_t)w[j] * v[j];
                acc += s;
            }
            out[r * Cp + c] = c < C ? acc : 0;
        }
    }
}
