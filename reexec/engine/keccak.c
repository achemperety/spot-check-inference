/* Keccak-256 as the EVM defines it (padding 0x01): scalar, and eight messages at a time with AVX-512. */
#include "keccak.h"
#include <string.h>
#define ROL(a, n) (((a) << (n)) | ((a) >> ((64 - (n)) & 63)))
static const uint64_t RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL, 0x000000000000808bULL,
    0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL, 0x0000000000000088ULL,
    0x0000000080008009ULL, 0x000000008000000aULL, 0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
/* One round from state A to state E, generic over the word type: theta (as D = C ^ rot C), then rho, pi and chi one
 * output row at a time, so that few values are alive at once. */
#define ROW(T, XR, ROT, CHI, E, e, x0, d0, r0, x1, d1, r1, x2, d2, r2, x3, d3, r3, x4, d4, r4)                          \
    do {                                                                                                                \
        T b0 = ROT(XR(x0, d0), r0), b1 = ROT(XR(x1, d1), r1), b2 = ROT(XR(x2, d2), r2), b3 = ROT(XR(x3, d3), r3), b4 = ROT(XR(x4, d4), r4); \
        E[e] = CHI(b0, b1, b2); E[e + 1] = CHI(b1, b2, b3); E[e + 2] = CHI(b2, b3, b4); E[e + 3] = CHI(b3, b4, b0); E[e + 4] = CHI(b4, b0, b1); \
    } while (0)
#define ROUND(T, XOR5, XR, ROT, CHI, IOTA, A, E, rc)                                                                    \
    do {                                                                                                                \
        T C0 = XOR5(A[0], A[5], A[10], A[15], A[20]), C1 = XOR5(A[1], A[6], A[11], A[16], A[21]);                       \
        T C2 = XOR5(A[2], A[7], A[12], A[17], A[22]), C3 = XOR5(A[3], A[8], A[13], A[18], A[23]);                       \
        T C4 = XOR5(A[4], A[9], A[14], A[19], A[24]);                                                                   \
        T D0 = XR(C4, ROT(C1, 1)), D1 = XR(C0, ROT(C2, 1)), D2 = XR(C1, ROT(C3, 1)), D3 = XR(C2, ROT(C4, 1)), D4 = XR(C3, ROT(C0, 1)); \
        ROW(T, XR, ROT, CHI, E, 0, A[0], D0, 0, A[6], D1, 44, A[12], D2, 43, A[18], D3, 21, A[24], D4, 14);             \
        E[0] = IOTA(E[0], rc);                                                                                          \
        ROW(T, XR, ROT, CHI, E, 5, A[3], D3, 28, A[9], D4, 20, A[10], D0, 3, A[16], D1, 45, A[22], D2, 61);             \
        ROW(T, XR, ROT, CHI, E, 10, A[1], D1, 1, A[7], D2, 6, A[13], D3, 25, A[19], D4, 8, A[20], D0, 18);              \
        ROW(T, XR, ROT, CHI, E, 15, A[4], D4, 27, A[5], D0, 36, A[11], D1, 10, A[17], D2, 15, A[23], D3, 56);           \
        ROW(T, XR, ROT, CHI, E, 20, A[2], D2, 62, A[8], D3, 55, A[14], D4, 39, A[15], D0, 41, A[21], D1, 2);            \
    } while (0)
#define S_X5(a, b, c, d, e) ((a) ^ (b) ^ (c) ^ (d) ^ (e))
#define S_XR(a, b) ((a) ^ (b))
#define S_CHI(a, b, c) ((a) ^ (~(b) & (c)))
#define S_IO(a, rc) ((a) ^ (rc))
static void f1600(uint64_t *A) {
    uint64_t E[25];
    for (int r = 0; r < 24; r += 2) {
        ROUND(uint64_t, S_X5, S_XR, ROL, S_CHI, S_IO, A, E, RC[r]);
        ROUND(uint64_t, S_X5, S_XR, ROL, S_CHI, S_IO, E, A, RC[r + 1]);
    }
}
void kk_hash(const uint8_t *in, size_t len, uint8_t *out) {
    uint64_t A[25] = {0};
    uint8_t blk[136];
    while (len >= 136) {
        for (int i = 0; i < 17; i++) { uint64_t w; memcpy(&w, in + 8 * i, 8); A[i] ^= w; }
        f1600(A);
        in += 136; len -= 136;
    }
    memset(blk, 0, 136);
    if (len) memcpy(blk, in, len);
    blk[len] ^= 0x01; blk[135] ^= 0x80;
    for (int i = 0; i < 17; i++) { uint64_t w; memcpy(&w, blk + 8 * i, 8); A[i] ^= w; }
    f1600(A);
    memcpy(out, A, 32);
}
#ifdef __AVX512F__
#include <immintrin.h>
typedef __m512i v8;
#define V_X5(a, b, c, d, e) _mm512_ternarylogic_epi64(_mm512_ternarylogic_epi64(a, b, c, 0x96), d, e, 0x96)
#define V_XR(a, b) _mm512_xor_si512(a, b)
#define V_ROT(a, n) _mm512_rol_epi64(a, n)
#define V_CHI(a, b, c) _mm512_ternarylogic_epi64(a, b, c, 0xD2)
#define V_IO(a, rc) _mm512_xor_si512(a, _mm512_set1_epi64((long long)(rc)))
static void f1600x8(v8 *A) {
    v8 E[25];
    for (int r = 0; r < 24; r += 2) {
        ROUND(v8, V_X5, V_XR, V_ROT, V_CHI, V_IO, A, E, RC[r]);
        ROUND(v8, V_X5, V_XR, V_ROT, V_CHI, V_IO, E, A, RC[r + 1]);
    }
}
static inline void tr8(v8 *r) { /* 8x8 transpose of 64-bit words */
    v8 a0 = _mm512_unpacklo_epi64(r[0], r[1]), a1 = _mm512_unpackhi_epi64(r[0], r[1]), a2 = _mm512_unpacklo_epi64(r[2], r[3]), a3 = _mm512_unpackhi_epi64(r[2], r[3]);
    v8 a4 = _mm512_unpacklo_epi64(r[4], r[5]), a5 = _mm512_unpackhi_epi64(r[4], r[5]), a6 = _mm512_unpacklo_epi64(r[6], r[7]), a7 = _mm512_unpackhi_epi64(r[6], r[7]);
    v8 b0 = _mm512_shuffle_i64x2(a0, a2, 0x88), b1 = _mm512_shuffle_i64x2(a1, a3, 0x88), b2 = _mm512_shuffle_i64x2(a0, a2, 0xdd), b3 = _mm512_shuffle_i64x2(a1, a3, 0xdd);
    v8 b4 = _mm512_shuffle_i64x2(a4, a6, 0x88), b5 = _mm512_shuffle_i64x2(a5, a7, 0x88), b6 = _mm512_shuffle_i64x2(a4, a6, 0xdd), b7 = _mm512_shuffle_i64x2(a5, a7, 0xdd);
    r[0] = _mm512_shuffle_i64x2(b0, b4, 0x88); r[1] = _mm512_shuffle_i64x2(b1, b5, 0x88); r[2] = _mm512_shuffle_i64x2(b2, b6, 0x88); r[3] = _mm512_shuffle_i64x2(b3, b7, 0x88);
    r[4] = _mm512_shuffle_i64x2(b0, b4, 0xdd); r[5] = _mm512_shuffle_i64x2(b1, b5, 0xdd); r[6] = _mm512_shuffle_i64x2(b2, b6, 0xdd); r[7] = _mm512_shuffle_i64x2(b3, b7, 0xdd);
}
static inline void absorb8(v8 *A, const uint8_t *const *p) { /* 136 bytes from each of 8 messages */
    v8 w[8];
    for (int i = 0; i < 8; i++) w[i] = _mm512_loadu_si512(p[i]);
    tr8(w);
    for (int i = 0; i < 8; i++) A[i] = _mm512_xor_si512(A[i], w[i]);
    for (int i = 0; i < 8; i++) w[i] = _mm512_loadu_si512(p[i] + 64);
    tr8(w);
    for (int i = 0; i < 8; i++) A[8 + i] = _mm512_xor_si512(A[8 + i], w[i]);
    uint64_t t[8];
    for (int i = 0; i < 8; i++) memcpy(&t[i], p[i] + 128, 8);
    A[16] = _mm512_xor_si512(A[16], _mm512_loadu_si512(t));
}
static void hash8(const uint8_t *base, size_t stride, size_t len, uint8_t *out) {
    v8 A[25];
    for (int i = 0; i < 25; i++) A[i] = _mm512_setzero_si512();
    const uint8_t *p[8];
    for (int i = 0; i < 8; i++) p[i] = base + (size_t)i * stride;
    while (len >= 136) {
        absorb8(A, p);
        f1600x8(A);
        for (int i = 0; i < 8; i++) p[i] += 136;
        len -= 136;
    }
    uint8_t blk[8][136];
    for (int i = 0; i < 8; i++) {
        memcpy(blk[i], p[i], len);
        memset(blk[i] + len, 0, 136 - len);
        blk[i][len] ^= 0x01; blk[i][135] ^= 0x80;
        p[i] = blk[i];
    }
    absorb8(A, p);
    f1600x8(A);
    v8 w[8] = {A[0], A[1], A[2], A[3], A[0], A[1], A[2], A[3]};
    tr8(w);
    for (int i = 0; i < 8; i++) _mm256_storeu_si256((__m256i *)(out + 32 * i), _mm512_castsi512_si256(w[i]));
}
#endif
void kk_many(const uint8_t *base, size_t stride, size_t len, size_t n, uint8_t *out, int par) {
    const long blocks = (long)((n + 63) / 64);
#pragma omp parallel for schedule(static) if (par && n * (len + 136) > 65536)
    for (long b = 0; b < blocks; b++) {
        size_t i = (size_t)b * 64, e = i + 64 < n ? i + 64 : n;
#ifdef __AVX512F__
        for (; i + 8 <= e; i += 8) hash8(base + i * stride, stride, len, out + 32 * i);
        if (e - i >= 3) { /* pad a partial group with copies */
            uint8_t tmp[8 * 1024], o8[256];
            if (len <= 1024) {
                for (size_t j = 0; j < 8; j++) memcpy(tmp + j * len, base + (i + (j < e - i ? j : 0)) * stride, len);
                hash8(tmp, len, len, o8);
                memcpy(out + 32 * i, o8, 32 * (e - i));
                i = e;
            }
        }
#endif
        for (; i < e; i++) kk_hash(base + i * stride, len, out + 32 * i);
    }
}
void kk_rows8(uint8_t *base, size_t stride, size_t len, size_t n, uint8_t *out) {
    const size_t total = (len / 136 + 1) * 136;
    for (size_t i = 0; i < n; i++) {
        uint8_t *q = base + i * stride;
        memset(q + len, 0, total - len);
        q[len] = 0x01;
        q[total - 1] ^= 0x80;
    }
#ifdef __AVX512F__
    v8 A[25];
    for (int i = 0; i < 25; i++) A[i] = _mm512_setzero_si512();
    const uint8_t *p[8];
    for (size_t i = 0; i < 8; i++) p[i] = base + (i < n ? i : 0) * stride;
    for (size_t b = 0; b < total; b += 136) {
        absorb8(A, p);
        f1600x8(A);
        for (int i = 0; i < 8; i++) p[i] += 136;
    }
    v8 w[8] = {A[0], A[1], A[2], A[3], A[0], A[1], A[2], A[3]};
    tr8(w);
    for (size_t i = 0; i < n; i++) _mm256_storeu_si256((__m256i *)(out + 32 * i), _mm512_castsi512_si256(w[i]));
#else
    for (size_t i = 0; i < n; i++) {
        uint64_t A[25] = {0};
        for (size_t b = 0; b < total; b += 136) {
            for (int k = 0; k < 17; k++) { uint64_t w; memcpy(&w, base + i * stride + b + 8 * k, 8); A[k] ^= w; }
            f1600(A);
        }
        memcpy(out + 32 * i, A, 32);
    }
#endif
}
