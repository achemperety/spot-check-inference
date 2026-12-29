/* Integer LLM engine: bit-exact C implementation of the harness recipe C_pt_rms (see SPEC.md section 2).
 * The same functions serve the provider (batched prefill, one-token decode), the verifier (single units) and the
 * full re-execution. Threads only split rows or tokens, so the thread count cannot change a result. */
#include "ivl.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __AVX512VNNI__
#include <immintrin.h>
#define VNNI 1
#else
#define VNNI 0
#endif
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
/* Calls inside this library must stay inside it. Another library in the same process can hold a copy of these functions under the same names (zk/prover/libspot.so
 * does, and was loaded with RTLD_GLOBAL): an engine loaded after it called that copy instead of its own. "protected": exported, but never replaced. */
#pragma GCC visibility push(protected)
#define INL static inline __attribute__((always_inline))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

const char *ivl_build(void) {
#if VNNI
    return "avx512-vnni " __VERSION__;
#else
    return "scalar " __VERSION__;
#endif
}
void ivl_threads(int n) {
#ifdef _OPENMP
    omp_set_num_threads(n);
#endif
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

/* ---- scalar primitives of the recipe ---- */
INL int64_t rs64(int64_t v, int k) { return k > 0 ? (v + ((int64_t)1 << (k - 1))) >> k : v * ((int64_t)1 << -k); }
INL int64_t sat64(int64_t v, int b) {
    int64_t hi = ((int64_t)1 << (b - 1)) - 1, lo = -hi - 1;
    return v > hi ? hi : v < lo ? lo : v;
}
int ivl_minshift(int64_t vmax, int64_t vmin, int b) {
    int64_t hi = ((int64_t)1 << (b - 1)) - 1;
    int s = 0;
    while (rs64(vmax, s) > hi || rs64(vmin, s) < -hi - 1) s++;
    return s;
}
/* reciprocal square root of S/d as a 9-bit mantissa and exponent: 1/sqrt(S/d) ~ mant * 2^k, mant in [256, 512].
 * Exact integer rule; equals the harness's float64 expression (metric F2). */
void ivl_rsqrt(int64_t S, int64_t d, int32_t *mant, int32_t *k) {
    if (S < 1) S = 1;
    int j = 0; /* 4^j * S <= d < 4^(j+1) * S */
    if (S <= d) while ((S << (2 * (j + 1))) <= d) j++;
    else { j = -1; while (S > (d << (-2 * j))) j--; }
    /* m = round(sqrt(P / S)), P = d * 4^(8-j): largest m with (2m-1)^2 * S <= 4P */
    __int128 P4 = ((__int128)d << (2 * (8 - j))) * 4;
    int64_t lo = 256, hi = 512;
    while (lo < hi) {
        int64_t m = (lo + hi + 1) / 2;
        if ((__int128)((2 * m - 1) * (2 * m - 1)) * S <= P4) lo = m; else hi = m - 1;
    }
    *mant = (int32_t)lo;
    *k = j - 8;
}

/* ---- matrix kernels: Y[n][rows] = X[n][cols] * W[rows][cols]^T, int32 accumulation ---- */
#if VNNI
INL __m128i hsum4(__m512i a, __m512i b, __m512i c, __m512i e) {
    __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
    __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(c, e), _mm512_unpackhi_epi32(c, e));
    __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
    __m256i v = _mm256_add_epi32(_mm512_castsi512_si256(u), _mm512_extracti64x4_epi64(u, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}
/* two-operand form: keeps GCC's register allocator from spilling the accumulators */
#define DP(acc, w, x) __asm__("vpdpwssd %2, %1, %0" : "+v"(acc) : "v"(w), "v"(x))
/* 4 rows of W against N <= 6 rows of X over `cols` columns (multiple of 32), added to Y */
INL void kern4(const int16_t *W, long ldw, const int16_t *X, long ldx, long cols, int N, int32_t *Y, long ldy) {
    __m512i A[6][4];
#pragma GCC unroll 6
    for (int n = 0; n < N; n++)
#pragma GCC unroll 4
        for (int r = 0; r < 4; r++) A[n][r] = _mm512_setzero_si512();
    for (long i = 0; i < cols; i += 32) {
        __m512i w0 = _mm512_loadu_si512(W + i), w1 = _mm512_loadu_si512(W + ldw + i);
        __m512i w2 = _mm512_loadu_si512(W + 2 * ldw + i), w3 = _mm512_loadu_si512(W + 3 * ldw + i);
#pragma GCC unroll 6
        for (int n = 0; n < N; n++) {
            __m512i x = _mm512_loadu_si512(X + n * ldx + i);
            DP(A[n][0], w0, x);
            DP(A[n][1], w1, x);
            DP(A[n][2], w2, x);
            DP(A[n][3], w3, x);
        }
    }
#pragma GCC unroll 6
    for (int n = 0; n < N; n++) {
        __m128i s = hsum4(A[n][0], A[n][1], A[n][2], A[n][3]);
        __m128i *y = (__m128i *)(Y + n * ldy);
        _mm_storeu_si128(y, _mm_add_epi32(_mm_loadu_si128(y), s));
    }
}
static void kern4_1(const int16_t *W, long w, const int16_t *X, long x, long c, int32_t *Y, long y) { kern4(W, w, X, x, c, 1, Y, y); }
static void kern4_2(const int16_t *W, long w, const int16_t *X, long x, long c, int32_t *Y, long y) { kern4(W, w, X, x, c, 2, Y, y); }
static void kern4_3(const int16_t *W, long w, const int16_t *X, long x, long c, int32_t *Y, long y) { kern4(W, w, X, x, c, 3, Y, y); }
static void kern4_4(const int16_t *W, long w, const int16_t *X, long x, long c, int32_t *Y, long y) { kern4(W, w, X, x, c, 4, Y, y); }
static void kern4_5(const int16_t *W, long w, const int16_t *X, long x, long c, int32_t *Y, long y) { kern4(W, w, X, x, c, 5, Y, y); }
static void kern4_6(const int16_t *W, long w, const int16_t *X, long x, long c, int32_t *Y, long y) { kern4(W, w, X, x, c, 6, Y, y); }
typedef void (*kern_t)(const int16_t *, long, const int16_t *, long, long, int32_t *, long);
static const kern_t KERN[7] = {0, kern4_1, kern4_2, kern4_3, kern4_4, kern4_5, kern4_6};
INL int32_t dot_seq(const int16_t *W, const int16_t *x, long cols) { /* one row, one vector, with prefetch */
    __m512i a = _mm512_setzero_si512(), b = a, c = a, e = a;
    for (long i = 0; i < cols; i += 128) {
        a = _mm512_dpwssd_epi32(a, _mm512_loadu_si512(W + i), _mm512_loadu_si512(x + i));
        b = _mm512_dpwssd_epi32(b, _mm512_loadu_si512(W + i + 32), _mm512_loadu_si512(x + i + 32));
        c = _mm512_dpwssd_epi32(c, _mm512_loadu_si512(W + i + 64), _mm512_loadu_si512(x + i + 64));
        e = _mm512_dpwssd_epi32(e, _mm512_loadu_si512(W + i + 96), _mm512_loadu_si512(x + i + 96));
        _mm_prefetch((const char *)(W + i + 2048), _MM_HINT_T0);
        _mm_prefetch((const char *)(W + i + 2048 + 32), _MM_HINT_T0);
        _mm_prefetch((const char *)(W + i + 2048 + 64), _MM_HINT_T0);
        _mm_prefetch((const char *)(W + i + 2048 + 96), _MM_HINT_T0);
    }
    return _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_add_epi32(a, b), _mm512_add_epi32(c, e)));
}
#endif

INL int32_t dot_plain(const int16_t *a, const int16_t *b, long n) {
    int32_t s = 0;
    for (long i = 0; i < n; i++) s += (int32_t)a[i] * b[i];
    return s;
}

/* a block of rows [r0, r1) */
static void gemm_rows(const int16_t *W, long cols, const int16_t *X, long n, int32_t *Y, long ldy, long r0, long r1) {
#if VNNI
    if (n == 1 && cols % 128 == 0) {
        for (long r = r0; r < r1; r++) Y[r] = dot_seq(W + r * cols, X, cols);
        return;
    }
    const long CB = 2048, RB = 4, NB = 6;
    if (cols % 32 == 0 && (r1 - r0) % RB == 0) {
        for (long t = 0; t < n; t++) memset(Y + t * ldy + r0, 0, (size_t)(r1 - r0) * 4);
        for (long r = r0; r < r1; r += RB)
            for (long c = 0; c < cols; c += CB) {
                long cc = MIN(CB, cols - c);
                for (long t = 0; t < n; t += NB) {
                    int nn = (int)MIN(NB, n - t);
                    KERN[nn](W + r * cols + c, cols, X + t * cols + c, cols, cc, Y + t * ldy + r, ldy);
                }
            }
        return;
    }
#endif
    for (long r = r0; r < r1; r++)
        for (long t = 0; t < n; t++) Y[t * ldy + r] = dot_plain(W + r * cols, X + t * cols, cols);
}

/* ---- alternative weight layouts (DEVIATIONS.md, entry 5): same products, same accumulators ----
 * p10: rows of 10-bit fields, 32 weights in 40 bytes: 37% less memory traffic when few rows are multiplied.
 * dig: two int8 digit planes, w = 32 w1 + w0, tiled for AMX: 16 rows x 64 columns per plane and tile. */
#if defined(__AMX_INT8__) && defined(__AVX512VBMI__) && VNNI
#define ALT 1
#else
#define ALT 0
#endif
typedef struct { const int16_t *w; long rows, cols; uint8_t *p10; int8_t *dig; size_t np, nd; } Alt;
static Alt alts[2048];
static int nalt, alt_on = 3; /* bit 0: packed, bit 1: digits */
void ivl_alt_use(int mask) { alt_on = mask; }
#if ALT
static void *big(size_t n) {
    void *p = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}
/* Karatsuba digits of 32 int16 values in [-512, 511]: hi in [-16, 16], lo in [-16, 15] */
INL void digits(__m512i x, __m256i *hi, __m256i *lo) {
    __m512i h = _mm512_srai_epi16(_mm512_add_epi16(x, _mm512_set1_epi16(16)), 5);
    *hi = _mm512_cvtepi16_epi8(h);
    *lo = _mm512_cvtepi16_epi8(_mm512_sub_epi16(x, _mm512_slli_epi16(h, 5)));
}
#endif
/* what: 1 packed, 2 digits. Returns 0 if the CPU, the build or the shape does not support it. One caller at a time (ivl.engine holds a lock). */
int ivl_alt_add(const int16_t *w, long rows, long cols, int what) {
#if ALT
    for (int i = 0; i < nalt; i++)
        if (alts[i].w == w) return what & ((alts[i].p10 ? 1 : 0) | (alts[i].dig ? 2 : 0)); /* it has its copies */
    int at = 0;
    while (at < nalt && alts[at].w) at++; /* a place that ivl_alt_drop has left, or the next one */
    if (cols % 128 || rows % 16 || at == 2048) return 0;
    if ((what & 2) && syscall(SYS_arch_prctl, 0x1023, 18)) what &= ~2; /* ask the kernel for tile state */
    Alt a = {0, rows, cols, 0, 0, 0, 0};
    if (what & 1) {
        const long rb = cols / 32 * 40;
        a.np = (size_t)(rows * rb + 64);
        a.p10 = big(a.np);
#pragma omp parallel for schedule(static)
        for (long r = 0; r < rows; r++)
            for (long c = 0; c < cols; c += 4) {
                uint64_t v = 0;
                for (int j = 0; j < 4; j++) v |= (uint64_t)((uint16_t)w[r * cols + c + j] & 1023) << (10 * j);
                memcpy(a.p10 + r * rb + c / 4 * 5, &v, 5);
            }
    }
    if (what & 2) {
        a.nd = (size_t)(rows * cols * 2);
        a.dig = big(a.nd);
#pragma omp parallel for schedule(static)
        for (long b = 0; b < rows / 16; b++)
            for (long k = 0; k < cols / 64; k++) {
                int8_t *d = a.dig + (b * (cols / 64) + k) * 2048;
                for (int r = 0; r < 16; r++)
                    for (int j = 0; j < 64; j++) {
                        int v = w[(b * 16 + r) * cols + k * 64 + j], h = (v + 16) >> 5;
                        d[(j / 4) * 64 + r * 4 + j % 4] = (int8_t)h;
                        d[1024 + (j / 4) * 64 + r * 4 + j % 4] = (int8_t)(v - 32 * h);
                    }
            }
    }
    alts[at] = a;
    __atomic_store_n(&alts[at].w, w, __ATOMIC_RELEASE); /* last: from here on it can be found */
    if (at == nalt) __atomic_store_n(&nalt, nalt + 1, __ATOMIC_RELEASE);
    return what;
#else
    return 0;
#endif
}
/* The matrix at w is about to be freed. Its copies are found by address, so they must go with it: another matrix may come to lie there. */
void ivl_alt_drop(const int16_t *w) {
#if ALT
    for (int i = 0; i < nalt; i++)
        if (w && alts[i].w == w) {
            Alt a = alts[i];
            __atomic_store_n(&alts[i].w, 0, __ATOMIC_RELEASE); /* other entries stay where they are: somebody may be looking for them now */
            if (a.p10) munmap(a.p10, a.np);
            if (a.dig) munmap(a.dig, a.nd);
        }
#endif
}
int ivl_alt_live(void) {
    int n = 0;
    for (int i = 0; i < nalt; i++) n += alts[i].w != 0;
    return n;
}
void ivl_alt_clear(void) {
#if ALT
    for (int i = 0; i < nalt; i++) ivl_alt_drop(alts[i].w);
#endif
    nalt = 0;
}
#if ALT
static const Alt *find_alt(const int16_t *W, long cols) {
    for (int i = 0; i < nalt; i++)
        if (alts[i].w && W >= alts[i].w && W < alts[i].w + alts[i].rows * alts[i].cols && alts[i].cols == cols) return &alts[i];
    return 0;
}
INL __m512i unpack10(const uint8_t *p) {
    const __m512i perm = _mm512_set_epi8(0, 0, 0, 39, 38, 37, 36, 35, 0, 0, 0, 34, 33, 32, 31, 30, 0, 0, 0, 29, 28, 27, 26, 25, 0, 0, 0, 24, 23, 22, 21, 20,
                                         0, 0, 0, 19, 18, 17, 16, 15, 0, 0, 0, 14, 13, 12, 11, 10, 0, 0, 0, 9, 8, 7, 6, 5, 0, 0, 0, 4, 3, 2, 1, 0);
    const __m512i ms = _mm512_set1_epi64(0x261e1c14120a0800LL);
    __m512i v = _mm512_multishift_epi64_epi8(ms, _mm512_permutexvar_epi8(perm, _mm512_loadu_si512(p)));
    return _mm512_srai_epi16(_mm512_slli_epi16(v, 6), 6);
}
INL void pack_row(const uint8_t *p, const int16_t *X, long cols, int n, int32_t *Y, long ldy) { /* one row, n <= 4 vectors */
    __m512i A[4][2];
#pragma GCC unroll 4
    for (int t = 0; t < n; t++) A[t][0] = A[t][1] = _mm512_setzero_si512();
    for (long c = 0; c < cols; c += 64, p += 80) {
        __m512i w0 = unpack10(p), w1 = unpack10(p + 40);
#pragma GCC unroll 4
        for (int t = 0; t < n; t++) {
            __m512i x0 = _mm512_loadu_si512(X + t * cols + c), x1 = _mm512_loadu_si512(X + t * cols + c + 32);
            DP(A[t][0], w0, x0);
            DP(A[t][1], w1, x1);
        }
        _mm_prefetch((const char *)p + 2560, _MM_HINT_T0);
        _mm_prefetch((const char *)p + 2560 + 64, _MM_HINT_T0);
    }
#pragma GCC unroll 4
    for (int t = 0; t < n; t++) Y[t * ldy] = _mm512_reduce_add_epi32(_mm512_add_epi32(A[t][0], A[t][1]));
}
static void gemm_p10(const Alt *a, long off, long rows, const int16_t *X, long n, int32_t *Y, long ldy) {
    const long cols = a->cols, rb = cols / 32 * 40;
#pragma omp parallel for schedule(static)
    for (long r = 0; r < rows; r++) {
        const uint8_t *p = a->p10 + (off + r) * rb;
        if (n == 1) pack_row(p, X, cols, 1, Y + r, ldy);
        else if (n == 2) pack_row(p, X, cols, 2, Y + r, ldy);
        else if (n == 3) pack_row(p, X, cols, 3, Y + r, ldy);
        else pack_row(p, X, cols, 4, Y + r, ldy);
    }
}
typedef struct { uint8_t pal, start, r[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed, aligned(64))) TileCfg;
/* rows in blocks of 16, tokens in blocks of 16 (padded with zero rows), three digit products accumulated in tiles */
static void gemm_amx1(const Alt *a, long off, long rows, const int16_t *X, long n, int32_t *Y, long ldy) {
    const long cols = a->cols, K = cols / 64, TB = (n + 15) / 16;
    int8_t *xd = aligned_alloc(64, (size_t)(TB * K * 3072)); /* [token block][k][hi, lo, sum][16][64] */
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (long tb = 0; tb < TB; tb++)
            for (long k = 0; k < K; k++) {
                int8_t *d = xd + (tb * K + k) * 3072;
                for (long i = 0; i < 16; i++) {
                    __m512i h, l;
                    if (tb * 16 + i < n) {
                        const int16_t *x = X + (tb * 16 + i) * cols + k * 64;
                        __m256i h0, h1, l0, l1;
                        digits(_mm512_loadu_si512(x), &h0, &l0);
                        digits(_mm512_loadu_si512(x + 32), &h1, &l1);
                        h = _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
                        l = _mm512_inserti64x4(_mm512_castsi256_si512(l0), l1, 1);
                    } else h = l = _mm512_setzero_si512();
                    _mm512_store_si512(d + i * 64, h);
                    _mm512_store_si512(d + 1024 + i * 64, l);
                    _mm512_store_si512(d + 2048 + i * 64, _mm512_add_epi8(h, l));
                }
            }
        TileCfg cfg = {0};
        cfg.pal = 1;
        for (int i = 0; i < 8; i++) { cfg.colsb[i] = 64; cfg.rows[i] = 16; }
        _tile_loadconfig(&cfg);
        int8_t bs[8 * 1024] __attribute__((aligned(64)));
        const long KB = 8; /* column block: its three planes of W stay in L1 while all tokens pass */
        int32_t *acc = aligned_alloc(64, (size_t)(TB * 3 * 1024));
#pragma omp for schedule(static)
        for (long b = 0; b < rows / 16; b++) {
            const int8_t *W = a->dig + ((off / 16 + b) * K) * 2048;
            for (long k0 = 0; k0 < K; k0 += KB) {
                const long k1 = MIN(K, k0 + KB);
                for (long k = k0; k < k1; k++)
                    for (int i = 0; i < 16; i++)
                        _mm512_store_si512(bs + (k - k0) * 1024 + i * 64, _mm512_add_epi8(_mm512_load_si512(W + k * 2048 + i * 64), _mm512_load_si512(W + k * 2048 + 1024 + i * 64)));
                for (long tb = 0; tb < TB; tb += 2) {
                    const int two = tb + 1 < TB;
                    int32_t *c0 = acc + tb * 768, *c1 = c0 + 768;
                    if (!k0) { _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3); _tile_zero(4); _tile_zero(5); }
                    else {
                        _tile_loadd(0, c0, 64); _tile_loadd(1, c0 + 256, 64); _tile_loadd(2, c0 + 512, 64);
                        if (two) { _tile_loadd(3, c1, 64); _tile_loadd(4, c1 + 256, 64); _tile_loadd(5, c1 + 512, 64); }
                    }
                    for (long k = k0; k < k1; k++) {
                        const int8_t *x0 = xd + (tb * K + k) * 3072, *x1 = x0 + K * 3072, *w = W + k * 2048;
                        _tile_loadd(7, w, 64); _tile_loadd(6, x0, 64); _tile_dpbssd(0, 6, 7);
                        if (two) { _tile_loadd(6, x1, 64); _tile_dpbssd(3, 6, 7); }
                        _tile_loadd(7, w + 1024, 64); _tile_loadd(6, x0 + 1024, 64); _tile_dpbssd(1, 6, 7);
                        if (two) { _tile_loadd(6, x1 + 1024, 64); _tile_dpbssd(4, 6, 7); }
                        _tile_loadd(7, bs + (k - k0) * 1024, 64); _tile_loadd(6, x0 + 2048, 64); _tile_dpbssd(2, 6, 7);
                        if (two) { _tile_loadd(6, x1 + 2048, 64); _tile_dpbssd(5, 6, 7); }
                    }
                    _tile_stored(0, c0, 64); _tile_stored(1, c0 + 256, 64); _tile_stored(2, c0 + 512, 64);
                    if (two) { _tile_stored(3, c1, 64); _tile_stored(4, c1 + 256, 64); _tile_stored(5, c1 + 512, 64); }
                }
            }
            for (long t = 0; t < n; t++) { /* 1024 P1 + 32 (Ps - P1 - P0) + P0 */
                const int32_t *c = acc + (t / 16) * 768 + (t % 16) * 16;
                __m512i p1 = _mm512_load_si512(c), p0 = _mm512_load_si512(c + 256), ps = _mm512_load_si512(c + 512);
                __m512i m1 = _mm512_sub_epi32(_mm512_sub_epi32(ps, p1), p0);
                __m512i y = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(p1, 10), _mm512_slli_epi32(m1, 5)), p0);
                _mm512_storeu_si512(Y + t * ldy + b * 16, y);
            }
        }
        _tile_release();
        free(acc);
    }
    free(xd);
}
static long amx_l2 = 1600000; /* bytes of token digit planes per pass: must stay in L2 while the weights stream by */
void ivl_amx_l2(long b) { amx_l2 = b; }
static void gemm_amx(const Alt *a, long off, long rows, const int16_t *X, long n, int32_t *Y, long ldy) {
    long c = MAX(32, amx_l2 / (3 * a->cols) / 32 * 32);
    long parts = (n + c - 1) / c;
    c = ((n + parts - 1) / parts + 15) / 16 * 16; /* equal parts, whole tiles */
    for (long t = 0; t < n; t += c) gemm_amx1(a, off, rows, X + t * a->cols, MIN(c, n - t), Y + t * ldy, ldy);
}
#endif
void ivl_gemm(const int16_t *W, long rows, long cols, const int16_t *X, long n, int32_t *Y, long ldy) {
#if ALT
    if (nalt && alt_on && rows % 16 == 0 && (n <= 4 || n >= 8)) {
        const Alt *a = find_alt(W, cols);
        if (a) {
            const long off = (W - a->w) / cols;
            if (n <= 4 && a->p10 && (alt_on & 1)) { gemm_p10(a, off, rows, X, n, Y, ldy); return; }
            if (n >= 8 && a->dig && (alt_on & 2) && off % 16 == 0) { gemm_amx(a, off, rows, X, n, Y, ldy); return; }
        }
    }
#endif
    const long B = 64;
#pragma omp parallel for schedule(static)
    for (long b = 0; b < (rows + B - 1) / B; b++) gemm_rows(W, cols, X, n, Y, ldy, b * B, MIN(rows, (b + 1) * B));
}

/* ---- row functions ---- */
INL void requant(const int32_t *acc, const int32_t *c, int e, int bits, long n, int16_t *out) {
    for (long r = 0; r < n; r++) out[r] = (int16_t)sat64(rs64(acc[r], c[r] - e), bits);
}
INL void minmax32(const int32_t *x, long n, int32_t *mx, int32_t *mn) {
    int32_t a = x[0], b = x[0];
    for (long i = 1; i < n; i++) { a = MAX(a, x[i]); b = MIN(b, x[i]); }
    *mx = a; *mn = b;
}
/* RMS normalisation with a per-token shift; returns the exponent of h */
int ivl_norm(const Model *m, const int32_t *x, int16_t *h) {
    const long d = m->d;
    int32_t mx, mn, mant, k;
    minmax32(x, d, &mx, &mn);
    int sh = ivl_minshift(mx, mn, 10);
    int32_t half = sh ? 1 << (sh - 1) : 0;
    int64_t S = 0;
    for (long i = 0; i < d; i++) { int32_t v = (x[i] + half) >> sh; S += v * v; }
    ivl_rsqrt(S, d, &mant, &k);
    int s = ivl_minshift((int64_t)mx * mant, (int64_t)mn * mant, m->act);
    int32_t hs = s ? 1 << (s - 1) : 0;
    for (long i = 0; i < d; i++) h[i] = (int16_t)((x[i] * mant + hs) >> s); /* |x*mant| < 2^29 */
    return k - sh + s;
}
static void fwht(int32_t *a, int n) {
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += 2 * len)
            for (int j = i; j < i + len; j++) { int32_t u = a[j], v = a[j + len]; a[j] = u + v; a[j + len] = u - v; }
}

/* q, k, v of n tokens from normalised rows. what: 1 = q, 2 = k and v. Rows of head groups g0..g1-1 only. */
void ivl_qkv(const Model *m, int l, long n, const int16_t *h, const int32_t *eh, const int32_t *tpos, int what, int g0,
             int g1, int16_t *rq, int16_t *rk, int16_t *v, long stride_kv) {
    const Layer *q = &m->lay[l];
    const long d = m->d, hd = m->hd, gh = m->H / m->KV;
    const struct { const int16_t *W; const int32_t *c; int sh, heads, on; } P[3] = {
        {q->wq, q->c_q, q->sh_rq, (int)gh, what & 1}, {q->wk, q->c_k, q->sh_rk, 1, what & 2}, {q->wv, q->c_v, 0, 1, what & 2}};
    for (int p = 0; p < 3; p++) {
        if (!P[p].on) continue;
        const long rows = (g1 - g0) * P[p].heads * hd, off = g0 * P[p].heads * hd;
        int32_t *acc = aligned_alloc(64, (size_t)((n * rows * 4 + 63) & ~63L));
        ivl_gemm(P[p].W + off * d, rows, d, h, n, acc, rows);
#pragma omp parallel for schedule(static) if (n > 8)
        for (long t = 0; t < n; t++) {
            const int16_t *cs = m->cos_ + tpos[t] * hd, *sn = m->sin_ + tpos[t] * hd;
            const long h2 = hd / 2;
            int16_t y[64], o[64];
            for (long b = 0; b < rows / hd; b++) {
                requant(acc + t * rows + b * hd, P[p].c + off + b * hd, eh[t], m->act, hd, y);
                if (p < 2) {
                    for (long i = 0; i < h2; i++) {
                        int32_t a0 = y[i] * cs[i] - y[i + h2] * sn[i], a1 = y[i + h2] * cs[i + h2] + y[i] * sn[i + h2];
                        o[i] = (int16_t)sat64(rs64(a0, P[p].sh), m->qk);
                        o[i + h2] = (int16_t)sat64(rs64(a1, P[p].sh), m->qk);
                    }
                } else memcpy(o, y, sizeof y);
                if (p == 0) memcpy(rq + t * rows + b * hd, o, (size_t)hd * 2);
                else memcpy((p == 1 ? rk : v) + (g0 + b) * stride_kv + t * hd, o, (size_t)hd * 2); /* [g][t][hd] */
            }
        }
        free(acc);
    }
}

/* softmax of one query head over keys 0..S-1: p[s] in [0, 2^prob]; idx = positions with p > 0; returns their number */
INL long att_soft(const Model *m, const Layer *q, const int32_t *A, long S, int16_t *p, int32_t *idx) {
    const int lim = (1 << m->idxb) - 1, sh = q->sh_idx;
    const int32_t one2 = 2 << m->prob;
    int32_t mx = A[0];
    int64_t tot = 0;
    for (long s = 1; s < S; s++) mx = MAX(mx, A[s]);
    for (long s = 0; s < S; s++) {
        int64_t i = rs64((int64_t)A[s] - mx, sh);
        i = i < -lim ? -lim : i > 0 ? 0 : i;
        p[s] = m->exp_tab[i + lim];
        tot += p[s];
    }
    long c = 0;
    for (long s = 0; s < S; s++) {
        int64_t num = (int64_t)p[s] * one2 + tot;
        if (num < 2 * tot) { p[s] = 0; continue; }
        p[s] = (int16_t)((uint32_t)num / (uint32_t)(2 * tot));
        idx[c++] = (int32_t)s;
    }
    return c;
}
/* the unshifted mix of one head: sum of p[s] * V[s] over the c positions in idx */
INL void att_mix(const Model *m, const int16_t *p, const int32_t *idx, long c, const int16_t *V, int32_t *av) {
    const long hd = m->hd;
#if VNNI
    __m512i a0 = _mm512_setzero_si512(), a1 = a0, b0 = a0, b1 = a0;
    static const int16_t zero[64] __attribute__((aligned(64)));
    for (long i = 0; i < c; i += 2) {
        const int16_t *v0 = V + (long)idx[i] * hd, *v1 = i + 1 < c ? V + (long)idx[i + 1] * hd : zero;
        __m512i pp = _mm512_set1_epi32((int)((uint16_t)p[idx[i]] | (i + 1 < c ? (uint32_t)(uint16_t)p[idx[i + 1]] << 16 : 0)));
        __m512i x0 = _mm512_loadu_si512(v0), x1 = _mm512_loadu_si512(v1), y0 = _mm512_loadu_si512(v0 + 32), y1 = _mm512_loadu_si512(v1 + 32);
        a0 = _mm512_dpwssd_epi32(a0, _mm512_unpacklo_epi16(x0, x1), pp);
        a1 = _mm512_dpwssd_epi32(a1, _mm512_unpackhi_epi16(x0, x1), pp);
        b0 = _mm512_dpwssd_epi32(b0, _mm512_unpacklo_epi16(y0, y1), pp);
        b1 = _mm512_dpwssd_epi32(b1, _mm512_unpackhi_epi16(y0, y1), pp);
    }
    const __m512i lo = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), hi = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    __m512i u[2][2] = {{a0, a1}, {b0, b1}};
    for (int k = 0; k < 2; k++) { /* undo the in-lane interleave */
        _mm512_storeu_si512(av + 32 * k, _mm512_permutex2var_epi64(u[k][0], lo, u[k][1]));
        _mm512_storeu_si512(av + 32 * k + 16, _mm512_permutex2var_epi64(u[k][0], hi, u[k][1]));
    }
#else
    for (long e = 0; e < hd; e++) av[e] = 0;
    for (long i = 0; i < c; i++)
        for (long e = 0; e < hd; e++) av[e] += (int32_t)p[idx[i]] * V[(long)idx[i] * hd + e];
#endif
}

/* Unshifted attention mix of head group g for one query token at position t: rq [heads*hd], K,V [..][hd] keys 0..t.
 * av [heads*hd]; P optional [heads][t+1]. */
void ivl_attn_group(const Model *m, int l, long t, const int16_t *rq, const int16_t *K, const int16_t *V, int32_t *av, int16_t *P) {
    const long hd = m->hd, gh = m->H / m->KV, S = t + 1, ld = S + 4;
    int32_t *Y = malloc((size_t)(gh * ld) * 4), *idx = malloc((size_t)S * 4);
    int16_t *p = P ? P : malloc((size_t)S * 2);
#if VNNI
    long S4 = S & ~3L;
    memset(Y, 0, (size_t)(gh * ld) * 4);
    for (long s = 0; s < S4; s += 4)
        for (long h = 0; h < gh; h += 4) KERN[MIN(4, gh - h)](K + s * hd, hd, rq + h * hd, hd, hd, Y + h * ld + s, ld);
    for (long s = S4; s < S; s++)
        for (long h = 0; h < gh; h++) Y[h * ld + s] = dot_plain(K + s * hd, rq + h * hd, hd);
#else
    for (long h = 0; h < gh; h++)
        for (long s = 0; s < S; s++) Y[h * ld + s] = dot_plain(K + s * hd, rq + h * hd, hd);
#endif
    for (long h = 0; h < gh; h++) {
        int16_t *ph = P ? P + h * S : p;
        long c = att_soft(m, &m->lay[l], Y + h * ld, S, ph, idx);
        if (V && av) att_mix(m, ph, idx, c, V, av + h * hd);
    }
    free(Y); free(idx);
    if (!P) free(p);
}
/* unshifted mixes of n query tokens, all groups: rq [n][od], av [n][od]; K, V as in State for one layer */
void ivl_attn_rows(const Model *m, int l, long n, const int32_t *tpos, const int16_t *rq, const int16_t *K, const int16_t *V, long TM, int32_t *av) {
    const long hd = m->hd, KV = m->KV, gd = m->H / KV * hd;
#pragma omp parallel for schedule(dynamic, 1)
    for (long i = 0; i < n; i++)
        for (long g = 0; g < KV; g++)
            ivl_attn_group(m, l, tpos[i], rq + (i * KV + g) * gd, K + g * TM * hd, V + g * TM * hd, av + (i * KV + g) * gd, 0);
}
/* mix from given probabilities P [heads][t+1] (the verifier reads V only where some p > 0) */
void ivl_attn_mix(const Model *m, long t, const int16_t *P, const int16_t *V, int32_t *av) {
    const long hd = m->hd, gh = m->H / m->KV, S = t + 1;
    int32_t *idx = malloc((size_t)S * 4);
    for (long h = 0; h < gh; h++) {
        long c = 0;
        for (long s = 0; s < S; s++) if (P[h * S + s]) idx[c++] = (int32_t)s;
        att_mix(m, P + h * S, idx, c, V, av + h * hd);
    }
    free(idx);
}

/* requantise a full mix row; returns s_o; ext = max, min per group; *gs = lowest group that needs s_o */
#define KV_MAX 128 /* the loader (py/ivl/engine.py) admits rows of at most 8,192 values in heads of 64, so at most 128 key-value heads */
int ivl_o_row(const Model *m, const int32_t *av, int16_t *o, int32_t *ext, int32_t *gs) {
    const long d = m->H * m->hd, gd = d / m->KV;
    int32_t mx = INT32_MIN, mn = INT32_MAX, e[2 * KV_MAX];
    for (long g = 0; g < m->KV; g++) {
        minmax32(av + g * gd, gd, &e[2 * g], &e[2 * g + 1]);
        mx = MAX(mx, e[2 * g]); mn = MIN(mn, e[2 * g + 1]);
    }
    int s = ivl_minshift(mx, mn, m->act);
    if (ext) memcpy(ext, e, (size_t)m->KV * 8);
    if (gs) {
        int g = 0;
        if (s) while (ivl_minshift(e[2 * g], e[2 * g + 1], m->act) < s) g++;
        *gs = g;
    }
    int32_t hs = s ? 1 << (s - 1) : 0;
    for (long i = 0; i < d; i++) o[i] = (int16_t)((av[i] + hs) >> s);
    return s;
}

/* token-local part after attention: x' = x + Wo o, then the MLP. x [n][d] in, xo [n][d] out (may alias) */
void ivl_pm(const Model *m, int l, long n, const int32_t *x, const int16_t *o, const int32_t *so, int32_t *xo) {
    const Layer *q = &m->lay[l];
    const long d = m->d, f = m->f, od = m->H * m->hd;
    int32_t *acc = aligned_alloc(64, (size_t)((n * MAX(d, f) * 4 + 63) & ~63L)), *acu = aligned_alloc(64, (size_t)((n * f * 4 + 63) & ~63L));
    int16_t *h = aligned_alloc(64, (size_t)((n * d * 2 + 63) & ~63L)), *pq = aligned_alloc(64, (size_t)((n * f * 2 + 63) & ~63L));
    int32_t *x1 = aligned_alloc(64, (size_t)((n * d * 4 + 63) & ~63L)), *eh = malloc((size_t)n * 4), *sp = malloc((size_t)n * 4);
    ivl_gemm(q->wo, d, od, o, n, acc, d);
#pragma omp parallel for schedule(static) if (n > 4)
    for (long t = 0; t < n; t++) {
        for (long r = 0; r < d; r++)
            x1[t * d + r] = (int32_t)sat64(rs64(x[t * d + r], q->sh_a1) + rs64(acc[t * d + r], q->c_o[r] - so[t]), m->resid);
        eh[t] = ivl_norm(m, x1 + t * d, h + t * d);
    }
    ivl_gemm(q->wg, f, d, h, n, acc, f);
    ivl_gemm(q->wu, f, d, h, n, acu, f);
#pragma omp parallel for schedule(static) if (n > 4)
    for (long t = 0; t < n; t++) {
        int16_t g[8192], u[8192];
        int32_t pr[8192] __attribute__((aligned(64)));
        requant(acc + t * f, q->c_g, eh[t], m->act, f, g);
        requant(acu + t * f, q->c_u, eh[t], m->act, f, u);
        const int16_t *tab = q->silu + (1 << (m->act - 1));
        for (long r = 0; r < f; r++) pr[r] = (int32_t)tab[g[r]] * u[r];
        for (long b = 0; b < f; b += m->hb) fwht(pr + b, m->hb);
        int32_t mx, mn;
        minmax32(pr, f, &mx, &mn);
        int s = sp[t] = ivl_minshift(mx, mn, m->act);
        int32_t hs = s ? 1 << (s - 1) : 0;
        for (long r = 0; r < f; r++) pq[t * f + r] = (int16_t)((pr[r] + hs) >> s);
    }
    ivl_gemm(q->wd, d, f, pq, n, acc, d);
#pragma omp parallel for schedule(static) if (n > 4)
    for (long t = 0; t < n; t++)
        for (long r = 0; r < d; r++)
            xo[t * d + r] = (int32_t)sat64(rs64(x1[t * d + r], q->sh_a2) + rs64(acc[t * d + r], q->c_d[r] - sp[t]), m->resid);
    free(acc); free(acu); free(h); free(pq); free(x1); free(eh); free(sp);
}

/* logits of n normalised rows; argmax = first maximum of the aligned logits */
void ivl_lm(const Model *m, long n, const int16_t *hf, int32_t *arg, int64_t *logits) {
    const long V = m->V;
    int32_t *acc = aligned_alloc(64, (size_t)((n * V * 4 + 63) & ~63L));
    ivl_gemm(m->lm, V, m->d, hf, n, acc, V);
#pragma omp parallel for schedule(static) if (n > 1)
    for (long t = 0; t < n; t++) {
        const int32_t *a = acc + t * V;
        int64_t best = INT64_MIN;
        for (long v = 0; v < V; v++) { int64_t x = (int64_t)a[v] * ((int64_t)1 << m->c_lm[v]); best = MAX(best, x); }
        long i = 0;
        while ((int64_t)a[i] * ((int64_t)1 << m->c_lm[i]) != best) i++;
        if (arg) arg[t] = (int32_t)i;
        if (logits) for (long v = 0; v < V; v++) logits[t * V + v] = (int64_t)a[v] * ((int64_t)1 << m->c_lm[v]);
    }
    free(acc);
}

/* A token number comes from outside and is used as a row of the embedding */
static int tokens_ok(const Model *m, long n, const int32_t *tok) {
    for (long t = 0; t < n; t++) if (tok[t] < 0 || tok[t] >= m->V) return 0;
    return 1;
}
/* 0; -1 if a token is outside 0 .. V - 1: then the embedding was not read */
int ivl_embed(const Model *m, long n, const int32_t *tok, int32_t *x) {
    if (!tokens_ok(m, n, tok)) return -1;
    for (long t = 0; t < n; t++) memcpy(x + t * m->d, m->E + (long)tok[t] * m->d, (size_t)m->d * 4);
    return 0;
}
void ivl_norm_rows(const Model *m, long n, const int32_t *x, int16_t *h, int32_t *eh) {
#pragma omp parallel for schedule(static) if (n > 4)
    for (long t = 0; t < n; t++) eh[t] = ivl_norm(m, x + t * m->d, h + t * m->d);
}

/* Append n tokens to the state. hook(l, ctx), if given, runs after layer l with the tensors of that layer in place
 * (the provider hashes there, while the rows are still in cache). Returns seconds spent in the hook. Refused before the model
 * is read: -1 if the tokens do not fit into the state or the context, -2 if there is none or one is outside 0 .. V - 1. */
double ivl_forward(const Model *m, State *S, const int32_t *tok, long n, int flags, void (*hook)(void *, int, long, long), void *ctx) {
    const long d = m->d, hd = m->hd, KV = m->KV, gh = m->H / KV, od = m->H * hd, T0 = S->pos, TM = S->Tmax;
    double th = 0;
    if (n > TM - T0 || n > m->N - T0) return -1;
    if (n < 1 || !tokens_ok(m, n, tok)) return -2;
    int32_t *x = aligned_alloc(64, (size_t)(n * d * 4)), *eh = malloc((size_t)n * 4), *tpos = malloc((size_t)n * 4), *sol = malloc((size_t)n * 4);
    int16_t *h = aligned_alloc(64, (size_t)(n * d * 2)), *rq = aligned_alloc(64, (size_t)(n * od * 2));
    int16_t *ol = S->O ? NULL : aligned_alloc(64, (size_t)(n * od * 2));
    for (long t = 0; t < n; t++) tpos[t] = (int32_t)(T0 + t);
    ivl_embed(m, n, tok, x);
    for (int l = 0; l < m->L; l++) {
        ivl_norm_rows(m, n, x, h, eh);
        int16_t *K = S->K + l * KV * TM * hd, *V = S->V + l * KV * TM * hd;
        ivl_qkv(m, l, n, h, eh, tpos, 3, 0, (int)KV, rq, K + T0 * hd, V + T0 * hd, TM * hd);
        int16_t *O = S->O ? S->O + ((long)l * TM + T0) * od : ol;
#pragma omp parallel for schedule(dynamic, 1)
        for (long t = 0; t < n; t++) {
            int32_t av[8192] __attribute__((aligned(64)));
            for (long g = 0; g < KV; g++)
                ivl_attn_group(m, l, T0 + t, rq + t * od + g * gh * hd, K + g * TM * hd, V + g * TM * hd, av + g * gh * hd, 0);
            sol[t] = ivl_o_row(m, av, O + t * od, S->EXT ? S->EXT + ((l * TM + T0 + t) * KV) * 2 : 0, S->GS ? S->GS + l * TM + T0 + t : 0);
        }
        if (S->SO) memcpy(S->SO + l * TM + T0, sol, (size_t)n * 4);
        ivl_pm(m, l, n, x, O, sol, x);
        if (S->X) memcpy(S->X + ((long)l * TM + T0) * d, x, (size_t)(n * d) * 4);
        if (hook) { double a = now(); hook(ctx, l, T0, n); th += now() - a; }
    }
    int16_t *hf = S->HF ? S->HF + T0 * d : h;
    ivl_norm_rows(m, n, x, hf, eh);
    if (!(flags & F_NO_LM)) {
        long a = flags & F_LM_ALL ? 0 : n - 1;
        ivl_lm(m, n - a, hf + a * d, S->ARG ? S->ARG + T0 + a : 0, S->LOGITS ? S->LOGITS + (T0 + a) * m->V : 0);
    }
    if (hook) { double a = now(); hook(ctx, m->L, T0, n); th += now() - a; }
    S->pos = (int32_t)(T0 + n);
    free(x); free(eh); free(tpos); free(sol); free(h); free(rq); free(ol);
    return th;
}

/* ---- Freivalds helpers over p = 2^61 - 1 (light verifier) ---- */
#define P61 (((uint64_t)1 << 61) - 1)
INL uint64_t red61(unsigned __int128 v) {
    uint64_t r = (uint64_t)(v & P61) + (uint64_t)(v >> 61);
    r = (r & P61) + (r >> 61);
    return r >= P61 ? r - P61 : r;
}
/* sum of r[i] * a[i] for signed 32-bit a */
uint64_t fr_dot32(const uint64_t *r, const int32_t *a, long n) {
    __int128 pos = 0;
    uint64_t acc = 0;
    for (long i = 0; i < n; i++) {
        pos += (__int128)r[i] * a[i]; /* |term| < 2^92: 2^20 terms fit */
        if ((i & 0xffff) == 0xffff || i == n - 1) {
            uint64_t m = pos < 0 ? P61 - red61((unsigned __int128)-pos) : red61((unsigned __int128)pos);
            acc = red61((unsigned __int128)acc + m);
            pos = 0;
        }
    }
    return acc;
}
uint64_t fr_dot16(const uint64_t *r, const int16_t *a, long n) {
    __int128 s = 0;
    for (long i = 0; i < n; i++) s += (__int128)r[i] * a[i];
    return s < 0 ? (P61 - red61((unsigned __int128)-s)) % P61 : red61((unsigned __int128)s);
}
/* out[c] = sum over rows of r[row] * W[row][c] mod p: the only thing a light verifier keeps of a matrix */
void fr_project(const int16_t *W, long rows, long cols, const uint64_t *r, uint64_t *out) {
#pragma omp parallel for schedule(static)
    for (long b = 0; b < cols / 64; b++) {
        __int128 s[64] = {0};
        for (long i = 0; i < rows; i++)
            for (long j = 0; j < 64; j++) s[j] += (__int128)r[i] * W[i * cols + b * 64 + j];
        for (long j = 0; j < 64; j++) out[b * 64 + j] = s[j] < 0 ? (P61 - red61((unsigned __int128)-s[j])) % P61 : red61((unsigned __int128)s[j]);
    }
}
/* ivl_pm for one row with the four matrix products supplied (acc) instead of computed; h and pq are returned */
void ivl_pm_given(const Model *m, int l, const int32_t *x, int32_t so, const int32_t *ao, const int32_t *ag, const int32_t *au, const int32_t *ad,
                  int16_t *h, int16_t *pq, int32_t *xo) {
    const Layer *q = &m->lay[l];
    const long d = m->d, f = m->f;
    int32_t x1[8192], pr[8192] __attribute__((aligned(64))), mx, mn;
    int16_t g[8192], u[8192];
    for (long r = 0; r < d; r++) x1[r] = (int32_t)sat64(rs64(x[r], q->sh_a1) + rs64(ao[r], q->c_o[r] - so), m->resid);
    int e = ivl_norm(m, x1, h);
    requant(ag, q->c_g, e, m->act, f, g);
    requant(au, q->c_u, e, m->act, f, u);
    const int16_t *tab = q->silu + (1 << (m->act - 1));
    for (long r = 0; r < f; r++) pr[r] = (int32_t)tab[g[r]] * u[r];
    for (long b = 0; b < f; b += m->hb) fwht(pr + b, m->hb);
    minmax32(pr, f, &mx, &mn);
    int s = ivl_minshift(mx, mn, m->act);
    int32_t hs = s ? 1 << (s - 1) : 0;
    for (long r = 0; r < f; r++) pq[r] = (int16_t)((pr[r] + hs) >> s);
    for (long r = 0; r < d; r++) xo[r] = (int32_t)sat64(rs64(x1[r], q->sh_a2) + rs64(ad[r], q->c_d[r] - s), m->resid);
}
