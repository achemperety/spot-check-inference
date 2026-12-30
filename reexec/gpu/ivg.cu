/* CUDA port of the integer engine (engine/engine.c) and of the trace commitment (engine/commit.c), for Turing and later.
 *
 * Exactness. Every quantity is an integer and no step rounds unless the recipe says so. The matrix products run on the tensor
 * cores in one of two ways:
 *   I8   both operands are split into two digits of 5 bits, three products of digit planes are accumulated in int32 and recombined
 *        modulo 2^32, which is exact because the true sums of the recipe stay below 2^30.46. Operands are stored with an offset
 *        (u = w + 512); the offsets are subtracted at the end:
 *            sum (uw - 512)(ux - 512) = sum uw ux - 512 (sum uw + sum ux) + K 512^2.
 *   F16  the FP16 tensor cores as integer multipliers. A 10-bit integer is an exact FP16 number and a product of two an exact FP32
 *        number of at most 2^18. The FP32 accumulators are emptied into int32 so often that no partial sum can exceed 2^24. Up to
 *        2^24 every integer is an FP32 number, so no addition rounds, in whatever order the hardware adds. The bound for the columns
 *        between two emptyings is one of
 *            |sum w x| <= sum |w| max |x| <= 2^15 2^9                (from the weights alone)
 *            |sum w x| <= sqrt(sum w^2) sqrt(sum x^2) <= 2^24        (Cauchy-Schwarz, with what is known of the token at hand)
 *        and both hold for every subset of the terms, so for every partial sum. The table `thr` has what follows for each 16 rows.
 *        Of a token the largest sum x^2 over 256 aligned columns is known (info[].x). k_long does without the int32 sums.
 * The attention works in int8 with digits of 6 bits. Nothing depends on the order in which threads run.
 *
 * Layouts. `lane` = 4 g + l is the position of a thread in its warp, g < 8, l < 4 (see mma_s8, mma_f16).
 *   weights   [m / 16][k / 64][WT bytes], 10 bits per weight, WT = 1280
 *     I8      [5][16 m][16 k]: four planes with 8 bits (low digit, 3 bits of the high digit), one with 2 bits of four neighbours
 *     F16     ten words per lane, see Fp16::unpack
 *   operands  [n / 16][k / 16][512 bytes]
 *     I8      [lo, hi][16 n][16 k]
 *     F16     [4 g + l][h][b][2]: FP16 numbers, token g + 8 h, column 2 l + i + 8 b: one load of 16 bytes per lane
 *   K cache   [layer][slot][group][t / 32][3072]: tiles of 32 keys, 12 bits per value (put_kv)
 *   V cache   [layer][slot][group][t / 32][2560]: tiles of 32 values, 10 bits per value (put_kv)
 *
 * Built with nvcc for a GPU, or with g++ -DEMU against emu.h for the emulator. */
#ifdef EMU
#include "emu.h"
#define LAUNCH(C, NAME, K, gx, gy, gz, nt, shb, ...) \
    do { (C)->launches++; if ((C)->prof) (C)->tick(NAME); auto _k = K; emu::launch(dim3(gx, gy, gz), nt, shb, [=]() { _k(__VA_ARGS__); }); if ((C)->prof) (C)->tock(); } while (0)
#define SH() SHARED_BASE
#define BSWAP32(x) __builtin_bswap32(x)
#define PACK16(a, b) (((a) & 0xffffu) | (b) << 16)
#else
#include <cuda_runtime.h>
#define LAUNCH(C, NAME, K, gx, gy, gz, nt, shb, ...) \
    do { (C)->launches++; if ((C)->prof) (C)->tick(NAME); auto _k = K; _k<<<dim3(gx, gy, gz), nt, shb, (C)->st>>>(__VA_ARGS__); launched(NAME); if ((C)->prof) (C)->tock(); } while (0)
extern __shared__ __align__(16) char g_sh[];
#define SH() g_sh
#define BSWAP32(x) __byte_perm(x, 0, 0x0123)
#define PACK16(a, b) __byte_perm(a, b, 0x5410)
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#ifndef EMU
static void launched(const char *name) { /* a kernel that does not fit the card is not started at all: never go on with old results */
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { fprintf(stderr, "kernel %s was not launched: %s\n", name, cudaGetErrorString(e)); abort(); }
}
#endif
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
typedef long long i64;
enum { KTILE = 3072, VTILE = 2560 };
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__

#ifndef EMU
/* The tensor-core instructions, with the register layouts of the PTX manual (mma.sync). Lane 4 g + l holds
 *   mma_s8   c += a b with A 8 x 16: row g, columns 4 l + (0..3); B 16 x 8: rows 4 l + (0..3), column g; C 8 x 8: row g, columns 2 l, 2 l + 1
 *   mma_f16  c += a b with A 16 x 8: rows g (a0) and g + 8 (a1), columns 2 l, 2 l + 1; B 8 x 8: rows 2 l, 2 l + 1, column g;
 *            C 16 x 8: rows g (c[0], c[1]) and g + 8 (c[2], c[3]), columns 2 l, 2 l + 1 */
DEV void mma_s8(int *c, u32 a, u32 b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[0]), "+r"(c[1]) : "r"(a), "r"(b));
}
DEV void mma_f16(float *c, u32 a0, u32 a1, u32 b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
DEV u32 hsub2(u32 a, u32 b) { u32 r; asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; } /* two FP16 differences */
#endif

/* ------------------------------------------------ scalar arithmetic ------------------------------------------------ */
HD int imax(int a, int b) { return a > b ? a : b; }
HD int imin(int a, int b) { return a < b ? a : b; }
HD int clampi(int v, int lo, int hi) { return imin(imax(v, lo), hi); }
/* round(a / 2^k), then clamp to [lo, hi], where |lo|, |hi| <= 2^29. ((a >> (k-1)) + 1) >> 1 equals (a + 2^(k-1)) >> k and cannot
 * overflow. For k <= 0 the value a 2^s, s = -k, is formed from a clamped to +-2^(30-s): beyond that it is above 2^30 anyway. */
HD int rs_clamp(int a, int k, int lo, int hi) {
    const int s = imin(imax(-k, 0), 30), b = 1 << (30 - s);
    const int v = k > 0 ? ((a >> imin(k - 1, 31)) + 1) >> 1 : clampi(a, -b, b) << s;
    return clampi(v, lo, hi);
}
HD int rsh(int v, int s) { return s ? ((v >> (s - 1)) + 1) >> 1 : v; }
HD int bitlen(u32 v) {
#if defined(__CUDA_ARCH__)
    return 32 - __clz((int)v);
#else
    return v ? 32 - __builtin_clz(v) : 0;
#endif
}
/* smallest s >= 0 at which both extremes fit b bits after rounding; every s below bitlen - b fails, so start there */
HD int minshift(int mx, int mn, int b) {
    const int hi = (1 << (b - 1)) - 1;
    int s = imax(bitlen((u32)(mx > 0 ? mx : 0) | (u32)(mn < 0 ? ~mn : 0)) - b, 0);
    while (rsh(mx, s) > hi || rsh(mn, s) < -hi - 1) s++;
    return s;
}
/* 1/sqrt(S/d) ~ mant 2^k, mant in [256, 512]: the exact rule of ivl_rsqrt in 64 bits (S < 2^31, d <= 2^13). j is the largest integer
 * with s 4^j <= d, mant the largest one with (2 mant - 1)^2 s <= 4 d 4^(8-j); both start from an estimate that is off by one at most. */
HD void rsqrt_int(u32 S, int d, int *mant, int *k) {
    const u64 s = S < 1 ? 1 : S, D = (u64)d;
    int j = (bitlen((u32)d) - bitlen((u32)s) + 1) >> 1;
    if (j >= 0 ? (s << (2 * j)) > D : s > (D << (-2 * j))) j--;
    const u64 P4 = (D << (2 * (8 - j))) * 4;
    int m = clampi((int)((sqrtf((float)P4 / (float)s) + 1.0f) * 0.5f), 256, 512);
    while (m < 512 && (u64)(u32)((2 * m + 1) * (2 * m + 1)) * s <= P4) m++;
    while (m > 256 && (u64)(u32)((2 * m - 1) * (2 * m - 1)) * s > P4) m--;
    *mant = m;
    *k = j - 8;
}
/* floor(n / D) = (n m) >> (32 + s) for every n < 2^26 and 2 <= D <= 2^22. With D <= 2^L and m = floor(2^(26+L) / D) + 1 = (2^(26+L) + e) / D,
 * 0 < e <= D, the product n m / 2^(26+L) exceeds n / D by less than 2^26 e / (D 2^(26+L)) <= 1 / D, which never reaches the next integer.
 * L >= 6 makes 2^(26+L) a multiple of 2^32, so that the remainder of the estimate, at most 9 D in size, comes out right in 32 bits. */
struct Inverse { u32 m; int s; };
HD Inverse inverse(u32 D) {
    const int L = imax(bitlen(D - 1), 6);
    const float inv = 1.0f / (float)D;
    int q = (int)(u32)(inv * 67108864.0f * (float)(1u << L)), r = (int)(0u - (u32)q * D);
    const int t = (int)((float)r * inv);
    q += t; r -= t * (int)D;
    if (r < 0) q--;
    else if (r >= (int)D) q++;
    return Inverse{(u32)q + 1, L - 6};
}
HD int div_by(u32 n, Inverse v) {
#if defined(__CUDA_ARCH__)
    return (int)(__umulhi(n, v.m) >> v.s);
#else
    return (int)((u32)((u64)n * v.m >> 32) >> v.s);
#endif
}

/* reductions over a warp */
DEV u32 red_add(u32 v) {
#pragma unroll
    for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    return v;
}
DEV int red_max(int v) {
#pragma unroll
    for (int s = 16; s; s >>= 1) v = imax(v, __shfl_xor_sync(0xffffffffu, v, s));
    return v;
}

/* ------------------------------------------------ matrix products ------------------------------------------------ */
/* An arithmetic (ID; FMT = layout of the operands) multiplies one group of 16 rows x 64 columns of packed weights (Wg), 16 columns at a time (Wk), with 16 columns of
 * 16 tokens (Xr as loaded, Xk ready to use), and accumulates 16 x 16 results (Acc). Register r = 4 h + 2 a + i of a lane belongs to
 * row g + 8 a and token 8 h + 2 l + i. Tiles are read with ordinary loads, so that warps of a block share them through L1. */
DEV int cell_of(int lane, int r) { return (8 * (r >> 2) + 2 * (lane & 3) + (r & 1)) * 16 + (lane >> 2) + 8 * ((r >> 1) & 1); }
struct Int8 {
    enum { ID = 0, FMT = 0, WT = 1280, PH = 1 };
    struct Wg { u32 v[5][2]; };
    struct Xr { u32 v[2][2]; };
    struct Xk { u32 v[3][2]; };
    struct Wk { u32 v[3][2]; };
    struct Acc { int v[3][8]; };
    DEV static void zero(Acc &c) {
#pragma unroll
        for (int p = 0; p < 3; p++)
#pragma unroll
            for (int r = 0; r < 8; r++) c.v[p][r] = 0;
    }
    DEV static void load(Wg &w, const u8 *p) {
        const int lane = threadIdx.x & 31, off = (lane >> 2) * 16 + (lane & 3) * 4;
#pragma unroll
        for (int q = 0; q < 5; q++)
#pragma unroll
            for (int a = 0; a < 2; a++) w.v[q][a] = *(const u32 *)(p + q * 256 + a * 128 + off);
    }
    DEV static void load(Xr &x, const u8 *p) {
        const int lane = threadIdx.x & 31, off = (lane >> 2) * 16 + (lane & 3) * 4;
#pragma unroll
        for (int d = 0; d < 2; d++)
#pragma unroll
            for (int h = 0; h < 2; h++) x.v[d][h] = *(const u32 *)(p + d * 256 + h * 128 + off);
    }
#ifdef EMU
    static void unused(Xr &, int, int) {}
#endif
    DEV static void prep(const Xr &x, Xk &b) {
#pragma unroll
        for (int h = 0; h < 2; h++) { b.v[0][h] = x.v[0][h]; b.v[1][h] = x.v[1][h]; b.v[2][h] = x.v[0][h] + x.v[1][h]; }
    }
    DEV static void unpack(const Wg &w, int k, u32, Wk &o) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            const u32 p = w.v[k][a], t = w.v[4][a], h2 = k == 0 ? t << 3 : k == 1 ? t << 1 : k == 2 ? t >> 1 : t >> 3;
            const u32 lo = p & 0x1f1f1f1fu, hi = ((p >> 5) & 0x07070707u) | (h2 & 0x18181818u);
            o.v[0][a] = lo; o.v[1][a] = hi; o.v[2][a] = lo + hi;
        }
    }
    DEV static void mul(Acc &c, const Wk &a, const Xk &b, int) {
#pragma unroll
        for (int p = 0; p < 3; p++)
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int q = 0; q < 2; q++) mma_s8(&c.v[p][4 * h + 2 * q], a.v[p][q], b.v[p][h]);
    }
    DEV static void flush(Acc &) {}
    DEV static int total(const Acc &c, int r) { return (int)(992u * (u32)c.v[1][r] + 32u * (u32)c.v[2][r] - 31u * (u32)c.v[0][r]); } /* 1024 hh + 32 (ss - hh - ll) + ll */
};
struct Fp16 {
    enum { ID = 1, FMT = 1, FMT_FEW = 2, WT = 1280, PH = 2 }; /* FMT_FEW: the same layout for kernels that do not ask for sums of x^2 */
    struct Wg { u32 v[10]; };
    struct Xr { u32 v[2][2]; };                 /* [token half h][column half b] */
    typedef Xr Xk;
    struct Wk { u32 v[2][2]; };                 /* [column half b][row half a] */
    struct Acc { float f[8]; int s[8]; };
    DEV static void zero(Acc &c) {
#pragma unroll
        for (int r = 0; r < 8; r++) { c.f[r] = 0.0f; c.s[r] = 0; }
    }
    DEV static void load(Wg &w, const u8 *p) {
        const int lane = threadIdx.x & 31;
        const uint4 a = *(const uint4 *)(p + lane * 16), b = *(const uint4 *)(p + 512 + lane * 16);
        const uint2 c = *(const uint2 *)(p + 1024 + lane * 8);
        w.v[0] = a.x; w.v[1] = a.y; w.v[2] = a.z; w.v[3] = a.w; w.v[4] = c.x;
        w.v[5] = b.x; w.v[6] = b.y; w.v[7] = b.z; w.v[8] = b.w; w.v[9] = c.y;
    }
    DEV static void load(Xr &x, const u8 *p) {
        const int lane = threadIdx.x & 31;
        const uint4 a = *(const uint4 *)(p + lane * 16);
        x.v[0][0] = a.x; x.v[0][1] = a.y; x.v[1][0] = a.z; x.v[1][1] = a.w;
    }
    DEV static void prep(const Xr &x, Xk &b) { b = x; }
#ifdef EMU /* rows that belong to no token may hold anything; the emulator's check for rounding must not look at them */
    static void unused(Xr &x, int first, int N) { for (int h = 0; h < 2; h++) if (first + (threadIdx.x % 32 >> 2) + 8 * h >= N) x.v[h][0] = x.v[h][1] = 0x7e007e00u; }
#endif
    /* Five words w0..w4 hold the eight registers r = 4 (k & 1) + 2 b + a of 32 columns, two fields u = w + 512 of 10 bits each, at bits
     * 0 and 16: registers 0 to 4 are the low 10 bits of the words' halves, the other three are made of the upper 6 bits. u with the
     * exponent of 2^10 in front (E = 0x64006400) is the FP16 number 1024 + u; subtracting 1536 leaves w. E comes in a register,
     * because an instruction has room for only one constant and (r & M) | E should be one instruction. */
    DEV static void unpack(const Wg &g, int k, u32 E, Wk &o) {
        const u32 *w = g.v + (k >> 1) * 5, M = 0x03ff03ffu, C = 0x66006600u, m6 = 0x003f003fu, m8 = 0x00ff00ffu;
        u32 r[4];
        if (!(k & 1)) { r[0] = w[0]; r[1] = w[1]; r[2] = w[2]; r[3] = w[3]; }
        else {
            r[0] = w[4];
            r[1] = ((w[0] >> 10) & m6) | ((w[3] >> 4) & ~m6);
            r[2] = ((w[1] >> 10) & m6) | ((w[4] >> 4) & ~m6);
            const u32 t = ((w[2] >> 10) & m6) | ((w[3] >> 8) & ~m6);
            r[3] = (t & m8) | ((w[4] >> 6) & ~m8);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) o.v[i >> 1][i & 1] = hsub2((r[i] & M) | E, C);
    }
    DEV static void mul(Acc &c, const Wk &a, const Xk &x, int b) {
#pragma unroll
        for (int h = 0; h < 2; h++) mma_f16(c.f + 4 * h, a.v[b][0], a.v[b][1], x.v[h][b]);
    }
    DEV static void flush(Acc &c) {
#pragma unroll
        for (int r = 0; r < 8; r++) { c.s[r] += (int)c.f[r]; c.f[r] = 0.0f; }
    }
    DEV static int total(const Acc &c, int r) { return c.s[r] + (int)c.f[r]; }
};
/* A yardstick, never used for serving: the product an ordinary FP16 engine would run, on the same tiles. Weights are FP16 numbers of
 * 2 bytes and the FP32 accumulators are never emptied, so large sums round. Its time against that of Fp16 is the price of exactness. */
struct Plain {
    enum { ID = 2, FMT = 1, WT = 2048, PH = 2 };
    struct Wg { u32 v[16]; };                   /* [16-column step][column half b][row half a] */
    typedef Fp16::Xr Xr;
    typedef Fp16::Xk Xk;
    typedef Fp16::Wk Wk;
    struct Acc { float f[8]; };
    DEV static void zero(Acc &c) {
#pragma unroll
        for (int r = 0; r < 8; r++) c.f[r] = 0.0f;
    }
    DEV static void load(Wg &w, const u8 *p) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int k = 0; k < 4; k++) { const uint4 a = *(const uint4 *)(p + k * 512 + lane * 16); w.v[4 * k] = a.x; w.v[4 * k + 1] = a.y; w.v[4 * k + 2] = a.z; w.v[4 * k + 3] = a.w; }
    }
    DEV static void load(Xr &x, const u8 *p) { Fp16::load(x, p); }
    DEV static void prep(const Xr &x, Xk &b) { b = x; }
#ifdef EMU
    static void unused(Xr &x, int first, int N) { Fp16::unused(x, first, N); }
#endif
    DEV static void unpack(const Wg &g, int k, u32, Wk &o) {
#pragma unroll
        for (int i = 0; i < 4; i++) o.v[i >> 1][i & 1] = g.v[4 * k + i];
    }
    DEV static void mul(Acc &c, const Wk &a, const Xk &x, int b) {
#pragma unroll
        for (int h = 0; h < 2; h++) mma_f16(c.f + 4 * h, a.v[b][0], a.v[b][1], x.v[h][b]);
    }
    DEV static void flush(Acc &) {}
    DEV static int total(const Acc &c, int r) { return (int)c.f[r]; }
};

/* What happens to the results. t = {offset term of row m, static shift} comes from wi[m], u = {offset term of token n, exponent} from
 * xi[n]. In F16 there are no offsets: wi[m].x = 0 and xi[n].x is a sum of x^2, to be ignored here (off = 0 instead of -1).
 * elem: any row and token, any shift; a lane finishes row m of 16 and 8 tokens of 16 in each tile.
 * quad: the normal case, tiles without padding and right shifts by k + 1 = 1 .. 32 only; a lane finishes rows m .. m + 3 of 2 tokens.
 *   wy: the static shifts as bytes, tmin and tmax their range; whole = 0 if they are not usable (a shift that is no byte, M % 4). */
struct Fin { const int2 *wi, *xi; const u8 *wy; int M, N, off, tmin, tmax, whole; };
struct FinY : Fin {   /* y[n][m] = 10-bit requantised value */
    enum { QUAD = 1 };
    int16_t *y; int lo, hi;
    DEV void quad(const int *a, const int *k, int m, int n) {
        u32 v[4];
#pragma unroll
        for (int q = 0; q < 4; q++) v[q] = (u32)clampi(((a[q] >> k[q]) + 1) >> 1, lo, hi);
        *(uint2 *)(y + (size_t)n * M + m) = make_uint2(PACK16(v[0], v[1]), PACK16(v[2], v[3]));
    }
    DEV void begin() {}
    DEV void elem(int, int acc, int m, int n, int2 t, int2 u) {
        if (m < M && n < N) y[(size_t)n * M + m] = (int16_t)rs_clamp((int)((u32)acc + (u32)t.x + (u32)(u.x & off)), t.y - u.y, lo, hi);
    }
    DEV void end(int, int) {}
};
struct FinRes : Fin { /* x[n][m] = sat20(rs(x, sh) + rs(acc, shift)). |x| <= 2^19 and sh >= -9 (ivg_shifts), so the first term is at most 2^28 */
    enum { QUAD = 1 };
    int *x; int sh, lo, hi;
    DEV void quad(const int *a, const int *k, int m, int n) {
        int4 *p = (int4 *)(x + (size_t)n * M + m);
        const int4 o = *p;
        int v[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
        for (int q = 0; q < 4; q++) v[q] = clampi((sh > 0 ? ((v[q] >> imin(sh - 1, 31)) + 1) >> 1 : v[q] << -sh) + (((a[q] >> k[q]) + 1) >> 1), lo, hi);
        *p = make_int4(v[0], v[1], v[2], v[3]);
    }
    DEV void begin() {}
    DEV void elem(int, int acc, int m, int n, int2 t, int2 u) {
        if (m < M && n < N) {
            int *p = x + (size_t)n * M + m;
            const int b = rs_clamp((int)((u32)acc + (u32)t.x + (u32)(u.x & off)), t.y - u.y, -(1 << 29), 1 << 29); /* what is cut off here saturates anyway */
            *p = clampi(rs_clamp(*p, sh, -(1 << 29), 1 << 29) + b, lo, hi);
        }
    }
    DEV void end(int, int) {}
};
struct FinLM : Fin {  /* v[n][block] = max over the rows of this warp of (logit << c) * 2^20 + (2^20 - 1 - m): ties go to the lowest m */
    enum { QUAD = 0 };
    i64 *v; int nb;
    i64 b[8];
    DEV void quad(const int *, const int *, int, int) {}
    DEV void begin() {
#pragma unroll
        for (int i = 0; i < 8; i++) b[i] = -((i64)1 << 62);
    }
    DEV void elem(int r, int acc, int m, int n, int2 t, int2 u) {
        if (m < M && n < N) {
            const i64 k = ((i64)(int)((u32)acc + (u32)t.x + (u32)(u.x & off)) << (t.y + 20)) + ((1 << 20) - 1 - m);
            if (k > b[r]) b[r] = k;
        }
    }
    DEV void end(int mblock, int nt) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int r = 0; r < 8; r++) {
#pragma unroll
            for (int s = 8; s; s >>= 1) { const i64 o = __shfl_xor_sync(0xffffffffu, b[r], s); if (o > b[r]) b[r] = o; }
            const int n = nt * 16 + 2 * r + (lane >> 4);
            if ((lane & 15) == 0 && n < N) v[(size_t)n * nb + mblock] = b[r];
        }
    }
};

/* The end of a warp's work on MT x NT tiles of 16 x 16 results: what it needs of shifts and exponents, and the way out. */
template <class AR, int MT, int NT, class FIN> struct End {
    int2 tv[MT];
    u32 ty[MT];
    int uy[NT][2], ux[NT][2], tx[MT][4], tk[MT][4];
    bool quad;
    enum { QUAD = FIN::QUAD && !((int)AR::ID == (int)Int8::ID && MT * NT < 4) }; /* the small int8 kernels must do with 96 registers: with 97 only four of their
                                                                                  * warps fit a quarter of an SM, not five, and a matrix needs two waves of blocks */
    DEV void early(const FIN &fin, int mt0) { /* the shifts of this lane's rows, so that they are here when they are needed */
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int i = 0; i < MT; i++) {
            if (QUAD) ty[i] = *(const u32 *)(fin.wy + (mt0 + i) * 16 + 4 * (lane & 3));
            else tv[i] = fin.wi[imin((mt0 + i) * 16 + (lane & 15), fin.M - 1)];
        }
    }
    DEV void decide(const FIN &fin, int mt0, int nt0) { /* quad or elem; every warp that has a part of these tiles sees the same tokens and decides alike */
        const int lane = threadIdx.x & 31;
        quad = QUAD && fin.whole && (mt0 + MT) * 16 <= fin.M && (nt0 + NT) * 16 <= fin.N;
        if (quad) {
            int a = -2147483647 - 1, b = 2147483647;
#pragma unroll
            for (int j = 0; j < NT; j++)
#pragma unroll
                for (int z = 0; z < 2; z++) {
                    const int2 u = fin.xi[(nt0 + j) * 16 + (lane >> 2) + 8 * z];
                    uy[j][z] = u.y; ux[j][z] = u.x; a = imax(a, u.y); b = imin(b, u.y);
                }
            quad = !__any_sync(0xffffffffu, fin.tmin - a < 1 || fin.tmax - b > 32);
        }
        if (quad) {
#pragma unroll
            for (int i = 0; i < MT; i++) {
#pragma unroll
                for (int q = 0; q < 4; q++) tk[i][q] = (int)((ty[i] >> (8 * q)) & 255) - 1;
                if ((int)AR::FMT == (int)Int8::FMT) {
                    const int4 *p = (const int4 *)(fin.wi + (mt0 + i) * 16 + 4 * (lane & 3)), t = p[0], o = p[1];
                    tx[i][0] = t.x; tx[i][1] = t.z; tx[i][2] = o.x; tx[i][3] = o.z;
                }
            }
        } else if (QUAD) {
#pragma unroll
            for (int i = 0; i < MT; i++) tv[i] = fin.wi[imin((mt0 + i) * 16 + (lane & 15), fin.M - 1)];
        }
    }
    /* Results go through shared memory (sh: 256 ints), cell [token][row] of a tile, into an order in which a warp writes whole rows of 16.
     * list: n further terms {256 (NT i + j) + cell, value} to be added, see k_long. */
    DEV void write(typename AR::Acc (&c)[MT][NT], FIN &fin, int mb, int mt0, int nt0, int *sh, const int2 *list, int n) {
        const int lane = threadIdx.x & 31, cell4 = (lane >> 2) * 16 + 4 * (lane & 3); /* + 128 z: this lane's four results of two tokens */
#pragma unroll
        for (int j = 0; j < NT; j++) {
            int2 uv[8];
            if (!quad) {
#pragma unroll
                for (int r = 0; r < 8; r++) uv[r] = fin.xi[(nt0 + j) * 16 + 2 * r + (lane >> 4)];
                fin.begin();
            }
#pragma unroll
            for (int i = 0; i < MT; i++) {
#pragma unroll
                for (int r = 0; r < 8; r++) sh[cell_of(lane, r)] = AR::total(c[i][j], r);
                __syncwarp();
                if (n) {
                    for (int k = lane; k < n; k += 32) if (list[k].x >> 8 == i * NT + j) atomicAdd(sh + (list[k].x & 255), list[k].y);
                    __syncwarp();
                }
                if (quad) {
#pragma unroll
                    for (int z = 0; z < 2; z++) {
                        const int4 v = *(const int4 *)(sh + cell4 + 128 * z);
                        int a[4] = {v.x, v.y, v.z, v.w}, k[4];
#pragma unroll
                        for (int q = 0; q < 4; q++) { k[q] = tk[i][q] - uy[j][z]; if ((int)AR::FMT == (int)Int8::FMT) a[q] = (int)((u32)a[q] + (u32)tx[i][q] + (u32)ux[j][z]); }
                        fin.quad(a, k, (mt0 + i) * 16 + 4 * (lane & 3), (nt0 + j) * 16 + (lane >> 2) + 8 * z);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 8; r++) {
                        const int e = lane + 32 * r;
                        fin.elem(r, sh[e], (mt0 + i) * 16 + (e & 15), (nt0 + j) * 16 + (e >> 4), tv[i], uv[r]);
                    }
                }
                __syncwarp();
            }
            if (!quad) fin.end(mb, nt0 + j);
        }
    }
};
/* largest info[].x of the tokens of a warp */
template <int NT> DEV int largest_info(const Fin &fin, int nt0) {
    int e = 0;
#pragma unroll
    for (int j = 0; j < NT; j++) { const int n = (nt0 + j) * 16 + (threadIdx.x & 15); if (n < fin.N) e = imax(e, fin.xi[n].x); }
    return red_max(e);
}
/* groups between two emptyings, a power of two, that are safe for the rows and tokens of a warp: thr[m / 16][j] is the largest info[].x
 * for which 2^j groups are safe for those 16 rows; lane j % 8 checks it */
template <int MT> DEV int safe_interval(const int *thr, int mt0, int e) {
    const int j = threadIdx.x & 7;
    int lim = 2147483647;
#pragma unroll
    for (int i = 0; i < MT; i++) lim = imin(lim, thr[(mt0 + i) * 8 + j]);
    return 1 << red_max(e <= lim ? j : 0);
}
/* What k_long does every `step` groups: see there */
struct Watch { int step; float most; int2 *list; int *count; };
enum { LIST = 128 };
template <class AR, int MT, int NT> DEV bool watch_sums(typename AR::Acc (&c)[MT][NT], const Watch &o) {
    const int lane = threadIdx.x & 31;
    float m = 0.0f;
#pragma unroll
    for (int t = 0; t < MT * NT; t++)
#pragma unroll
        for (int r = 0; r < 8; r++) m = fmaxf(m, fabsf(c[t / NT][t % NT].f[r]));
    if (!__any_sync(0xffffffffu, m > o.most)) return true;
#pragma unroll
    for (int t = 0; t < MT * NT; t++)
#pragma unroll
        for (int r = 0; r < 8; r++) {
            float &f = c[t / NT][t % NT].f[r];
            if (fabsf(f) > o.most) {
                const int k = atomicAdd(o.count, 1);
                if (k < LIST) { o.list[k] = make_int2(256 * t + cell_of(lane, r), (int)f); f = 0.0f; }
            }
        }
    __syncwarp();
    return *o.count <= LIST;
}
/* The products of groups g0 .. g1 - 1, on top of what c holds. wp, xp: weights and operands of group g0. PF = what is loaded ahead: 0
 * nothing, 1 the weights of the next group, 2 those and the operands of the next 16 columns, 3 the weights of the next group, and the
 * operands of a whole group when it starts, 4 weights and operands of a whole group when it starts. w (PF 1 to 3) and x (PF 2) come with
 * the first load done. FREE: the sums stay in FP32 and are watched; false = the watch gave up. */
template <class AR, int MT, int NT, int PF, bool FREE>
DEV bool mm_loop(typename AR::Acc (&c)[MT][NT], typename AR::Wg (&w)[MT], typename AR::Xr (&x)[NT], const u8 *wp, const u8 *xp, size_t WR, size_t XR, int g0, int g1, int fl, u32 E, const Watch &watch, int nt0, int N) {
    enum { AHEAD = PF >= 1 && PF <= 3, WHOLE = PF >= 3 };
    typename AR::Wg wn[MT];
    typename AR::Xr xn[NT], xg[4][NT];
    for (int kg = g0; kg < g1; kg++) {
        /* tile t = NT i + j is emptied after 16-column step t % 4 of the groups f0 (t < 4) or f1: every 64 fl columns, never all at once */
        const bool more = kg + 1 < g1, f0 = !FREE && (kg & (fl - 1)) == 0, f1 = !FREE && (kg & (fl - 1)) == fl >> 1;
        if (AHEAD) {
            if (more) {
#pragma unroll
                for (int i = 0; i < MT; i++) AR::load(wn[i], wp + AR::WT + i * WR);
            }
        } else {
#pragma unroll
            for (int i = 0; i < MT; i++) AR::load(w[i], wp + i * WR);
        }
        if (WHOLE) {
#pragma unroll
            for (int k = 0; k < 4; k++)
#pragma unroll
                for (int j = 0; j < NT; j++) AR::load(xg[k][j], xp + 512 * k + j * XR);
        }
#pragma unroll
        for (int k = 0; k < 4; k++) {
            if (WHOLE) {
#pragma unroll
                for (int j = 0; j < NT; j++) x[j] = xg[k][j];
            } else if (PF == 2) {
                if (k < 3 || more) {
#pragma unroll
                    for (int j = 0; j < NT; j++) AR::load(xn[j], xp + 512 * (k + 1) + j * XR);
                }
            } else {
#pragma unroll
                for (int j = 0; j < NT; j++) AR::load(x[j], xp + 512 * k + j * XR);
            }
            typename AR::Wk a[MT];
            typename AR::Xk b[NT];
#pragma unroll
            for (int j = 0; j < NT; j++) {
#ifdef EMU
                AR::unused(x[j], (nt0 + j) * 16, N);
#endif
                AR::prep(x[j], b[j]);
            }
#pragma unroll
            for (int i = 0; i < MT; i++) AR::unpack(w[i], k, E, a[i]);
#pragma unroll
            for (int ph = 0; ph < AR::PH; ph++)
#pragma unroll
                for (int i = 0; i < MT; i++)
#pragma unroll
                    for (int j = 0; j < NT; j++) AR::mul(c[i][j], a[i], b[j], ph);
#pragma unroll
            for (int t = k; t < MT * NT; t += 4)
                if (t & 4 ? f1 : f0) AR::flush(c[t / NT][t % NT]);
            if (PF == 2) {
#pragma unroll
                for (int j = 0; j < NT; j++) x[j] = xn[j];
            }
        }
        if (AHEAD) {
#pragma unroll
            for (int i = 0; i < MT; i++) w[i] = wn[i];
        }
        wp += AR::WT; xp += 2048;
        if constexpr (FREE) if (more && ((kg + 1) & (watch.step - 1)) == 0 && !watch_sums<AR, MT, NT>(c, watch)) return false;
    }
    return true;
}

/* One warp computes MT x NT tiles of 16 x 16 results over one of WS parts of the columns; WM x WN x WS warps per block. With one part,
 * warps have nothing in common but the L1 cache. With several, the partial sums meet in shared memory: then even a small matrix has
 * many loads in flight at once. PF: see mm_loop.
 * fl: groups between two emptyings of the FP32 accumulators, a power of two that is safe for every row and token. A warp with many tiles
 * looks for a longer interval. */
enum { LONG = 4 }; /* tiles per warp from which the search for a longer interval pays */
template <class AR, int MT, int NT, int WM, int WN, int WS, int PF, class FIN>
__global__ void k_mm(const u8 *__restrict__ W, const u8 *__restrict__ X, int KG, int mtiles, int ntiles, int zb, int fl, const int *thr, u32 pat, u32 zero, FIN fin) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, part = warp / (WM * WN);
    const u32 E = pat ^ ((u32)lane & zero); /* = 0x64006400; the compiler cannot know that zero = 0 and so keeps E in a register */
    const int mb = blockIdx.y * WM + warp % WM, mt0 = mb * MT, nt0 = ((blockIdx.z * zb + blockIdx.x) * WN + warp / WM % WN) * NT;
    if (mt0 >= mtiles || nt0 >= ntiles) return;
    const size_t WR = (size_t)KG * AR::WT, XR = (size_t)KG * 2048;
    const int g0 = WS > 1 ? KG * part / WS : 0, g1 = WS > 1 ? KG * (part + 1) / WS : KG;
    const u8 *wp = W + mt0 * WR + (size_t)g0 * AR::WT, *xp = X + nt0 * XR + (size_t)g0 * 2048;
    typename AR::Acc c[MT][NT];
    typename AR::Wg w[MT];
    typename AR::Xr x[NT];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++) AR::zero(c[i][j]);
    if (PF >= 1 && PF <= 3) {
#pragma unroll
        for (int i = 0; i < MT; i++) AR::load(w[i], wp + i * WR);
    }
    if (PF == 2) {
#pragma unroll
        for (int j = 0; j < NT; j++) AR::load(x[j], xp + j * XR);
    }
    End<AR, MT, NT, FIN> end;
    end.early(fin, mt0);
    if ((int)AR::ID == (int)Fp16::ID && MT * NT >= LONG) fl = safe_interval<MT>(thr, mt0, largest_info<NT>(fin, nt0));
    mm_loop<AR, MT, NT, PF, false>(c, w, x, wp, xp, WR, XR, g0, g1, fl, E, Watch(), nt0, fin.N);
    end.decide(fin, mt0, nt0);
    int *sh = (int *)SH();
    if (WS == 1) end.write(c, fin, mb, mt0, nt0, sh + warp * 256, nullptr, 0);
    else { /* the first half of the parts stores, the second half adds, then every part finishes some of the tokens */
        enum { HS = WS > 1 ? WS / 2 : 1 };
        sh += warp % (WM * WN) * (HS * MT * NT * 256);
        int *mine = sh + part % HS * (MT * NT * 256);
        if (part < HS) {
#pragma unroll
            for (int t = 0; t < MT * NT; t++)
#pragma unroll
                for (int r = 0; r < 8; r++) mine[t * 256 + cell_of(lane, r)] = AR::total(c[t / NT][t % NT], r);
        }
        __syncthreads();
        if (part >= HS) {
#pragma unroll
            for (int t = 0; t < MT * NT; t++)
#pragma unroll
                for (int r = 0; r < 8; r++) mine[t * 256 + cell_of(lane, r)] += AR::total(c[t / NT][t % NT], r);
        }
        __syncthreads();
        if (end.quad) {
            for (int h = part; h < 2 * NT; h += WS) { /* half a tile of tokens at a time */
                const int j = h >> 1, n = (nt0 + j) * 16 + (lane >> 2) + 8 * (h & 1);
                const int2 u = fin.xi[n];
#pragma unroll
                for (int i = 0; i < MT; i++) {
                    int a[4] = {0, 0, 0, 0}, k[4];
#pragma unroll
                    for (int s = 0; s < HS; s++) {
                        const int4 v = *(const int4 *)(sh + ((s * MT + i) * NT + j) * 256 + (lane >> 2) * 16 + 4 * (lane & 3) + 128 * (h & 1));
                        a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w;
                    }
#pragma unroll
                    for (int q = 0; q < 4; q++) { k[q] = end.tk[i][q] - u.y; if ((int)AR::FMT == (int)Int8::FMT) a[q] = (int)((u32)a[q] + (u32)end.tx[i][q] + (u32)u.x); }
                    fin.quad(a, k, (mt0 + i) * 16 + 4 * (lane & 3), n);
                }
            }
            return;
        }
        for (int j = part; j < NT; j += WS) {
            int2 uv[8];
#pragma unroll
            for (int r = 0; r < 8; r++) uv[r] = fin.xi[(nt0 + j) * 16 + 2 * r + (lane >> 4)];
            fin.begin();
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
                for (int r = 0; r < 8; r++) {
                    const int e = lane + 32 * r;
                    u32 v = 0;
#pragma unroll
                    for (int s = 0; s < HS; s++) v += (u32)sh[((s * MT + i) * NT + j) * 256 + e];
                    fin.elem(r, (int)v, (mt0 + i) * 16 + (e & 15), (nt0 + j) * 16 + (e >> 4), end.tv[i], uv[r]);
                }
            fin.end(mb, nt0 + j);
        }
    }
}

/* Exact FP16 products without integer accumulators, for warps with twice as many tiles. The FP32 sums are not emptied but watched.
 * b = sqrt(max sum w^2) sqrt(max sum x^2), over windows of 4 groups, bounds every subset of the terms of such a window (Cauchy-Schwarz), and
 * 2 b, 4 b, .. of 8, 16, .. groups. If no sum is above most = 2^24 - b when a window starts, none can pass 2^24 inside it, so nothing rounds.
 * This is checked before every window. A larger sum, which is rare, moves to a list in shared memory and starts again from 0. If the list
 * is full, or b too large, the warp starts afresh with the ordinary arithmetic. q4[m / 16]: the largest sum w^2 of those rows. */
struct Free16 : Fp16 {
    struct Acc { float f[8]; };
    DEV static void zero(Acc &c) {
#pragma unroll
        for (int r = 0; r < 8; r++) c.f[r] = 0.0f;
    }
    DEV static void mul(Acc &c, const Wk &a, const Xk &x, int b) {
#pragma unroll
        for (int h = 0; h < 2; h++) mma_f16(c.f + 4 * h, a.v[b][0], a.v[b][1], x.v[h][b]);
    }
    DEV static void flush(Acc &) {}
    DEV static int total(const Acc &c, int r) { return (int)c.f[r]; }
};
enum { LONG_SH = 256 + 2 * LIST + 4 }; /* ints of shared memory per warp: a tile of results, the list, its length */
template <int MT, int NT, int WM, int WN, class FIN>
__global__ void k_long(const u8 *__restrict__ W, const u8 *__restrict__ X, int KG, int mtiles, int ntiles, int zb, const int *thr, const int *q4, u32 pat, u32 zero, FIN fin) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const u32 E = pat ^ ((u32)lane & zero);
    const int mb = blockIdx.y * WM + warp % WM, mt0 = mb * MT, nt0 = ((blockIdx.z * zb + blockIdx.x) * WN + warp / WM) * NT;
    if (mt0 >= mtiles || nt0 >= ntiles) return;
    const size_t WR = (size_t)KG * Fp16::WT, XR = (size_t)KG * 2048;
    const u8 *wp = W + mt0 * WR, *xp = X + nt0 * XR;
    int *sh = (int *)SH() + warp * LONG_SH;
    Watch o;
    o.list = (int2 *)(sh + 256); o.count = sh + 256 + 2 * LIST; o.step = 4;
    if (lane == 0) *o.count = 0;
    __syncwarp();
    const int e = largest_info<NT>(fin, nt0);
    float b = sqrtf((float)red_max(lane < MT ? q4[mt0 + lane % MT] : 0) * (float)e) * 1.00001f + 2.0f; /* rounded up */
    while (o.step < KG && 2.0f * b <= 10000000.0f) { o.step *= 2; b *= 2.0f; }
    o.most = 16777216.0f - b;
    if (o.most >= 1048576.0f) {
        Free16::Acc c[MT][NT];
        Fp16::Wg w[MT];
        Fp16::Xr x[NT];
#pragma unroll
        for (int i = 0; i < MT; i++)
#pragma unroll
            for (int j = 0; j < NT; j++) Free16::zero(c[i][j]);
        End<Free16, MT, NT, FIN> end;
        end.early(fin, mt0);
        if (mm_loop<Free16, MT, NT, 0, true>(c, w, x, wp, xp, WR, XR, 0, KG, 1, E, o, nt0, fin.N)) {
            end.decide(fin, mt0, nt0);
            end.write(c, fin, mb, mt0, nt0, sh, o.list, *o.count);
            return;
        }
    }
    for (int h = 0; h < MT; h += MT / 2) {
        Fp16::Acc c[MT / 2][NT];
        Fp16::Wg w[MT / 2];
        Fp16::Xr x[NT];
#pragma unroll
        for (int i = 0; i < MT / 2; i++)
#pragma unroll
            for (int j = 0; j < NT; j++) Fp16::zero(c[i][j]);
        End<Fp16, MT / 2, NT, FIN> end;
        end.early(fin, mt0 + h);
        mm_loop<Fp16, MT / 2, NT, 0, false>(c, w, x, wp + h * WR, xp, WR, XR, 0, KG, safe_interval<MT / 2>(thr, mt0 + h, e), E, o, nt0, fin.N);
        end.decide(fin, mt0 + h, nt0);
        end.write(c, fin, mb, mt0 + h, nt0, sh, nullptr, 0);
    }
}

/* ------------------------------------------------ rows ------------------------------------------------ */
struct Cap { u8 *msg; const int *slot, *pos; int Tmax, gch, stride; }; /* packed leaf messages [slot][t][part][stride] */
/* maximum and minimum, or the sum, over all threads of the block; sh: 2 ints per warp */
DEV void block_range(int &mx, int &mn, int *sh) {
    const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    mx = red_max(mx); mn = ~red_max(~mn);
    if ((threadIdx.x & 31) == 0) { sh[2 * warp] = mx; sh[2 * warp + 1] = mn; }
    __syncthreads();
    for (int w = 0; w < nw; w++) { mx = imax(mx, sh[2 * w]); mn = imin(mn, sh[2 * w + 1]); }
    __syncthreads();
}
DEV u32 block_add(u32 v, int *sh) {
    const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = red_add(v);
    if ((threadIdx.x & 31) == 0) sh[warp] = (int)v;
    __syncthreads();
    v = 0;
    for (int w = 0; w < nw; w++) v += (u32)sh[w];
    __syncthreads();
    return v;
}
DEV int block_max(int v, int *sh) { /* v is the same in lanes 0 to 15, and in lanes 16 to 31 */
    const int warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = imax(v, __shfl_xor_sync(0xffffffffu, v, 16));
    if ((threadIdx.x & 31) == 0) sh[warp] = v;
    __syncthreads();
    for (int w = 0; w < nw; w++) v = imax(v, sh[w]);
    __syncthreads();
    return v;
}
/* 16 consecutive values (u = value + 512) of token n, column block c, as part of an operand with K columns */
DEV void put_row(u8 *X, int K, int n, int c, const int *u, int fmt) {
    u8 *p = X + (size_t)(n >> 4) * K * 32 + (size_t)c * 512;
    u32 a[4], b[4];
    if (fmt != Int8::FMT) {
        p += (n & 7) * 64 + (n >> 3 & 1) * 8;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            const u32 t = (u32)u[2 * l] | (u32)u[2 * l + 1] << 16, s = (u32)u[8 + 2 * l] | (u32)u[9 + 2 * l] << 16;
            *(uint2 *)(p + 16 * l) = make_uint2(hsub2(t | 0x64006400u, 0x66006600u), hsub2(s | 0x64006400u, 0x66006600u));
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        a[i] = b[i] = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) { a[i] |= (u32)(u[4 * i + j] & 31) << (8 * j); b[i] |= (u32)(u[4 * i + j] >> 5) << (8 * j); }
    }
    p += (n & 15) * 16;
    *(uint4 *)p = make_uint4(a[0], a[1], a[2], a[3]);
    *(uint4 *)(p + 256) = make_uint4(b[0], b[1], b[2], b[3]);
}
/* what a token contributes to info[].x: summed over its values u = x + 512, then finished by put_info */
DEV u32 info_add(int u, int fmt) { return fmt != Int8::FMT ? (u32)((u - 512) * (u - 512)) : (u32)u; }
DEV void put_info(int2 *info, u32 sum, int exponent, int fmt, int *sh) {
    if (fmt == Int8::FMT) sum = block_add(sum, sh);
    else if (fmt == Fp16::FMT) { /* the largest sum over 256 aligned columns, those of 16 threads */
#pragma unroll
        for (int s = 8; s; s >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
        sum = (u32)block_max((int)sum, sh);
    }
    if (threadIdx.x == 0) *info = make_int2(fmt == Int8::FMT ? (int)(0u - 512u * sum) : fmt == Fp16::FMT ? (int)sum : 0, exponent);
}
/* 16 values as big-endian 10-bit fields, most significant bit first: 20 bytes. u = value + 512, so the field is u ^ 512. */
DEV void put_fields10(u8 *dst, const int *u) {
    u32 f[16];
#pragma unroll
    for (int i = 0; i < 16; i++) f[i] = (u32)(u[i] ^ 512);
    u32 *d = (u32 *)dst;
    d[0] = BSWAP32(f[0] << 22 | f[1] << 12 | f[2] << 2 | f[3] >> 8);
    d[1] = BSWAP32(f[3] << 24 | f[4] << 14 | f[5] << 4 | f[6] >> 6);
    d[2] = BSWAP32(f[6] << 26 | f[7] << 16 | f[8] << 6 | f[9] >> 4);
    d[3] = BSWAP32(f[9] << 28 | f[10] << 18 | f[11] << 8 | f[12] >> 2);
    d[4] = BSWAP32(f[12] << 30 | f[13] << 20 | f[14] << 10 | f[15]);
}
DEV void capture16(const Cap &c, int n, int chunk, const int *u, int so, int gs) {
    if (!c.msg) return;
    const int part = chunk / c.gch, in = chunk % c.gch;
    u8 *m = c.msg + (((size_t)c.slot[n] * c.Tmax + c.pos[n]) * 4 + part) * c.stride;
    put_fields10(m + in * 20, u);
    if (in == 0) { /* the tail: s_o, g*, 0, 0 in 10 bits each */
        u32 *t = (u32 *)(m + c.gch * 20);
        t[0] = BSWAP32((u32)so << 22 | (u32)gs << 12);
        t[1] = 0;
    }
}

/* The memory is idle while a decode step runs its short row kernels. They get extra blocks, which read the first bytes of the next
 * weight matrix; these land in the L2 cache, where the matrix product that follows finds them. */
struct Pre { const u8 *w; size_t bytes; int rows, blocks; u32 *never; };
DEV bool prefetch(const Pre &p) {
    const int b = blockIdx.x - p.rows;
    if (b < 0) return false;
    const size_t step = (size_t)p.blocks * blockDim.x * 32; /* one load per sector of 32 bytes */
    u32 s = 0;
#pragma unroll 4
    for (size_t i = ((size_t)b * blockDim.x + threadIdx.x) * 32; i < p.bytes; i += step) s ^= *(const u32 *)(p.w + i);
    if (p.never) *p.never = s; /* a null pointer; keeps the loads alive */
    return true;
}

__global__ void k_embed(int *x, const int *E, const int *tok, const int *slot, const int *last, int N, int d) {
    const int n = blockIdx.x;
    int t = tok[n];
    if (t < 0) t = last[slot[n]];
    for (int i = threadIdx.x * 4; i < d; i += blockDim.x * 4) *(int4 *)(x + (size_t)n * d + i) = *(const int4 *)(E + (size_t)t * d + i);
}

/* RMS normalisation of row sel[r] (or r) with a per-token shift; one block per row, one thread per 16 values */
__global__ void k_norm(const int *x, const int *sel, int d, int act, u8 *X, int fmt, int2 *info, Cap cap, Pre pre) {
    if (prefetch(pre)) return;
    const int r = blockIdx.x, n = sel ? sel[r] : r, c = threadIdx.x;
    int *sh = (int *)SH();
    int v[16], mx = -2147483647 - 1, mn = 2147483647;
    const bool on = c * 16 < d;
    if (on) {
        const int4 *p = (const int4 *)(x + (size_t)n * d) + c * 4;
#pragma unroll
        for (int i = 0; i < 4; i++) { const int4 a = p[i]; v[4 * i] = a.x; v[4 * i + 1] = a.y; v[4 * i + 2] = a.z; v[4 * i + 3] = a.w; }
#pragma unroll
        for (int i = 0; i < 16; i++) { mx = imax(mx, v[i]); mn = imin(mn, v[i]); }
    }
    block_range(mx, mn, sh);
    const int s1 = minshift(mx, mn, 10), half = s1 ? 1 << (s1 - 1) : 0;
    u32 S = 0;
    if (on) {
#pragma unroll
        for (int i = 0; i < 16; i++) { const int q = (v[i] + half) >> s1; S += (u32)(q * q); }
    }
    int mant, k;
    S = block_add(S, sh);
    rsqrt_int(S, d, &mant, &k);
    const int s = minshift(mx * mant, mn * mant, act), hs = s ? 1 << (s - 1) : 0;
    u32 sum = 0;
    if (on) {
        int u[16];
#pragma unroll
        for (int i = 0; i < 16; i++) { u[i] = ((v[i] * mant + hs) >> s) + 512; sum += info_add(u[i], fmt); }
        if (X) put_row(X, d, r, c, u, fmt);
        capture16(cap, n, c, u, 0, 0);
    }
    if (X) put_info(info + r, sum, k - s1 + s, fmt, sh);
}

/* ------------------------------------------------ attention ------------------------------------------------ */
/* One value u = k + 2048 or v + 512 is stored as its low byte and, apart from it, its remaining 4 or 2 bits.
 *   K tile, 32 keys: low bytes of key t at t * 64 + [l][et][j] for value e = 16 et + 4 l + j; at 2048 + t * 32 + [l][et % 2][j] the
 *     upper bits, low nibble for et < 2, high nibble for et >= 2. Lane 4 g + l so finds key 8 kb + g, columns 16 et + 4 l .. + 3.
 *   V tile, 2 x 16 keys of 1280 bytes: low bytes at [eb / 4][4 g + l][eb % 4][j] for value e = 8 eb + g; at 1024 + [4 g + l][eb % 2][j]
 *     the upper bits, 2 bits for each eb / 2. The key inside the 16 is 2 l + (j & 1) + 8 (j >> 1): the order in which the scores of a
 *     lane come out of the tensor core, so that probabilities go from its registers straight into the next product. */
struct Row {
    const int16_t *y, *cs, *sn, *etab;
    const int *slot, *pos, *sel;
    u8 *Kc, *Vc, *X;
    int2 *info;
    int *av, *qo;  /* the mix before requantisation and the rotated queries: written if not null (tests; rows too long for one block) */
    Cap cap;
    int H, KV, gh, Tmax, shq, shk, qlo, qhi, shidx, idxb, prob, act, fmt, T32;
};
/* 16 values e = 16 et + 4 l + j of one rotated head; y, cs, sn start at its value 0 */
DEV void rot16(const int16_t *y, const int16_t *cs, const int16_t *sn, int l, int sh, int lo, int hi, int *o) {
#pragma unroll
    for (int et = 0; et < 2; et++) {
        const int i = 16 * et + 4 * l;
        const uint2 y0 = *(const uint2 *)(y + i), y1 = *(const uint2 *)(y + i + 32), c0 = *(const uint2 *)(cs + i), c1 = *(const uint2 *)(cs + i + 32);
        const uint2 s0 = *(const uint2 *)(sn + i), s1 = *(const uint2 *)(sn + i + 32);
#pragma unroll
        for (int j = 0; j < 4; j++) {
#define I16(p) ((int)(((j < 2 ? p.x : p.y) >> (16 * (j & 1))) << 16) >> 16)
            const int p = I16(y0), q = I16(y1);
            o[4 * et + j] = rs_clamp(p * I16(c0) - q * I16(s0), sh, lo, hi);
            o[4 * et + 8 + j] = rs_clamp(q * I16(c1) + p * I16(s1), sh, lo, hi);
#undef I16
        }
    }
}
/* the key and the value of row n in one group; run by one warp */
DEV void put_kv(const Row &a, int n, int grp) {
    const int lane = threadIdx.x & 31, g = lane >> 2, l = lane & 3, pos = a.pos[n], t = pos & 31;
    const int16_t *y = a.y + (size_t)n * (a.H + 2 * a.KV) * 64;
    const size_t tile = ((size_t)a.slot[n] * a.KV + grp) * (a.Tmax >> 5) + (pos >> 5);
    if (g == 0) {
        int k[16];
        rot16(y + (a.H + grp) * 64, a.cs + pos * 64, a.sn + pos * 64, l, a.shk, a.qlo, a.qhi, k);
        u32 A[4] = {0, 0, 0, 0}, B[2] = {0, 0};
#pragma unroll
        for (int et = 0; et < 4; et++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const u32 u = (u32)(k[4 * et + j] + 2048);
                A[et] |= (u & 255) << (8 * j);
                B[et & 1] |= (u >> 8) << (8 * j + (et & 2) * 2);
            }
        u8 *p = a.Kc + tile * KTILE;
        *(uint4 *)(p + t * 64 + l * 16) = make_uint4(A[0], A[1], A[2], A[3]);
        *(uint2 *)(p + 2048 + t * 32 + l * 8) = make_uint2(B[0], B[1]);
    }
    if (l < 2) {
        u8 *p = a.Vc + tile * VTILE + (t >> 4) * 1280;
        const int lt = 4 * g + ((t >> 1) & 3), jt = (t & 1) + ((t >> 3) & 1) * 2;
        u32 hi = 0;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int eb = l + 2 * q;
            const u32 u = (u32)(y[(a.H + a.KV + grp) * 64 + 8 * eb + g] + 512);
            p[(eb >> 2) * 512 + lt * 16 + (eb & 3) * 4 + jt] = (u8)u;
            hi |= (u >> 8) << (2 * q);
        }
        p[1024 + lt * 8 + l * 4 + jt] = (u8)hi;
    }
}
__global__ void k_kv(Row a) { put_kv(a, blockIdx.x, threadIdx.x >> 5); }

/* The end of a row: requantise the mix of all heads: s_o, the lowest group that needs it, the operand of W_o, and the captured row.
 * Thread c has the 16 values v of columns 16 c. sh: 2 KV + 3 ints per warp. */
DEV void finish_row(const int *v, bool on, int c, int n, int od, int KV, int act, u8 *X, int fmt, int2 *info, const Cap &cap, int *sh) {
    const int warp = c >> 5, nw = blockDim.x >> 5, gch = od / KV / 16, g = c / gch;
    int mx = -2147483647 - 1, mn = 2147483647;
    if (on) {
#pragma unroll
        for (int i = 0; i < 16; i++) { mx = imax(mx, v[i]); mn = imin(mn, v[i]); }
    }
    for (int j = 0; j < KV; j++) {
        const int a = red_max(on && g == j ? mx : -2147483647 - 1), b = red_max(on && g == j ? ~mn : -2147483647 - 1);
        if ((c & 31) == 0) { sh[(warp * KV + j) * 2] = a; sh[(warp * KV + j) * 2 + 1] = b; }
    }
    __syncthreads();
    int so = 0, gs = 0;
    for (int j = 0; j < KV; j++) { /* s_o of the row is the largest shift any group needs; the first group to reach it is g* */
        int a = -2147483647 - 1, b = a;
        for (int w = 0; w < nw; w++) { a = imax(a, sh[(w * KV + j) * 2]); b = imax(b, sh[(w * KV + j) * 2 + 1]); }
        const int s = minshift(a, ~b, act);
        if (s > so) { so = s; gs = j; }
    }
    __syncthreads();
    const int hs = so ? 1 << (so - 1) : 0;
    u32 sum = 0;
    if (on) {
        int u[16];
#pragma unroll
        for (int i = 0; i < 16; i++) { u[i] = ((v[i] + hs) >> so) + 512; sum += info_add(u[i], fmt); }
        put_row(X, od, n, c, u, fmt);
        capture16(cap, n, c, u, so, gs);
    }
    put_info(info + n, sum, so, fmt, sh);
}
/* the same for a mix that lies in memory */
__global__ void k_orow(const int *av, const int *sel, int od, int KV, int act, u8 *X, int fmt, int2 *info, Cap cap) {
    const int n = sel ? sel[blockIdx.x] : blockIdx.x, c = threadIdx.x;
    const bool on = c * 16 < od;
    int v[16];
    if (on) {
        const int4 *p = (const int4 *)(av + (size_t)n * od) + c * 4;
#pragma unroll
        for (int i = 0; i < 4; i++) { const int4 a = p[i]; v[4 * i] = a.x; v[4 * i + 1] = a.y; v[4 * i + 2] = a.z; v[4 * i + 3] = a.w; }
    }
    finish_row(v, on, c, n, od, KV, act, X, fmt, info, cap, (int *)SH());
}

/* Maximum or sum of a value over the 4 lanes of its head and, if WP warps share the keys, over those. red: 8 ints per warp */
template <int WP, bool MAX> DEV int head_red(int v, int *red, int warp, int part, int g, int l) {
#pragma unroll
    for (int s = 2; s; s >>= 1) { const int o = __shfl_xor_sync(0xffffffffu, v, s); v = MAX ? imax(v, o) : v + o; }
    if (WP > 1) {
        if (l == 0) red[warp * 8 + g] = v;
        __syncthreads();
        v = red[(warp - part) * 8 + g];
#pragma unroll
        for (int p = 1; p < WP; p++) { const int o = red[(warp - part + p) * 8 + g]; v = MAX ? imax(v, o) : v + o; }
    }
    return v;
}
struct KTile { u32 lo[4][4], hi[4][2]; };
DEV void load_k(KTile &k, const u8 *p, int lane) {
#pragma unroll
    for (int b = 0; b < 4; b++) {
        const uint4 a = *(const uint4 *)(p + b * 512 + lane * 16);
        const uint2 h = *(const uint2 *)(p + 2048 + b * 256 + lane * 8);
        k.lo[b][0] = a.x; k.lo[b][1] = a.y; k.lo[b][2] = a.z; k.lo[b][3] = a.w; k.hi[b][0] = h.x; k.hi[b][1] = h.y;
    }
}
struct VTile { u32 lo[2][8], hi[2][2]; };
DEV void load_v(VTile &v, const u8 *p, int lane) {
#pragma unroll
    for (int b = 0; b < 2; b++) {
        const uint4 a = *(const uint4 *)(p + b * 1280 + lane * 16), c = *(const uint4 *)(p + b * 1280 + 512 + lane * 16);
        const uint2 h = *(const uint2 *)(p + b * 1280 + 1024 + lane * 8);
        v.lo[b][0] = a.x; v.lo[b][1] = a.y; v.lo[b][2] = a.z; v.lo[b][3] = a.w; v.lo[b][4] = c.x; v.lo[b][5] = c.y; v.lo[b][6] = c.z; v.lo[b][7] = c.w;
        v.hi[b][0] = h.x; v.hi[b][1] = h.y;
    }
}
DEV int comb64(int l, int h, int s) { return (int)(4032u * (u32)h + 64u * (u32)s - 63u * (u32)l); } /* 4096 hh + 64 (ss - hh - ll) + ll */

/* Attention of one row over keys 0..pos and the requantisation of its result. A block holds U groups of 8 heads with WP warps each;
 * lane 4 g + l works for head g. Queries have signed digits (q = 64 q1 + q0, 0 <= q0 < 64), keys the unsigned ones of k + 2048, which
 * adds 2048 sum(q) to every score of a head: a constant that leaves the softmax alone. KW: the row first writes its own key and value
 * (allowed if no other row of the launch reads them). */
template <int WP, int KW>
__global__ void k_row(Row a) {
    const int n = a.sel ? a.sel[blockIdx.x] : blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, l = lane & 3;
    const int U = (blockDim.x >> 5) / WP, u = warp / WP, part = warp % WP, grp = blockIdx.y * U + u, pos = a.pos[n], S = pos + 1, T32 = (S + 31) >> 5, od = a.H * 64;
    const size_t cell = ((size_t)a.slot[n] * a.KV + grp) * (a.Tmax >> 5);
    const u8 *Kc = a.Kc + cell * KTILE, *Vc = a.Vc + cell * VTILE;
    if (KW) {
        if (part == 0) put_kv(a, n, grp);
        __syncthreads();
    }
    u32 q0[4], q1[4], qs[4];
    {
        int q[16];
#pragma unroll
        for (int i = 0; i < 16; i++) q[i] = 0;
        if (g < a.gh) {
            const int h = grp * a.gh + g;
            rot16(a.y + ((size_t)n * (a.H + 2 * a.KV) + h) * 64, a.cs + pos * 64, a.sn + pos * 64, l, a.shq, a.qlo, a.qhi, q);
            if (a.qo && part == 0) for (int i = 0; i < 16; i++) a.qo[((size_t)n * a.H + h) * 64 + (i >> 2) * 16 + 4 * l + (i & 3)] = q[i];
        }
#pragma unroll
        for (int et = 0; et < 4; et++) {
            q0[et] = q1[et] = qs[et] = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int v = q[4 * et + j], d0 = v & 63, d1 = v >> 6;
                q0[et] |= (u32)d0 << (8 * j); q1[et] |= (u32)(d1 & 255) << (8 * j); qs[et] |= (u32)((d0 + d1) & 255) << (8 * j);
            }
        }
    }
    /* Shared memory, first use: scores [U][T32][2][32 lanes][4], each tile written and read by one warp, and behind them, if WP > 1, two
     * tables of 8 ints per warp for the reductions. A score is at most 64 * 2^11 * 2^12 = 2^29 in size. Keys that do not exist get FAR, which is
     * so low that they fall on entry 0 of the table of exponentials, and that is 0 (ivg_table and ivg_shifts check both). */
    enum { FAR = -(1 << 30) };
    int4 *A = (int4 *)SH() + (size_t)u * a.T32 * 64 + lane;
    int *red = (int *)SH() + U * a.T32 * 256;
    int mx = -2147483647 - 1;
    {
        KTile k, kn;
        if (part < T32) load_k(k, Kc + part * KTILE, lane);
        for (int st = part; st < T32; st += WP) {
            if (st + WP < T32) load_k(kn, Kc + (st + WP) * KTILE, lane);
            int cl[4][2], ch[4][2], cs[4][2];
#pragma unroll
            for (int b = 0; b < 4; b++) cl[b][0] = cl[b][1] = ch[b][0] = ch[b][1] = cs[b][0] = cs[b][1] = 0;
#pragma unroll
            for (int et = 0; et < 4; et++)
#pragma unroll
                for (int b = 0; b < 4; b++) {
                    const u32 p = k.lo[b][et], h = k.hi[b][et & 1];
                    const u32 lo = p & 0x3f3f3f3fu, hi = ((p >> 6) & 0x03030303u) | ((et < 2 ? h << 2 : h >> 2) & 0x3c3c3c3cu);
                    mma_s8(cl[b], q0[et], lo); mma_s8(ch[b], q1[et], hi); mma_s8(cs[b], qs[et], lo + hi);
                }
            int w[8];
#pragma unroll
            for (int r = 0; r < 8; r++) {
                w[r] = st * 32 + 8 * (r >> 1) + 2 * l + (r & 1) < S ? comb64(cl[r >> 1][r & 1], ch[r >> 1][r & 1], cs[r >> 1][r & 1]) : (int)FAR;
                mx = imax(mx, w[r]);
            }
            A[st * 64] = make_int4(w[0], w[1], w[2], w[3]); A[st * 64 + 32] = make_int4(w[4], w[5], w[6], w[7]);
            k = kn;
        }
    }
    VTile v, vn;
    if (part < T32) load_v(v, Vc + part * VTILE, lane); /* on its way while the softmax runs */
    mx = head_red<WP, true>(mx, red, warp, part, g, l);
    const int lim = (1 << a.idxb) - 1, off = (a.shidx ? 1 << (a.shidx - 1) : 0) - mx; /* w + off = w - mx + half, between -2^31 and half */
    int tot = 0;
    for (int st = part; st < T32; st += WP) {
#pragma unroll
        for (int z = 0; z < 2; z++) {
            const int4 q = A[st * 64 + 32 * z];
            int w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int e = a.etab[imax((w[r] + off) >> a.shidx, -lim) + lim]; /* w <= mx: never above entry lim */
                tot += e; w[r] = e;
            }
            A[st * 64 + 32 * z] = make_int4(w[0], w[1], w[2], w[3]);
        }
    }
    tot = head_red<WP, false>(tot, red + (blockDim.x >> 5) * 8, warp, part, g, l);
    /* p = floor((e 2^(prob+1) + tot) / (2 tot)), which is 0 for e = 0; u = v + 512, so 512 sum(p) is subtracted at the end */
    const Inverse D = inverse(2u * (u32)imax(tot, 1));
    int sp = 0, ml[8][2], mh[8][2], ms[8][2];
#pragma unroll
    for (int b = 0; b < 8; b++) ml[b][0] = ml[b][1] = mh[b][0] = mh[b][1] = ms[b][0] = ms[b][1] = 0;
    {
        for (int st = part; st < T32; st += WP) {
            if (st + WP < T32) load_v(vn, Vc + (st + WP) * VTILE, lane);
#pragma unroll
            for (int z = 0; z < 2; z++) {
                const int4 w = A[st * 64 + 32 * z];
                const int e[4] = {w.x, w.y, w.z, w.w};
                u32 p0 = 0, p1 = 0;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int p = div_by(((u32)e[j] << (a.prob + 1)) + (u32)tot, D);
                    sp += p; p0 |= (u32)(p & 63) << (8 * j); p1 |= (u32)(p >> 6) << (8 * j);
                }
                const u32 ps = p0 + p1;
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    const u32 x = v.lo[z][b], lo = x & 0x3f3f3f3fu, hi = ((x >> 6) & 0x03030303u) | ((v.hi[z][b & 1] >> (2 * (b >> 1))) & 0x03030303u) << 2;
                    mma_s8(ml[b], p0, lo); mma_s8(mh[b], p1, hi); mma_s8(ms[b], ps, lo + hi);
                }
            }
            v = vn;
        }
    }
#pragma unroll
    for (int s = 2; s; s >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, s);
    __syncthreads(); /* everybody has read its scores. Second use: the partial mixes [WP][U][gh][64], sum(p) of 8 heads per warp, finish_row's table */
    int *R = (int *)SH(), *SP = R + WP * U * a.gh * 64;
    if (l == 0) SP[warp * 8 + g] = sp;
    if (g < a.gh) {
        int *r = R + ((part * U + u) * a.gh + g) * 64 + 2 * l;
#pragma unroll
        for (int b = 0; b < 8; b++) *(int2 *)(r + 8 * b) = make_int2(comb64(ml[b][0], mh[b][0], ms[b][0]), comb64(ml[b][1], mh[b][1], ms[b][1]));
    }
    __syncthreads();
    const int h = tid >> 2; /* from here on thread c = tid has columns 16 c .. 16 c + 15 of the block's heads */
    const bool on = h < U * a.gh;
    int m[16];
    if (on) {
        u32 t[16], off = 0;
#pragma unroll
        for (int i = 0; i < 16; i++) t[i] = 0;
#pragma unroll
        for (int p = 0; p < WP; p++) {
            const int4 *r = (const int4 *)(R + (p * U * a.gh + h) * 64 + (tid & 3) * 16);
#pragma unroll
            for (int i = 0; i < 4; i++) { const int4 x = r[i]; t[4 * i] += (u32)x.x; t[4 * i + 1] += (u32)x.y; t[4 * i + 2] += (u32)x.z; t[4 * i + 3] += (u32)x.w; }
            off += (u32)SP[(h / a.gh * WP + p) * 8 + h % a.gh];
        }
#pragma unroll
        for (int i = 0; i < 16; i++) m[i] = (int)(t[i] - 512u * off);
        if (a.av) for (int i = 0; i < 16; i++) a.av[(size_t)n * od + (blockIdx.y * U * a.gh * 4 + tid) * 16 + i] = m[i];
    }
    if (a.X) finish_row(m, on, tid, n, od, a.KV, a.act, a.X, a.fmt, a.info, a.cap, SP + (blockDim.x >> 5) * 8);
}
/* bytes of shared memory k_row needs */
static int row_shared(int U, int WP, int KV, int gh, int T32) { return std::max(U * T32 * 1024 + (WP > 1 ? U * WP * 64 : 0), U * WP * (gh * 256 + (8 + 2 * KV + 3) * 4)); }

static int act_shared(int threads) { return threads / 2 + 2048; }
/* gated activation, Hadamard transform in blocks of hb, requantisation. One thread per 16 values, one warp per 512. */
__global__ void k_act(const int16_t *y, const int16_t *silu, int f, int hb, int act, u8 *X, int fmt, int2 *info, Pre pre) {
    if (prefetch(pre)) return;
    const int n = blockIdx.x, c = threadIdx.x;
    const bool on = c * 16 < f;
    int16_t *tab = (int16_t *)(SH() + 16 * (blockDim.x >> 5)); /* the table in shared memory, which serves scattered reads faster than L1 */
    for (int i = c; i < 256; i += blockDim.x) ((uint2 *)tab)[i] = ((const uint2 *)silu)[i];
    uint4 g[2], w[2];
    if (on) {
        const uint4 *p = (const uint4 *)(y + (size_t)n * 2 * f) + 2 * c, *q = (const uint4 *)(y + ((size_t)n * 2 + 1) * f) + 2 * c;
        g[0] = p[0]; g[1] = p[1]; w[0] = q[0]; w[1] = q[1];
    }
    __syncthreads();
    int v[16];
    if (on) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
#define I32(a) (i % 4 == 0 ? a[i >> 2].x : i % 4 == 1 ? a[i >> 2].y : i % 4 == 2 ? a[i >> 2].z : a[i >> 2].w)
            const u32 a = I32(g), b = I32(w);
#undef I32
            v[2 * i] = (int)tab[((int)(a << 16) >> 16) + 512] * ((int)(b << 16) >> 16);
            v[2 * i + 1] = (int)tab[((int)a >> 16) + 512] * ((int)b >> 16);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] = 0;
    }
#pragma unroll
    for (int len = 1; len < 16; len <<= 1)
#pragma unroll
        for (int i = 0; i < 16; i++) if (!(i & len)) { const int p = v[i], q = v[i + len]; v[i] = p + q; v[i + len] = p - q; }
    for (int b = 1; 16 * b < hb; b <<= 1) {
        const int sg = (c & b) != 0 ? -1 : 1;
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] = __shfl_xor_sync(0xffffffffu, v[i], b) + v[i] * sg;
    }
    int mx = -2147483647 - 1, mn = 2147483647;
    if (on) {
#pragma unroll
        for (int i = 0; i < 16; i++) { mx = imax(mx, v[i]); mn = imin(mn, v[i]); }
    }
    block_range(mx, mn, (int *)SH());
    const int s = minshift(mx, mn, act), hs = s ? 1 << (s - 1) : 0;
    u32 sum = 0;
    if (on) {
        int u[16];
#pragma unroll
        for (int i = 0; i < 16; i++) { u[i] = ((v[i] + hs) >> s) + 512; sum += info_add(u[i], fmt); }
        put_row(X, f, n, c, u, fmt);
    }
    put_info(info + n, sum, s, fmt, (int *)SH());
}

/* greedy token of each row: largest key of all blocks */
__global__ void k_argmax(const i64 *v, int nb, const int *sel, const int *slot, int *arg, int *last) {
    const int r = blockIdx.x;
    i64 b = -((i64)1 << 62);
    for (int i = threadIdx.x; i < nb; i += 32) { const i64 k = v[(size_t)r * nb + i]; if (k > b) b = k; }
#pragma unroll
    for (int s = 16; s; s >>= 1) { const i64 o = __shfl_xor_sync(0xffffffffu, b, s); if (o > b) b = o; }
    if (threadIdx.x == 0) {
        const int m = (1 << 20) - 1 - (int)(b & ((1 << 20) - 1));
        arg[r] = m;
        last[slot[sel ? sel[r] : r]] = m;
    }
}

/* ------------------------------------------------ keccak-256 and the trace tree ------------------------------------------------ */
HD u64 rol64(u64 a, int n) { return (a << n) | (a >> (64 - n)); }
#define KROW(E, e, a, r0, b, r1, c, r2, d, r3, f, r4)                                                             \
    do {                                                                                                          \
        const u64 b0 = r0 ? rol64(a, r0 ? r0 : 1) : (a), b1 = rol64(b, r1), b2 = rol64(c, r2), b3 = rol64(d, r3), b4 = rol64(f, r4); \
        E[e] = b0 ^ (~b1 & b2); E[e + 1] = b1 ^ (~b2 & b3); E[e + 2] = b2 ^ (~b3 & b4); E[e + 3] = b3 ^ (~b4 & b0); E[e + 4] = b4 ^ (~b0 & b1); \
    } while (0)
#define RC_LIST {0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL, 0x000000000000808bULL, \
    0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL, 0x0000000000000088ULL,             \
    0x0000000080008009ULL, 0x000000008000000aULL, 0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,             \
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,             \
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL}
static const u64 RC_HOST[24] = RC_LIST;
#ifndef EMU
static __constant__ const u64 RC_DEV[24] = RC_LIST;
#endif
HD void keccakf(u64 *A) {
    u64 E[25];
    for (int r = 0; r < 24; r++) {
        const u64 C0 = A[0] ^ A[5] ^ A[10] ^ A[15] ^ A[20], C1 = A[1] ^ A[6] ^ A[11] ^ A[16] ^ A[21], C2 = A[2] ^ A[7] ^ A[12] ^ A[17] ^ A[22];
        const u64 C3 = A[3] ^ A[8] ^ A[13] ^ A[18] ^ A[23], C4 = A[4] ^ A[9] ^ A[14] ^ A[19] ^ A[24];
        const u64 D0 = C4 ^ rol64(C1, 1), D1 = C0 ^ rol64(C2, 1), D2 = C1 ^ rol64(C3, 1), D3 = C2 ^ rol64(C4, 1), D4 = C3 ^ rol64(C0, 1);
        KROW(E, 0, A[0] ^ D0, 0, A[6] ^ D1, 44, A[12] ^ D2, 43, A[18] ^ D3, 21, A[24] ^ D4, 14);
        KROW(E, 5, A[3] ^ D3, 28, A[9] ^ D4, 20, A[10] ^ D0, 3, A[16] ^ D1, 45, A[22] ^ D2, 61);
        KROW(E, 10, A[1] ^ D1, 1, A[7] ^ D2, 6, A[13] ^ D3, 25, A[19] ^ D4, 8, A[20] ^ D0, 18);
        KROW(E, 15, A[4] ^ D4, 27, A[5] ^ D0, 36, A[11] ^ D1, 10, A[17] ^ D2, 15, A[23] ^ D3, 56);
        KROW(E, 20, A[2] ^ D2, 62, A[8] ^ D3, 55, A[14] ^ D4, 39, A[15] ^ D0, 41, A[21] ^ D1, 2);
#if defined(__CUDA_ARCH__)
        E[0] ^= RC_DEV[r];
#else
        E[0] ^= RC_HOST[r];
#endif
#pragma unroll
        for (int i = 0; i < 25; i++) A[i] = E[i];
    }
}
HD void node4(const u64 *c /* 16 words */, u64 *out) {
    u64 A[25];
#pragma unroll
    for (int i = 0; i < 16; i++) A[i] = c[i];
#pragma unroll
    for (int i = 16; i < 25; i++) A[i] = 0;
    A[16] = 0x8000000000000001ULL; /* 128 bytes, then 0x01 .. 0x80 in the last lane of the rate */
    keccakf(A);
#pragma unroll
    for (int i = 0; i < 4; i++) out[i] = A[i];
}
DEV u64 bswap64d(u64 v) { return (u64)BSWAP32((u32)v) << 32 | BSWAP32((u32)(v >> 32)); }

/* leaves of K and V: thread i = (request, layer, kind * 4 + group, t). dig [r][l][8][cap][4 words] */
struct LeafKV { const u8 *Kc, *Vc; const int *rs; u64 *dig; int L, KV, B, Tmax, n; };
__global__ void k_leaf_kv(LeafKV a, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = i % a.n, j = i / a.n, tr = j % (2 * a.KV), rl = j / (2 * a.KV), l = rl % a.L, r = rl / a.L;
    const int w = tr / a.KV, g = tr % a.KV;
    const size_t tile = (((size_t)l * a.B + a.rs[r]) * a.KV + g) * (a.Tmax / 32) + (t >> 5);
    u64 A[25];
#pragma unroll
    for (int q = 0; q < 25; q++) A[q] = 0;
    if (w == 0) { /* 64 fields of 12 bits: 96 bytes. 16 fields = 3 words */
        const u8 *p = a.Kc + tile * KTILE;
        u32 lo[4][4], hi[4][2];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint4 x = *(const uint4 *)(p + (t & 31) * 64 + q * 16);
            const uint2 y = *(const uint2 *)(p + 2048 + (t & 31) * 32 + q * 8);
            lo[q][0] = x.x; lo[q][1] = x.y; lo[q][2] = x.z; lo[q][3] = x.w; hi[q][0] = y.x; hi[q][1] = y.y;
        }
#pragma unroll
        for (int e = 0; e < 4; e++) {
            u32 f[16];
#pragma unroll
            for (int q = 0; q < 16; q++) f[q] = (((lo[q >> 2][e] >> (8 * (q & 3))) & 255) | ((hi[q >> 2][e & 1] >> (8 * (q & 3) + 4 * (e >> 1))) & 15) << 8) ^ 2048;
            const u64 b0 = (u64)f[0] << 52 | (u64)f[1] << 40 | (u64)f[2] << 28 | (u64)f[3] << 16 | (u64)f[4] << 4 | f[5] >> 8;
            const u64 b1 = (u64)f[5] << 56 | (u64)f[6] << 44 | (u64)f[7] << 32 | (u64)f[8] << 20 | (u64)f[9] << 8 | f[10] >> 4;
            const u64 b2 = (u64)f[10] << 60 | (u64)f[11] << 48 | (u64)f[12] << 36 | (u64)f[13] << 24 | (u64)f[14] << 12 | f[15];
            A[3 * e] = bswap64d(b0); A[3 * e + 1] = bswap64d(b1); A[3 * e + 2] = bswap64d(b2);
        }
        A[12] = 1;
    } else { /* 64 fields of 10 bits: 80 bytes. 32 fields = 5 words */
        const u8 *p = a.Vc + tile * VTILE + ((t >> 4) & 1) * 1280;
        const int lt = (t >> 1) & 3, sh = 8 * ((t & 1) + ((t >> 3) & 1) * 2);
        u32 f[64];
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const uint4 x = *(const uint4 *)(p + (4 * q + lt) * 16), y = *(const uint4 *)(p + 512 + (4 * q + lt) * 16);
            const uint2 z = *(const uint2 *)(p + 1024 + (4 * q + lt) * 8);
            const u32 lo[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w}, hi[2] = {z.x, z.y};
#pragma unroll
            for (int eb = 0; eb < 8; eb++) f[8 * eb + q] = (((lo[eb] >> sh) & 255) | ((hi[eb & 1] >> (sh + 2 * (eb >> 1))) & 3) << 8) ^ 512;
        }
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const u32 *h = f + 32 * e;
            const u64 b0 = (u64)h[0] << 54 | (u64)h[1] << 44 | (u64)h[2] << 34 | (u64)h[3] << 24 | (u64)h[4] << 14 | (u64)h[5] << 4 | h[6] >> 6;
            const u64 b1 = (u64)h[6] << 58 | (u64)h[7] << 48 | (u64)h[8] << 38 | (u64)h[9] << 28 | (u64)h[10] << 18 | (u64)h[11] << 8 | h[12] >> 2;
            const u64 b2 = (u64)h[12] << 62 | (u64)h[13] << 52 | (u64)h[14] << 42 | (u64)h[15] << 32 | (u64)h[16] << 22 | (u64)h[17] << 12 | (u64)h[18] << 2 | h[19] >> 8;
            const u64 b3 = (u64)h[19] << 56 | (u64)h[20] << 46 | (u64)h[21] << 36 | (u64)h[22] << 26 | (u64)h[23] << 16 | (u64)h[24] << 6 | h[25] >> 4;
            const u64 b4 = (u64)h[25] << 60 | (u64)h[26] << 50 | (u64)h[27] << 40 | (u64)h[28] << 30 | (u64)h[29] << 20 | (u64)h[30] << 10 | h[31];
            A[5 * e] = bswap64d(b0); A[5 * e + 1] = bswap64d(b1); A[5 * e + 2] = bswap64d(b2); A[5 * e + 3] = bswap64d(b3); A[5 * e + 4] = bswap64d(b4);
        }
        A[10] = 1;
    }
    A[16] ^= 0x8000000000000000ULL;
    keccakf(A);
    u64 *o = a.dig + (((size_t)r * a.L + l) * 8 + w * 4 + g) * a.n * 4 + (size_t)t * 4;
#pragma unroll
    for (int q = 0; q < 4; q++) o[q] = A[q];
}
/* leaves of attention outputs (l < L) and of the final row (l = L) from their packed messages. dig [r][l][4 n][4 words] */
struct LeafO { const u8 *O, *HF; const int *rs; u64 *dig; int L, KV, B, Tmax, n, bytes, stride; };
__global__ void k_leaf_o(LeafO a, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = i % (4 * a.n), rl = i / (4 * a.n), l = rl % (a.L + 1), r = rl / (a.L + 1), t = c >> 2, part = c & 3;
    u64 *o = a.dig + (size_t)i * 4;
    if (part >= a.KV) {
#pragma unroll
        for (int q = 0; q < 4; q++) o[q] = 0;
        return;
    }
    const u8 *base = l < a.L ? a.O + (size_t)l * a.B * a.Tmax * 4 * a.stride : a.HF;
    const u64 *m = (const u64 *)(base + (((size_t)a.rs[r] * a.Tmax + t) * 4 + part) * a.stride);
    u64 A[25];
#pragma unroll
    for (int q = 0; q < 25; q++) A[q] = 0;
    const int full = a.bytes / 136, rest = a.bytes % 136;
    for (int b = 0; b <= full; b++, m += 17) { /* one permutation in the code, all indices constant: the state stays in registers */
        const bool last = b == full;
#pragma unroll
        for (int q = 0; q < 17; q++) {
            u64 w = !last || q < (rest + 7) / 8 ? m[q] : 0; /* bytes after the message are zero in the capture buffer */
            if (last && q == rest >> 3) w ^= (u64)1 << (8 * (rest & 7));
            A[q] ^= w;
        }
        if (last) A[16] ^= 0x8000000000000000ULL;
        keccakf(A);
    }
#pragma unroll
    for (int q = 0; q < 4; q++) o[q] = A[q];
}
/* one level of `trees` equal trees: ceil(cnt / 4) parents each; missing children are the empty subtree z */
__global__ void k_level(const u64 *in, u64 *out, int trees, int cnt, const u64 *z) {
    const int up = (cnt + 3) >> 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= trees * up) return;
    const int t = i / up, p = i % up;
    u64 c[16];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const u64 *s = 4 * p + j < cnt ? in + ((size_t)t * cnt + 4 * p + j) * 4 : z;
#pragma unroll
        for (int q = 0; q < 4; q++) c[4 * j + q] = s[q];
    }
    node4(c, out + (size_t)i * 4);
}
/* the node of each layer from its K, V (roots of the groups) and O quadrants; layer L has only the last. */
__global__ void k_layer(const u64 *kv, const u64 *o, u64 *out, int R, int L, int KV, int tau, const u64 *Z) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R * (L + 1)) return;
    const int l = i % (L + 1), r = i / (L + 1);
    u64 q[16], c[16];
    for (int w = 0; w < 2; w++) {
        if (l < L) {
            for (int g = 0; g < 4; g++) {
                const u64 *s = g < KV ? kv + (((size_t)r * L + l) * 8 + w * 4 + g) * 4 : Z + tau * 4;
                for (int j = 0; j < 4; j++) c[4 * g + j] = s[j];
            }
            node4(c, q + 4 * w);
        } else for (int j = 0; j < 4; j++) q[4 * w + j] = Z[(tau + 1) * 4 + j];
    }
    for (int j = 0; j < 4; j++) { q[8 + j] = o[(size_t)i * 4 + j]; q[12 + j] = Z[(tau + 1) * 4 + j]; }
    node4(q, out + (size_t)i * 4);
}

/* ------------------------------------------------ host side ------------------------------------------------ */
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Mat { u8 *w[3] = {nullptr, nullptr, nullptr}, *wy = nullptr; int2 *info[3] = {nullptr, nullptr, nullptr}; int *thr = nullptr, *q4 = nullptr; int M = 0, K = 0, fl = 1, tmin = 0, tmax = 0, whole = 0; }; /* index: ID of the arithmetic */
struct Variant { int ar, mt, nt, wm, wn, ws, pf; }; /* ID of the arithmetic (0 = Int8, 1 = Fp16, 2 = Plain) and the parameters of k_mm */
struct Ctx {
#ifndef EMU
    cudaStream_t st;
#endif
    int dev, L, d, f, H, KV, hd, V, N, hb, act, resid, qk, prob, idxb, gh, gd, od;
    int B, Tmax, maxrows, maxlm, formats;
    size_t R; /* rows the buffers hold */
    std::vector<Mat> qkv, o, gu, dn;
    std::vector<int> a1, a2, rq, rk, si;
    Mat lm;
    int *E;
    int16_t *cs, *sn, *etab, *silu;
    u8 *Kc, *Vc, *Ocap = nullptr, *HFcap = nullptr, *X;
    int *last, *x, *av = nullptr, *arg, *rows, *rs; /* last[slot]: the greedy token computed last in this slot, by whatever request was there */
    std::vector<int> next; /* the one position of each slot at which ivg_forward may use last[slot], or -1 */
    int2 *info;
    int16_t *y;
    i64 *lmv;
    u64 *Z, *dig[2] = {nullptr, nullptr};
    size_t digcap[2] = {0, 0};
    int stride, capture = 0, prof = 0;
    int *h_rows, *h_arg;
    long launches = 0;
    size_t bytes = 0;
    std::map<std::string, std::pair<double, long>> times;
    std::string cur;
    double t0;
    Variant small[5], large[5]; /* per matrix kind: q k v, o, gate up, down, lm head */
    int attn = 4;               /* warps per head group in decode steps */
    int smallmax = 32, chunk = 2048; /* rows up to which `small` is used; KB of operands per chunk of rows (should fit the L2 cache) */
    int pre[5] = {0, 0, 0, 0, 0};    /* KB of a matrix read ahead by the row kernel before it, per matrix kind, in decode steps */
    void sync();
    void tick(const char *n) { sync(); cur = n; t0 = now(); }
    void tock() { sync(); auto &p = times[cur]; p.first += now() - t0; p.second++; }
};
#ifdef EMU
void Ctx::sync() {}
static void *dalloc(Ctx *c, size_t n, int fill = 0xC3) { n = (n + 255) & ~255ul; c->bytes += n; void *p = aligned_alloc(256, n + 256); memset(p, fill, n + 256); return p; }
static void dfree(void *p) { free(p); }
static void put(Ctx *, void *d, const void *s, size_t n) { memcpy(d, s, n); }
static void get(Ctx *, void *d, const void *s, size_t n) { memcpy(d, s, n); }
static void *halloc(size_t n) { return aligned_alloc(256, (n + 255) & ~255ul); }
#else
#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA: %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); abort(); } } while (0)
void Ctx::sync() { CK(cudaStreamSynchronize(st)); }
static void *dalloc(Ctx *c, size_t n, int fill = 0xC3) { void *p; n = (n + 255) & ~255ul; c->bytes += n; CK(cudaMalloc(&p, n + 256)); CK(cudaMemset(p, fill, n + 256)); return p; }
static void dfree(void *p) { CK(cudaFree(p)); }
static void put(Ctx *c, void *d, const void *s, size_t n) { CK(cudaMemcpyAsync(d, s, n, cudaMemcpyHostToDevice, c->st)); }
static void get(Ctx *c, void *d, const void *s, size_t n) { CK(cudaMemcpyAsync(d, s, n, cudaMemcpyDeviceToHost, c->st)); }
static void *halloc(size_t n) { void *p; CK(cudaMallocHost(&p, n)); return p; }
#endif
static int up32(int a) { return (a + 31) & ~31; }
static const Variant &variant(Ctx *c, int kind, int N) { return (N <= c->smallmax ? c->small : c->large)[kind]; }
static int ar_of(Ctx *c, int kind, int N) { return variant(c, kind, N).ar; }
static int fmt_of(Ctx *c, int kind, int N) { const Variant &v = variant(c, kind, N); return v.ar == Int8::ID ? (int)Int8::FMT : v.ar == Fp16::ID && v.mt * v.nt >= LONG ? (int)Fp16::FMT : (int)Fp16::FMT_FEW; }
static size_t wt_of(int ar) { return ar == Plain::ID ? (int)Plain::WT : (int)Fp16::WT; }

template <class FIN> static void gemm_launch(Ctx *c, const char *name, int kind, const Mat &A, int N, FIN fin) {
    const Variant v = variant(c, kind, N);
    const int KG = A.K / 64, mtiles = (A.M + 15) / 16, ntiles = (N + 15) / 16, nt = v.mt == 1 && ntiles == 1 ? 1 : v.nt;
    const int gy = (mtiles + v.mt * v.wm - 1) / (v.mt * v.wm), nbl = (ntiles + nt * v.wn - 1) / (nt * v.wn);
    const int zb = std::max(1, c->chunk * 1024 / (2 * A.K * 16 * nt * v.wn)), gz = (nbl + zb - 1) / zb, gx = std::min(nbl, zb);
    const int th = 32 * v.wm * v.wn * v.ws, shb = 1024 * v.wm * v.wn * (v.ws > 1 ? v.ws / 2 * v.mt * nt : 1);
    if (!A.w[v.ar]) { fprintf(stderr, "weights are not loaded in the format of matrix kernel %d\n", v.ar); abort(); }
    if (v.pf == 5) { /* the kernel without integer accumulators; not for the lm head, see ivg_variant */
        if constexpr (FIN::QUAD) {
#define GOL(MT, NT, WM, WN)                                                                                                        \
    if (v.mt == MT && v.nt == NT && v.wm == WM && v.wn == WN) {                                                                    \
        LAUNCH(c, name, (k_long<MT, NT, WM, WN, FIN>), gx, gy, gz, th, 4 * LONG_SH * WM * WN, A.w[1], c->X, KG, mtiles, ntiles, zb, A.thr, A.q4, 0x64006400u, 0u, fin); \
        return;                                                                                                                    \
    }
            GOL(4, 4, 4, 2) GOL(4, 4, 4, 1) GOL(4, 4, 2, 2)
#undef GOL
        }
    }
#define GO(AR, MT, NT, WM, WN, WS, PF)                                                                                             \
    if (v.ar == AR::ID && v.mt == MT && nt == NT && v.wm == WM && v.wn == WN && v.ws == WS && v.pf == PF) {                       \
        LAUNCH(c, name, (k_mm<AR, MT, NT, WM, WN, WS, PF, FIN>), gx, gy, gz, th, shb, A.w[v.ar], c->X, KG, mtiles, ntiles, zb, A.fl, A.thr, 0x64006400u, 0u, fin); \
        return;                                                                                                                    \
    }
#define GO12(AR, WM, WS, PF) GO(AR, 1, 1, WM, 1, WS, PF) GO(AR, 1, 2, WM, 1, WS, PF)
    /* few rows */
    GO12(Int8, 4, 1, 3) GO12(Int8, 1, 4, 3) GO12(Int8, 2, 4, 3) GO12(Int8, 2, 1, 3)
    GO12(Fp16, 4, 1, 3) GO12(Fp16, 1, 4, 3) GO12(Fp16, 2, 4, 3) GO12(Fp16, 4, 4, 3) GO12(Fp16, 4, 2, 3) GO12(Fp16, 2, 2, 3) GO12(Fp16, 1, 1, 3) GO12(Fp16, 1, 2, 3)
    GO12(Plain, 4, 1, 3) GO12(Plain, 1, 4, 3) GO12(Plain, 2, 4, 3)
    GO(Fp16, 2, 2, 4, 1, 1, 3) GO(Fp16, 2, 2, 2, 1, 1, 3) GO(Fp16, 2, 2, 1, 1, 4, 3) GO(Fp16, 2, 2, 2, 1, 4, 3) GO(Fp16, 2, 2, 1, 1, 2, 3) GO(Fp16, 2, 2, 2, 1, 2, 3)
    GO(Fp16, 2, 2, 4, 1, 1, 4) GO(Fp16, 2, 2, 2, 1, 1, 4) GO(Fp16, 2, 2, 1, 1, 4, 4) GO(Fp16, 2, 2, 2, 1, 4, 4) GO(Fp16, 2, 2, 2, 1, 2, 4)
    GO(Fp16, 4, 2, 2, 1, 1, 4) GO(Fp16, 4, 2, 1, 1, 1, 4) GO(Fp16, 4, 2, 1, 1, 2, 4) GO(Fp16, 4, 2, 1, 1, 4, 4)
    GO(Fp16, 4, 2, 2, 1, 1, 0) GO(Fp16, 4, 2, 1, 1, 1, 0) GO(Fp16, 4, 2, 1, 1, 2, 0) GO(Fp16, 4, 2, 1, 1, 4, 0)
    /* many rows */
    GO(Int8, 2, 2, 4, 2, 1, 0) GO(Int8, 2, 2, 4, 2, 1, 3)
    GO(Fp16, 2, 4, 4, 2, 1, 0) GO(Fp16, 2, 4, 4, 2, 1, 1) GO(Fp16, 2, 4, 4, 1, 1, 0)
    GO(Plain, 2, 4, 4, 2, 1, 0) GO(Plain, 2, 4, 4, 2, 1, 1) GO(Plain, 4, 4, 4, 2, 1, 0)
#undef GO12
#undef GO
    fprintf(stderr, "no such matrix kernel: %d %d %d %d %d %d %d\n", v.ar, v.mt, nt, v.wm, v.wn, v.ws, v.pf);
    abort();
}
/* a warp may start inside a matrix and end outside, so W and X are padded to whole warps when they are allocated */
static const int PADM = 8, PADN = 8;

static Fin fin_of(Ctx *c, int kind, const Mat &A, int N) { return Fin{A.info[ar_of(c, kind, N)], c->info, A.wy, A.M, N, fmt_of(c, kind, N) == Int8::FMT ? -1 : 0, A.tmin, A.tmax, A.whole}; }
static void gemm_y(Ctx *c, const char *name, int kind, const Mat &A, int N) {
    FinY f;
    (Fin &)f = fin_of(c, kind, A, N); f.y = c->y; f.hi = (1 << (c->act - 1)) - 1; f.lo = -f.hi - 1;
    gemm_launch(c, name, kind, A, N, f);
}
static void gemm_res(Ctx *c, const char *name, int kind, const Mat &A, int N, int sh) {
    FinRes f;
    (Fin &)f = fin_of(c, kind, A, N); f.x = c->x; f.sh = sh; f.hi = (1 << (c->resid - 1)) - 1; f.lo = -f.hi - 1;
    gemm_launch(c, name, kind, A, N, f);
}
static int lm_blocks(Ctx *c, int N) { const int mt = variant(c, 4, N).mt; return ((c->lm.M + 15) / 16 + mt - 1) / mt; }
static void gemm_lm(Ctx *c, int N) {
    FinLM f;
    (Fin &)f = fin_of(c, 4, c->lm, N); f.v = c->lmv; f.nb = lm_blocks(c, N);
    gemm_launch(c, "gemm_lm", 4, c->lm, N, f);
}
static const Pre NOPRE{nullptr, 0, 2147483647, 0, nullptr};
static Pre pre_of(Ctx *c, int kind, const Mat &A, int N, int threads) {
    const size_t b = std::min((size_t)c->pre[kind] * 1024, (size_t)((A.M + 15) / 16) * (A.K / 64) * wt_of(ar_of(c, kind, N)));
    return N <= c->smallmax && b ? Pre{A.w[ar_of(c, kind, N)], b, N, (int)((b + 128 * threads - 1) / (128 * threads)), nullptr} : NOPRE;
}
static void launch_norm(Ctx *c, int kind, const Mat &A, int N, const int *sel, const Cap &cap) {
    const int nth = up32(c->d / 16);
    const Pre p = pre_of(c, kind, A, N, nth);
    LAUNCH(c, "norm", k_norm, N + p.blocks, 1, 1, nth, 12 * (nth / 32) + 16, c->x, sel, c->d, c->act, c->X, fmt_of(c, kind, N), c->info, cap, p);
}
static void need_av(Ctx *c) { if (!c->av) c->av = (int *)dalloc(c, c->R * c->od * 4); }
/* attention of gx rows whose keys fit T32 tiles; r.sel must be set if the rows are not 0 .. gx - 1 */
static void launch_rows(Ctx *c, int gx, Row r, int WP, int KW, int T32) {
    int U = c->KV;
    while (U > 1 && row_shared(U, WP, c->KV, c->gh, T32) > 65536) U /= 2;
    const bool whole = U == c->KV; /* otherwise the groups of a row end in different blocks and k_orow puts them together */
    if (!whole) { need_av(c); r.av = c->av; r.X = nullptr; }
    r.T32 = T32;
    const int gy = c->KV / U, nt = 32 * WP * U, shb = row_shared(U, WP, c->KV, c->gh, T32);
    if (WP == 1 && !KW) LAUNCH(c, "attn", (k_row<1, 0>), gx, gy, 1, nt, shb, r);
    else if (WP == 1) LAUNCH(c, "attn", (k_row<1, 1>), gx, gy, 1, nt, shb, r);
    else if (WP == 2 && KW) LAUNCH(c, "attn", (k_row<2, 1>), gx, gy, 1, nt, shb, r);
    else if (WP == 4 && KW) LAUNCH(c, "attn", (k_row<4, 1>), gx, gy, 1, nt, shb, r);
    else { fprintf(stderr, "no such attention kernel: %d %d\n", WP, KW); abort(); }
    if (!whole) {
        const int oth = up32(c->od / 16);
        LAUNCH(c, "orow", k_orow, gx, 1, 1, oth, (2 * c->KV + 3) * 4 * (oth / 32), c->av, r.sel, c->od, c->KV, c->act, c->X, r.fmt, c->info, r.cap);
    }
}
static Row row_args(Ctx *c, int l, const int *slot, const int *pos) {
    const size_t cell = (size_t)l * c->B * c->KV * (c->Tmax / 32);
    Row r;
    r.y = c->y; r.cs = c->cs; r.sn = c->sn; r.etab = c->etab; r.slot = slot; r.pos = pos; r.sel = nullptr;
    r.Kc = c->Kc + cell * KTILE; r.Vc = c->Vc + cell * VTILE; r.X = c->X; r.info = c->info; r.av = r.qo = nullptr;
    r.cap = Cap{nullptr, slot, pos, c->Tmax, c->gd / 16, c->stride};
    r.H = c->H; r.KV = c->KV; r.gh = c->gh; r.Tmax = c->Tmax; r.shq = c->rq[l]; r.shk = c->rk[l]; r.qhi = (1 << (c->qk - 1)) - 1; r.qlo = -r.qhi - 1;
    r.shidx = c->si[l]; r.idxb = c->idxb; r.prob = c->prob; r.act = c->act; r.fmt = 0; r.T32 = 0;
    return r;
}

extern "C" {
const char *ivg_build() {
#ifdef EMU
    return "emulator";
#else
    return "cuda, gcc " __VERSION__;
#endif
}
#ifndef EMU
int ivg_devices() { int n = 0; return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0; }
#else
int ivg_devices() { return 1; }
#endif

/* dims: L d f H KV hd V N hb act resid qk prob idxb. formats: bit i = keep the weights for the arithmetic with ID i */
Ctx *ivg_open(int dev, const int *dims, int B, int Tmax, int maxrows, int maxlm, int formats) {
    Ctx *c = new Ctx;
#ifndef EMU
    CK(cudaSetDevice(dev));
    CK(cudaStreamCreate(&c->st));
#endif
    c->dev = dev; c->formats = formats;
#ifndef EMU
    /* more than 48 KB of shared memory per block has to be asked for */
    for (const void *f : {(const void *)k_row<1, 0>, (const void *)k_row<1, 1>, (const void *)k_row<2, 1>, (const void *)k_row<4, 1>}) CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
#endif
    const int ar = formats & 2 ? 1 : formats & 1 ? 0 : 2;
    for (int k = 0; k < 5; k++) { c->small[k] = Variant{ar, 1, 2, 4, 1, 1, 1}; c->large[k] = ar ? Variant{1, 2, 4, 4, 2, 1, 1} : Variant{0, 2, 2, 4, 2, 1, 0}; }
    int *p[] = {&c->L, &c->d, &c->f, &c->H, &c->KV, &c->hd, &c->V, &c->N, &c->hb, &c->act, &c->resid, &c->qk, &c->prob, &c->idxb};
    for (int i = 0; i < 14; i++) *p[i] = dims[i];
    c->gh = c->H / c->KV; c->gd = c->gh * c->hd; c->od = c->H * c->hd;
    if (c->hd != 64 || c->gh > 8 || c->KV > 4 || c->KV == 3 || c->act != 10 || c->qk != 12 || c->prob > 12 || c->d % 64 || c->f % 64 || c->od % 64 || c->hb > 512 || c->hb < 16 || c->gd % 16 || Tmax % 32 || Tmax > 512) {
        delete c;
        return nullptr;
    }
    c->B = B; c->Tmax = Tmax; c->maxrows = maxrows; c->maxlm = maxlm; c->next.assign(B, -1);
    c->qkv.resize(c->L); c->o.resize(c->L); c->gu.resize(c->L); c->dn.resize(c->L);
    for (auto v : {&c->a1, &c->a2, &c->rq, &c->rk, &c->si}) v->resize(c->L);
    const size_t R = c->R = (maxrows + 16 * PADN - 1) / (16 * PADN) * (16 * PADN), Km = std::max({c->d, c->f, c->od}), cells = (size_t)c->L * B * Tmax;
    c->E = (int *)dalloc(c, (size_t)c->V * c->d * 4);
    c->cs = (int16_t *)dalloc(c, (size_t)c->N * 64 * 2); c->sn = (int16_t *)dalloc(c, (size_t)c->N * 64 * 2);
    c->etab = (int16_t *)dalloc(c, (size_t)2 << c->idxb); c->silu = (int16_t *)dalloc(c, (size_t)c->L * 2048);
    /* Digit planes are added bytewise, so every byte an int8 tile can load must be a digit, also in cells nobody has written yet: a
     * stray large byte would carry into its neighbour. Hence zeros in X; the caches hold digits by construction. The rest starts as junk. */
    c->Kc = (u8 *)dalloc(c, cells * c->KV / 32 * KTILE); c->Vc = (u8 *)dalloc(c, cells * c->KV / 32 * VTILE);
    c->last = (int *)dalloc(c, (size_t)B * 4);
    c->x = (int *)dalloc(c, R * c->d * 4); c->X = (u8 *)dalloc(c, R * Km * 2, 0); c->info = (int2 *)dalloc(c, R * 8);
    c->y = (int16_t *)dalloc(c, R * std::max(2 * c->f, c->od + 2 * c->KV * 64) * 2);
    c->rows = (int *)dalloc(c, R * 5 * 4); c->arg = (int *)dalloc(c, R * 4); c->rs = (int *)dalloc(c, (size_t)B * 4);
    c->lmv = (i64 *)dalloc(c, ((size_t)maxlm + 32) * ((c->V + 15) / 16) * 8);
    c->h_rows = (int *)halloc(R * 5 * 4 + 8192); c->h_arg = (int *)halloc(R * 4 + 8192);
    c->stride = (c->gd * 10 / 8 + 5 + 7) & ~7;
    u64 z[40 * 4], q[16];
    memset(z, 0, sizeof z);
    for (int k = 1; k < 40; k++) { for (int i = 0; i < 16; i++) q[i] = z[(k - 1) * 4 + i % 4]; node4(q, z + 4 * k); }
    c->Z = (u64 *)dalloc(c, sizeof z);
    memcpy(c->h_rows, z, sizeof z);
    put(c, c->Z, c->h_rows, sizeof z);
    c->sync();
    return c;
}
static void drop(Mat &m) { for (int i = 0; i < 3; i++) if (m.w[i]) { dfree(m.w[i]); dfree(m.info[i]); m.w[i] = nullptr; } if (m.thr) { dfree(m.thr); dfree(m.wy); dfree(m.q4); m.thr = m.q4 = nullptr; m.wy = nullptr; } }
void ivg_close(Ctx *c) {
    for (auto v : {&c->qkv, &c->o, &c->gu, &c->dn}) for (auto &m : *v) drop(m);
    drop(c->lm);
    for (void *p : {(void *)c->E, (void *)c->cs, (void *)c->sn, (void *)c->etab, (void *)c->silu, (void *)c->Kc, (void *)c->Vc, (void *)c->last, (void *)c->x,
                    (void *)c->X, (void *)c->info, (void *)c->y, (void *)c->av, (void *)c->rows, (void *)c->arg, (void *)c->rs, (void *)c->lmv, (void *)c->Z,
                    (void *)c->Ocap, (void *)c->HFcap, (void *)c->dig[0], (void *)c->dig[1]})
        if (p) dfree(p);
    delete c;
}
size_t ivg_bytes(Ctx *c) { return c->bytes; }
long ivg_launches(Ctx *c) { return c->launches; }

/* small tensors by name */
int ivg_table(Ctx *c, const char *name, int l, const void *data, size_t n) {
    void *dst = !strcmp(name, "E") ? (void *)c->E : !strcmp(name, "cos") ? c->cs : !strcmp(name, "sin") ? c->sn : !strcmp(name, "exp_tab") ? c->etab : !strcmp(name, "silu") ? (void *)(c->silu + (size_t)l * 1024) : nullptr;
    if (!dst || (dst == (void *)c->etab && *(const int16_t *)data != 0)) return -1; /* entry 0 has to be 0: see k_row */
    put(c, dst, data, n);
    c->sync();
    return 0;
}
int ivg_shifts(Ctx *c, int l, const int *s) {
    c->a1[l] = s[0]; c->a2[l] = s[1]; c->rq[l] = s[2]; c->rk[l] = s[3]; c->si[l] = s[4];
    return s[0] < -9 || s[1] < -9 || c->resid > 20 || s[4] < 0 || s[4] > 17 ? -1 : 0; /* see FinRes and k_row */
}

/* u = w + 512 of row m < 16, column k < 64 into a tile of zeros */
static void put_w8(u8 *t, int m, int k, u32 u) {
    const int e = m * 16 + (k & 15), j = k >> 4;
    t[j * 256 + e] = (u8)((u & 31) | ((u >> 5) & 7) << 5);
    t[1024 + e] |= (u8)((u >> 8) << (2 * j));
}
static void put_w16(u8 *t, int m, int k, u32 u) { /* the inverse of Fp16::unpack */
    const int hh = k >> 5, r = ((k >> 4) & 1) * 4 + ((k >> 3) & 1) * 2 + (m >> 3), lane = 4 * (m & 7) + ((k >> 1) & 3), s = 16 * (k & 1);
    u32 *a = (u32 *)(t + hh * 512 + lane * 16), *b = (u32 *)(t + 1024 + lane * 8 + hh * 4);
    if (r < 4) a[r] |= u << s;
    else if (r == 4) *b |= u << s;
    else if (r == 5) { a[0] |= (u & 63) << (10 + s); a[3] |= (u >> 6) << (10 + s); }
    else if (r == 6) { a[1] |= (u & 63) << (10 + s); *b |= (u >> 6) << (10 + s); }
    else { a[2] |= (u & 63) << (10 + s); a[3] |= ((u >> 6) & 3) << (14 + s); *b |= (u >> 8) << (14 + s); }
}
static uint16_t half_of(int v) { /* FP16 bits of an integer, |v| <= 2048 */
    if (!v) return 0;
    const int a = abs(v), e = 31 - __builtin_clz(a);
    return (uint16_t)((v < 0 ? 0x8000 : 0) | (e + 15) << 10 | (e <= 10 ? (a << (10 - e)) & 1023 : 0));
}
/* packed form of a matrix given as up to three stacked parts of M_i x K int16 (values of 10 bits) with their static shifts */
static void set_mat(Ctx *c, Mat &A, int parts, const int16_t *const *w, const int32_t *const *cc, const int *Ms, int K) {
    A.K = K; A.M = 0;
    for (int i = 0; i < parts; i++) A.M += Ms[i];
    const int KG = K / 64, mt = ((A.M + 15) / 16 + PADM - 1) / PADM * PADM, kt = K / 16;
    u8 *h[3] = {nullptr, nullptr, nullptr};
    auto bytes = [&](int i) { return (size_t)mt * KG * wt_of(i); };
    for (int i = 0; i < 3; i++) if (c->formats >> i & 1) { h[i] = (u8 *)calloc(bytes(i), 1); A.w[i] = (u8 *)dalloc(c, bytes(i)); A.info[i] = (int2 *)dalloc(c, (size_t)A.M * 8); }
    const int nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency())), step = ((mt * 16 + nt - 1) / nt + 15) & ~15;
    std::vector<int2> inf(A.M);
    std::vector<int> thr(mt * 8, 2147483647), q4(mt, 0);
    auto work = [&](int t) {
        std::vector<i64> P(kt + 1, 0), Q(kt + 1, 0); /* sums of |w| and w^2 over the first steps of 16 columns */
        std::vector<double> S(kt / 16 + 2, 0);
        const std::vector<int16_t> none(K, 0); /* rows of the padding */
        for (int m = t * step; m < std::min(mt * 16, (t + 1) * step); m++) {
            const int16_t *r = none.data();
            int sh = 0;
            if (m < A.M) { int q = m, i = 0; while (q >= Ms[i]) q -= Ms[i++]; r = w[i] + (size_t)q * K; sh = cc[i][q]; }
            i64 s = 0;
            const size_t row = (size_t)(m >> 4) * KG;
            for (int k = 0; k < K; k++) {
                const u32 u = (u32)(r[k] + 512);
                s += u;
                if (!(k & 15)) { P[(k >> 4) + 1] = P[k >> 4]; Q[(k >> 4) + 1] = Q[k >> 4]; }
                P[(k >> 4) + 1] += abs(r[k]); Q[(k >> 4) + 1] += r[k] * r[k];
                if (h[0]) put_w8(h[0] + (row + (k >> 6)) * Int8::WT, m & 15, k & 63, u);
                if (h[1]) put_w16(h[1] + (row + (k >> 6)) * Fp16::WT, m & 15, k & 63, u);
                if (h[2]) ((uint16_t *)(h[2] + (row + (k >> 6)) * Plain::WT))[(k >> 4 & 3) * 256 + (4 * (m & 7) + (k >> 1 & 3)) * 8 + (k >> 3 & 1) * 4 + (m >> 3 & 1) * 2 + (k & 1)] = half_of(r[k]);
            }
            if (m < A.M) inf[m] = make_int2((int)(u32)(-512 * s + (i64)K * 262144), sh);
            /* Cauchy-Schwarz piece by piece, with E = the largest sum x^2 over 256 aligned columns (info[].x): a window whose pieces between
             * multiples of 256 have the sums w^2 q1, q2, .. gives at most (sqrt q1 + sqrt q2 + ..) sqrt E */
            for (int b = 0; 16 * b < kt; b++) {
                const i64 q = Q[std::min(kt, 16 * b + 16)] - Q[16 * b];
                q4[m >> 4] = std::max(q4[m >> 4], (int)q); S[b + 1] = S[b] + sqrt((double)q);
            }
            for (int j = 1; j < 8; j++) for (int a = 0; a == 0 || a + (4 << j) <= kt; a++) { /* every window of 2^j groups */
                const int e = std::min(kt, a + (4 << j)), b0 = (a + 15) >> 4, b1 = e >> 4;
                if (P[e] - P[a] <= 32768) continue;
                const double r = b0 > b1 ? sqrt((double)(Q[e] - Q[a])) : sqrt((double)(Q[16 * b0] - Q[a])) + S[b1] - S[b0] + sqrt((double)(Q[e] - Q[16 * b1]));
                int &h = thr[(m >> 4) * 8 + j];
                h = (int)std::min((double)h, floor(281474976710656.0 / (r * r) * (1 - 1e-9)));
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++) th.emplace_back(work, t);
    for (auto &t : th) t.join();
    A.fl = 1; /* 64 values below 2^9 times 2^9 stay below 2^24 */
    for (int j = 0; j < 8; j++) {
        bool ok = true;
        for (int t = 0; t < mt; t++) ok = ok && thr[t * 8 + j] == 2147483647;
        if (ok) A.fl = 1 << j;
    }
    A.thr = (int *)dalloc(c, thr.size() * 4); A.q4 = (int *)dalloc(c, q4.size() * 4);
    put(c, A.thr, thr.data(), thr.size() * 4); c->sync();
    put(c, A.q4, q4.data(), q4.size() * 4); c->sync();
    std::vector<u8> wy(mt * 16, 0);
    A.tmin = 2147483647; A.tmax = -2147483647;
    for (int m = 0; m < A.M; m++) { wy[m] = (u8)inf[m].y; A.tmin = std::min(A.tmin, inf[m].y); A.tmax = std::max(A.tmax, inf[m].y); }
    A.whole = A.M % 4 == 0 && A.tmin >= 0 && A.tmax <= 255;
    A.wy = (u8 *)dalloc(c, wy.size());
    put(c, A.wy, wy.data(), wy.size()); c->sync();
    for (int i = 0; i < 3; i++) if (h[i]) {
        if (i != Int8::ID) for (auto &p : inf) p.x = 0;
        put(c, A.w[i], h[i], bytes(i)); c->sync();
        put(c, A.info[i], inf.data(), inf.size() * 8); c->sync();
        free(h[i]);
    }
}
static Mat &mat(Ctx *c, int kind, int l) { return kind == 0 ? c->qkv[l] : kind == 1 ? c->o[l] : kind == 2 ? c->gu[l] : kind == 3 ? c->dn[l] : c->lm; }
/* kind 0 = q k v, 1 = o, 2 = gate up, 3 = down, 4 = lm head */
void ivg_matrix(Ctx *c, int kind, int l, int parts, const int16_t *const *w, const int32_t *const *cc, const int *Ms, int K) {
    Mat &A = mat(c, kind, l);
    drop(A);
    set_mat(c, A, parts, w, cc, Ms, K);
}
/* groups of 64 columns between two emptyings of the FP32 accumulators that are safe for every token; thr [rows / 16][8]: see k_mm */
int ivg_interval(Ctx *c, int kind, int l, int *thr) {
    const Mat &A = mat(c, kind, l);
    if (thr) { get(c, thr, A.thr, (size_t)((A.M + 15) / 16) * 32); c->sync(); }
    return A.fl;
}
void ivg_variant(Ctx *c, int which, int kind, const int *v) { /* kind -1: all matrices */
    for (int k = 0; k < 5; k++) if (kind < 0 || kind == k) (which ? c->large : c->small)[k] = k == 4 && v[6] == 5 ? Variant{1, 2, 4, 4, 2, 1, 0} : Variant{v[0], v[1], v[2], v[3], v[4], v[5], v[6]};
}
void ivg_tune(Ctx *c, int smallmax, int chunk, int attn, const int *pre) { c->smallmax = smallmax; c->chunk = chunk; c->attn = attn; for (int k = 0; k < 5; k++) c->pre[k] = pre[k]; }
void ivg_capture(Ctx *c, int on) {
    c->capture = on;
    if (on && !c->Ocap) {
        const size_t row = (size_t)c->B * c->Tmax * 4 * c->stride;
        c->Ocap = (u8 *)dalloc(c, row * c->L); c->HFcap = (u8 *)dalloc(c, row);
    }
}
void ivg_profile(Ctx *c, int on) { c->prof = on; c->times.clear(); }
int ivg_profile_read(Ctx *c, char *buf, int cap) {
    std::string s;
    char t[160];
    for (auto &p : c->times) { snprintf(t, sizeof t, "%s %.9f %ld\n", p.first.c_str(), p.second.first, p.second.second); s += t; }
    snprintf(buf, cap, "%s", s.c_str());
    return (int)s.size();
}

/* Append N rows. Row i belongs to request slot[i] at position pos[i]; a request starts at position 0, and its rows must be
 * consecutive positions that follow what the slot holds. Logits for the rows lmrow[0..nlm-1] (nlm = -1: all rows).
 * tok[i] = -1, for decode steps, takes the last greedy token of the slot. That may still be the token of the request that had the
 * slot before, perhaps another client's. So -1 is accepted only where this request has computed it: in the row directly after the
 * slot's last one, if that was the slot's only row with logits in its call.
 * Everything is queued; ivg_tokens waits and returns the greedy tokens. Returns 0, or before anything is queued -1: no rows, or more
 * than there is room for; -2: a slot, position, token or row that does not exist; -3: a token -1 that is not accepted. */
int ivg_forward(Ctx *c, int N, const int *slot, const int *pos, const int *tok, int nlm, const int *lmrow) {
    const int nl = nlm < 0 ? N : nlm;
    if (N < 1 || N > c->maxrows || nl > c->maxlm) return -1;
    int count[4] = {0, 0, 0, 0}, Smax = 0; /* rows by length: up to 128, 256, 384, 512 keys */
    bool single = N <= c->smallmax;        /* a decode step: every row is the only one of its request */
    std::vector<char> seen(c->B, 0);
    for (int i = 0; i < N; i++) {
        if (slot[i] < 0 || slot[i] >= c->B || pos[i] < 0 || pos[i] >= c->Tmax || pos[i] >= c->N || tok[i] < -1 || tok[i] >= c->V) return -2;
        if (tok[i] < 0 && (seen[slot[i]] || pos[i] != c->next[slot[i]])) return -3;
        Smax = std::max(Smax, pos[i] + 1);
        count[pos[i] >> 7]++;
        if (seen[slot[i]]) single = false;
        seen[slot[i]] = 1;
    }
    for (int r = 0; r < nlm; r++) if (lmrow[r] < 0 || lmrow[r] >= N) return -2;
    std::vector<int> end(c->B, 0), got(c->B, 0); /* of each slot: the position behind its last row, its rows with logits */
    for (int i = 0; i < N; i++) { end[slot[i]] = pos[i] + 1; c->next[slot[i]] = -1; }
    for (int r = 0; r < nl; r++) { /* two rows with logits write last[] in any order */
        const int i = nlm < 0 ? r : lmrow[r], s = slot[i];
        c->next[s] = ++got[s] == 1 && pos[i] + 1 == end[s] ? end[s] : -1;
    }
    int *h = c->h_rows, at[4] = {0, count[0], count[0] + count[1], count[0] + count[1] + count[2]};
    memcpy(h, slot, (size_t)N * 4); memcpy(h + N, pos, (size_t)N * 4); memcpy(h + 2 * N, tok, (size_t)N * 4);
    for (int i = 0; i < N; i++) h[3 * N + at[pos[i] >> 7]++] = i;
    if (nlm > 0) memcpy(h + 4 * N, lmrow, (size_t)nlm * 4);
    put(c, c->rows, h, (size_t)(4 * N + (nlm > 0 ? nlm : 0)) * 4);
    const int *ds = c->rows, *dp = c->rows + N, *dt = c->rows + 2 * N, *order = c->rows + 3 * N, *dl = nlm < 0 ? nullptr : c->rows + 4 * N;
    const int nth = up32(c->d / 16), fth = up32(c->f / 16);
    LAUNCH(c, "embed", k_embed, N, 1, 1, 128, 0, c->x, c->E, dt, ds, c->last, N, c->d);
    const Cap none{nullptr, ds, dp, c->Tmax, c->gd / 16, c->stride};
    for (int l = 0; l < c->L; l++) {
        launch_norm(c, 0, c->qkv[l], N, nullptr, none);
        gemm_y(c, "gemm_qkv", 0, c->qkv[l], N);
        Row r = row_args(c, l, ds, dp);
        r.fmt = fmt_of(c, 1, N);
        if (c->capture) r.cap.msg = c->Ocap + (size_t)l * c->B * c->Tmax * 4 * c->stride;
        if (single) launch_rows(c, N, r, c->attn, 1, (Smax + 31) >> 5);
        else {
            LAUNCH(c, "kv", k_kv, N, 1, 1, 32 * c->KV, 0, r);
            for (int k = 0, a = 0; k < 4; a += count[k++]) if (count[k]) { r.sel = order + a; launch_rows(c, count[k], r, 1, 0, std::min(4 * (k + 1), (Smax + 31) >> 5)); }
        }
        gemm_res(c, "gemm_o", 1, c->o[l], N, c->a1[l]);
        launch_norm(c, 2, c->gu[l], N, nullptr, none);
        gemm_y(c, "gemm_gu", 2, c->gu[l], N);
        const Pre p = pre_of(c, 3, c->dn[l], N, fth);
        LAUNCH(c, "act", k_act, N + p.blocks, 1, 1, fth, act_shared(fth), c->y, c->silu + (size_t)l * 1024, c->f, c->hb, c->act, c->X, fmt_of(c, 3, N), c->info, p);
        gemm_res(c, "gemm_d", 3, c->dn[l], N, c->a2[l]);
    }
    if (c->capture) {
        Cap cp = none;
        cp.msg = c->HFcap;
        LAUNCH(c, "hfcap", k_norm, N, 1, 1, nth, 12 * (nth / 32) + 16, c->x, nullptr, c->d, c->act, nullptr, 0, nullptr, cp, NOPRE);
    }
    if (nl) {
        launch_norm(c, 4, c->lm, nl, dl, none);
        gemm_lm(c, nl);
        LAUNCH(c, "argmax", k_argmax, nl, 1, 1, 32, 0, c->lmv, lm_blocks(c, nl), dl, ds, c->arg, c->last);
    }
    return 0;
}
void ivg_tokens(Ctx *c, int n, int *out) {
    if (n) get(c, c->h_arg, c->arg, (size_t)n * 4);
    c->sync();
    memcpy(out, c->h_arg, (size_t)n * 4);
}
void ivg_sync(Ctx *c) { c->sync(); }

/* v2 roots of R requests that all have n rows; out [R][32]. Queued; the digests are on the host when this returns. */
static void need(Ctx *c, int i, size_t words) {
    if (c->digcap[i] >= words) return;
    if (c->dig[i]) { c->sync(); dfree(c->dig[i]); }
    c->dig[i] = (u64 *)dalloc(c, words * 8);
    c->digcap[i] = words;
}
static int grid(int total, int bs) { return (total + bs - 1) / bs; }
int ivg_roots(Ctx *c, int R, const int *slots, int n, u8 *out) {
    if (!c->Ocap || R < 1 || R > c->B || n < 1 || n > c->Tmax) return -1;
    int tau = 1, lam = 0;
    while ((1l << (2 * tau)) < n) tau++;
    while ((1l << (2 * lam)) < c->L + 1) lam++;
    const int L = c->L, KV = c->KV, BS = 128;
    /* two buffers used alternately by the levels; K, V trees first, then O trees; the K, V roots are parked behind */
    const size_t kvw = (size_t)R * L * 8 * n * 4, ow = (size_t)R * (L + 1) * 4 * n * 4, park = (size_t)R * L * 8 * 4;
    need(c, 0, std::max(kvw, ow) + park); need(c, 1, std::max(kvw, ow) + park);
    memcpy(c->h_rows, slots, (size_t)R * 4);
    put(c, c->rs, c->h_rows, (size_t)R * 4);
    u64 *kvroot = c->dig[0] + std::max(kvw, ow);
    LeafKV a{c->Kc, c->Vc, c->rs, c->dig[0], L, KV, c->B, c->Tmax, n};
    int tot = R * L * 2 * KV * n, cnt = n, s = 0;
    LAUNCH(c, "leaf_kv", k_leaf_kv, grid(tot, BS), 1, 1, BS, 0, a, tot);
    for (int k = 0; k < tau; k++) {
        u64 *dst = k == tau - 1 ? kvroot : c->dig[1 - s];
        LAUNCH(c, "nodes", k_level, grid(R * L * 8 * ((cnt + 3) >> 2), BS), 1, 1, BS, 0, c->dig[s], dst, R * L * 8, cnt, c->Z + 4 * k);
        cnt = (cnt + 3) >> 2; s = 1 - s;
    }
    LeafO b{c->Ocap, c->HFcap, c->rs, c->dig[0], L, KV, c->B, c->Tmax, n, c->gd * 10 / 8 + 5, c->stride};
    tot = R * (L + 1) * 4 * n; cnt = 4 * n; s = 0;
    LAUNCH(c, "leaf_o", k_leaf_o, grid(tot, BS), 1, 1, BS, 0, b, tot);
    for (int k = 0; k < tau + 1; k++) {
        LAUNCH(c, "nodes", k_level, grid(R * (L + 1) * ((cnt + 3) >> 2), BS), 1, 1, BS, 0, c->dig[s], c->dig[1 - s], R * (L + 1), cnt, c->Z + 4 * k);
        cnt = (cnt + 3) >> 2; s = 1 - s;
    }
    LAUNCH(c, "nodes", k_layer, grid(R * (L + 1), BS), 1, 1, BS, 0, kvroot, c->dig[s], c->dig[1 - s], R, L, KV, tau, c->Z);
    s = 1 - s; cnt = L + 1;
    for (int k = 0; k < lam; k++) {
        LAUNCH(c, "nodes", k_level, grid(R * ((cnt + 3) >> 2), BS), 1, 1, BS, 0, c->dig[s], c->dig[1 - s], R, cnt, c->Z + 4 * (tau + 2 + k));
        cnt = (cnt + 3) >> 2; s = 1 - s;
    }
    get(c, c->h_arg, c->dig[s], (size_t)R * 32);
    c->sync();
    memcpy(out, c->h_arg, (size_t)R * 32);
    return 0;
}

/* A whole job: B prompts of T tokens in slots 0..B-1, G greedy tokens each, every step's tokens on the host before the next one
 * starts. gen [B][G]. roots, if given: [B][32] over T + G - 1 rows. Returns the seconds from call to results; t[0] = first tokens. */
double ivg_job(Ctx *c, int B, int T, int G, const int *prompts, int *gen, u8 *roots, double *t) {
    std::vector<int> slot(B * T), pos(B * T), tok(B * T), lm(B), one(B);
    const double a = now();
    for (int b = 0; b < B; b++) for (int i = 0; i < T; i++) { slot[b * T + i] = b; pos[b * T + i] = i; tok[b * T + i] = prompts[b * T + i]; }
    for (int b = 0; b < B; b++) lm[b] = b * T + T - 1;
    if (ivg_forward(c, B * T, slot.data(), pos.data(), tok.data(), B, lm.data())) return -1;
    ivg_tokens(c, B, one.data());
    if (t) t[0] = now() - a;
    for (int b = 0; b < B; b++) { gen[b * G] = one[b]; slot[b] = b; tok[b] = -1; }
    for (int g = 1; g < G; g++) {
        for (int b = 0; b < B; b++) pos[b] = T + g - 1;
        if (ivg_forward(c, B, slot.data(), pos.data(), tok.data(), -1, nullptr)) return -1;
        ivg_tokens(c, B, one.data());
        for (int b = 0; b < B; b++) gen[b * G + g] = one[b];
    }
    if (roots) { for (int b = 0; b < B; b++) slot[b] = b; if (ivg_roots(c, B, slot.data(), T + G - 1, roots)) return -1; }
    return now() - a;
}

/* ---- single kernels for the tests: data in host memory, results copied back ---- */
static void kv_put(u8 *K, u8 *V, int t, const int *k, const int *v) { /* host view of one position of one group; K, V: its first tile */
    u8 *kt = K + (size_t)(t >> 5) * KTILE, *vt = V + (size_t)(t >> 5) * VTILE + ((t >> 4) & 1) * 1280;
    const int a = t & 31, lt = (t >> 1) & 3, jt = (t & 1) + ((t >> 3) & 1) * 2;
    for (int e = 0; e < 64; e++) {
        const int x = k[e] + 2048, y = v[e] + 512, et = e >> 4, l = (e >> 2) & 3, j = e & 3, eb = e >> 3, g = e & 7;
        kt[a * 64 + l * 16 + et * 4 + j] = (u8)x;
        u8 *q = kt + 2048 + a * 32 + l * 8 + (et & 1) * 4 + j, *w = vt + 1024 + (4 * g + lt) * 8 + (eb & 1) * 4 + jt;
        *q = (u8)((*q & (et < 2 ? 0xf0 : 0x0f)) | (x >> 8) << (et < 2 ? 0 : 4));
        vt[(eb >> 2) * 512 + (4 * g + lt) * 16 + (eb & 3) * 4 + jt] = (u8)y;
        *w = (u8)((*w & ~(3 << (2 * (eb >> 1)))) | (y >> 8) << (2 * (eb >> 1)));
    }
}
static void kv_get(const u8 *K, const u8 *V, int t, int *k, int *v) {
    const u8 *kt = K + (size_t)(t >> 5) * KTILE, *vt = V + (size_t)(t >> 5) * VTILE + ((t >> 4) & 1) * 1280;
    const int a = t & 31, lt = (t >> 1) & 3, jt = (t & 1) + ((t >> 3) & 1) * 2;
    for (int e = 0; e < 64; e++) {
        const int et = e >> 4, l = (e >> 2) & 3, j = e & 3, eb = e >> 3, g = e & 7;
        k[e] = kt[a * 64 + l * 16 + et * 4 + j] + ((kt[2048 + a * 32 + l * 8 + (et & 1) * 4 + j] >> (et < 2 ? 0 : 4)) & 15) * 256 - 2048;
        v[e] = vt[(eb >> 2) * 512 + (4 * g + lt) * 16 + (eb & 3) * 4 + jt] + ((vt[1024 + (4 * g + lt) * 8 + (eb & 1) * 4 + jt] >> (2 * (eb >> 1))) & 3) * 256 - 512;
    }
}
/* where value k of token n of an operand with K columns lies in the FP16 layout, in units of FP16 numbers */
static size_t half_at(int K, int n, int k) { return (size_t)(n >> 4) * K * 16 + (size_t)(k >> 4) * 256 + (4 * (n & 7) + ((k >> 1) & 3)) * 8 + (n >> 3 & 1) * 4 + ((k >> 3) & 1) * 2 + (k & 1); }
/* one matrix (kind as above, layer l) times N rows of K values in [-512, 511] with exponents e: requantised y [N][M] */
int ivg_test_gemm(Ctx *c, int kind, int l, int N, const int16_t *X, const int *e, int mode, int sh, const int *x0, int *out) {
    const Mat &A = mat(c, kind, l);
    if (N > c->maxrows) return -1;
    const int K = A.K, fmt = fmt_of(c, kind, N);
    std::vector<u8> h((size_t)((N + 15) / 16) * 16 * K * 2, 0x1f); /* unused rows of the last tile hold junk: digits, or NaNs */
    if (fmt != Int8::FMT) for (size_t i = 0; i < h.size() / 2; i++) ((uint16_t *)h.data())[i] = 0x7e00;
    std::vector<int2> inf(N);
    for (int n = 0; n < N; n++) {
        i64 s = 0, most = 0; /* sum of u, or the largest sum of x^2 over 256 aligned columns */
        for (int k = 0; k < K; k++) {
            const int x = X[(size_t)n * K + k], u = x + 512;
            if (fmt != Int8::FMT && k % 256 == 0) s = 0;
            s += fmt != Int8::FMT ? x * x : u;
            most = std::max(most, s);
            if (fmt != Int8::FMT) { ((uint16_t *)h.data())[half_at(K, n, k)] = half_of(x); continue; }
            u8 *p = h.data() + (size_t)(n >> 4) * K * 32 + (size_t)(k >> 4) * 512 + (n & 15) * 16 + (k & 15);
            p[0] = (u8)(u & 31); p[256] = (u8)(u >> 5);
        }
        inf[n] = make_int2(fmt != Int8::FMT ? (int)most : (int)(u32)(-512 * s), e[n]);
    }
    put(c, c->X, h.data(), h.size()); c->sync();
    put(c, c->info, inf.data(), inf.size() * 8); c->sync();
    if (mode == 0) {
        gemm_y(c, "t", kind, A, N);
        std::vector<int16_t> y((size_t)N * A.M);
        get(c, y.data(), c->y, y.size() * 2); c->sync();
        for (size_t i = 0; i < y.size(); i++) out[i] = y[i];
    } else if (mode == 1) {
        put(c, c->x, x0, (size_t)N * A.M * 4); c->sync();
        gemm_res(c, "t", kind, A, N, sh);
        get(c, out, c->x, (size_t)N * A.M * 4); c->sync();
    } else {
        std::vector<int> z(N, 0);
        put(c, c->rows, z.data(), (size_t)N * 4); c->sync();
        gemm_lm(c, N);
        LAUNCH(c, "t", k_argmax, N, 1, 1, 32, 0, c->lmv, lm_blocks(c, N), nullptr, c->rows, c->arg, c->last);
        c->next[0] = -1; /* that was no request's token */
        get(c, out, c->arg, (size_t)N * 4); c->sync();
    }
    memset(h.data(), 0, h.size()); /* the int8 layout must never meet anything but digits */
    put(c, c->X, h.data(), h.size()); c->sync();
    return 0;
}
static void read_rows(Ctx *c, int N, int K, int fmt, int *out, int *e) { /* operand rows back to values; checks the offset terms on the way */
    std::vector<u8> h((size_t)((N + 15) / 16) * 16 * K * 2);
    std::vector<int2> inf(N);
    get(c, h.data(), c->X, h.size()); c->sync();
    get(c, inf.data(), c->info, inf.size() * 8); c->sync();
    for (int n = 0; n < N; n++) {
        i64 s = 0, most = 0;
        for (int k = 0; k < K; k++) {
            int &o = out[(size_t)n * K + k];
            if (fmt != Int8::FMT && k % 256 == 0) s = 0;
            if (fmt != Int8::FMT) { /* the one FP16 number that equals an integer of the range, else a value no test expects */
                const uint16_t v = ((uint16_t *)h.data())[half_at(K, n, k)];
                const int ex = (v >> 10) & 31, m = (v & 1023) | 1024, a = v & 0x7fff ? ex >= 15 && ex <= 25 && !(m & ((1 << (25 - ex)) - 1)) ? m >> (25 - ex) : 1 << 30 : 0;
                o = v & 0x8000 ? (a ? -a : 1 << 30) : a;
                s += (i64)o * o; most = std::max(most, s);
                continue;
            }
            const u8 *p = h.data() + (size_t)(n >> 4) * K * 32 + (size_t)(k >> 4) * 512 + (n & 15) * 16 + (k & 15);
            const int u = p[256] * 32 + p[0];
            s += u;
            o = p[0] > 31 || p[256] > 31 ? 1 << 30 : u - 512;
        }
        e[n] = inf[n].x == (fmt == Int8::FMT ? (int)(u32)(-512 * s) : fmt == Fp16::FMT ? (int)most : 0) ? inf[n].y : 1 << 30;
    }
}
/* what 0: norm of x [N][d]; 1: requantisation of av [N][od]; 2: activation of y [N][2 f]. fmt: layout of the resulting operand */
int ivg_test_rows(Ctx *c, int what, int fmt, int l, int N, const int *in, int *out, int *e) {
    Cap none{nullptr, nullptr, nullptr, c->Tmax, c->gd / 16, c->stride};
    if (what == 0) {
        const int nth = up32(c->d / 16);
        put(c, c->x, in, (size_t)N * c->d * 4); c->sync();
        LAUNCH(c, "t", k_norm, N, 1, 1, nth, 12 * (nth / 32) + 16, c->x, nullptr, c->d, c->act, c->X, fmt, c->info, none, NOPRE);
        read_rows(c, N, c->d, fmt, out, e);
    } else if (what == 1) {
        const int oth = up32(c->od / 16);
        need_av(c);
        put(c, c->av, in, (size_t)N * c->od * 4); c->sync();
        LAUNCH(c, "t", k_orow, N, 1, 1, oth, (2 * c->KV + 3) * 4 * (oth / 32), c->av, nullptr, c->od, c->KV, c->act, c->X, fmt, c->info, none);
        read_rows(c, N, c->od, fmt, out, e);
    } else {
        const int fth = up32(c->f / 16);
        std::vector<int16_t> y((size_t)N * 2 * c->f);
        for (size_t i = 0; i < y.size(); i++) y[i] = (int16_t)in[i];
        put(c, c->y, y.data(), y.size() * 2); c->sync();
        LAUNCH(c, "t", k_act, N, 1, 1, fth, act_shared(fth), c->y, c->silu + (size_t)l * 1024, c->f, c->hb, c->act, c->X, fmt, c->info, NOPRE);
        read_rows(c, N, c->f, fmt, out, e);
    }
    std::vector<u8> z((size_t)((N + 15) / 16) * 16 * std::max({c->d, c->f, c->od}) * 2, 0);
    put(c, c->X, z.data(), z.size()); c->sync();
    return 0;
}
/* Attention of rows 0..N-1 of slot 0 from y [N][(H + 2 KV) 64]. mode 0: as in a prefill, all keys and values first, then all rows;
 * mode 1, 2, 4: as in decode steps, row after row with that many warps per group. q [N][od], k, v [KV][N][64], av [N][od] (the mix),
 * o [N][od] and so [N] (its requantisation in the layout fmt) */
int ivg_test_attn(Ctx *c, int l, int N, const int16_t *y, int mode, int fmt, int *q, int *k, int *v, int *av, int *o, int *so) {
    if (N > c->Tmax || N > c->maxrows) return -1;
    std::vector<int> row(3 * N, 0);
    for (int i = 0; i < N; i++) row[N + i] = row[2 * N + i] = i;
    put(c, c->rows, row.data(), row.size() * 4); c->sync();
    put(c, c->y, y, (size_t)N * (c->H + 2 * c->KV) * 128); c->sync();
    need_av(c);
    int *qo = (int *)dalloc(c, (size_t)N * c->od * 4);
    Row r = row_args(c, l, c->rows, c->rows + N);
    r.av = c->av; r.qo = qo; r.fmt = fmt;
    if (mode) for (int i = 0; i < N; i++) { r.sel = c->rows + 2 * N + i; launch_rows(c, 1, r, mode, 1, (i + 32) >> 5); }
    else {
        LAUNCH(c, "t", k_kv, N, 1, 1, 32 * c->KV, 0, r);
        for (int a = 0; a < N; a += 128) { r.sel = c->rows + 2 * N + a; launch_rows(c, std::min(N - a, 128), r, 1, 0, (std::min(N, a + 128) + 31) >> 5); }
    }
    const size_t kb = (size_t)c->KV * c->Tmax / 32;
    std::vector<u8> K(kb * KTILE), V(kb * VTILE);
    get(c, K.data(), r.Kc, K.size()); get(c, V.data(), r.Vc, V.size());
    get(c, av, c->av, (size_t)N * c->od * 4); get(c, q, qo, (size_t)N * c->od * 4);
    c->sync();
    read_rows(c, N, c->od, fmt, o, so);
    dfree(qo);
    for (int g = 0; g < c->KV; g++) for (int t = 0; t < N; t++)
        kv_get(K.data() + (size_t)g * (c->Tmax / 32) * KTILE, V.data() + (size_t)g * (c->Tmax / 32) * VTILE, t, k + ((size_t)g * N + t) * 64, v + ((size_t)g * N + t) * 64);
    std::vector<u8> z((size_t)((N + 15) / 16) * 16 * c->od * 2, 0);
    put(c, c->X, z.data(), z.size()); c->sync();
    return 0;
}
/* packed leaf messages as the kernels write them: what 0: final rows from x [N][d]; 1: attention outputs from av [N][od].
 * Rows go to slot 1, positions 0..N-1. msg [N][4][stride] */
int ivg_test_capture(Ctx *c, int what, int N, const int *in, u8 *msg) {
    if (c->B < 2 || N > c->Tmax) return -1;
    ivg_capture(c, 1);
    std::vector<int> row(2 * N, 1);
    for (int i = 0; i < N; i++) row[N + i] = i;
    put(c, c->rows, row.data(), row.size() * 4); c->sync();
    const size_t one = (size_t)c->Tmax * 4 * c->stride;
    Cap cp{what ? c->Ocap : c->HFcap, c->rows, c->rows + N, c->Tmax, c->gd / 16, c->stride};
    if (what == 0) {
        const int nth = up32(c->d / 16);
        put(c, c->x, in, (size_t)N * c->d * 4); c->sync();
        LAUNCH(c, "t", k_norm, N, 1, 1, nth, 12 * (nth / 32) + 16, c->x, nullptr, c->d, c->act, nullptr, 0, nullptr, cp, NOPRE);
    } else {
        const int oth = up32(c->od / 16);
        need_av(c);
        put(c, c->av, in, (size_t)N * c->od * 4); c->sync();
        LAUNCH(c, "t", k_orow, N, 1, 1, oth, (2 * c->KV + 3) * 4 * (oth / 32), c->av, nullptr, c->od, c->KV, c->act, c->X, 0, c->info, cp);
    }
    get(c, msg, cp.msg + one, (size_t)N * 4 * c->stride);
    c->sync();
    return c->stride;
}
/* a given trace in the caches and capture buffers of a slot: K, V [L][KV][n][64], leaf messages O [L][n][4][stride], HF [n][4][stride] */
int ivg_test_load(Ctx *c, int slot, int n, const int16_t *K, const int16_t *V, const u8 *O, const u8 *HF) {
    if (slot >= c->B || n > c->Tmax) return -1;
    ivg_capture(c, 1);
    const size_t kb = (size_t)c->KV * c->Tmax / 32 * KTILE, vb = (size_t)c->KV * c->Tmax / 32 * VTILE, ob = (size_t)c->Tmax * 4 * c->stride;
    std::vector<u8> h(kb), w(vb);
    for (int l = 0; l < c->L; l++) {
        for (int g = 0; g < c->KV; g++) for (int t = 0; t < n; t++) {
            int k[64], v[64];
            const size_t at = (((size_t)l * c->KV + g) * n + t) * 64;
            for (int e = 0; e < 64; e++) { k[e] = K[at + e]; v[e] = V[at + e]; }
            kv_put(h.data() + (size_t)g * (c->Tmax / 32) * KTILE, w.data() + (size_t)g * (c->Tmax / 32) * VTILE, t, k, v);
        }
        const size_t at = ((size_t)l * c->B + slot);
        put(c, c->Kc + at * kb, h.data(), kb); c->sync();
        put(c, c->Vc + at * vb, w.data(), vb); c->sync();
        put(c, c->Ocap + at * ob, O + (size_t)l * n * 4 * c->stride, (size_t)n * 4 * c->stride); c->sync();
    }
    put(c, c->HFcap + slot * ob, HF, (size_t)n * 4 * c->stride); c->sync();
    return 0;
}
/* host copies of the scalar rules, for tests against the CPU engine */
int ivg_h_minshift(int a, int b, int c) { return minshift(a, b, c); }
void ivg_h_rsqrt(u32 S, int d, int *m, int *k) { rsqrt_int(S, d, m, k); }
int ivg_h_rs(int a, int k, int lo, int hi) { return rs_clamp(a, k, lo, hi); }
int ivg_h_div(u32 a, u32 D) { return div_by(a, inverse(D)); }
} /* extern "C" */
