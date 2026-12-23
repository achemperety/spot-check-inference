// KoalaBear field p = 2^31 - 2^24 + 1 in Montgomery form, its extension F_p[X]/(X^4 - 3), and AVX-512 forms of both.
#pragma once
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <immintrin.h>
#include "pool.h"
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64; typedef int32_t i32; typedef int64_t i64;
#define INL static inline __attribute__((always_inline))
static const u32 P = 0x7f000001u, MU = 0x81000001u;               // MU = p^-1 mod 2^32
static const u32 R1 = 0x01fffffeu;                                 // 2^32 mod p (one)
static const u32 R2 = 0x17f7efe4u;                                 // 2^64 mod p
INL u32 redc(u64 x) { u32 h = (u32)(x >> 32), t = (u32)(((u64)((u32)x * MU) * P) >> 32); return h >= t ? h - t : h - t + P; }     // x < 2^32 p
INL u32 redc4(u64 x) { u32 h = (u32)(x >> 32), t = (u32)(((u64)((u32)x * MU) * P) >> 32); if (h >= P) h -= P; return h >= t ? h - t : h - t + P; } // x < 4 p^2
INL u32 fadd(u32 a, u32 b) { u32 c = a + b; return c >= P ? c - P : c; }
INL u32 fsub(u32 a, u32 b) { return a >= b ? a - b : a - b + P; }
INL u32 fmul(u32 a, u32 b) { return redc((u64)a * b); }
INL u32 toM(u32 x) { return fmul(x, R2); }
INL u32 frM(u32 x) { return redc(x); }
INL u32 fint(i64 v) { v %= (i64)P; if (v < 0) v += P; return toM((u32)v); }          // integer -> field
static inline u32 fpow(u32 a, u64 e) { u32 r = R1; for (; e; e >>= 1, a = fmul(a, a)) if (e & 1) r = fmul(r, a); return r; }
static inline u32 finv(u32 a) { return fpow(a, P - 2); }
static inline u32 fpow2(int s) { return s >= 0 ? fpow(toM(2), (u64)s) : finv(fpow(toM(2), (u64)-s)); }   // 2^s, any sign
static inline u32 root(int logn) { u32 g = fpow(toM(3), 127); for (int i = 24; i > logn; i--) g = fmul(g, g); return g; } // order 2^logn

struct E4 { u32 c[4]; };
static const E4 E0 = {{0, 0, 0, 0}}, E1 = {{R1, 0, 0, 0}};
INL E4 ef(u32 a) { return {{a, 0, 0, 0}}; }
INL E4 ei(i64 v) { return ef(fint(v)); }
INL E4 operator+(const E4 &a, const E4 &b) { return {{fadd(a.c[0], b.c[0]), fadd(a.c[1], b.c[1]), fadd(a.c[2], b.c[2]), fadd(a.c[3], b.c[3])}}; }
INL E4 operator-(const E4 &a, const E4 &b) { return {{fsub(a.c[0], b.c[0]), fsub(a.c[1], b.c[1]), fsub(a.c[2], b.c[2]), fsub(a.c[3], b.c[3])}}; }
INL u32 x3(u32 b) { return fadd(fadd(b, b), b); }
INL E4 operator*(const E4 &a, const E4 &b) {
    const u64 a0 = a.c[0], a1 = a.c[1], a2 = a.c[2], a3 = a.c[3]; const u32 *y = b.c; const u32 t1 = x3(y[1]), t2 = x3(y[2]), t3 = x3(y[3]);
    return {{redc4(a0 * y[0] + a1 * t3 + a2 * t2 + a3 * t1), redc4(a0 * y[1] + a1 * y[0] + a2 * t3 + a3 * t2),
             redc4(a0 * y[2] + a1 * y[1] + a2 * y[0] + a3 * t3), redc4(a0 * y[3] + a1 * y[2] + a2 * y[1] + a3 * y[0])}};
}
INL E4 mulb(const E4 &a, u32 b) { return {{fmul(a.c[0], b), fmul(a.c[1], b), fmul(a.c[2], b), fmul(a.c[3], b)}}; }
INL E4 &operator+=(E4 &a, const E4 &b) { a = a + b; return a; }
INL E4 &operator-=(E4 &a, const E4 &b) { a = a - b; return a; }
INL E4 &operator*=(E4 &a, const E4 &b) { a = a * b; return a; }
INL bool operator==(const E4 &a, const E4 &b) { return !memcmp(a.c, b.c, 16); }
INL bool operator!=(const E4 &a, const E4 &b) { return !(a == b); }
INL E4 neg(const E4 &a) { return E0 - a; }
INL E4 mulX(const E4 &a) { return {{x3(a.c[3]), a.c[0], a.c[1], a.c[2]}}; }           // times X
static inline E4 einv(const E4 &a) {                                                     // (A + BX)^-1 = (A - BX) / (A^2 - Y B^2), Y = X^2, Y^2 = 3
    auto m2 = [](u32 a0, u32 a1, u32 b0, u32 b1, u32 &c0, u32 &c1) { c0 = fadd(fmul(a0, b0), x3(fmul(a1, b1))); c1 = fadd(fmul(a0, b1), fmul(a1, b0)); };
    u32 p0, p1, q0, q1; m2(a.c[0], a.c[2], a.c[0], a.c[2], p0, p1); m2(a.c[1], a.c[3], a.c[1], a.c[3], q0, q1);
    u32 n0 = fsub(p0, x3(q1)), n1 = fsub(p1, q0), d = finv(fsub(fmul(n0, n0), x3(fmul(n1, n1)))), i0 = fmul(n0, d), i1 = fsub(0, fmul(n1, d));
    u32 r0, r2, r1, r3; m2(a.c[0], a.c[2], i0, i1, r0, r2); m2(fsub(0, a.c[1]), fsub(0, a.c[3]), i0, i1, r1, r3);
    return {{r0, r1, r2, r3}};
}
static inline E4 epow(E4 a, u64 e) { E4 r = E1; for (; e; e >>= 1, a = a * a) if (e & 1) r = r * a; return r; }

// ---------------------------------------------------------------- 16 lanes
typedef __m512i V;
#define VSET(x) _mm512_set1_epi32((int)(x))
INL V vld(const u32 *p) { return _mm512_loadu_si512(p); }
INL void vst(u32 *p, V a) { _mm512_storeu_si512(p, a); }
INL V vadd(V a, V b) { V c = _mm512_add_epi32(a, b); return _mm512_min_epu32(c, _mm512_sub_epi32(c, VSET(P))); }
INL V vsub(V a, V b) { V c = _mm512_sub_epi32(a, b); return _mm512_min_epu32(c, _mm512_add_epi32(c, VSET(P))); }
INL V vhi(V e, V o) { return _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(e, 32), o); }        // high halves of two products
INL V vred(V pe, V po) {                                                                             // products < 2^32 p
    const V mu = VSET(MU), p = VSET(P);
    V te = _mm512_mul_epu32(_mm512_mul_epu32(pe, mu), p), to = _mm512_mul_epu32(_mm512_mul_epu32(po, mu), p);
    V r = _mm512_sub_epi32(vhi(pe, po), vhi(te, to));
    return _mm512_min_epu32(r, _mm512_add_epi32(r, p));
}
INL V vred4(V pe, V po) {                                                                            // sums < 4 p^2
    const V mu = VSET(MU), p = VSET(P);
    V te = _mm512_mul_epu32(_mm512_mul_epu32(pe, mu), p), to = _mm512_mul_epu32(_mm512_mul_epu32(po, mu), p);
    V h = vhi(pe, po); h = _mm512_min_epu32(h, _mm512_sub_epi32(h, p));
    V r = _mm512_sub_epi32(h, vhi(te, to));
    return _mm512_min_epu32(r, _mm512_add_epi32(r, p));
}
INL V vodd(V a) { return _mm512_srli_epi64(a, 32); }
INL V vmul(V a, V b) { return vred(_mm512_mul_epu32(a, b), _mm512_mul_epu32(vodd(a), vodd(b))); }
INL V vx3(V a) { return vadd(vadd(a, a), a); }
INL V vtoM(V a) { return vmul(a, VSET(R2)); }
INL V vfrM(V a) { return vred(_mm512_and_si512(a, _mm512_set1_epi64(0xffffffff)), vodd(a)); }
INL V vint(V a) { return vtoM(_mm512_mask_add_epi32(a, _mm512_movepi32_mask(a), a, VSET(P))); }  // signed 32-bit integers -> field, |a| < p
struct VE { V c[4]; };
INL VE eld(const u32 *const p[4], size_t i) { return {{vld(p[0] + i), vld(p[1] + i), vld(p[2] + i), vld(p[3] + i)}}; }
INL void est(u32 *const p[4], size_t i, const VE &a) { for (int k = 0; k < 4; k++) vst(p[k] + i, a.c[k]); }
INL VE eset(const E4 &a) { return {{VSET(a.c[0]), VSET(a.c[1]), VSET(a.c[2]), VSET(a.c[3])}}; }
INL VE operator+(const VE &a, const VE &b) { return {{vadd(a.c[0], b.c[0]), vadd(a.c[1], b.c[1]), vadd(a.c[2], b.c[2]), vadd(a.c[3], b.c[3])}}; }
INL VE operator-(const VE &a, const VE &b) { return {{vsub(a.c[0], b.c[0]), vsub(a.c[1], b.c[1]), vsub(a.c[2], b.c[2]), vsub(a.c[3], b.c[3])}}; }
INL VE operator*(const VE &a, const VE &b) {
    const V t1 = vx3(b.c[1]), t2 = vx3(b.c[2]), t3 = vx3(b.c[3]);
    const V a0 = a.c[0], a1 = a.c[1], a2 = a.c[2], a3 = a.c[3], b0 = b.c[0], b1 = b.c[1], b2 = b.c[2], b3 = b.c[3];
    const V A0 = vodd(a0), A1 = vodd(a1), A2 = vodd(a2), A3 = vodd(a3), B0 = vodd(b0), B1 = vodd(b1), B2 = vodd(b2), B3 = vodd(b3), T1 = vodd(t1), T2 = vodd(t2), T3 = vodd(t3);
#define M_(x, y) _mm512_mul_epu32(x, y)
#define S4_(p, q, r, s) _mm512_add_epi64(_mm512_add_epi64(p, q), _mm512_add_epi64(r, s))
    return {{vred4(S4_(M_(a0, b0), M_(a1, t3), M_(a2, t2), M_(a3, t1)), S4_(M_(A0, B0), M_(A1, T3), M_(A2, T2), M_(A3, T1))),
             vred4(S4_(M_(a0, b1), M_(a1, b0), M_(a2, t3), M_(a3, t2)), S4_(M_(A0, B1), M_(A1, B0), M_(A2, T3), M_(A3, T2))),
             vred4(S4_(M_(a0, b2), M_(a1, b1), M_(a2, b0), M_(a3, t3)), S4_(M_(A0, B2), M_(A1, B1), M_(A2, B0), M_(A3, T3))),
             vred4(S4_(M_(a0, b3), M_(a1, b2), M_(a2, b1), M_(a3, b0)), S4_(M_(A0, B3), M_(A1, B2), M_(A2, B1), M_(A3, B0)))}};
}
INL VE vemb(const VE &a, V b) { V B = vodd(b); VE r; for (int k = 0; k < 4; k++) r.c[k] = vred(_mm512_mul_epu32(a.c[k], b), _mm512_mul_epu32(vodd(a.c[k]), B)); return r; }
INL VE vz() { V z = _mm512_setzero_si512(); return {{z, z, z, z}}; }
INL u32 vsum(V a) {                                                                                  // sum of 16 lanes mod p
    u64 s = _mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_and_si512(a, _mm512_set1_epi64(0xffffffff)), _mm512_srli_epi64(a, 32)));
    return (u32)(s % P);
}
INL E4 esum(const VE &a) { return {{vsum(a.c[0]), vsum(a.c[1]), vsum(a.c[2]), vsum(a.c[3])}}; }

// ---------------------------------------------------------------- arrays of extension elements, one array per coordinate
struct EA {
    u32 *c[4] = {0, 0, 0, 0}; size_t n = 0, cap = 0;                                                  // n used entries; storage is rounded up to 16 and zeroed there
    EA() {} EA(size_t m) { init(m); } EA(const EA &) = delete; EA &operator=(const EA &) = delete;
    EA(EA &&o) { *this = static_cast<EA &&>(o); }
    EA &operator=(EA &&o) { if (this != &o) { big_free(c[0]); memcpy(c, o.c, sizeof c); n = o.n; cap = o.cap; memset(o.c, 0, sizeof o.c); o.n = o.cap = 0; } return *this; }
    ~EA() { big_free(c[0]); }
    void init(size_t m) { big_free(c[0]); n = m; cap = ((m + 31) & ~(size_t)15) + 16 * 37; u32 *p = big_alloc<u32>(cap * 4); for (int k = 0; k < 4; k++) { c[k] = p + k * cap; memset(c[k] + (m & ~(size_t)15), 0, (cap - 16 * 37 - (m & ~(size_t)15)) * 4); } }
    void zero() { memset(c[0], 0, cap * 16); }
    E4 at(size_t i) const { return {{c[0][i], c[1][i], c[2][i], c[3][i]}}; }
    void set(size_t i, const E4 &v) { for (int k = 0; k < 4; k++) c[k][i] = v.c[k]; }
};
// eq(z, x) for all x in {0,1}^k; z[0] belongs to the top bit of x
static inline std::vector<E4> eq_table(const E4 *z, int k) {
    std::vector<E4> t(1, E1);
    for (int i = 0; i < k; i++) { std::vector<E4> n(t.size() * 2); for (size_t j = 0; j < t.size(); j++) { E4 h = t[j] * z[i]; n[2 * j + 1] = h; n[2 * j] = t[j] - h; } t.swap(n); }
    return t;
}
static inline E4 eq1(const E4 &a, const E4 &b) { E4 ab = a * b; return E1 - a - b + ab + ab; }
static inline E4 eq_int(const E4 *z, int k, u64 x) { E4 r = E1; for (int i = 0; i < k; i++) r *= (x >> (k - 1 - i)) & 1 ? z[i] : E1 - z[i]; return r; }
