// Everything the prover knows about one column: all witness cells, the lookup tuples that are not cells themselves, and for every
// lookup the table entry it hits. Throws `Unprovable` if a value leaves the range the circuit can express.
#pragma once
#include "circuit.h"
extern "C" {
int ivl_minshift(int64_t vmax, int64_t vmin, int b);
void ivl_rsqrt(int64_t S, int64_t d, int32_t *mant, int32_t *k);
void ivl_gemm(const int16_t *W, long rows, long cols, const int16_t *X, long n, int32_t *Y, long ldy);
}
struct Unprovable : std::runtime_error { using std::runtime_error::runtime_error; };
struct Req { const int16_t *K, *V; int n, Tmax; };                                                    // K, V: [L][KV][Tmax][64]; rows 0..n-1 are committed
template <class T> struct Buf { T *p = 0; size_t n = 0; Buf() {} Buf(size_t m) { init(m); } Buf(const Buf &) = delete; Buf(Buf &&o) { p = o.p; n = o.n; o.p = 0; } ~Buf() { big_free(p); }
    void init(size_t m, bool zero = true) { big_free(p); n = m; p = (T *)big_alloc<u8>((m * sizeof(T) + 127) / 64 * 64); if (zero) memset((void *)p, 0, (m * sizeof(T) + 127) / 64 * 64); } T &operator[](size_t i) { return p[i]; } const T &operator[](size_t i) const { return p[i]; } };
static void i2f(const int32_t *x, size_t n, u32 *o) { size_t i = 0; for (; i + 16 <= n; i += 16) vst(o + i, vint(_mm512_loadu_si512(x + i))); for (; i < n; i++) o[i] = fint(x[i]); }

struct Col {
    int t, rq, tok, next; bool out; Buf<u32> A, V0, V1, ix;                                                     // cells; first and second tuple entry where virtual; table cell (~0: none)
    Buf<int32_t> acc;                                                                                 // scratch
};
struct WitGen {
    const Model &m; const Pub &p; const Layout &y; u32 pw2[96];                                       // pw2[k] = 2^(k-24)
    WitGen(const Model &m_, const Pub &p_, const Layout &y_) : m(m_), p(p_), y(y_) { for (int k = 0; k < 96; k++) pw2[k] = fpow2(k - 24); if (memcmp(m.exp_tab, EXPTAB, sizeof EXPTAB)) throw std::runtime_error("the model's exponential table is not the public one"); }
    u32 f2(int s) const { return pw2[s + 24]; }
    static void need(bool c, const char *w) { if (!c) throw Unprovable(w); }
    static int minsh(const int32_t *v, size_t n, int32_t &mx, int32_t &mn) { mx = mn = v[0]; for (size_t i = 1; i < n; i++) { mx = std::max(mx, v[i]); mn = std::min(mn, v[i]); } return ivl_minshift(mx, mn, 10); }
    // all columns of one proof together: matrix products are batched
    void run(std::vector<Col> &C, const std::vector<Req> &R) const {
        const int B = (int)C.size(), L = p.L, d = p.d, f = p.f, H = p.H, KV = p.KV, T = p.T, kv = KV * 64; const size_t u = (size_t)p.u;
        const int SR = p.SR, pr = d + 2 * kv + 2 * f; const u32 HALF = fpow2(-1), QRT = fpow2(-2);
        Buf<int16_t> h((size_t)B * (size_t)std::max(d, f)); Buf<int32_t> acc((size_t)B * (size_t)std::max(pr, (int)(p.Vu * p.u))), x((size_t)B * (size_t)d), eh((size_t)B);
        for (Col &c : C) { c.A.init((size_t)y.UA * u); c.V0.init((size_t)y.UL * u); c.V1.init((size_t)y.UL * u); c.ix.init((size_t)y.UL * u); memset(c.ix.p, 0xff, c.ix.n * 4); }
#define PAR _Pragma("omp parallel for schedule(static) if (B > 1)")
        auto cell = [&](Col &c, int fam) { return c.A.p + (size_t)y.a[fam] * u; };
        auto v0 = [&](Col &c, int fam) { return c.V0.p + (size_t)y.l[fam] * u; }; auto v1 = [&](Col &c, int fam) { return c.V1.p + (size_t)y.l[fam] * u; }; auto ix = [&](Col &c, int fam) { return c.ix.p + (size_t)y.l[fam] * u; };
        auto tb = [&](int tf) { return (u32)(y.t[tf] * p.u); };
        const u32 tRX = tb(T_RX), tR = tb(T_R), tXT = tb(T_XT), tC10 = tb(T_C10), tC12 = tb(T_C12), tS = tb(T_S), tX = tb(T_X), tZ = tb(T_Z), tP = tb(T_P), tQ = tb(T_Q), tM = tb(T_M);
        auto rem_ix = [&](int s, i64 rem) { return s >= 1 ? tR + (u32)(((i64)1 << s) + rem) : tR + (s == 0 ? 1u : 0u); };
        std::atomic<const char *> err{nullptr};
        auto guard = [&](auto &&fn) { try { fn(); } catch (const Unprovable &e) { err = e.what(); } };
        // normalisation number mi of column c: input x (d values), output h
        auto norm = [&](Col &c, int mi, const int32_t *xx, int16_t *hh, int32_t &e) {
            int32_t mx, mn; const int sh = minsh(xx, (size_t)d, mx, mn); need(sh <= 10, "residual too large"); const i32 ha = (i32)hf_(sh); const size_t o = (size_t)mi * (size_t)d;
            std::vector<int32_t> a((size_t)d), b((size_t)d), g((size_t)d), lo((size_t)d), hi((size_t)d); i64 S = 0; int xm = 0;
            for (int i = 0; i < d; i++) { a[(size_t)i] = (xx[i] + ha) >> sh; b[(size_t)i] = xx[i] + ha - (a[(size_t)i] << sh); S += (i64)a[(size_t)i] * a[(size_t)i]; xm = std::max(xm, std::abs(a[(size_t)i])); }
            need(sh < 10 || xm <= p.xtmax, "residual close to its limit");
            i32 mant, k; ivl_rsqrt(S, d, &mant, &k); const int jn = -(k + 8) - 2; need(jn >= 0 && jn < 8, "norm out of range");
            const int s = ivl_minshift((i64)mx * mant, (i64)mn * mant, 10); const bool c9 = CH.at(CH_NORM9) && mi == (int)(CH.a & 255) && s == p.kN - 1; need((s > p.kN || c9) && s <= 21, "norm shift out of range"); const i32 hs = (i32)hf_(s);
            for (int i = 0; i < d; i++) { i32 t = xx[i] * mant + hs, q = t >> s, r = t - (q << s);
                if (c9) { u64 h_ = (u64)CH.b * 0x9e3779b97f4a7c15ull ^ (u64)i * 0xc2b2ae3d27d4eb4full; h_ ^= h_ >> 31; h_ *= 0xbf58476d1ce4e5b9ull; h_ ^= h_ >> 29; const i32 v_ = xx[i] * mant; q = (v_ >> s) - (i32)(h_ & 1); r = v_ - (q << s); if (q < -512) { q += 1; r -= 1 << s; } REC_CNT += (int)(h_ & 1); }   // review attack F3: HH = floor or floor - 1, remainder below 2^kN, hi = 1/4
                g[(size_t)i] = q; lo[(size_t)i] = c9 ? r : r & ((1 << p.kN) - 1); hi[(size_t)i] = c9 ? 0 : r >> p.kN; hh[i] = (int16_t)q; }
            e = k - sh + s; need(e <= 20 && e >= -20, "exponent out of range");
            i2f(xx, (size_t)d, cell(c, XS) + o); i2f(a.data(), (size_t)d, cell(c, XT) + o); i2f(g.data(), (size_t)d, cell(c, HH) + o); i2f(lo.data(), (size_t)d, cell(c, HLO) + o);
            if (sh) i2f(b.data(), (size_t)d, v0(c, LN1) + o); else std::fill_n(v0(c, LN1) + o, d, HALF);
            i2f(hi.data(), (size_t)d, v0(c, LN4) + o); if (c9) std::fill_n(v0(c, LN4) + o, d, QRT);
            u32 *i1 = ix(c, LN1) + o, *i2 = ix(c, LN2) + o, *i3 = ix(c, LN3) + o, *i4 = ix(c, LN4) + o, *i5 = ix(c, LN5) + o;
            for (int i = 0; i < d; i++) { i1[i] = sh ? tR + (1u << sh) + (u32)b[(size_t)i] : tR + 1; i2[i] = tXT + ((u32)sh << 10) + (u32)(a[(size_t)i] + 512); i3[i] = tR + (1u << p.kN) + (u32)lo[(size_t)i]; i4[i] = c9 ? tR : tR + (1u << (s - p.kN)) + (u32)hi[(size_t)i]; i5[i] = tR + 1024 + (u32)(g[(size_t)i] + 512); }
            // scalars and the two witnesses of minimality
            auto S_ = [&](int fam, i64 v) { cell(c, fam)[mi] = fint(v); }; auto SF = [&](int fam, u32 v) { cell(c, fam)[mi] = v; };
            i64 Slo, Shi; { const int aj = jn + 2; const __int128 P4 = (__int128)d << (2 * (9 + aj)); Shi = std::min((i64)d << (2 * aj), (i64)(P4 / ((i64)(2 * mant - 1) * (2 * mant - 1)))); Slo = ((i64)d << (2 * (aj - 1))) + 1; if (mant < 512) Slo = std::max(Slo, (i64)(P4 / ((i64)(2 * mant + 1) * (2 * mant + 1))) + 1); }
            need(S >= Slo && S <= Shi, "reciprocal root");
            const int imx = (int)(std::max_element(xx, xx + d) - xx), imn = (int)(std::min_element(xx, xx + d) - xx);
            auto pick = [&](int s_, i64 mul, int e1f, int e2f, int fsg, int fsx, int fth, int fhi, int LL, int LH, int CT) {
                int sg = 0, i = imx; if (s_ > 0 && (i64)mx * mul - thrA(s_, 0) < 0) { sg = 1; i = imn; }
                const i64 v = sg ? -(i64)xx[i] : xx[i], sl = v * mul - thrA(s_, sg); need(sl >= 0 && sl >> (2 * SR) == 0, "minimal shift");
                cell(c, e1f)[mi * p.e1 + sg * (d / 32) + (i >> 5)] = R1; cell(c, e2f)[mi * 32 + (i & 31)] = R1; S_(fsg, sg); S_(fsx, v); S_(fth, thrA(s_, sg)); S_(fhi, sl >> SR);
                v0(c, LL)[mi] = fint(sl & ((1 << SR) - 1)); ix(c, LL)[mi] = tR + (1u << SR) + (u32)(sl & ((1 << SR) - 1)); ix(c, LH)[mi] = tR + (1u << SR) + (u32)(sl >> SR); ix(c, CT)[mi] = tM + (u32)(2 * s_ + sg);
            };
            pick(sh, 1, E1A, E2A, S_SGA, S_SXA, S_THA, S_HIA, C7L, C7H, C1); pick(s, mant, E1B, E2B, S_SGB, S_SXB, S_THB, S_HIB, C8L, C8H, C2);
            S_(S_SH, sh); SF(S_PWSH, f2(sh)); S_(S_S, s); SF(S_PWS, f2(s)); SF(S_EH, fpow2(-e)); S_(S_MANT, mant); S_(S_JX, jn); S_(S_SLO, Slo); S_(S_SHI, Shi); S_(S_SUM, S);
            v0(c, C3)[mi] = fint(-e); ix(c, C3)[mi] = tM + (u32)(108 - e); ix(c, C4)[mi] = tQ + (u32)(jn * 512 + mant - 256); ix(c, C11)[mi] = c9 ? tR : tR + 32 + (u32)(s - p.kN - 1);
            auto rng = [&](i64 v, int fam, int LL, int LH) { S_(fam, v >> SR); need(v >> (2 * SR) == 0, "sum of squares"); v0(c, LL)[mi] = fint(v & ((1 << SR) - 1)); ix(c, LL)[mi] = tR + (1u << SR) + (u32)(v & ((1 << SR) - 1)); ix(c, LH)[mi] = tR + (1u << SR) + (u32)(v >> SR); };
            rng(S - Slo, S_DLH, C5L, C5H); rng(Shi - S, S_DHH, C6L, C6H);
        };
        // one block of projection rows: accumulators -> unsaturated Y, saturated yv, remainder limbs
        auto proj = [&](Col &c, size_t o, const int32_t *ac, const int32_t *cs, int e, int n, int32_t *yv) {
            std::vector<int32_t> Y((size_t)n), lo((size_t)n), hi((size_t)n), sv((size_t)n); int smin = 99, smax = -99, bad = 0; const int kP = p.kP;
            for (int r = 0; r < n; r++) { int s = cs[r] - e; sv[(size_t)r] = s; smin = std::min(smin, s); smax = std::max(smax, s); }
            need(smin > kP && smax <= 21, "projection shift out of range");
            for (int r = 0; r < n; r++) { const int s = sv[(size_t)r]; const i32 a = ac[r] + (1 << (s - 1)), q = a >> s, rm = a - (q << s), R = yrange(s); bad |= (q < -R) | (q >= R); Y[(size_t)r] = q; lo[(size_t)r] = rm & ((1 << kP) - 1); hi[(size_t)r] = rm >> kP; yv[r] = std::min(511, std::max(-512, q)); }
            need(!bad, "projection far beyond saturation");
            i2f(Y.data(), (size_t)n, cell(c, PY) + o); i2f(yv, (size_t)n, cell(c, Py) + o); i2f(lo.data(), (size_t)n, cell(c, PLO) + o); i2f(hi.data(), (size_t)n, v0(c, LP2) + o);
            u32 *w = v1(c, LP2) + o, *i1 = ix(c, LP1) + o, *i2 = ix(c, LP2) + o, *i3 = ix(c, LP3) + o;
            for (int r = 0; r < n; r++) { const int g = sv[(size_t)r] - kP; w[r] = pw2[g + 24]; i1[r] = tR + (1u << kP) + (u32)lo[(size_t)r]; i2[r] = tR + (1u << g) + (u32)hi[(size_t)r]; i3[r] = tC10 + ((u32)g << 12) + (u32)(Y[(size_t)r] + 2048); }
        };
        // residual addition number mi: x <- x' + round(acc 2^-shift)
        auto add = [&](Col &c, int mi, int32_t *xx, const int32_t *ac, const int32_t *cs, int so) {
            const int a = p.a[(size_t)mi]; const size_t o = (size_t)mi * (size_t)d; u32 *r0 = v0(c, LX1) + o, *r1 = v1(c, LX1) + o, *i1 = ix(c, LX1) + o; int bad = 0;
            if (a > 0) { int k = 0; while (y.apos[(size_t)k] != mi) k++; const size_t q = (size_t)k * (size_t)d; u32 *xp = cell(c, XSP) + q, *rr = v0(c, LX2) + q, *i2 = ix(c, LX2) + q;
                u32 *xh = cell(c, XSH) + q, *xl = v0(c, LX4) + q, *i3 = ix(c, LX3) + q, *i4 = ix(c, LX4) + q;
                for (int r = 0; r < d; r++) { i64 n = rsh(xx[r], a), rm = xx[r] + hf_(a) - (n << a); xp[r] = fint(n); rr[r] = fint(rm); i2[r] = tR + (1u << a) + (u32)rm; xx[r] = (i32)n;
                    need(n >= -(1 << 19) && n < (1 << 19), "rescaled residual"); const u32 z = (u32)(n + (1 << 19)); xh[r] = fint(z >> 10); xl[r] = fint(z & 1023); i3[r] = tR + 1024 + (z >> 10); i4[r] = tR + 1024 + (z & 1023); } }
            else for (int r = 0; r < d; r++) xx[r] *= 1 << -a;
            int done_ = 0;
            for (int r = 0; r < d; r++) { const int s = cs[r] - so; if (s < -1 || s > RXS) { bad = 2; break; } const i64 b = rsh(ac[r], s), rm = s >= 1 ? ac[r] + hf_(s) - (b << s) : 0; r0[r] = s >= 1 ? fint(rm) : s == 0 ? HALF : QRT; r1[r] = f2(s); i1[r] = CH.at(CH_RXOLD) ? rem_ix(s, rm) : rem_ix(s, rm) - tR + tRX; i64 n = xx[r] + b;
                if (CH.at(CH_XSP) && mi == (int)CH.a && a > 0 && s >= 1) {   // review attack F2: another remainder for the rescaled residual (XSP no longer an integer), x_new moves by eps
                    u64 hx = (u64)CH.b * 0x9e3779b97f4a7c15ull ^ (u64)r * 0xc2b2ae3d27d4eb4full; hx ^= hx >> 31; hx *= 0xbf58476d1ce4e5b9ull; hx ^= hx >> 29;
                    if (CH.b >= 1000 ? done_ < (int)(CH.b - 1000) : (hx & 1)) {
                        u32 *xp = cell(c, XSP), *rr2 = v0(c, LX2), *i2 = ix(c, LX2); int k = 0; while (y.apos[(size_t)k] != mi) k++; const size_t q = (size_t)k * (size_t)d + (size_t)r;
                        const i64 rm2 = (i64)frM(rr2[q]), A_ = (i64)1 << a, S_ = (i64)1 << s; bool ok = false;
                        for (int eps : {(hx & 2) ? 1 : -1, (hx & 2) ? -1 : 1}) { for (i64 dl = -rm2; dl < A_ - rm2 && !ok; dl++) { if (!dl) continue; const i64 num = A_ * (rm - S_ * eps) - S_ * dl; if (num % A_) continue; const i64 r0n = num / A_; if (r0n < 0 || r0n >= S_) continue;
                                xp[q] = fsub(fint((i64)xx[r]), fmul(fint(dl), fpow2(-a))); rr2[q] = fint(rm2 + dl); i2[q] = tR + (1u << a) + (u32)(rm2 + dl); r0[r] = fint(r0n); i1[r] = rem_ix(s, r0n) - tR + tRX; n += eps; ok = true; }
                            if (ok) break; }
                        if (ok) { done_++; REC_CNT++; }
                    }
                }
                bad |= n > 524287 || n < -524288; xx[r] = (i32)n; }
            need(bad != 2, "residual shift too large"); need(!bad, "residual saturates");
        };
        // rescale with the smallest shift that fits (attention output, gated product)
        auto fit = [&](Col &c, int mi, const int32_t *v, int n, int fo, int frm, size_t o, int L1, int L2, int e1f, int e2f, int e1n, int16_t *out) {
            int32_t mx, mn; const int s = minsh(v, (size_t)n, mx, mn); need(s <= SR && s <= 20, "attention or product shift"); const i32 ha = (i32)hf_(s); std::vector<int32_t> q((size_t)n), rm((size_t)n);
            for (int i = 0; i < n; i++) { q[(size_t)i] = (v[i] + ha) >> s; rm[(size_t)i] = v[i] + ha - (q[(size_t)i] << s); out[i] = (int16_t)q[(size_t)i]; }
            i2f(q.data(), (size_t)n, cell(c, fo) + o); if (s) i2f(rm.data(), (size_t)n, cell(c, frm) + o); else std::fill_n(cell(c, frm) + o, n, HALF);
            u32 *i1 = ix(c, L1) + o, *i2 = ix(c, L2) + o; for (int i = 0; i < n; i++) { i1[i] = s ? tR + (1u << s) + (u32)rm[(size_t)i] : tR + 1; i2[i] = tR + 1024 + (u32)(q[(size_t)i] + 512); }
            int sg = 0, i = (int)(std::max_element(v, v + n) - v); if (s > 0 && (i64)mx - thrA(s, 0) < 0) { sg = 1; i = (int)(std::min_element(v, v + n) - v); }
            const i64 sl = (sg ? -(i64)v[i] : (i64)v[i]) - thrA(s, sg); need(sl >= 0 && sl >> (2 * SR) == 0, "minimal shift");
            const int l = mi / 2; cell(c, e1f)[l * e1n + sg * (e1n / 2) + (i >> 5)] = R1; cell(c, e2f)[l * 32 + (i & 31)] = R1;
            auto S_ = [&](int fam, i64 w) { cell(c, fam)[mi] = fint(w); };
            S_(S_SP, s); cell(c, S_PWSP)[mi] = f2(s); cell(c, S_ES)[mi] = fpow2(-s); S_(S_SGO, sg); cell(c, S_THO)[mi] = thrO(s, sg); S_(S_SOUT, sg ? -q[(size_t)i] : q[(size_t)i]);
            { u32 r = cell(c, frm)[o + (size_t)i]; cell(c, S_SREM)[mi] = sg ? fsub(0, r) : r; } S_(S_HIO, sl >> SR);
            ix(c, C9)[mi] = tM + (u32)(44 + 2 * s + sg); v0(c, C9B)[mi] = fint(-s); ix(c, C9B)[mi] = tM + (u32)(108 - s); v0(c, C10L)[mi] = fint(sl & ((1 << SR) - 1)); ix(c, C10L)[mi] = tR + (1u << SR) + (u32)(sl & ((1 << SR) - 1)); ix(c, C10H)[mi] = tR + (1u << SR) + (u32)(sl >> SR);
            return s;
        };
        PAR for (int b = 0; b < B; b++) { Col &c = C[(size_t)b]; memcpy(x.p + (size_t)b * (size_t)d, m.E + (size_t)c.tok * (size_t)d, (size_t)d * 4); }
        std::vector<std::vector<int16_t>> o16((size_t)B, std::vector<int16_t>((size_t)std::max(d, f))); std::vector<int> so((size_t)B);
        for (int l = 0; l < L; l++) {
            const Layer &q = m.lay[l]; const size_t pb = (size_t)l * (size_t)p.pu * u;
            PAR for (int b = 0; b < B; b++) guard([&] { norm(C[(size_t)b], 2 * l, x.p + b * d, h.p + b * d, eh[(size_t)b]); });
            if (err) throw Unprovable(err);
            ivl_gemm(q.wq, d, d, h.p, B, acc.p, pr); ivl_gemm(q.wk, kv, d, h.p, B, acc.p + d, pr); ivl_gemm(q.wv, kv, d, h.p, B, acc.p + d + kv, pr);
            PAR for (int b = 0; b < B; b++) guard([&] {
                Col &c = C[(size_t)b]; const Req &rq = R[(size_t)c.rq]; const int t = c.t; const int32_t *ac = acc.p + (size_t)b * (size_t)pr; std::vector<int32_t> yv((size_t)(d + 2 * kv)), rqv((size_t)d);
                proj(c, pb, ac, q.c_q, eh[(size_t)b], d, yv.data()); proj(c, pb + (size_t)d, ac + d, q.c_k, eh[(size_t)b], kv, yv.data() + d); proj(c, pb + (size_t)(d + kv), ac + d + kv, q.c_v, eh[(size_t)b], kv, yv.data() + d + kv);
                // rotary embedding of q and k; values pass through
                const int16_t *cs = m.cos_ + t * 64, *sn = m.sin_ + t * 64; const size_t rb = (size_t)l * (size_t)(p.du + p.kvu) * u;
                for (int k = 0; k < (d + kv) / 64; k++) {
                    const bool isk = k * 64 >= d; const int sh = isk ? p.srk[(size_t)l] : p.srq[(size_t)l]; const int32_t *yy = yv.data() + k * 64; const size_t o = rb + (size_t)k * 64; u32 *rp = cell(c, RP) + o, *r0 = v0(c, LR1) + o, *r1 = v1(c, LR1) + o, *i1 = ix(c, LR1) + o, *i2 = ix(c, LR2) + o;
                    for (int i = 0; i < 64; i++) {
                        const i32 tq = i < 32 ? yy[i] * cs[i] - yy[i + 32] * sn[i] : yy[i] * cs[i] + yy[i - 32] * sn[i]; const i64 a = rsh(tq, sh), rm = tq + hf_(sh) - (a << sh); const int r = (int)std::min<i64>(2047, std::max<i64>(-2048, a));
                        need(a >= -4096 && a < 4096, "rotary value far beyond saturation"); rp[i] = fint(a); r0[i] = fint(rm); r1[i] = f2(sh); i1[i] = tR + (1u << sh) + (u32)rm; i2[i] = tC12 + (u32)(a + 4096);
                        { const size_t kidx = (((size_t)l * (size_t)KV + (size_t)((k * 64 - d) / 64)) * (size_t)rq.Tmax + (size_t)t) * 64 + (size_t)i; if (isk) { if (REC) const_cast<int16_t *>(rq.K)[kidx] = (int16_t)r; else need(CH.at(CH_BLIND) || r == rq.K[kidx], "key row differs from the committed one"); } else rqv[(size_t)(k * 64 + i)] = r; }
                    }
                }
                for (int i = 0; i < kv; i++) { const size_t o = rb + (size_t)(d + kv + i); const int v = yv[(size_t)(d + kv + i)]; cell(c, RP)[o] = fint(v); v0(c, LR1)[o] = HALF; v1(c, LR1)[o] = R1; ix(c, LR1)[o] = tR + 1; ix(c, LR2)[o] = tC12 + (u32)(v + 4096);
                    { const size_t vidx = (((size_t)l * (size_t)KV + (size_t)(i / 64)) * (size_t)rq.Tmax + (size_t)t) * 64 + (size_t)(i % 64); if (REC) const_cast<int16_t *>(rq.V)[vidx] = (int16_t)v; else need(CH.at(CH_BLIND) || v == rq.V[vidx], "value row differs from the committed one"); } }
                i2f(rqv.data(), (size_t)d, cell(c, RQ) + (size_t)l * (size_t)d);
                // attention
                const int half = 1 << (p.sidx[(size_t)l] - 1), kz = p.sidx[(size_t)l] - 1; std::vector<int32_t> av((size_t)d), sc((size_t)T); const size_t ab = (size_t)l * (size_t)H * (size_t)T;
                need(kz >= 4 && kz <= p.KZ, "softmax shift");
                for (int hq = 0; hq < H; hq++) {
                    const int g = hq / p.hh; const int32_t *qv = rqv.data() + hq * 64; const int16_t *K = rq.K + ((size_t)l * (size_t)KV + (size_t)g) * (size_t)rq.Tmax * 64, *V = rq.V + ((size_t)l * (size_t)KV + (size_t)g) * (size_t)rq.Tmax * 64;
                    i32 Mx = INT32_MIN; for (int s = 0; s < T; s++) { i32 a = 0; if (s < rq.n) for (int i = 0; i < 64; i++) a += qv[i] * K[(size_t)s * 64 + (size_t)i]; sc[(size_t)s] = a; if (s <= t) Mx = std::max(Mx, a); }
                    const size_t o = ab + (size_t)hq * (size_t)T; u32 *jj = cell(c, JJ) + o, *fi = cell(c, FI) + o, *ex = cell(c, EX) + o, *pp = cell(c, PP) + o, *qh = cell(c, QH) + o, *qk = cell(c, QK) + o; i64 tot = 0; int cnt = 0; int32_t e_[1024], *av_ = av.data() + hq * 64;
                    u32 *r0 = v0(c, LA1) + o, *i1 = ix(c, LA1) + o, *i2 = ix(c, LA2) + o, *q0 = v0(c, LA3) + o, *q1 = v0(c, LA4) + o, *i3 = ix(c, LA3) + o, *i4 = ix(c, LA4) + o, *i5 = ix(c, LA5) + o, *i7 = ix(c, LA7) + o; i64 sumP = 0;
                    for (int s = 0; s < T; s++) {
                        const i64 dl = (i64)Mx - sc[(size_t)s]; if (s > t) { r0[s] = fint(dl); e_[s] = 0; continue; }
                        if (dl == 0) { fi[s] = R1; ex[s] = fint(4096); e_[s] = 4096; r0[s] = 0; i1[s] = tZ + (u32)kz; i2[s] = tX + 65535; cnt++; }
                        else { const i64 j = (dl - 1) / half, r = dl - j * half; need(j < 65535, "score spread"); e_[s] = m.exp_tab[std::max<i64>(0, 4095 - ((j + 1) >> 1))]; jj[s] = fint(j); ex[s] = fint(e_[s]); r0[s] = fint(r); i1[s] = tZ + (u32)(half + r - 1); i2[s] = tX + (u32)j; }
                        tot += e_[s];
                    }
                    for (int i = 0; i < 64; i++) av_[i] = 0;
                    std::vector<char> inS((size_t)T, 0); std::vector<i64> avd(64, 0);
                    if (CH.at(CH_SOFT) && (CH.a >> l & 1) && (CH.b > 0 || hq == 0)) {   // review attack F1. CH.a: layers; CH.b = 0: first dependent set of head 0; > 0: seed of a combination over all heads
                        std::vector<u64> bv(64, 0); std::vector<std::vector<char>> bc(64); int nk = 0;
                        for (int s = 0; s <= t; s++) { u64 v = 0; for (int i = 0; i < 64; i++) v |= (u64)(V[(size_t)s * 64 + (size_t)i] & 1) << i; std::vector<char> cs_((size_t)T, 0); cs_[(size_t)s] = 1;
                            for (int bit = 63; bit >= 0 && v; bit--) if (v >> bit & 1) { if (bv[(size_t)bit]) { v ^= bv[(size_t)bit]; for (int q = 0; q < T; q++) cs_[(size_t)q] ^= bc[(size_t)bit][(size_t)q]; } else { bv[(size_t)bit] = v; bc[(size_t)bit] = cs_; v = ~0ull; break; } }
                            if (v == 0) { u64 hsh = (u64)CH.b * 0x9e3779b97f4a7c15ull ^ (u64)(l * 1000 + hq) * 0xc2b2ae3d27d4eb4full ^ (u64)nk * 0x165667b19e3779f9ull; hsh ^= hsh >> 29; hsh *= 0xbf58476d1ce4e5b9ull; hsh ^= hsh >> 32;
                                if (CH.b == 0 || (hsh & 1)) for (int q = 0; q < T; q++) inS[(size_t)q] ^= cs_[(size_t)q]; nk++; if (CH.b == 0) break; } }
                        int ns = 0; for (int s = 0; s <= t; s++) ns += inS[(size_t)s]; REC_CNT += ns;
                    }
                    for (int s = 0; s < T; s++) {
                        if (s > t) { q0[s] = fint(tot); q1[s] = fint(tot - 1); continue; }
                        const i64 nm = (i64)8192 * e_[s] + tot, P_ = nm / (2 * tot); i64 a = nm - 2 * tot * P_; int sg_ = 0; if (inS[(size_t)s]) { if (a >= tot) { a -= tot; sg_ = 1; } else { a += tot; sg_ = -1; } }
                        const i64 b_ = 2 * tot - 1 - a, mk = (1 << SR) - 1; pp[s] = sg_ > 0 ? fadd(fint(P_), HALF) : sg_ < 0 ? fsub(fint(P_), HALF) : fint(P_);
                        if (sg_) for (int i = 0; i < 64; i++) avd[(size_t)i] += sg_ * V[(size_t)s * 64 + (size_t)i]; qh[s] = fint(a >> SR); qk[s] = fint(b_ >> SR); q0[s] = fint(a & mk); q1[s] = fint(b_ & mk);
                        i7[s] = tR + 8192 + (u32)P_; sumP += P_;
                        i3[s] = tR + (1u << SR) + (u32)(a & mk); i4[s] = tR + (1u << SR) + (u32)(b_ & mk); i5[s] = tP + (_pdep_u32((u32)(a >> SR), 0xaaaaaaaau) | _pdep_u32((u32)(b_ >> SR), 0x55555555u));
                        if (P_) for (int i = 0; i < 64; i++) av_[i] += (i32)P_ * V[(size_t)s * 64 + (size_t)i];
                    }
                    for (int i = 0; i < 64; i++) { if (avd[(size_t)i] & 1) throw std::runtime_error("review attack: odd"); av_[i] += (i32)(avd[(size_t)i] / 2); }
                    const size_t lh = (size_t)(l * H + hq); cell(c, MX)[lh] = fint(Mx); cell(c, TOT)[lh] = fint(tot); v0(c, LA6)[lh] = fint(cnt - 1); ix(c, LA6)[lh] = tR + (1u << SR) + (u32)(cnt - 1);
                    { const i64 us = 2 * sumP - 8192 + t; need(us >= 0 && us <= 2 * t + 1, "softmax sum"); v0(c, LA8)[lh] = fint(us); ix(c, LA8)[lh] = tR + 1024 + (u32)us; v0(c, LA9)[lh] = fint(2 * t + 1 - us); ix(c, LA9)[lh] = tR + 1024 + (u32)(2 * t + 1 - us); }
                }
                so[(size_t)b] = fit(c, 2 * l, av.data(), d, OO, ORM, (size_t)l * (size_t)d, LO1, LO2, E1O, E2O, p.e1, o16[(size_t)b].data());
            });
            if (err) throw Unprovable(err);
            for (int b = 0; b < B; b++) memcpy(h.p + b * d, o16[(size_t)b].data(), (size_t)d * 2);
            ivl_gemm(q.wo, d, d, h.p, B, acc.p, d);
            PAR for (int b = 0; b < B; b++) guard([&] { add(C[(size_t)b], 2 * l, x.p + b * d, acc.p + b * d, q.c_o, so[(size_t)b]); norm(C[(size_t)b], 2 * l + 1, x.p + b * d, h.p + b * d, eh[(size_t)b]); });
            if (err) throw Unprovable(err);
            ivl_gemm(q.wg, f, d, h.p, B, acc.p, pr); ivl_gemm(q.wu, f, d, h.p, B, acc.p + f, pr);
            PAR for (int b = 0; b < B; b++) guard([&] {
                Col &c = C[(size_t)b]; const int32_t *ac = acc.p + (size_t)b * (size_t)pr; std::vector<int32_t> yv((size_t)(2 * f)), ph((size_t)f), sl((size_t)f); const size_t o = pb + (size_t)(d + 2 * kv), g = (size_t)l * (size_t)f;
                proj(c, o, ac, q.c_g, eh[(size_t)b], f, yv.data()); proj(c, o + (size_t)f, ac + f, q.c_u, eh[(size_t)b], f, yv.data() + f);
                u32 *i4 = ix(c, LP4) + g; for (int r = 0; r < f; r++) { sl[(size_t)r] = q.silu[yv[(size_t)r] + 512]; i4[r] = tS + (u32)(l * 1024 + yv[(size_t)r] + 512); ph[(size_t)r] = sl[(size_t)r] * yv[(size_t)(f + r)]; }
                i2f(sl.data(), (size_t)f, cell(c, SIL) + g);
                for (int k = 0; k < f; k += p.u) for (int n = 1; n < p.u; n *= 2) for (int i = k; i < k + p.u; i += 2 * n) for (int j = i; j < i + n; j++) { i32 a = ph[(size_t)j], e = ph[(size_t)(j + n)]; ph[(size_t)j] = a + e; ph[(size_t)(j + n)] = a - e; }
                so[(size_t)b] = fit(c, 2 * l + 1, ph.data(), f, PQ, PRM, g, LG1, LG2, E1P, E2P, p.e1p, o16[(size_t)b].data());
            });
            if (err) throw Unprovable(err);
            for (int b = 0; b < B; b++) memcpy(h.p + b * f, o16[(size_t)b].data(), (size_t)f * 2);
            ivl_gemm(q.wd, d, f, h.p, B, acc.p, d);
            PAR for (int b = 0; b < B; b++) guard([&] { add(C[(size_t)b], 2 * l + 1, x.p + b * d, acc.p + b * d, q.c_d, so[(size_t)b]); });
            if (err) throw Unprovable(err);
        }
        PAR for (int b = 0; b < B; b++) guard([&] { norm(C[(size_t)b], 2 * L, x.p + b * d, h.p + b * d, eh[(size_t)b]); });
        if (err) throw Unprovable(err);
        bool any = false; for (Col &c : C) any |= c.out;
        if (any) ivl_gemm(m.lm, p.V, d, h.p, B, acc.p, p.V);
        PAR for (int b = 0; b < B; b++) guard([&] {
            Col &c = C[(size_t)b]; u32 *lo = cell(c, DLO), *hi = cell(c, DHI), *i1 = ix(c, LL1), *i2 = ix(c, LL2); const int32_t *ac = acc.p + (size_t)b * (size_t)p.V;
            if (REC && c.out) { int bi = 0; for (int v = 1; v < p.V; v++) if (((i64)ac[v] << m.c_lm[v]) > ((i64)ac[bi] << m.c_lm[bi])) bi = v; REC_NEXT = bi; c.next = bi; } const int nx = c.out ? c.next : 0; const i64 Lu = c.out ? (i64)ac[nx] << m.c_lm[nx] : 0;
            for (int v = 0; v < p.V; v++) { i64 D = c.out ? Lu - ((i64)ac[v] << m.c_lm[v]) - (v < nx) : 0; need(CH.at(CH_BLIND) || D >= 0, "the next token is not the first largest logit"); need(CH.at(CH_BLIND) || D >> (SR + 13) == 0, "logit spread"); lo[v] = fint(D & ((1 << SR) - 1)); hi[v] = fint(D >> SR); i1[v] = tR + (1u << SR) + (u32)(D & ((1 << SR) - 1)); i2[v] = tR + (1u << 13) + ((u32)(D >> SR) & 8191); }
            cell(c, S_LU)[0] = fint(Lu);
            const u32 *e = c.A.p + (size_t)y.sel0 * u; u32 *is = ix(c, LSEL); for (size_t i = 0; i < (size_t)y.seln * u; i++) is[i] = tR + 2 + (e[i] != 0);
        });
        if (err) throw Unprovable(err);
#undef PAR
    }
    // tuple of a lookup: per unit three or four cell pointers and constants. Used by the prover and by the direct checker.
    struct LU { const u32 *k[4]; u32 cst[4]; int tag; };
    LU unit(const Col &c, int lf, int j) const {                                                       // j-th unit of family lf
        const size_t u = (size_t)p.u; auto A = [&](int fam, int q) { return c.A.p + ((size_t)y.a[fam] + (size_t)q) * u; }; const u32 *V0 = c.V0.p + ((size_t)y.l[lf] + (size_t)j) * u, *V1 = c.V1.p + ((size_t)y.l[lf] + (size_t)j) * u;
        LU r = {{0, 0, 0, 0}, {0, 0, 0, 0}, 0}; const u32 F512 = fint(512), SRp = f2(p.SR); const int l = j / std::max(1, p.au);
        switch (lf) {
        case LA1: r.k[0] = V0; r.k[1] = A(FI, j); r.cst[2] = f2(p.sidx[(size_t)l] - 1); r.tag = T_Z; break;
        case LA2: r.k[0] = A(JJ, j); r.k[1] = A(FI, j); r.k[2] = A(EX, j); r.tag = T_X; break;
        case LA3: case LA4: case C5L: case C6L: case C7L: case C8L: case C10L: case LA6: r.k[0] = V0; r.cst[1] = SRp; break;
        case LA5: r.k[0] = A(QH, j); r.k[1] = A(QK, j); r.tag = T_P; break;
        case LN1: r.k[0] = V0; r.tag = T_R; break;                                                     // second entry is a scalar per instance: filled below
        case LN2: r.k[0] = A(XT, j); r.cst[0] = F512; r.tag = T_XT; break;
        case LN3: r.k[0] = A(HLO, j); r.cst[1] = f2(p.kN); break;
        case LN4: r.k[0] = V0; break;
        case LN5: r.k[0] = A(HH, j); r.cst[0] = F512; r.cst[1] = f2(10); break;
        case LP1: r.k[0] = A(PLO, j); r.cst[1] = f2(p.kP); break;
        case LP2: r.k[0] = V0; r.k[1] = V1; break;
        case LP3: r.k[0] = A(PY, j); r.k[1] = A(Py, j); r.k[2] = c.V1.p + ((size_t)y.l[LP2] + (size_t)j) * u; r.tag = T_C10; break;
        case LP4: { const int ll = j / p.fu; r.k[0] = A(Py, ll * p.pu + p.du + p.kvu + j % p.fu); r.k[1] = A(SIL, j); r.cst[2] = fint(ll); r.tag = T_S; break; }
        case LR1: r.k[0] = V0; r.k[1] = V1; break;
        case LR2: { const int n = p.du + p.kvu, ll = j / n, q = j % n; r.k[0] = A(RP, j); r.k[1] = q < p.du ? A(RQ, ll * p.du + q) : nullptr; r.tag = T_C12; break; }   // key and value rows: the committed row, filled by the caller
        case LO1: r.k[0] = A(ORM, j); break; case LG1: r.k[0] = A(PRM, j); break;
        case LO2: r.k[0] = A(OO, j); r.cst[0] = F512; r.cst[1] = f2(10); break; case LG2: r.k[0] = A(PQ, j); r.cst[0] = F512; r.cst[1] = f2(10); break;
        case LX1: r.k[0] = V0; r.k[1] = V1; r.tag = CH.at(CH_RXOLD) ? 0 : 12; break;
        case LX2: r.k[0] = V0; r.cst[1] = f2(p.a[(size_t)y.apos[(size_t)(j / p.du)]]); break;
        case LL1: r.k[0] = A(DLO, j); r.cst[1] = SRp; break; case LL2: r.k[0] = A(DHI, j); r.cst[1] = f2(13); break;
        case LSEL: r.k[0] = c.A.p + ((size_t)y.sel0 + (size_t)j) * u; r.cst[1] = f2(1); break;
        case C1: r.k[0] = A(S_SH, j); r.k[1] = A(S_PWSH, j); r.k[2] = A(S_SGA, j); r.k[3] = A(S_THA, j); r.tag = 9; break;
        case C2: r.k[0] = A(S_S, j); r.k[1] = A(S_PWS, j); r.k[2] = A(S_SGB, j); r.k[3] = A(S_THB, j); r.tag = 9; break;
        case C3: r.k[0] = V0; r.k[1] = A(S_EH, j); r.tag = 11; break;
        case C4: r.k[0] = A(S_MANT, j); r.k[1] = A(S_JX, j); r.k[2] = A(S_SLO, j); r.k[3] = A(S_SHI, j); r.tag = T_Q; break;
        case C5H: r.k[0] = A(S_DLH, j); r.cst[1] = SRp; break; case C6H: r.k[0] = A(S_DHH, j); r.cst[1] = SRp; break; case C7H: r.k[0] = A(S_HIA, j); r.cst[1] = SRp; break; case C8H: r.k[0] = A(S_HIB, j); r.cst[1] = SRp; break; case C10H: r.k[0] = A(S_HIO, j); r.cst[1] = SRp; break;
        case C9: r.k[0] = A(S_SP, j); r.k[1] = A(S_PWSP, j); r.k[2] = A(S_SGO, j); r.k[3] = A(S_THO, j); r.tag = 10; break;
        case C9B: r.k[0] = V0; r.k[1] = A(S_ES, j); r.tag = 11; break;
        case LA7: r.k[0] = A(PP, j); r.cst[1] = f2(13); break;                                        // softmax numerator < 2^13
        case LA8: case LA9: r.k[0] = V0; r.cst[1] = f2(10); break;                                   // 2 sum P - 8192 + t and its distance to 2 t + 1, both < 2^10
        case LX3: r.k[0] = A(XSH, j); r.cst[1] = f2(10); break; case LX4: r.k[0] = V0; r.cst[1] = f2(10); break;     // the two limbs of XSP + 2^19
        case C11: r.k[0] = A(S_S, j); r.cst[0] = fint(-(i64)p.kN - 1); r.cst[1] = f2(5); break;        // normalisation shift - kN - 1 in [0, 32)
        }
        // scalars of an instance that enter every tuple of its units
        auto S = [&](int fam, int mi) { return c.A.p[(size_t)y.a[fam] * u + (size_t)mi]; };
        if (lf == LN1 || lf == LN2) r.cst[1] = S(S_PWSH, j / p.du);
        if (lf == LN4) r.cst[1] = fmul(S(S_PWS, j / p.du), f2(-p.kN));
        if (lf == LO1) r.cst[1] = S(S_PWSP, 2 * (j / p.du));
        if (lf == LG1) r.cst[1] = S(S_PWSP, 2 * (j / p.fu) + 1);
        return r;
    }
};
