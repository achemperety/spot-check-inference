// Sum of fractions over all lookups, layer by layer (LogUp-GKR). Node x of a layer adds nodes x and x + half of the next one.
#pragma once
#include "sess.h"
struct EqSplit {                                                         // eq(z, x) over the last k variables of z as a product of two small tables; the low one is shared by all rounds of a layer
    static constexpr int LO = 10; int lo; EA l; std::vector<std::vector<E4>> hi;                        // hi[k]: table over variables n-k .. n-LO-1
    EqSplit(const E4 *z, int n) : lo(std::min(n, LO)) {
        auto t = eq_table(z + (n - lo), lo); l.init(std::max<size_t>(16, t.size())); l.zero(); for (size_t i = 0; i < t.size(); i++) l.set(i, t[i]);
        hi.resize((size_t)n + 1); std::vector<E4> h(1, E1); for (int k = lo; k <= n; k++) { hi[(size_t)k] = h; if (k == n) break; const E4 &v = z[n - k - 1]; std::vector<E4> g(h.size() * 2); for (size_t j = 0; j < h.size(); j++) { g[j + h.size()] = h[j] * v; g[j] = h[j] - g[j + h.size()]; } h.swap(g); }
    }
};
// All values of 16 neighbouring nodes sit side by side: few memory streams, which the hardware can follow.
template <int K> struct Blk {                                             // K extension elements per node
    u32 *d = 0; size_t n = 0; Blk() {} Blk(const Blk &) = delete; Blk &operator=(const Blk &) = delete; Blk(Blk &&o) { d = o.d; n = o.n; o.d = 0; } ~Blk() { big_free(d); }
    void init(size_t m) { big_free(d); n = m; d = big_alloc<u32>(((m + 15) & ~(size_t)15) * 4 * K + 16); }
    VE ld(size_t i, int j) const { const u32 *q = d + i * 4 * K + 64 * j; return {{vld(q), vld(q + 16), vld(q + 32), vld(q + 48)}}; }                  // i: multiple of 16
    void st(size_t i, int j, const VE &v) { u32 *q = d + i * 4 * K + 64 * j; for (int k = 0; k < 4; k++) vst(q + 16 * k, v.c[k]); }
    E4 at(size_t i, int j) const { const u32 *q = d + (i & ~(size_t)15) * 4 * K + 64 * j + (i & 15); return {{q[0], q[16], q[32], q[48]}}; }
    void set(size_t i, int j, const E4 &v) { u32 *q = d + (i & ~(size_t)15) * 4 * K + 64 * j + (i & 15); for (int k = 0; k < 4; k++) q[16 * k] = v.c[k]; }
};
typedef Blk<2> Layer4;                                                    // 0: numerator, 1: denominator
struct Gkr {
    int n; size_t used; std::vector<Layer4> L;                            // L[k]: 2^k nodes; L[n]: the leaves, `used` of them, the rest are 0/1
    void build() {
        for (int k = n - 1; k >= 1; k--) {
            const Layer4 &c = L[(size_t)k + 1]; const size_t h = (size_t)1 << k, up = std::min(c.n > h ? c.n - h : 0, h); Layer4 &o = L[(size_t)k]; o.init(h);
#pragma omp parallel for schedule(static) if (h > 4096)
            for (size_t x = 0; x < h; x += 16) {
                if (x >= up) { o.st(x, 0, c.ld(x, 0)); o.st(x, 1, c.ld(x, 1)); }
                else if (x + 16 <= up) { const VE p0 = c.ld(x, 0), q0 = c.ld(x, 1), p1 = c.ld(x + h, 0), q1 = c.ld(x + h, 1); o.st(x, 0, p0 * q1 + p1 * q0); o.st(x, 1, q0 * q1); }
                else for (size_t i = x; i < std::min(x + 16, h); i++) { E4 a = c.at(i, 0), b = c.at(i, 1), e = i < up ? c.at(i + h, 0) : E0, f = i < up ? c.at(i + h, 1) : E1; o.set(i, 0, a * f + e * b); o.set(i, 1, b * f); }
            }
        }
    }
};
// one layer: claim = sum_x eq(z, x) [p0 q1 + q0 s1](x) with s1 = p1 + lambda q1. Returns the point; the four folded values in out.
static Aff gkr_layer(Sess &S, Gkr *g, int k, const std::vector<E4> &z, const E4 &lam, Aff claim, E4 truth, std::vector<E4> &pt, E4 out[4]) {
    if (!S.prover) { for (int i = 0; i < k; i++) claim = S.round(claim, nullptr, 3, pt); return claim; }
    const Layer4 &c = g->L[(size_t)k + 1]; const size_t N = (size_t)1 << k, up = std::min(c.n - N, N); Blk<4> f; f.init(std::max<size_t>(N / 2, 16));   // p0, q0, q1, s1
    const VE vl = eset(lam), one = eset(E1), ls = eset(lam);
    auto src = [&](size_t x, VE o[4]) {                                   // the four arrays read straight from the layer below
        o[0] = c.ld(x, 0); o[1] = c.ld(x, 1);
        if (x + 16 <= up) { o[2] = c.ld(x + N, 1); o[3] = c.ld(x + N, 0) + vl * o[2]; } else if (x >= up) { o[2] = one; o[3] = ls; }
        else { alignas(64) u32 b[4][4][16]; for (size_t i = 0; i < 16; i++) { const E4 q1 = x + i < up ? c.at(x + i + N, 1) : E1, p1 = x + i < up ? c.at(x + i + N, 0) : E0, s1 = p1 + lam * q1; for (int j = 0; j < 4; j++) { b[2][j][i] = q1.c[j]; b[3][j][i] = s1.c[j]; } } for (int j = 0; j < 4; j++) { o[2].c[j] = vld(b[2][j]); o[3].c[j] = vld(b[3][j]); } }
    };
    auto srs = [&](size_t x, E4 o[4]) { o[0] = c.at(x, 0); o[1] = c.at(x, 1); o[2] = x < up ? c.at(x + N, 1) : E1; o[3] = (x < up ? c.at(x + N, 0) : E0) + lam * o[2]; };
    E4 pre = E1, r = E0; const EqSplit eq(z.data(), k);
    for (int i = 0; i < k; i++) {
        const size_t h = N >> (i + 1); const int kl = std::min(k - i - 1, eq.lo); const size_t bl = (size_t)1 << kl; E4 t0 = E0, ti = E0; const VE vr = eset(r);
        EA low; const EA *el = &eq.l; if (kl < eq.lo) { auto t = eq_table(z.data() + i + 1, kl); low.init(std::max<size_t>(16, t.size())); for (size_t q = 0; q < t.size(); q++) low.set(q, t[q]); el = &low; } const std::vector<E4> one1(1, E1); const std::vector<E4> &eh = kl < eq.lo ? one1 : eq.hi[(size_t)(k - i - 1)];
        if (h >= 16) {
#pragma omp parallel if (h > 1024)
            {
                VE a0 = vz(), ai = vz();
#pragma omp for schedule(static) nowait
                for (size_t b = 0; b < h; b += bl) {
                    VE s0 = vz(), si = vz();
                    for (size_t x = b; x < b + bl; x += 16) {
                        VE lo[4], hi[4];
                        if (i == 0) { src(x, lo); src(x + h, hi); }
                        else if (i == 1) { VE u0[4], u1[4], u2[4], u3[4]; src(x, u0); src(x + h, u1); src(x + 2 * h, u2); src(x + 3 * h, u3); for (int j = 0; j < 4; j++) { lo[j] = u0[j] + vr * (u2[j] - u0[j]); hi[j] = u1[j] + vr * (u3[j] - u1[j]); f.st(x, j, lo[j]); f.st(x + h, j, hi[j]); } }
                        else for (int j = 0; j < 4; j++) { VE a = f.ld(x, j), e = f.ld(x + h, j); lo[j] = a + vr * (f.ld(x + 2 * h, j) - a); hi[j] = e + vr * (f.ld(x + 3 * h, j) - e); f.st(x, j, lo[j]); f.st(x + h, j, hi[j]); }
                        const VE w = eld(el->c, x - b);
                        s0 = s0 + w * (lo[0] * lo[2] + lo[1] * lo[3]); si = si + w * ((hi[0] - lo[0]) * (hi[2] - lo[2]) + (hi[1] - lo[1]) * (hi[3] - lo[3]));
                    }
                    const VE e = eset(eh[b / bl]); a0 = a0 + e * s0; ai = ai + e * si;
                }
#pragma omp critical
                { t0 += esum(a0); ti += esum(ai); }
            }
        } else for (size_t x = 0; x < h; x++) {
            E4 lo[4], hi[4];
            if (i == 0) { srs(x, lo); srs(x + h, hi); }
            else if (i == 1) { E4 u2[4], u3[4]; srs(x, lo); srs(x + h, hi); srs(x + 2 * h, u2); srs(x + 3 * h, u3); for (int j = 0; j < 4; j++) { lo[j] += r * (u2[j] - lo[j]); hi[j] += r * (u3[j] - hi[j]); f.set(x, j, lo[j]); f.set(x + h, j, hi[j]); } }
            else for (int j = 0; j < 4; j++) { E4 a = f.at(x, j), e = f.at(x + h, j); lo[j] = a + r * (f.at(x + 2 * h, j) - a); hi[j] = e + r * (f.at(x + 3 * h, j) - e); f.set(x, j, lo[j]); f.set(x + h, j, hi[j]); }
            const E4 w = eh[x >> kl] * el->at(x & (bl - 1)); t0 += w * (lo[0] * lo[2] + lo[1] * lo[3]); ti += w * ((hi[0] - lo[0]) * (hi[2] - lo[2]) + (hi[1] - lo[1]) * (hi[3] - lo[3]));
        }
        const E4 zi = z[(size_t)i], e0 = E1 - zi, e1 = zi + zi - E1, t1 = (truth * einv(pre) - e0 * t0) * einv(zi), a1 = t1 - t0 - ti;
        E4 co[4] = {pre * e0 * t0, pre * (e0 * a1 + e1 * t0), pre * (e0 * ti + e1 * a1), pre * e1 * ti};
        claim = S.round(claim, co, 3, pt); r = pt.back(); truth = co[0] + r * (co[1] + r * (co[2] + r * co[3])); pre *= eq1(zi, r);
    }
    if (k == 0) { E4 o[4]; srs(0, o); for (int j = 0; j < 4; j++) f.set(0, j, o[j]); } else if (k == 1) { E4 a[4], b[4]; srs(0, a); srs(1, b); for (int j = 0; j < 4; j++) { f.set(0, j, a[j]); f.set(1, j, b[j]); } }
    for (int j = 0; j < 4; j++) out[j] = k ? f.at(0, j) + r * (f.at(1, j) - f.at(0, j)) : f.at(0, j);
    out[3] = out[3] - lam * out[2]; std::swap(out[1], out[3]); std::swap(out[2], out[3]);                 // -> p0, p1, q0, q1
    return claim;
}
// whole tree: returns the claims about the leaves at the point z (n variables)
static void gkr_run(Sess &S, Gkr *g, int n, std::vector<E4> &z, Aff &Pc, Aff &Qc, E4 *tP, E4 *tQ) {
    E4 v[4] = {E0, E0, E0, E0}, qr = E0; auto get = [&](const Layer4 &l) { v[0] = l.at(0, 0); v[1] = l.at(1, 0); v[2] = l.at(0, 1); v[3] = l.at(1, 1); };
    if (S.prover) { get(g->L[1]); qr = v[2] * v[3]; }
    std::vector<M1> m; for (auto &x : v) m.push_back(S.send(x)); M1 mq = S.send(qr), mi = S.send(S.prover ? einv(qr) : E0);
    { const Aff a = S.mul(m[0], m[3]), b = S.mul(m[1], m[2]), c = S.mul(m[2], m[3]), d = S.mul(mq, mi); S.zero(a + b); S.zero(c - mq.a); S.zero(d - aff(E1)); }     // the fractions add up to 0 / nonzero. One product per statement: their order is part of the format
    E4 tp = E0, tq = E0; z.clear();
    auto step = [&]() { E4 r = S.chal(); Pc = (E1 - r) * m[0].a + r * m[1].a; Qc = (E1 - r) * m[2].a + r * m[3].a; tp = v[0] + r * (v[1] - v[0]); tq = v[2] + r * (v[3] - v[2]); z.insert(z.begin(), r); };
    step();
    for (int k = 1; k < n; k++) {
        const E4 lam = S.chal(); std::vector<E4> pt; Aff c = gkr_layer(S, g, k, z, lam, Pc + lam * Qc, tp + lam * tq, pt, v);
        m.clear(); for (auto &x : v) m.push_back(S.send(x));
        E4 e = E1; for (int i = 0; i < k; i++) e *= eq1(z[(size_t)i], pt[(size_t)i]);
        const Aff a0 = S.mul(m[0], m[3]), a1 = S.mul(m[1], m[2]), a2 = S.mul(m[2], m[3]); S.zero(c - e * (a0 + a1 + lam * a2)); z = pt; step();
    }
    *tP = tp; *tQ = tq;
}
