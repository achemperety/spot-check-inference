// The argument about columns: lookups, then two batched sumchecks that turn every remaining claim into a linear claim about committed
// cells. `Proto::run` is executed by both sides; code under `if (P)` is the prover's.
#pragma once
#include "gkr.h"
struct StCol { int rq, t, tok, next, out; };
struct StReq { u8 root[32]; int n, use; };                              // commitment, positions, number of the random row used
struct Stmt { u8 wroot[32]; std::vector<StReq> r; std::vector<StCol> c; };

// ---------------------------------------------------------------- batched sumcheck over products of a few arrays
struct Mono { E4 c; std::vector<int> f; };
struct Group { int n, deg; std::vector<EA> f; std::vector<Mono> m; E4 coef, claim, rp[5]; };   // coef * sum_x sum_mono c * prod f(x); rp: last round polynomial
template <class T> INL T mono_eval(const std::vector<Mono> &m, const T *v, int only, const T &zero, T (*lift)(const E4 &)) {
    T s = zero; for (const Mono &q : m) { if (only && (int)q.f.size() != only) continue; T a = v[q.f[0]]; for (size_t i = 1; i < q.f.size(); i++) a = a * v[q.f[i]]; if (q.c != E1) a = a * lift(q.c); s = s + a; } return s;
}
static VE lift_v(const E4 &a) { return eset(a); } static E4 lift_s(const E4 &a) { return a; }
static void group_round(Group &g, size_t h, E4 c[5]) {                    // true coefficients of the round polynomial
    const int k = (int)g.f.size(); E4 e0 = E0, em = E0, e2 = E0, ei = E0;
    if (h >= 16) {
#pragma omp parallel if (h > 2048)
        {
            VE s0 = vz(), sm = vz(), s2 = vz(), si = vz(), a[16], b[16], v[16];
#pragma omp for schedule(static) nowait
            for (size_t x = 0; x < h; x += 16) {
                for (int j = 0; j < k; j++) { a[j] = eld(g.f[(size_t)j].c, x); b[j] = eld(g.f[(size_t)j].c, x + h) - a[j]; }
                s0 = s0 + mono_eval(g.m, a, 0, vz(), lift_v); si = si + mono_eval(g.m, b, g.deg, vz(), lift_v);
                if (g.deg >= 3) { for (int j = 0; j < k; j++) v[j] = a[j] - b[j]; sm = sm + mono_eval(g.m, v, 0, vz(), lift_v); }
                if (g.deg >= 4) { for (int j = 0; j < k; j++) v[j] = a[j] + b[j] + b[j]; s2 = s2 + mono_eval(g.m, v, 0, vz(), lift_v); }
            }
#pragma omp critical
            { e0 += esum(s0); em += esum(sm); e2 += esum(s2); ei += esum(si); }
        }
    } else for (size_t x = 0; x < h; x++) {
        E4 a[16], b[16], v[16]; for (int j = 0; j < k; j++) { a[j] = g.f[(size_t)j].at(x); b[j] = g.f[(size_t)j].at(x + h) - a[j]; }
        e0 += mono_eval(g.m, a, 0, E0, lift_s); ei += mono_eval(g.m, b, g.deg, E0, lift_s);
        if (g.deg >= 3) { for (int j = 0; j < k; j++) v[j] = a[j] - b[j]; em += mono_eval(g.m, v, 0, E0, lift_s); }
        if (g.deg >= 4) { for (int j = 0; j < k; j++) v[j] = a[j] + b[j] + b[j]; e2 += mono_eval(g.m, v, 0, E0, lift_s); }
    }
    const E4 e1 = g.claim - e0; static const u32 i2 = finv(toM(2)), i6 = finv(toM(6)); for (int i = 0; i < 5; i++) c[i] = E0; c[0] = e0;
    if (g.deg == 2) { c[2] = ei; c[1] = e1 - e0 - ei; }
    else if (g.deg == 3) { c[3] = ei; c[2] = mulb(e1 + em, i2) - e0; c[1] = e1 - c[0] - c[2] - c[3]; }
    else { c[4] = ei; c[2] = mulb(e1 + em, i2) - e0 - ei; E4 hh = mulb(e1 - em, i2), q = e2 - e0 - mulb(c[2], toM(4)) - mulb(ei, toM(16)); c[3] = mulb(q - hh - hh, i6); c[1] = hh - c[3]; }
}
static void fold(EA &f, size_t h, const E4 &r) {
    if (h >= 16) { const VE vr = eset(r);
#pragma omp parallel for schedule(static) if (h > 4096)
        for (size_t x = 0; x < h; x += 16) { VE a = eld(f.c, x); est(f.c, x, a + vr * (eld(f.c, x + h) - a)); }
    } else for (size_t x = 0; x < h; x++) { E4 a = f.at(x); f.set(x, a + r * (f.at(x + h) - a)); }
}
static Aff batched(Sess &S, std::vector<Group> &G, int n, int deg, Aff claim, std::vector<E4> &pt) {
    // A group with fewer variables starts later; before that it is a constant, so its sum carries the factor 2^-(n - g.n). g.claim stays unscaled.
    for (int i = 0; i < n; i++) {
        E4 c[5] = {E0, E0, E0, E0, E0}; const size_t h = (size_t)1 << (n - i - 1);
        if (S.prover) for (Group &g : G) {
            const int late = n - g.n; const E4 k = mulb(g.coef, fpow2(-std::min(i + 1, late)));
            if (i < late) c[0] += k * g.claim; else { for (E4 &v : g.rp) v = E0; group_round(g, h, g.rp); for (int j = 0; j < 5; j++) c[j] += k * g.rp[j]; }
        }
        claim = S.round(claim, S.prover ? c : nullptr, deg, pt);
        if (S.prover) for (Group &g : G) if (i >= n - g.n) { const E4 r = pt.back(), *k = g.rp; g.claim = k[0] + r * (k[1] + r * (k[2] + r * (k[3] + r * k[4]))); for (EA &f : g.f) fold(f, h, r); }
    }
    return claim;
}
// The same sumcheck for arrays that are lists of units of u cells: rows are pointers into the witness (base field) or own extension
// rows, absent rows are zero, and factors that are constant or shared over units stay outside. The unit number is bound first.
struct URow { const u32 *p = 0; bool ext = false; };                      // u values, or four coordinate rows of u values
struct UTerm { std::vector<E4> W; const EA *C; std::vector<int> S; };      // sum over U, j of W[U] C[j] prod_{k in S} f_k[U][j]; C null: 1; W empty: 1
struct UGroup {
    int nu = 0, deg = 0; size_t N = 0; std::vector<std::vector<URow>> f; std::vector<UTerm> t; E4 coef = E1, claim = E0, rp[5], r = E0; Buf<u32> st; bool pend = false;
    void init(int nu_, int deg_, size_t N_, int arrays) { nu = nu_; deg = deg_; N = N_; f.assign((size_t)arrays, std::vector<URow>(N_)); }
};
INL VE uld(const URow &r, size_t j, size_t u) { if (!r.p) return vz(); VE v = vz(); v.c[0] = vld(r.p + j); if (r.ext) for (int k = 1; k < 4; k++) v.c[k] = vld(r.p + (size_t)k * u + j); return v; }
static URow ufold(const URow &a, const URow &b, const VE &r, u32 *o, size_t u) {
    if (!a.p && !b.p) return {}; const bool e = a.ext || b.ext;
    for (size_t j = 0; j < u; j += 16) { VE x = uld(a, j, u), v; if (e) v = x + r * (uld(b, j, u) - x); else { const V d = vsub(b.p ? vld(b.p + j) : _mm512_setzero_si512(), x.c[0]); v = vemb(r, d); v.c[0] = vadd(v.c[0], x.c[0]); } for (int k = 0; k < 4; k++) vst(o + (size_t)k * u + j, v.c[k]); }
    return {o, true};
}
// applies the pending challenge, then gives the round polynomial over pairs (U, U + h)
static void ug_round(UGroup &g, size_t h, size_t u) {
    const size_t K = g.f.size(), nt = g.t.size(), h2 = 2 * h, N1 = g.pend ? std::min(g.N, h2) : g.N; Buf<u32> ns; const bool first = g.pend && !g.st.p; if (first) ns.init(N1 * K * 4 * u, false); u32 *dst = first ? ns.p : g.st.p; const VE vr = eset(g.r);
    if (g.pend) for (auto &t : g.t) if (!t.W.empty()) { for (size_t U = 0; U < N1; U++) { const E4 b = U + h2 < g.N ? t.W[U + h2] : E0; t.W[U] += g.r * (b - t.W[U]); } t.W.resize(N1); }
    E4 c[5] = {E0, E0, E0, E0, E0}; static const u32 i2 = finv(toM(2));
#pragma omp parallel
    {
        E4 lc[5] = {E0, E0, E0, E0, E0};
#pragma omp for schedule(dynamic, 4) nowait
        for (size_t U = 0; U < std::min(h, N1); U++) {
            if (g.pend) for (size_t k = 0; k < K; k++) for (size_t v = U; v < N1; v += h) g.f[k][v] = ufold(g.f[k][v], v + h2 < g.N ? g.f[k][v + h2] : URow{}, vr, dst + (v * K + k) * 4 * u, u);
            const bool hi = U + h < N1; const URow no{};
            for (size_t m = 0; m < nt; m++) {
                const UTerm &t = g.t[m]; const size_t s = t.S.size(); const URow *A[3], *B[3]; bool za = false, zb = !hi; for (size_t k = 0; k < s; k++) { A[k] = &g.f[(size_t)t.S[k]][U]; B[k] = hi ? &g.f[(size_t)t.S[k]][U + h] : &no; za |= !A[k]->p; zb |= !B[k]->p; }
                if (za && zb) { bool any = false; for (size_t k = 0; k < s; k++) any |= A[k]->p || B[k]->p; if (!any || s == 1) continue; }
                VE q[4] = {vz(), vz(), vz(), vz()};                       // values at 0, 1, -1 and the leading coefficient
                for (size_t j = 0; j < u; j += 16) {
                    VE a = uld(*A[0], j, u), b = uld(*B[0], j, u), d = b - a, n = a - d; for (size_t k = 1; k < s; k++) { const VE a1 = uld(*A[k], j, u), b1 = uld(*B[k], j, u), d1 = b1 - a1; a = a * a1; b = b * b1; d = d * d1; if (s == 3) n = n * (a1 - d1); }
                    if (t.C) { const VE w = eld(t.C->c, j); a = a * w; if (s > 1) b = b * w; d = d * w; if (s == 3) n = n * w; }
                    q[0] = q[0] + a; q[1] = q[1] + b; q[3] = q[3] + d; if (s == 3) q[2] = q[2] + n;
                }
                const E4 e0 = esum(q[0]), e1 = esum(q[1]), en = esum(q[2]), ed = esum(q[3]); E4 co[4] = {e0, E0, E0, E0};
                if (s == 1) co[1] = ed; else if (s == 2) { co[2] = ed; co[1] = e1 - e0 - ed; } else { co[3] = ed; co[2] = mulb(e1 + en, i2) - e0; co[1] = mulb(e1 - en, i2) - ed; }
                const bool c1 = t.W.empty(); const E4 w0 = c1 ? E1 : t.W[U], w1 = c1 ? E0 : (hi ? t.W[U + h] : E0) - w0; for (size_t k = 0; k <= s; k++) { lc[k] += w0 * co[k]; lc[k + 1] += w1 * co[k]; }
            }
        }
#pragma omp critical
        for (int k = 0; k < 5; k++) c[k] += lc[k];
    }
    if (first) { std::swap(g.st.p, ns.p); std::swap(g.st.n, ns.n); } g.N = N1; g.pend = false; for (int k = 0; k < 5; k++) g.rp[k] = c[k];
}
// one row per array is left: hand over to the plain version for the cell number. Factor 0..terms-1: weight times C, then the arrays
static Group ug_cells(UGroup &g, size_t u, int ub) {
    Group q; q.n = ub; q.deg = g.deg; q.coef = g.coef; q.claim = g.claim; const VE vr = eset(g.r); for (auto &t : g.t) { if (t.W.empty()) t.W.assign(1, E1); else if (g.pend) t.W[0] += g.r * ((g.N > 1 ? t.W[1] : E0) - t.W[0]); }
    for (auto &t : g.t) { EA a(u); const VE w = eset(t.W[0]); for (size_t j = 0; j < u; j += 16) est(a.c, j, t.C ? w * eld(t.C->c, j) : w); q.f.push_back(std::move(a)); }
    for (auto &x : g.f) { EA a(u); for (size_t j = 0; j < u; j += 16) { VE v = uld(x[0], j, u); if (g.pend) v = v + vr * (uld(g.N > 1 ? x[1] : URow{}, j, u) - v); est(a.c, j, v); } q.f.push_back(std::move(a)); }
    for (size_t m = 0; m < g.t.size(); m++) { Mono o{E1, {(int)m}}; for (int k : g.t[m].S) o.f.push_back((int)g.t.size() + k); q.m.push_back(o); } return q;
}
static Aff batched_units(Sess &S, std::vector<UGroup> &G, std::vector<Group> &fin, int n, int ub, int deg, Aff claim, std::vector<E4> &pt) {
    const size_t u = (size_t)1 << ub;
    for (int i = 0; i < n; i++) {
        E4 c[5] = {E0, E0, E0, E0, E0}; const bool cells = i >= n - ub;
        if (S.prover && i == n - ub) for (UGroup &g : G) fin.push_back(ug_cells(g, u, ub));
        auto poly = [&](const E4 *k, const E4 &r) { return k[0] + r * (k[1] + r * (k[2] + r * (k[3] + r * k[4]))); };
        if (S.prover) for (size_t q = 0; q < G.size(); q++) { UGroup &g = G[q]; const int late = n - ub - g.nu; const E4 k = mulb(g.coef, fpow2(-std::min(i + 1, late))); if (i < late) { c[0] += k * g.claim; continue; } E4 *rp = g.rp; if (cells) { rp = fin[q].rp; for (int j = 0; j < 5; j++) rp[j] = E0; group_round(fin[q], (size_t)1 << (n - i - 1), rp); } else ug_round(g, (size_t)1 << (n - ub - i - 1), u); for (int j = 0; j < 5; j++) c[j] += k * rp[j]; }
        claim = S.round(claim, S.prover ? c : nullptr, deg, pt); const E4 r = pt.back();
        if (S.prover) for (size_t q = 0; q < G.size(); q++) { UGroup &g = G[q]; if (i < n - ub - g.nu) continue; if (cells) { fin[q].claim = poly(fin[q].rp, r); for (EA &f : fin[q].f) fold(f, (size_t)1 << (n - i - 1), r); } else { g.claim = poly(g.rp, r); g.r = r; g.pend = true; } }
    }
    return claim;
}
// ---------------------------------------------------------------- lookup tables as columns; entries that come from the model vectors are left 0 in the public form
struct TabCache {
    Buf<u32> k[4]; std::vector<E4> tag;                                   // tag column as a multiple of gamma^4 (added when gamma is known)
    Buf<u32> tg;
    TabCache(const Pub &p, const Layout &y, const ModelVec *mv) {
        const size_t u = (size_t)p.u, n = (size_t)y.UT * u; for (auto &b : k) b.init(n); tg.init(n); ModelVec z; if (!mv) { z.v.assign((size_t)y.UM * u, 0); mv = &z; }
        for (int f = 0; f < NTF; f++) {
            const size_t b = (size_t)y.t[f] * u;
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < (size_t)(y.t[f + 1] - y.t[f]) * u; i++) { Tup t = table_entry(p, y, *mv, f, (u32)i); for (int j = 0; j < 4; j++) k[j][b + i] = t.k[j]; tg[b + i] = fint(t.tag); }
        }
    }
};
static inline E4 dotb(const EA &w, const u32 *c, size_t u) { VE s = vz(); for (size_t i = 0; i < u; i += 16) s = s + vemb(eld(w.c, i), vld(c + i)); return esum(s); }
static inline E4 dotee(const u32 *const a[4], size_t i, const u32 *const b[4], size_t j, size_t n) { VE s = vz(); for (size_t k = 0; k < n; k += 16) s = s + eld(a, i + k) * eld(b, j + k); return esum(s); }
static inline EA to_ea(const std::vector<E4> &v) { EA a(v.size()); for (size_t i = 0; i < v.size(); i++) a.set(i, v[i]); return a; }
typedef std::shared_ptr<std::vector<E4>> Inner;
static inline Inner mk(std::vector<E4> v) { return std::make_shared<std::vector<E4>>(std::move(v)); }

struct Proto {
    const Pub &p; const Layout &y; const Stmt &st; Sess &S; const bool P; Tiles tl; InMap im; const int B; const size_t u;
    // prover's data
    const WitGen *wg = 0; std::vector<Col> *C = 0; std::vector<const u32 *> D; const u32 *A = 0; const TabCache *tab = 0, *tpub; const ModelVec *mv = 0; const Model *m = 0;
    const int16_t *cos_ = 0, *sin_ = 0;                                   // rotary table, public
    int nk_() const { return p.du + p.kvu; }
    std::function<void(const E4 *, EA &)> pass; EA VT, V2; std::vector<E4> tw;      // weight pass: eq values of the lookup point -> all tiles folded over their rows (VT); V2: what gets committed; tw: point of the fold over stacks
    // challenges and points
    E4 al, g1, g2, g3, g4, kap, om; std::vector<E4> z, s1, s2, WT; int n = 0, n1 = 0, n1m = 0, n1h = 0, n2 = 0;
    Proto(const Pub &p_, const Layout &y_, const Stmt &s, Sess &S_, const TabCache *tp) : p(p_), y(y_), st(s), S(S_), P(S_.prover), tl(p_, y_), im(p_), B((int)s.c.size()), u((size_t)p_.u), tpub(tp) {}
    const E4 &W(int b, int lf, int j) const { return WT[(size_t)b * y.UL + y.l[lf] + (size_t)j]; }
    u32 aU(int b, int fam, int j) const { return (u32)b * y.UA + y.a[fam] + (u32)j; }                 // witness unit
    const u32 *cell(int b, int fam, int j = 0) const { return A + (size_t)aU(b, fam, j) * u; }
    static E4 sum(const std::vector<E4> &v, size_t a, size_t b) { E4 s = E0; for (size_t i = a; i < b; i++) s += v[i]; return s; }

    void leaves(Layer4 &L) const {
        const size_t N = (size_t)y.leafUnits * u; L.init(N); const size_t nc = (size_t)B * y.UL; const VE z0 = vz(), one = eset(E1);
#pragma omp parallel for schedule(dynamic, 32)
        for (size_t U = 0; U < nc; U++) {
            const int b = (int)(U / y.UL), q = (int)(U % y.UL); int f = 0; while (f < NLF && (u32)q >= y.l[f + 1]) f++;
            const size_t o = U * u; if (f == NLF || (u32)q - y.l[f] >= y.ln[f]) { for (size_t i = 0; i < u; i += 16) { L.st(o + i, 0, z0); L.st(o + i, 1, one); } continue; }
            const Col &c = (*C)[(size_t)b]; const int j = q - (int)y.l[f]; WitGen::LU t = wg->unit(c, f, j);
            if (f == LR2) { const int nk = p.du + p.kvu, r = j % nk; if (r >= p.du) t.k[1] = D[(size_t)c.rq] + (size_t)((c.t * p.L + j / nk) * p.kvu + r - p.du) * u; }
            const E4 a = al - ef(t.cst[0]) - mulb(g1, t.cst[1]) - mulb(g2, t.cst[2]) - mulb(g3, t.cst[3]) - mulb(g4, fint(t.tag)); const VE va = eset(a), G[3] = {eset(g1), eset(g2), eset(g3)}; const u32 *ix = c.ix.p + (size_t)q * u;
            for (size_t i = 0; i < u; i += 16) {
                VE d = va, m = z0; if (t.k[0]) d.c[0] = vsub(d.c[0], vld(t.k[0] + i));
                for (int k = 1; k < 4; k++) if (t.k[k]) d = d - vemb(G[k - 1], vld(t.k[k] + i));
                m.c[0] = _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(_mm512_loadu_si512(ix + i), _mm512_set1_epi32(-1)), VSET(R1)); L.st(o + i, 0, m); L.st(o + i, 1, d);
            }
        }
        const u32 *mu = A + (size_t)y.aMult * u; const VE va = eset(al), G[4] = {eset(g1), eset(g2), eset(g3), eset(g4)};
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < (size_t)y.UT * u; i += 16) {
            VE d = va; d.c[0] = vsub(d.c[0], vld(tab->k[0].p + i)); for (int k = 1; k < 4; k++) d = d - vemb(G[k - 1], vld(tab->k[k].p + i)); d = d - vemb(G[3], vld(tab->tg.p + i));
            VE nn = z0; nn.c[0] = vsub(_mm512_setzero_si512(), vld(mu + i)); L.st(nc * u + i, 0, nn); L.st(nc * u + i, 1, d);
        }
    }
    void run();
};
