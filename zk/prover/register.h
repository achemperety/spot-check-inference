// One-time check of the weight commitment: a random combination of its rows, hidden by a random row, is the codeword of a short enough
// vector. After it, every proof needs only few positions of the weight matrix.
#pragma once
#include "levels.h"
// sum over c < n of t^c eq(s, c), s[0] = top bit of c
static E4 prefix_powers(const E4 *s, int k, size_t n, const E4 &t) {
    if (n >> k) { E4 r = E1, b = t; for (int i = 0; i < k; i++) { const E4 &a = s[k - 1 - i]; r *= E1 - a + a * b; b *= b; } return r; }
    std::vector<E4> sq(1, t), lo(1, E1); for (int i = 0; i < k; i++) { const E4 &a = s[k - 1 - i]; lo.push_back(lo.back() * (E1 - a + a * sq.back())); sq.push_back(sq.back() * sq.back()); }       // lo[i]: free bits below i
    E4 r = E0, pre = E1; for (int i = k - 1; i >= 0; i--) { const E4 &a = s[k - 1 - i]; if (n >> i & 1) { r += pre * (E1 - a) * lo[(size_t)i]; pre *= a * sq[(size_t)i]; } else pre *= E1 - a; } return r;
}
static void registration(const Pub &p, const TabCache &tb, const Tiles &tl, Sess &S, const WeightCom *wc, const std::function<void(const E4 *, EA &)> &tiles, const u8 *root, int use) {
    static const char tag[] = "weight commitment v1"; S.tr.bytes(tag, sizeof tag); p.absorb(S.tr); S.tr.bytes(root, 32); S.tr.num((u32)use); S.pow(p.gs); const WeightShape z(p, tl.N); const int lK = clog2(z.K), m = std::max(p.mf, lK - 5);
    std::vector<E4> tw, zl; for (int i = 0; i < p.jw; i++) tw.push_back(S.chal()); for (int i = 0; i < p.ub; i++) zl.push_back(S.chal()); auto e = eq_table(tw.data(), p.jw); const auto ez = eq_table(zl.data(), p.ub); const E4 la = S.chal(); EA v, f; const size_t N = (size_t)1 << lK, u = z.u, Ls = e.size(), h0 = (size_t)tl.tb0 >> p.jw, h1 = ((size_t)tl.N + Ls - 1) >> p.jw;
    if (S.prover) {
        EA T; T.init(std::max((size_t)tl.N * u, p.jw ? (size_t)0 : N)); tiles(ez.data(), T); if (p.jw) v.init(N); else v = std::move(T); for (int k = 0; k < 4; k++) memset(v.c[k] + (p.jw ? 0 : (size_t)tl.N * u), 0, (N - (p.jw ? 0 : (size_t)tl.N * u)) * 4); wc->fold(p, T, (size_t)tl.N, e, ez, v);
    }
    // the public tables: their part of the folded row, weighted by powers of la, is a number the checker computes itself
    E4 own = E0, mu = E0, c = E1; { const EA EZ = to_ea(ez); for (size_t h = h0; h < h1; h++) for (size_t j = 0; j < u; j++, c *= la) { for (size_t l = 0; l < Ls; l++) { const size_t i = h * Ls + l; if (i >= (size_t)tl.N) continue; const int k = (int)i - tl.tb0; const size_t U = (size_t)(k % tl.nq) * u + j; if (U < tl.ts[NTF]) own += c * e[l] * dotb(EZ, (k / tl.nq < 4 ? tb.k[k / tl.nq] : tb.tg).p + U * u, u); }
        if (S.prover) { E4 q = E0; for (int k = 0; k < 4; k++) q.c[k] = wc->mask[(size_t)(4 * use + k) * z.K + h * u + j]; mu += c * q; } } }
    mu = S.clear(mu); S.pow(p.gs); const E4 be = S.chal(), th = S.chal(); for (E4 &x : e) x *= be;        // the clear value could be ground for new line challenges: proof of work first                                               // folded row = be x combination + random row
    if (S.prover) {
        const VE vb = eset(be); for (size_t i = 0; i < z.K; i += 16) { VE a = vb * eld(v.c, i); for (int k = 0; k < 4; k++) a.c[k] = vadd(a.c[k], vld(wc->mask + (size_t)(4 * use + k) * z.K + i)); est(v.c, i, a); }
        f.init(N); f.zero(); E4 a = E1; for (size_t i = h0 * u; i < h1 * u; i++) { f.set(i, a); a *= la; } a = epow(th, z.K); for (size_t i = z.K; i < N; i++) { f.set(i, a); a *= th; }        // everything from K on must be zero
    }
    auto first = [&]() { const auto ix = S.tr.indices(p.qr, p.lnw); const auto val = open_weights(S, z, wc, root, ix, e, ez, use); Positions r; for (size_t i = 0; i < ix.size(); i++) r.push_back({{0, 0, lK, rs_point(ix[i], z.lb, p.lnw), E0}, val[i]}); return r; };
    auto rest = [&](const FinalPoint &fp) { const E4 *s = fp.suf(lK); E4 r = E0, a = E1; const E4 lu = epow(la, u), in = prefix_powers(s + (lK - p.ub), p.ub, u, la); for (size_t h = h0; h < h1; h++) { r += a * eq_int(s, lK - p.ub, h); a *= lu; } return r * in + prefix_powers(s, lK, N, th) - prefix_powers(s, lK, z.K, th); };
    inner_levels(p, S, v, f, (size_t)1 << (lK - m), m, be * own + mu, p.gs, first, rest); if (!S.prover) CHECK(S.rd.p == S.rd.e && !S.rd.bad, "length of the proof");
}
