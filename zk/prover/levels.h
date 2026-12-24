// Inner levels: a vector in the clear except for its length, committed again and again at a low rate while it is folded; the linear claim
// about it, together with one claim per opened position of the previous matrix, ends as one value of the last short vector.
#pragma once
#include "commit.h"
// opened columns in the clear with one multiproof; returns field elements [position][row]
static std::vector<u32> opened(Sess &S, const Oracle *o, const u8 *root, int R, int ln, const std::vector<u32> &ix, const char *what = "inner levels") {
    const size_t len = 4 * (size_t)R, N = (size_t)1 << ln; if (!S.prover) CHECK(S.rd.left() / len >= ix.size(), "short proof"); std::vector<u32> v(ix.size() * (size_t)R);       // memory only for what the proof really holds
    if (S.prover) { std::vector<u8> b(64 * o->G); for (size_t k = 0; k < ix.size(); k++) { o->leaf(ix[k], b.data()); S.w.raw(b.data(), len); for (int r = 0; r < R; r++) v[k * (size_t)R + (size_t)r] = toM(get32(b.data() + 4 * r)); } mp_open(o->tree, N, ix, S.w.b); return v; }
    std::vector<u8> h(32 * ix.size()); for (size_t k = 0; k < ix.size(); k++) { const u8 *b = S.rd.take(len); CHECK(!S.rd.bad, "short proof"); kk_hash(b, len, &h[32 * k]); cut(&h[32 * k]); for (int r = 0; r < R; r++) { const u32 x = get32(b + 4 * r); CHECK(x < P, "not canonical"); v[k * (size_t)R + (size_t)r] = toM(x); } }
    CHECK(mp_check(root, N, ix, h, S.rd), "opening"); S.note(what, v.data(), std::min<size_t>(v.size(), 30 * (size_t)R)); return v;
}
struct Pow1 { int lev; size_t off; int len; u32 x; E4 c; };                // claim about a codeword position of the previous matrix: weight c x^j on the block of 2^len entries at off, vector of level lev
typedef std::vector<std::pair<Pow1, E4>> Positions;                       // with the values the opened columns give
struct FinalPoint {                                                       // all challenges of the inner levels: the point where everything is checked
    std::vector<E4> pt; const E4 *suf(int len) const { return pt.data() + (pt.size() - (size_t)len); }
    E4 top(size_t start, int len, size_t off) const { const int k = (int)pt.size() - (int)start - len; return k ? eq_int(pt.data() + start, k, off >> len) : E1; }      // weight of an aligned block
};
static inline E4 round_next(const E4 &c, const E4 &c0, const E4 &c2, const E4 &r) { const E4 c1 = c - c0 - c0 - c2; return c0 + r * (c1 + r * c2); }
// v: R rows of 2^m entries, f: weights with <f, v> = claim. first: opens the matrices above, gives positions of v. rest: value of the initial f at the final point
static void inner_levels(const Pub &p, Sess &S, EA &v, EA &f, size_t R, int m, E4 claim, int gs, const std::function<Positions()> &first, const std::function<E4(const FinalPoint &)> &rest) {
    const bool P = S.prover; std::vector<Pow1> pw; FinalPoint fp; std::vector<size_t> lp(1, 0); std::vector<std::unique_ptr<Oracle>> os; int R_prev = 0, ln_prev = 0; u8 root_prev[32]; std::vector<E4> er; const Oracle *o_prev = nullptr;
    for (int lev = 0;; lev++) {
        const bool last = lev > 0 && m <= p.mf && R == 1; u8 root[32]; std::unique_ptr<Oracle> o; const int ln = m + p.li; std::vector<E4> fin;
        { Tick t(S, "inner commit"); if (last) { fin.resize((size_t)1 << m); if (P) for (size_t i = 0; i < fin.size(); i++) fin[i] = v.at(i); S.vec(fin); }
          else { if (P) { o = std::make_unique<Oracle>(); std::vector<const u32 *> s; for (int b = 0; b < 4 * (int)R; b++) { int j, e; wide_at((int)R, b, j, e); s.push_back(v.c[e] + ((size_t)j << m)); } o->commit(s, m, ln); memcpy(root, o->root(), 32); } S.root(root); } }
        Tick t(S, "queries"); Positions nw;                               // each opened position gives one more linear claim about the vector
        if (lev == 0) { S.pow(gs); nw = first(); }
        else {
            S.pow(p.gi); const auto ix = S.tr.indices(p.qi, ln_prev); const auto c = opened(S, o_prev, root_prev, 4 * R_prev, ln_prev, ix); const int lc = ln_prev - p.li;
            for (size_t i = 0; i < ix.size(); i++) { E4 s = E0; const auto z = wide_read(c.data() + i * 4 * (size_t)R_prev, R_prev); for (int j = 0; j < R_prev; j++) s += er[(size_t)j] * z[(size_t)j]; nw.push_back({{lev, 0, lc, rs_point(ix[i], lc, ln_prev), E0}, s}); }
        }
        const E4 ka = S.chal(); E4 c = E1; for (auto &x : nw) { c *= ka; x.first.c = c; claim += c * x.second; pw.push_back(x.first); }
        if (P) for (size_t bl = 0; bl < R << m;) {                        // add them to the weights, block by block
            std::vector<const Pow1 *> z; size_t len = 0; for (auto &x : nw) if (x.first.off == bl) { z.push_back(&x.first); len = (size_t)1 << x.first.len; } if (z.empty()) throw std::runtime_error("no positions for a block");
            const size_t ch = std::min<size_t>(len, 1024); std::vector<std::vector<u32>> tb; for (auto *x : z) { std::vector<u32> a(ch); u32 b = R1; for (auto &e : a) { e = b; b = fmul(b, x->x); } a.push_back(b); tb.push_back(std::move(a)); }
#pragma omp parallel for schedule(static)
            for (size_t j = 0; j < len; j += ch) for (size_t i = 0; i < z.size(); i++) { const VE e = eset(mulb(z[i]->c, fpow(tb[i][ch], j / ch))); for (size_t k = 0; k < ch; k += 16) est(f.c, bl + j + k, eld(f.c, bl + j + k) + vemb(e, vld(tb[i].data() + k))); }
            bl += len;
        }
        // sumcheck over the rows of this level's matrix, or over everything at the end
        const int K = last ? m : clog2(R); const size_t wd = last ? 1 : (size_t)1 << m; size_t cur = last ? (size_t)1 << m : R; std::vector<E4> r;
        for (int i = 0; i < K; i++) {
            const size_t h = (size_t)1 << (K - i - 1); E4 c0 = E0, c2 = E0;
            if (P) for (size_t x = 0; x < std::min(cur, h); x++) { const bool hi = x + h < cur; if (wd >= 16) { VE a = vz(), b = vz(); for (size_t j = 0; j < wd; j += 16) { const VE l0 = eld(f.c, x * wd + j), v0 = eld(v.c, x * wd + j); a = a + l0 * v0; if (hi) b = b + (eld(f.c, (x + h) * wd + j) - l0) * (eld(v.c, (x + h) * wd + j) - v0); } c0 += esum(a); c2 += hi ? esum(b) : esum(a); } else { const E4 l0 = f.at(x), v0 = v.at(x); c0 += l0 * v0; c2 += (f.at(x + h) - l0) * (v.at(x + h) - v0); } }
            c0 = S.clear(c0); c2 = S.clear(c2); const E4 a = S.chal(); r.push_back(a); fp.pt.push_back(a); claim = round_next(claim, c0, c2, a);
            if (P) for (size_t x = 0; x < std::min(cur, h); x++) for (EA *q : {&f, &v}) { if (wd >= 16) { const VE va = eset(a), v1 = eset(E1 - a); for (size_t j = 0; j < wd; j += 16) { const VE z = eld(q->c, x * wd + j); est(q->c, x * wd + j, x + h < cur ? z + va * (eld(q->c, (x + h) * wd + j) - z) : v1 * z); } } else { const E4 z = q->at(x); q->set(x, z + a * (q->at(x + h) - z)); } }
            cur = std::min(cur, h);
        }
        if (last) {                                                       // everything must fit at one point
            const auto e = eq_table(r.data(), m); E4 vv = E0; for (size_t i = 0; i < fin.size(); i++) vv += e[i] * fin[i]; E4 fv = rest(fp);
            for (auto &x : pw) { E4 z = x.c * fp.top(lp[(size_t)x.lev], x.len, x.off); u32 b = x.x; const E4 *s = fp.suf(x.len); for (int i = 0; i < x.len; i++) { const E4 &a = s[x.len - 1 - i]; z *= E1 - a + mulb(a, b); b = fmul(b, b); } fv += z; }
            OWN(!P || fv == f.at(0), "functional at the final point"); if (P) OWN(claim == fv * vv, "final claim"); else CHECK(claim == fv * vv, "final claim"); break;
        }
        er = eq_table(r.data(), K); R_prev = (int)R; ln_prev = ln; memcpy(root_prev, root, 32); if (P) { os.push_back(std::move(o)); o_prev = os.back().get(); } lp.push_back(fp.pt.size());
        const int m2 = m <= p.mf ? m : std::max(p.mf, m - p.kf); R = (size_t)1 << (m - m2); m = m2;
    }
}
