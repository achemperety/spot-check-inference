// From linear claims about committed cells to a complete proof: consistency of the folded weights with the weight commitment, products
// of pads, one batched claim, a sumcheck over the rows of all matrices, and inner levels that shorten the folded row.
#pragma once
#include "levels.h"
struct Arg {
    const Pub &p; const Layout &y; const Stmt &st; Sess &S; Proto &q; const bool P; const size_t u; const Tiles &tl;
    int rows2, R0, K0, rcol, JS; size_t w, np, npD, KW;                          // rows of the folded weights, all rows; rounds of the row fold; rows per column; log2 of the number of parts; data and random cells per row; coefficients per weight row
    int a_lc(size_t r) const { return req_lc(p, st.r[r].n); }
    static const int NM = 16;                                             // random cells at the head of the padding that mask the row sumcheck
    // prover
    Oracle oA, oA2; EA A2p; Buf<u32> Ap; std::vector<ReqCom *> rc; const WeightCom *wc = 0; Rng *rng = 0; u8 rA[32], rA2[32];
    Arg(const Pub &p_, const Layout &y_, const Stmt &s_, Sess &S_, Proto &q_) : p(p_), y(y_), st(s_), S(S_), q(q_), P(S_.prover), u((size_t)p_.u), tl(q_.tl) {
        w = (size_t)y.DU * u; np = (size_t)p.padU * u; npD = (size_t)p.padD * u; KW = WeightShape(p, tl.N).K; rows2 = (int)((KW + w - 1) / w); R0 = y.rowsA + rows2 + 1; rcol = (int)(y.UA / (u32)y.DU); JS = clog2((u64)y.B + 2); K0 = JS + clog2((u64)std::max(rcol, std::max(y.rowsA - y.B * rcol, rows2 + 1)));
        CHECK(np >= (size_t)(p.qs + NM) && npD >= (size_t)(p.mD * p.qD), "too little padding for the queries"); CHECK(p.padw % p.u == 0 && p.m1 >= p.ub && p.lc >= p.m1, "parameters");
        for (auto &r : st.r) CHECK(r.n >= 1 && r.n <= p.T && clog2((u64)req_rows(p, r.n, req_lc(p, r.n)) + 1) <= K0, "request too long for these parameters");
    }
    void absorb() {
        static const char tag[] = "spot-check proof v1"; S.tr.bytes(tag, sizeof tag); p.absorb(S.tr); S.tr.bytes(st.wroot, 32); S.tr.num((u32)st.r.size()); S.tr.num((u32)st.c.size());
        for (auto &r : st.r) { S.tr.bytes(r.root, 32); S.tr.num((u32)r.n); S.tr.num((u32)r.use); } for (auto &c : st.c) for (int v : {c.rq, c.t, c.tok, c.next, c.out}) S.tr.num((u32)v);
    }
    std::vector<RowSrc> rowsA() const { std::vector<RowSrc> s; for (int i = 0; i < y.rowsA; i++) s.push_back({q.A + (size_t)i * w, Ap.p + (size_t)i * np, w}); return s; }
    static void spoil(Oracle &o) { for (size_t i = 0; i < (size_t)1 << o.ln; i++) if ((i * 2654435761u >> 8) % 1000 < (size_t)CH.a) { alignas(64) u32 t[16]; _mm512_store_si512(t, *o.col(0, i)); t[0] = fadd(t[0], R1); *o.col(0, i) = _mm512_load_si512(t); } o.hash(); }          // test: change one row at a share CH.a / 1000 of the positions
    void commitA() { if (P) { Tick t(S, "commit A"); Ap.init((size_t)y.rowsA * np); rng->fill_par(Ap.p, Ap.n); oA.commit(rowsA(), p.lc, p.ln); if (CH.at(CH_WORD)) spoil(oA); memcpy(rA, oA.root(), 32); } S.root(rA); S.pow(p.ga); }
    void foldW() {                                                        // the row of folded weights that is committed: tiles, padding, then one random row
        if (!P) return; const size_t n = (size_t)(rows2 + 1) * w, nt = (size_t)tl.N * u; if (p.jw) q.V2.init(n); else q.V2 = std::move(q.VT); for (int k = 0; k < 4; k++) memset(q.V2.c[k] + (p.jw ? 0 : nt), 0, ((size_t)rows2 * w - (p.jw ? 0 : nt)) * 4);
        wc->fold(p, q.VT, (size_t)tl.N, eq_table(q.tw.data(), p.jw), eq_table(q.z.data() + (q.n - p.ub), p.ub), q.V2); for (int k = 0; k < 4; k++) rng->fill_par(q.V2.c[k] + (size_t)rows2 * w, w); if (CH.at(CH_FOLDED)) q.V2.set((size_t)CH.a, q.V2.at((size_t)CH.a) + E1);
    }
    void commitA2() {
        if (P) { Tick t(S, "commit A2"); A2p.init((size_t)(rows2 + 1) * np); for (int k = 0; k < 4; k++) rng->fill_par(A2p.c[k], A2p.n); std::vector<RowSrc> s; for (int b = 0; b < 4 * (rows2 + 1); b++) { int i, e; wide_at(rows2 + 1, b, i, e); s.push_back({q.V2.c[e] + (size_t)i * w, A2p.c[e] + (size_t)i * np, w}); } oA2.commit(s, p.lc, p.ln); if (CH.at(CH_WORD2)) spoil(oA2); memcpy(rA2, oA2.root(), 32); }
        S.root(rA2);
    }
    void weights() {                                                      // the committed fold agrees with the weight matrix at random positions
        Tick t(S, "weight queries"); S.pow(p.gs); if (S.dry) return; const WeightShape z(p, tl.N); const std::vector<u32> ix = S.tr.indices(p.qw, p.lnw); const auto y_ = open_weights(S, z, wc, st.wroot, ix, eq_table(q.tw.data(), p.jw), eq_table(q.z.data() + (q.n - p.ub), p.ub), -1);
        for (size_t i = 0; i < ix.size(); i++) { Claim c; c.name = "weight position"; c.v = aff(y_[i]); c.q.push_back({1, rs_point(ix[i], z.lb, p.lnw), (size_t)rows2 * w}); S.claim(c); }     // all data cells of the folded weights
    }
    void triples() {                                                      // pad[NP + k] = pad[a_k] pad[b_k] for all k, by one sumcheck; three random pairs hide the final values
        for (int i = 0; i < 3; i++) { S.trip.push_back({S.npad, S.npad + 1}); S.npad += 2; }
        const size_t K = S.trip.size(); const int k3 = clog2(K); std::vector<E4> zt, r; for (int i = 0; i < k3; i++) zt.push_back(S.chal()); EA f[4]; Aff c; E4 cl = E0;
        if (P) { for (auto &a : f) { a.init(std::max<size_t>(16, (size_t)1 << k3)); a.zero(); } auto e = eq_table(zt.data(), k3); for (size_t i = 0; i < (size_t)1 << k3; i++) f[0].set(i, e[i]); for (size_t i = 0; i < K; i++) { f[1].set(i, S.pad[(size_t)S.trip[i].first]); f[2].set(i, S.pad[(size_t)S.trip[i].second]); f[3].set(i, S.pad[(size_t)S.NP + i]); } }
        for (int i = 0; i < k3; i++) {
            const size_t h = (size_t)1 << (k3 - i - 1); E4 co[4] = {E0, E0, E0, E0};
            if (P) { for (size_t x = 0; x < h; x++) { E4 a[4], b[4]; for (int j = 0; j < 4; j++) { a[j] = f[j].at(x); b[j] = f[j].at(x + h) - a[j]; } const E4 t0 = a[1] * a[2] - a[3], t1 = a[1] * b[2] + b[1] * a[2] - b[3], t2 = b[1] * b[2]; co[0] += a[0] * t0; co[1] += a[0] * t1 + b[0] * t0; co[2] += a[0] * t2 + b[0] * t1; co[3] += b[0] * t2; } OWN(co[0] + co[0] + co[1] + co[2] + co[3] == cl, "products of pads"); }
            c = S.round(c, P ? co : nullptr, 3, r); if (P) { const E4 &x = r.back(); cl = co[0] + x * (co[1] + x * (co[2] + x * co[3])); for (auto &a : f) fold(a, h, x); }
        }
        E4 v[3]; for (int j = 0; j < 3; j++) v[j] = S.clear(P ? f[j + 1].at(0) : E0); E4 e = E1; for (int i = 0; i < k3; i++) e *= eq1(zt[(size_t)i], r[(size_t)i]); S.zero(c - aff(e * (v[0] * v[1] - v[2])));
        const auto er = eq_table(r.data(), k3); Aff a, b, d; for (size_t i = 0; i < K; i++) { a.t.push_back({S.trip[i].first, er[i]}); b.t.push_back({S.trip[i].second, er[i]}); d.t.push_back({S.NP + (int)i, er[i]}); } S.zero(a - aff(v[0])); S.zero(b - aff(v[1])); S.zero(d - aff(v[2]));
    }
    // ------------------------------------------------------------ the batched functional
    std::vector<E4> fc; std::vector<E4> padc; E4 total = E0;              // factor of every claim, coefficients of the pads, value
    void batch(const E4 &tau) {
        E4 f = E1; padc.assign((size_t)S.NP + S.trip.size(), E0); total = E0; fc.clear();
        for (auto &c : S.cl) { f *= tau; fc.push_back(f); total += f * c.v.v; for (auto &t : c.v.t) padc[(size_t)t.first] -= f * t.second; }
        for (auto &e : S.eqs) { f *= tau; total -= f * e.v; for (auto &t : e.t) padc[(size_t)t.first] += f * t.second; }
        for (auto &c : S.cl) S.note("claim values", c.v.v.c, 4); for (auto &x : padc) S.note("pad weights", x.c, 4); S.note("total", total.c, 4);
    }
    static const E4 *basis() { static const E4 b[4] = {E1, mulX(E1), mulX(mulX(E1)), mulX(mulX(mulX(E1)))}; return b; }
    // Prover: the batched functional is a sum of few inner vectors placed at slots (column range, inner vector). The sumcheck over rows
    // then runs on two small arrays per matrix: coefficients and inner products, one entry per row and slot.
    struct Slot { size_t col; int k; const EA *in; u32 x; };                 // x != 0: the powers of x over the whole row
    // Parts of the main matrix: one per column, the tables and pads, the folded weights. Row r of part j has number r 2^JS + j.
    size_t index(int row) const { if (row >= y.rowsA) return ((size_t)(row - y.rowsA) << JS) + (size_t)y.B + 1; const int b = std::min(row / rcol, y.B); return ((size_t)(row - b * rcol) << JS) + (size_t)b; }
    struct Sub {                                                          // one part: R rows of w data cells and np random ones, base field or extension; first row r0 of its source
        int src, R; size_t w, np; size_t r0 = 0; const u32 *a = 0, *b = 0; const EA *ea = 0, *eb = 0; const u32 *mk[4] = {0, 0, 0, 0}; std::vector<Slot> sl;    // mk: one more row, random, over the extension
         EA L, E; int Rc = 0;    // Rc: rows left while folding
        E4 cell(size_t i, size_t c) const { return ea ? (c < w ? ea->at(i * w + c) : eb->at(i * np + c - w)) : ef(c < w ? a[i * w + c] : b[i * np + c - w]); }
    };
    std::map<const std::vector<E4> *, EA> inner; Inner bas;
    void slots(Sub &q, const std::vector<std::vector<E4>> *chi, size_t base) {     // chi: weights of the masking cells, row 0 of this matrix at base
        struct It { u64 key; u32 row; E4 c; }; std::vector<It> it; std::map<std::pair<const void *, int>, u32> id; std::vector<std::pair<const std::vector<E4> *, int>> ins; const size_t c0_ = q.r0 * q.w, c1_ = (q.r0 + (size_t)q.R) * q.w;
        auto idn = [&](const std::vector<E4> *v, int k) { auto f = id.find({v, k}); if (f != id.end()) return f->second; const u32 n = (u32)ins.size(); id[{v, k}] = n; ins.push_back({v, k}); if (!inner.count(v)) { EA e(std::max<size_t>(16, v->size())); e.zero(); for (size_t i = 0; i < v->size(); i++) e.set(i, (*v)[i]); inner[v] = std::move(e); } return n; };
        auto put = [&](size_t cell_, u32 n, const E4 &c) { cell_ -= c0_; it.push_back({(u64)(cell_ % q.w) << 16 | n, (u32)(cell_ / q.w), c}); };
        for (size_t c = 0; c < S.cl.size(); c++) for (auto &pc : S.cl[c].p) if (pc.src == q.src) { u32 n = ~0u; for (auto &b : pc.bl) if (b.first >= c0_ && b.first < c1_) { if (n == ~0u) n = idn(pc.in.get(), pc.k); put(b.first, n, fc[c] * b.second); } }
        if (q.src == 0 && (size_t)y.aPad * u + 4 * padc.size() > c0_ && (size_t)y.aPad * u < c1_) { if (!bas) bas = mk(std::vector<E4>(basis(), basis() + 4)); const u32 n = idn(bas.get(), 2); for (size_t i = 0; i < padc.size(); i++) { const size_t o = (size_t)y.aPad * u + 4 * i; if (o >= c0_ && o < c1_) put(o, n, padc[i]); } }
        std::sort(it.begin(), it.end(), [](const It &a, const It &b) { return a.key < b.key; }); u64 last = ~(u64)0; for (auto &x : it) if (x.key != last) { last = x.key; const auto &z = ins[x.key & 0xffff]; q.sl.push_back({(size_t)(x.key >> 16), z.second, &inner[z.first], 0}); }
        const size_t n0 = q.sl.size(); std::vector<std::pair<E4, Power>> pw; for (size_t c = 0; c < S.cl.size(); c++) for (auto &x : S.cl[c].q) if (x.src == q.src) { q.sl.push_back({0, 0, nullptr, x.x}); pw.push_back({fc[c], x}); }
        const size_t nm = q.sl.size(); if (chi) { if (!bas) bas = mk(std::vector<E4>(basis(), basis() + 4)); if (!inner.count(bas.get())) { EA e(16); e.zero(); for (size_t i = 0; i < 4; i++) e.set(i, basis()[i]); inner[bas.get()] = std::move(e); } for (size_t c = 0; c < chi->size(); c++) q.sl.push_back({q.w + 4 * c, 2, &inner[bas.get()], 0}); }
        const size_t N = q.sl.size(), st_ = N; q.L.init((size_t)q.R * st_ + 16); q.L.zero(); size_t k = 0; last = it.empty() ? 0 : it[0].key; for (auto &x : it) { if (x.key != last) { k++; last = x.key; } const size_t o = (size_t)x.row * st_ + k; q.L.set(o, q.L.at(o) + x.c); }
        for (size_t i = 0; i < pw.size(); i++) { const u32 g = fpow(pw[i].second.x, q.w); E4 c = pw[i].first; for (int r = 0; r < q.R && (size_t)r * q.w < pw[i].second.n; r++) { q.L.set((size_t)r * st_ + n0 + i, c); c = mulb(c, g); } }
        // inner products of every row with every slot
        q.E.init((size_t)q.R * st_ + 16); q.E.zero(); std::vector<std::vector<u32>> pt; for (auto &x : pw) { std::vector<u32> t(1024 + 16); u32 a = R1; for (size_t j = 0; j < 1024; j++) { t[j] = a; a = fmul(a, x.second.x); } t[1024] = a; pt.push_back(std::move(t)); }
#pragma omp parallel for schedule(dynamic, 1)
        for (int r = 0; r < q.R; r++) {
            if (q.mk[0] && r == q.R - 1) { for (size_t i = 0; i < n0; i++) { const Slot &z = q.sl[i]; const size_t len = (size_t)1 << z.k; if (len < 16) throw std::runtime_error("short slot"); q.E.set((size_t)r * st_ + i, dotee(z.in->c, 0, q.mk, z.col, len)); } continue; }
            for (size_t i = 0; i < n0; i++) { const Slot &z = q.sl[i]; const size_t o = (size_t)r * q.w + z.col, len = (size_t)1 << z.k; E4 v = E0; if (len < 16) for (size_t j = 0; j < len; j++) v += z.in->at(j) * (q.ea ? q.ea->at(o + j) : ef(q.a[o + j])); else v = q.ea ? dotee(z.in->c, 0, q.ea->c, o, len) : dotb(*z.in, q.a + o, len); q.E.set((size_t)r * st_ + i, v); }
            if (pw.empty()) continue; std::vector<E4> acc(pw.size(), E0), g(pw.size(), E1); const size_t lo = (size_t)r * q.w, len = q.w;   // every row, also those the claim does not touch: they meet in cross terms
            for (size_t b = 0; b < len; b += 1024) { const size_t e = std::min<size_t>(1024, len - b); for (size_t i = 0; i < pw.size(); i++) { E4 v; const u32 *t = pt[i].data(); if (q.ea) for (int c = 0; c < 4; c++) v.c[c] = dot1(t, q.ea->c[c] + lo + b, e); else v = ef(dot1(t, q.a + lo + b, e)); acc[i] += mulb(v, g[i].c[0]); g[i].c[0] = fmul(g[i].c[0], t[1024]); } }
            for (size_t i = 0; i < pw.size(); i++) q.E.set((size_t)r * st_ + n0 + i, acc[i]);
        }
        if (chi) for (size_t c = 0; c < chi->size(); c++) for (int r = 0; r < q.R; r++) { E4 v = E0; for (size_t e = 0; e < 4; e++) v += basis()[e] * q.cell((size_t)r, q.w + 4 * c + e); q.E.set((size_t)r * st_ + nm + c, v); q.L.set((size_t)r * st_ + nm + c, (*chi)[c][base + (size_t)r]); }
        q.Rc = q.R;
    }
    static u32 dot1(const u32 *a, const u32 *b, size_t n) {                // base-field inner product, n a multiple of 16; sums stay below 2^64 by taking off p 2^32
        const V Q = _mm512_set1_epi64((i64)((u64)::P << 32)); V e = _mm512_setzero_si512(), o = e; size_t j = 0;
        for (; j + 32 <= n; j += 32) { const V x = vld(a + j), y = vld(b + j), z = vld(a + j + 16), w = vld(b + j + 16); e = _mm512_add_epi64(e, _mm512_add_epi64(_mm512_mul_epu32(x, y), _mm512_mul_epu32(z, w))); o = _mm512_add_epi64(o, _mm512_add_epi64(_mm512_mul_epu32(vodd(x), vodd(y)), _mm512_mul_epu32(vodd(z), vodd(w)))); e = _mm512_min_epu64(e, _mm512_sub_epi64(e, Q)); o = _mm512_min_epu64(o, _mm512_sub_epi64(o, Q)); }
        for (; j < n; j += 16) { const V x = vld(a + j), y = vld(b + j); e = _mm512_add_epi64(e, _mm512_mul_epu32(x, y)); o = _mm512_add_epi64(o, _mm512_mul_epu32(vodd(x), vodd(y))); e = _mm512_min_epu64(e, _mm512_sub_epi64(e, Q)); o = _mm512_min_epu64(o, _mm512_sub_epi64(o, Q)); }
        return vsum(vred(e, o));
    }
    // round message of one matrix over the slot arrays, then the fold; h rows are paired with the next h
    static void sub_msg(const Sub &q, size_t h, E4 &c0, E4 &c2) {
        const size_t s = q.sl.size(), R = (size_t)q.Rc; c0 = c2 = E0;
        for (size_t x = 0; x < std::min(R, h); x++) { VE a = vz(), b = vz(); const size_t o = x * s, o2 = (x + h) * s; const bool hi = x + h < R; size_t j = 0; for (; j + 16 <= s; j += 16) { const VE l = eld(q.L.c, o + j), e = eld(q.E.c, o + j); a = a + l * e; if (hi) b = b + (eld(q.L.c, o2 + j) - l) * (eld(q.E.c, o2 + j) - e); } E4 t0 = esum(a), t2 = esum(b); for (; j < s; j++) { const E4 l = q.L.at(o + j), e = q.E.at(o + j); t0 += l * e; if (hi) t2 += (q.L.at(o2 + j) - l) * (q.E.at(o2 + j) - e); } c0 += t0; c2 += hi ? t2 : t0; }
    }
    static void sub_fold(Sub &q, size_t h, const E4 &r) {
        const size_t s = q.sl.size(), R = (size_t)q.Rc; const VE vr = eset(r), v1 = eset(E1 - r);
        for (size_t x = 0; x < std::min(R, h); x++) for (EA *f : {&q.L, &q.E}) { const size_t o = x * s, o2 = (x + h) * s; size_t j = 0; if (x + h < R) { for (; j + 16 <= s; j += 16) { const VE a = eld(f->c, o + j); est(f->c, o + j, a + vr * (eld(f->c, o2 + j) - a)); } for (; j < s; j++) { const E4 a = f->at(o + j); f->set(o + j, a + r * (f->at(o2 + j) - a)); } } else { for (; j + 16 <= s; j += 16) est(f->c, o + j, v1 * eld(f->c, o + j)); for (; j < s; j++) f->set(o + j, (E1 - r) * f->at(o + j)); } }
        q.Rc = (int)std::min(R, h);
    }
    // the folded functional and the folded row as vectors of length w + np, added to F and U with factor k; er: weight of every row
    void expand(const Sub &q, const E4 *er, const E4 &k, EA &F, EA &U, size_t off) const {    // k scales the functional only
        for (size_t i = 0; i < q.sl.size(); i++) { const Slot &z = q.sl[i]; if (z.x) continue; const E4 c = k * q.L.at(i); const size_t len = (size_t)1 << z.k, o = off + z.col; if (len < 16) for (size_t j = 0; j < len; j++) F.set(o + j, F.at(o + j) + c * z.in->at(j)); else { const VE v = eset(c); for (size_t j = 0; j < len; j += 16) est(F.c, o + j, eld(F.c, o + j) + v * eld(z.in->c, j)); } }
        for (size_t i = 0; i < q.sl.size(); i++) { const Slot &z = q.sl[i]; if (!z.x) continue; std::vector<u32> t(1024); u32 a = R1; for (auto &v : t) { v = a; a = fmul(a, z.x); } E4 c = k * q.L.at(i); for (size_t b = 0; b < q.w; b += 1024) { const VE v = eset(c); for (size_t j = 0; j < 1024 && b + j < q.w; j += 16) est(F.c, off + b + j, eld(F.c, off + b + j) + vemb(v, vld(t.data() + j))); c = mulb(c, a); } }
#pragma omp parallel for schedule(static)
        for (size_t b = 0; b < q.w + q.np; b += 256) { const size_t e = std::min(q.w + q.np, b + 256); VE s[16]; for (auto &v : s) v = vz(); for (int r = 0; r < q.R; r++) { const VE f = eset(er[r]); for (size_t j = b; j < e; j += 16) { const bool d = j < q.w; const size_t o = d ? (size_t)r * q.w + j : (size_t)r * q.np + j - q.w; VE &v = s[(j - b) / 16]; if (q.mk[0] && r == q.R - 1) v = v + f * eld(q.mk, j); else if (q.ea) v = v + f * eld((d ? q.ea : q.eb)->c, o); else v = v + vemb(f, vld((d ? q.a : q.b) + o)); } } for (size_t j = b; j < e; j += 16) est(U.c, off + j, eld(U.c, off + j) + s[(j - b) / 16]); }
    }
    // both sides: the multilinear value of the batched functional of one source. er: weight per row, s: point of the column index (lc coordinates)
    E4 value(int src, const E4 *er, size_t w_, const E4 *s, int lc, size_t cells) const {
        const int ub = p.ub, hi = lc - ub; const std::vector<E4> eh = eq_table(s, hi); const size_t du = w_ / u, nu = cells / u; std::vector<E4> eU(nu); for (size_t U = 0; U < nu; U++) eU[U] = er[U / du] * eh[U % du];
        std::map<const std::vector<E4> *, E4> in; E4 r = E0;
        for (size_t c = 0; c < S.cl.size(); c++) {
            E4 t = E0;
            for (auto &pc : S.cl[c].p) { if (pc.src != src || pc.bl.empty()) continue; E4 a = E0; const int k = pc.k;
                auto f = in.find(pc.in.get()); if (f == in.end()) { const auto e = eq_table(s + (lc - k), k); E4 v = E0; for (size_t i = 0; i < e.size(); i++) v += e[i] * (*pc.in)[i]; f = in.emplace(pc.in.get(), v).first; }
                if (k == ub) for (auto &b : pc.bl) a += b.second * eU[b.first >> ub]; else { const auto em = eq_table(s + hi, ub - k); for (auto &b : pc.bl) a += b.second * eU[b.first >> ub] * em[(b.first & (u - 1)) >> k]; }
                t += a * f->second; }
            for (auto &x : S.cl[c].q) { if (x.src != src) continue; E4 a = E0, lo = E1; u32 b = x.x; for (int i = 0; i < ub; i++) { const E4 &v = s[lc - 1 - i]; lo *= E1 - v + mulb(v, b); b = fmul(b, b); } u32 g = R1; for (size_t U = 0; U * u < x.n; U++) { a += mulb(eU[U], g); g = fmul(g, b); } t += a * lo; }
            S.note(src == 0 ? "claims, witness" : src == 1 ? "claims, folded weights" : "claims, request", t.c, 4); r += fc[c] * t;
        }
        if (src == 0) { const auto e = eq_table(s + hi, ub); E4 a = E0; const E4 *X = basis(); for (size_t i = 0; i < padc.size(); i++) { const size_t c = 4 * i; E4 v = E0; for (size_t j = 0; j < 4; j++) v += X[j] * e[(c + j) & (u - 1)]; a += padc[i] * eU[y.aPad + c / u] * v; } S.note("pads", a.c, 4); r += a; }
        return r;
    }
    void open();
    // Prover only, SPOT_DEBUG=1: every claim against the committed cells, every equation against the pads
    void debug() const {
        auto val = [&](const Aff &a) { E4 v = a.v; for (auto &t : a.t) v += t.second * S.pad[(size_t)t.first]; return v; }; int nb = 0;
        for (auto &c : S.cl) { E4 v = E0; for (auto &x : c.p) for (auto &b : x.bl) for (size_t i = 0; i < x.in->size(); i++) v += b.second * (*x.in)[i] * (x.src == 1 ? q.V2.at(b.first + i) : ef(x.src ? q.D[(size_t)x.src - 2][b.first + i] : q.A[b.first + i])); if (c.q.empty() && v != val(c.v)) { nb++; fprintf(stderr, "claim fails: %s\n", c.name); } }
        for (size_t i = 0; i < S.eqs.size(); i++) if (val(S.eqs[i]) != E0) { nb++; fprintf(stderr, "equation fails: %zu of %zu\n", i, S.eqs.size()); } fprintf(stderr, "%zu claims, %zu equations, %d fail\n", S.cl.size(), S.eqs.size(), nb);
    }
    void run() { absorb(); commitA(); q.run(); foldW(); if (P && getenv("SPOT_DEBUG")) debug(); commitA2(); weights(); triples(); open(); }
};
// ---------------------------------------------------------------- row fold and inner levels
inline void Arg::open() {
    if (S.dry) return;
    struct G { int src, lc, ln, K, R; size_t w, off = 0; std::vector<Sub> s; E4 claim = E0; std::vector<E4> er; }; std::vector<G> g;
    // matrices with the same code are folded into one vector; inside each part first, on slot arrays, then across the parts, on whole rows
    { G a; a.src = 0; a.lc = p.lc; a.ln = p.ln; a.R = R0; a.K = K0; a.w = w; g.push_back(std::move(a)); } for (size_t r = 0; r < st.r.size(); r++) { G a; a.src = 2 + (int)r; a.lc = req_lc(p, st.r[r].n); a.ln = a.lc + p.exD; a.R = req_rows(p, st.r[r].n, a.lc) + 1; a.K = clog2((u64)a.R); a.w = (size_t)req_w(p, a.lc) * u; g.push_back(std::move(a)); }
    const E4 ze = S.chal(); std::vector<E4> zp; { E4 a = ze; for (int m = 0; m < NM / 4; m++) { zp.push_back(a); a *= ze; } }                       // mask weights: generator zp[m], row i -> zp[m]^(i+1)
    const E4 *X = basis(); E4 sm = E0; auto padcell = [&](int i, int c) { return i < y.rowsA ? ef(Ap[(size_t)i * np + (size_t)c]) : A2p.at((size_t)(i - y.rowsA) * np + (size_t)c); };
    std::vector<std::vector<E4>> chi((size_t)(NM / 4)); for (int m = 0; m < NM / 4; m++) { E4 a = E1; for (int i = 0; i < R0; i++) { a *= zp[(size_t)m]; chi[(size_t)m].push_back(a); } }
    if (P) for (int m = 0; m < NM / 4; m++) for (int i = 0; i < R0; i++) { E4 a = E0; for (int e = 0; e < 4; e++) a += X[e] * padcell(i, 4 * m + e); sm += chi[(size_t)m][(size_t)i] * a; }
    sm = S.clear(sm); batch(S.chal()); E4 claim = total + sm;
    if (P) {
        Tick t(S, "functional"); for (int j = 0; j <= y.B; j++) { Sub a; a.src = 0; a.r0 = (size_t)(j * rcol); a.R = j < y.B ? rcol : y.rowsA - j * rcol; a.w = w; a.np = np; a.a = q.A + a.r0 * w; a.b = Ap.p + a.r0 * np; slots(a, &chi, a.r0); g[0].s.push_back(std::move(a)); } Sub b; b.src = 1; b.R = rows2 + 1; b.w = w; b.np = np; b.ea = &q.V2; b.eb = &A2p; slots(b, &chi, (size_t)y.rowsA); g[0].s.push_back(std::move(b));
        for (size_t r = 1; r < g.size(); r++) { Sub c; c.src = g[r].src; c.R = g[r].R; c.w = g[r].w; c.np = ((size_t)1 << g[r].lc) - c.w; c.a = rc[r - 1]->D.p; c.b = rc[r - 1]->pad.p; for (size_t e = 0; e < 4; e++) c.mk[e] = rc[r - 1]->mk.p + (((size_t)(4 * st.r[r - 1].use) + e) << a_lc(r - 1)); slots(c, nullptr, 0); g[r].s.push_back(std::move(c)); }
        E4 s = E0; for (G &x : g) { for (Sub &z : x.s) for (size_t i = 0; i < (size_t)z.R * z.sl.size(); i++) x.claim += z.L.at(i) * z.E.at(i); s += x.claim; } OWN(s == claim, "batched claim is false");
    }
    std::vector<E4> rho; const size_t C0 = (size_t)1 << p.lc, J = (size_t)y.B + 2; EA Fv, Uv; size_t Jc = J;     // one row of C0 cells per part
    { Tick t(S, "row fold"); for (int i = 0; i < K0; i++) {
        E4 c0 = E0, c2 = E0; std::vector<E4> m0(g.size(), E0), m2 = m0; const int d = i - (K0 - JS); const size_t hj = d >= 0 ? (size_t)1 << (JS - d - 1) : 0;
        if (P && d == 0) { const auto e = eq_table(rho.data(), K0 - JS); Fv.init(J * C0); Uv.init(J * C0); Fv.zero(); Uv.zero(); for (size_t j = 0; j < J; j++) expand(g[0].s[j], e.data(), E1, Fv, Uv, j * C0); }
        if (P) for (size_t k = 0; k < g.size(); k++) { G &a = g[k]; const int late = K0 - a.K; const E4 f = ef(fpow2(-std::min(i + 1, late))); if (i < late) { c0 += f * a.claim; continue; }
            if (k == 0 && d >= 0) {
                for (size_t x = 0; x < std::min(Jc, hj); x++) { VE s0 = vz(), s2 = vz(); const size_t o = x * C0, o2 = (x + hj) * C0; const bool hi = x + hj < Jc;
#pragma omp parallel
                    { VE t0 = vz(), t2 = vz();
#pragma omp for schedule(static) nowait
                      for (size_t j = 0; j < C0; j += 16) { const VE l = eld(Fv.c, o + j), v = eld(Uv.c, o + j); t0 = t0 + l * v; if (hi) t2 = t2 + (eld(Fv.c, o2 + j) - l) * (eld(Uv.c, o2 + j) - v); }
#pragma omp critical
                      { s0 = s0 + t0; s2 = s2 + t2; } }
                    m0[0] += esum(s0); m2[0] += esum(hi ? s2 : s0); }
            } else { std::vector<E4> x(a.s.size()), v = x;
#pragma omp parallel for schedule(dynamic, 1)
                for (size_t z = 0; z < a.s.size(); z++) sub_msg(a.s[z], (size_t)1 << (K0 - i - 1 - (k ? 0 : JS)), x[z], v[z]);
                for (size_t z = 0; z < a.s.size(); z++) { m0[k] += x[z]; m2[k] += v[z]; } }
            c0 += f * m0[k]; c2 += f * m2[k]; }
        c0 = S.clear(c0); c2 = S.clear(c2); const E4 r = S.chal(); rho.push_back(r); claim = round_next(claim, c0, c2, r);
        if (P) for (size_t k = 0; k < g.size(); k++) { G &a = g[k]; if (i < K0 - a.K) continue; a.claim = round_next(a.claim, m0[k], m2[k], r);
            if (k == 0 && d >= 0) { const VE vr = eset(r), v1 = eset(E1 - r); for (size_t x = 0; x < std::min(Jc, hj); x++) { const size_t o = x * C0, o2 = (x + hj) * C0; const bool hi = x + hj < Jc;
#pragma omp parallel for schedule(static)
                    for (size_t j = 0; j < C0; j += 16) for (EA *f : {&Fv, &Uv}) { const VE z = eld(f->c, o + j); est(f->c, o + j, hi ? z + vr * (eld(f->c, o2 + j) - z) : v1 * z); } } Jc = std::min(Jc, hj); }
            else
#pragma omp parallel for schedule(dynamic, 1)
                for (size_t z = 0; z < a.s.size(); z++) sub_fold(a.s[z], (size_t)1 << (K0 - i - 1 - (k ? 0 : JS)), r); }
    } }
    for (G &a : g) { const auto e = eq_table(rho.data() + (K0 - a.K), a.K); if (a.src) a.er = e; else for (int i = 0; i < R0; i++) a.er.push_back(e[index(i)]); }
    // the vectors that remain, side by side, longest first
    std::vector<int> ord; for (size_t k = 0; k < g.size(); k++) ord.push_back((int)k); std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return g[(size_t)a].lc > g[(size_t)b].lc; });
    int m = p.m1; size_t R = 0; for (int k : ord) { g[(size_t)k].off = R << m; R += (size_t)1 << (g[(size_t)k].lc - m); }
    EA v, f;                                                              // the vector and its weights
    if (P) { Tick t(S, "row fold"); v.init(R << m); f.init(R << m); v.zero(); f.zero(); for (G &a : g) { if (a.src) { expand(a.s[0], a.er.data(), ef(fpow2(-(K0 - a.K))), f, v, a.off); continue; }
        for (size_t j = 0; j < C0; j += 16) { est(v.c, a.off + j, eld(Uv.c, j)); est(f.c, a.off + j, eld(Fv.c, j)); } } }
    auto first = [&]() {
        Positions nw; std::vector<std::vector<u32>> ix; for (G &a : g) ix.push_back(S.tr.indices(a.src ? p.qD : p.qs, a.ln));
        for (size_t k = 0; k < g.size(); k++) {
            G &a = g[k]; const size_t nq = ix[k].size(); auto put = [&](size_t i, const E4 &s) { nw.push_back({{0, a.off, a.lc, rs_point(ix[k][i], a.lc, a.ln), E0}, s}); }; auto ext = [](const u32 *c) { return E4{{c[0], c[1], c[2], c[3]}}; };
            if (a.src == 0) { const size_t nA = (size_t)y.rowsA, n2 = (size_t)rows2 + 1; const auto cA = opened(S, &oA, rA, y.rowsA, a.ln, ix[k], "witness columns"), cB = opened(S, &oA2, rA2, (int)(4 * n2), a.ln, ix[k], "folded weight columns"); for (size_t i = 0; i < nq; i++) { E4 s = E0; for (size_t j = 0; j < nA; j++) s += mulb(a.er[j], cA[i * nA + j]); const auto z = wide_read(&cB[i * 4 * n2], (int)n2); for (size_t j = 0; j < n2; j++) s += a.er[nA + j] * z[j]; put(i, s); } }
            else { const size_t nd = (size_t)a.R - 1, n = nd + 4 * (size_t)p.mD; const auto c = opened(S, P ? &rc[k - 1]->o : nullptr, st.r[k - 1].root, (int)n, a.ln, ix[k], "request columns"); for (size_t i = 0; i < nq; i++) { E4 s = a.er[nd] * ext(&c[i * n + nd + 4 * (size_t)st.r[k - 1].use]); for (size_t j = 0; j < nd; j++) s += mulb(a.er[j], c[i * n + j]); put(i, s); } }
        }
        return nw;
    };
    auto rest = [&](const FinalPoint &fp) {
        E4 fv = E0; for (G &a : g) {
            const E4 *s = fp.suf(a.lc), sc = ef(fpow2(-(K0 - a.K))) * fp.top(0, a.lc, a.off); if (a.src) { fv += sc * value(a.src, a.er.data(), a.w, s, a.lc, (size_t)(a.R - 1) * a.w); continue; }
            E4 z = value(0, a.er.data(), w, s, a.lc, (size_t)y.rowsA * w) + value(1, a.er.data() + y.rowsA, w, s, a.lc, (size_t)rows2 * w); for (int c = 0; c < NM; c++) { E4 b = E0; for (int i = 0; i < R0; i++) b += a.er[(size_t)i] * chi[(size_t)(c / 4)][(size_t)i]; z += b * X[c % 4] * eq_int(s, a.lc, w + (size_t)c); } fv += sc * z; }
        return fv;
    };
    if (P && CH.at(CH_VECTOR)) v.set((size_t)CH.a, v.at((size_t)CH.a) + E1);
    inner_levels(p, S, v, f, R, m, claim, p.gs, first, rest);
    if (!P) CHECK(S.rd.p == S.rd.e && !S.rd.bad, "length of the proof");
}
