// One pass over all weights: every u x u tile folded over its rows with the values eq(z, r). This single pass serves the matrix
// products and the opening of the weight commitment.
#pragma once
#include "run.h"
struct TileSrc { const int16_t *w = 0; long stride = 0; int rows = 0; const int32_t *sh = 0; int kind = 0; };          // kind 0: 16-bit rows; 1: embedding, transposed; 2: model vectors; 3: empty
struct WeightView {
    const Model &m; const Pub &p; const ModelVec &mv; Tiles tl;
    const Layout &y; const TabCache &tb;                                  // tables without the entries that depend on the model
    WeightView(const Model &m_, const Pub &p_, const ModelVec &mv_, const Layout &y_, const TabCache &t) : m(m_), p(p_), mv(mv_), tl(p_, y_), y(y_), tb(t) {}
    u32 field(int i, size_t r, size_t c) const {                          // entry of a tile of field elements
        const size_t u = (size_t)p.u; if (i < tl.NI + tl.nmv) { const size_t o = ((size_t)(i - tl.NI) * u + r) * u + c; return o < mv.v.size() ? mv.v[o] : 0; }
        if (i < tl.tb0 || i >= tl.N) return 0; const int k = i - tl.tb0; const size_t U = (size_t)(k % tl.nq) * u + c; return U < tl.ts[NTF] ? (k / tl.nq < 4 ? tb.k[k / tl.nq] : tb.tg).p[U * u + r] : 0; }
    void tile(int i, int32_t *o) const { range(i, 0, p.u, o); }
    void range(int i, int r0, int nr, int32_t *o) const {                 // rows r0..r0+nr-1 of tile i as integers; model vectors are not integers and are handled apart
        const int u = p.u, du = p.du, fu = p.fu, kvn = p.KV * 64; memset(o, 0, (size_t)nr * (size_t)u * 4);
        auto rows = [&](const int16_t *W, int cols, int r, int c) { for (int k = 0; k < nr; k++) { const int16_t *s = W + (size_t)(r + r0 + k) * (size_t)cols + c; int32_t *q = o + (size_t)k * (size_t)u; for (int j = 0; j < u; j++) q[j] = s[j]; } };
        if (i < tl.L * tl.per) {
            const Layer &q = m.lay[i / tl.per]; int k = i % tl.per; const int r1 = du + p.kvu, r2 = r1 + 2 * fu;
            if (k < (r2 + du) * du) {
                const int ru = k / du, cu = k % du;
                if (ru < du) rows(q.wq, p.d, ru * u, cu * u);
                else if (ru < r1) { for (int e = 0; e < nr; e++) { const int x = (ru - du) * u + r0 + e; const int16_t *s = (x < kvn ? q.wk + (size_t)x * (size_t)p.d : q.wv + (size_t)(x - kvn) * (size_t)p.d) + cu * u; for (int j = 0; j < u; j++) o[e * u + j] = s[j]; } }
                else if (ru < r1 + fu) rows(q.wg, p.d, (ru - r1) * u, cu * u); else if (ru < r2) rows(q.wu, p.d, (ru - r1 - fu) * u, cu * u); else rows(q.wo, p.d, (ru - r2) * u, cu * u);
            } else { k -= (r2 + du) * du; rows(q.wd, p.f, k % du * u, k / du * u); }
        } else if ((i -= tl.L * tl.per) < tl.nlm) { const int ru = i / du, cu = i % du; for (int e = 0; e < nr; e++) { const int x = ru * u + r0 + e; if (x >= p.V) break; const int16_t *s = m.lm + (size_t)x * (size_t)p.d + cu * u; const int sh = m.c_lm[x]; for (int j = 0; j < u; j++) o[e * u + j] = (int32_t)s[j] * (1 << sh); } }
        else if ((i -= tl.nlm) < tl.net) { const int ru = i % du, cu = i / du; for (int j = 0; j < u && cu * u + j < p.V; j++) { const int32_t *s = m.E + (size_t)(cu * u + j) * (size_t)p.d + (size_t)(ru * u + r0); for (int e = 0; e < nr; e++) o[e * u + j] = s[e]; } }
    }
    void rows16(int i, int r0, int32_t *t, u32 *o) const {                // rows r0..r0+15 of tile i as field elements; t: scratch
        const int u = p.u; if (i >= tl.NI) { for (int r = 0; r < 16; r++) for (int c = 0; c < u; c++) o[r * u + c] = field(i, (size_t)(r0 + r), (size_t)c); return; }
        range(i, r0, 16, t); for (int k = 0; k < 16 * u; k += 16) vst(o + k, vint(_mm512_loadu_si512(t + k)));
    }
    void fieldtile(int i, u32 *o) const { const size_t u = (size_t)p.u; for (size_t r = 0; r < u; r++) for (size_t c = 0; c < u; c++) o[r * u + c] = field(i, r, c); }
    void pass_plain(const E4 *ez, EA &VT) const {                         // straightforward version; also the reference for the fast one
        const size_t u = (size_t)p.u; 
#pragma omp parallel
        {
            std::vector<int32_t> w(u * u); std::vector<i64> a(u); std::vector<u32> f(u * u);
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < tl.N; i++) {
                if (i >= tl.NI) { fieldtile(i, f.data()); for (size_t j = 0; j < u; j++) { E4 s = E0; for (size_t r = 0; r < u; r++) s += mulb(ez[r], f[r * u + j]); VT.set((size_t)i * u + j, s); } continue; }
                tile(i, w.data());
                for (int k = 0; k < 4; k++) { std::fill(a.begin(), a.end(), 0); for (size_t r = 0; r < u; r++) { const i64 e = ez[r].c[k]; const int32_t *q = w.data() + r * u; for (size_t j = 0; j < u; j++) a[j] += e * q[j]; } for (size_t j = 0; j < u; j++) { i64 v = a[j] % (i64)P; VT.c[k][(size_t)i * u + j] = (u32)(v < 0 ? v + P : v); } }
            }
        }
    }
};
