#pragma once
#include "proto.h"
static E4 eval_piece(const Piece &q, const u32 *base) {                   // prover: value of one piece on committed base-field cells
    const size_t len = (size_t)1 << q.k; E4 s = E0; if (q.bl.empty()) return s;
    if (len >= 16) { EA in = to_ea(*q.in);
#pragma omp parallel if (q.bl.size() * len > 65536)
        { E4 a = E0;
#pragma omp for schedule(static) nowait
          for (size_t i = 0; i < q.bl.size(); i++) a += q.bl[i].second * dotb(in, base + q.bl[i].first, len);
#pragma omp critical
          s += a; }
    } else for (auto &b : q.bl) { E4 a = E0; for (size_t i = 0; i < len; i++) a += mulb((*q.in)[i], base[b.first + i]); s += b.second * a; }
    return s;
}
inline void Proto::run() {
    const int ub = p.ub, L = p.L, M = p.M, du = p.du, fu = p.fu, kvu = p.kvu, pu = p.pu, H = p.H, T = p.T, lT = p.lT, kvn = p.KV * 64, LH = L * H, U_ = (int)u, lb = clog2((u64)B), lKV = clog2((u64)p.KV);
    const E4 h2 = ef(fpow2(-1)); auto F2 = [](int s) { return fpow2(s); }; auto I = [](i64 v) { return ei(v); };
    std::vector<const u32 *> src; if (P) { src.push_back(A); src.push_back(nullptr); for (auto d : D) src.push_back(d); }
    auto truth = [&](const Claim &c) { E4 s = E0; if (P) for (auto &q : c.p) s += eval_piece(q, src[(size_t)q.src]); return s; };
    al = S.chal(); g1 = S.chal(); g2 = g1 * g1; g3 = g2 * g1; g4 = g3 * g1;
    n = clog2((u64)y.leafUnits * u); Aff Pc, Qc; E4 tP = E0, tQ = E0;
    { Tick tk(S, "gkr"); if (P) { Gkr g; g.n = n; g.L.resize((size_t)n + 1); { Tick t2(S, "gkr.leaves"); leaves(g.L[(size_t)n]); g.build(); } gkr_run(S, &g, n, z, Pc, Qc, &tP, &tQ); } else gkr_run(S, nullptr, n, z, Pc, Qc, &tP, &tQ); }
    Tick tk1(S, "stage1");
    const int nu = n - ub; WT = eq_table(z.data(), nu); const std::vector<E4> ez = eq_table(z.data() + nu, ub), sig = eq_table(z.data() + (n - lT), lT), ez6 = eq_table(z.data() + (n - 6), 6), eh6 = eq_table(z.data() + nu, ub - 6); const EA EZ = to_ea(ez); const Inner iez = mk(ez);
    kap = S.chal(); const E4 k1 = E1 - kap; const u32 iP = F2(-p.kP), iN = F2(-p.kN), SRp = F2(p.SR);
    std::vector<E4> dz((size_t)y.aUnits, E0); Claim lin; lin.name = "direct terms"; E4 K = E0, Nn = E0, wl = E0; const E4 gh = h2 + g1;
    auto add = [&](int b, int fam, int j, const E4 &c) { dz[aU(b, fam, j)] += c; };
    // blocks of T cells, one per (layer, head)
    auto rows = [&](Claim &c, int b, int fam, const std::vector<E4> &w, const std::vector<E4> &in) {
        const int q = std::max(1, T / U_), k = std::min(lT, ub); for (int i = 0; i < q; i++) { Piece r{0, k, mk({in.begin() + ((long)i << k), in.begin() + ((long)(i + 1) << k)}), {}}; for (int x = 0; x < LH; x++) r.bl.push_back({(u32)(aU(b, fam, 0) * u + (size_t)x * (size_t)T + ((size_t)i << k)), w[(size_t)x]}); c.p.push_back(std::move(r)); }
    };
    auto singles = [&](Claim &c, std::vector<std::pair<u32, E4>> v) { c.p.push_back({0, 0, mk({E1}), std::move(v)}); };
    std::vector<std::vector<E4>> hw1((size_t)B), hw3((size_t)B), hw4((size_t)B), OmO((size_t)B), mask((size_t)B); std::vector<E4> le((size_t)B);
    n1m = clog2((u64)M * (u64)B); n1h = clog2((u64)LH * (u64)B); n1 = std::max(n1m, n1h);
    std::vector<E4> c1((size_t)1 << n1m, E0), c3 = c1, c6 = c1;           // constant parts of the factors U1, U3, U6
    typedef std::vector<std::pair<int, E4>> Lin; Lin l1, l2, l3, l6; std::vector<int> i1, i2, i3, i6;   // their linear parts: unit, weight, instance
    std::vector<std::pair<u32, E4>> x2, x6; std::vector<int> j2, j6;       // and single cells
    std::vector<std::vector<E4>> wATT((size_t)B), wMLP((size_t)B), wO((size_t)B), wD((size_t)B), wLM((size_t)B), wET((size_t)B);
    for (int b = 0; b < B; b++) {
        const StCol &sc = st.c[(size_t)b]; const int t = sc.t; const bool out = sc.out;
        auto hw = [&](int f) { std::vector<E4> r((size_t)LH); if (T <= U_) { const int hp = U_ / T; auto e = eq_table(z.data() + nu, ub - lT); for (int x = 0; x < LH; x++) r[(size_t)x] = W(b, f, x / hp) * e[(size_t)(x % hp)]; } else { const int q = T / U_; for (int x = 0; x < LH; x++) { r[(size_t)x] = E0; for (int i = 0; i < q; i++) r[(size_t)x] += W(b, f, x * q + i); } } return r; };
        hw1[(size_t)b] = hw(LA1); hw3[(size_t)b] = hw(LA3); hw4[(size_t)b] = hw(LA4); le[(size_t)b] = sum(sig, 0, (size_t)t + 1); mask[(size_t)b].assign((size_t)T, E0); for (int s = 0; s <= t; s++) mask[(size_t)b][(size_t)s] = E1;
        // attention
        std::vector<std::pair<u32, E4>> mx; for (int x = 0; x < LH; x++) mx.push_back({(u32)(aU(b, MX, 0) * u) + (u32)x, hw1[(size_t)b][(size_t)x]}); singles(lin, mx);
        for (int f = LA1; f <= LA5; f++) for (int j = 0; j < L * p.au; j++) {
            const E4 w = W(b, f, j); wl += w;
            const u32 half = F2(p.sidx[(size_t)(j / p.au)] - 1);
            switch (f) {
            case LA1: add(b, FI, j, g1 * w); add(b, JJ, j, neg(mulb(w, half))); K += w * (mulb(g2, half) + I(T_Z) * g4); break;
            case LA2: add(b, JJ, j, w); add(b, FI, j, g1 * w); add(b, EX, j, g2 * w); K += w * I(T_X) * g4; break;
            case LA3: add(b, EX, j, I(8192) * w); add(b, QH, j, neg(mulb(w, SRp))); K += w * mulb(g1, SRp); break;
            case LA4: add(b, EX, j, I(-8192) * w); add(b, QK, j, neg(mulb(w, SRp))); K += w * (mulb(g1, SRp) - E1); break;
            default: add(b, QH, j, w); add(b, QK, j, g1 * w); K += w * I(T_P) * g4;
            }
        }
        for (int j = 0; j < L * p.au; j++) { const E4 w = W(b, LA7, j); wl += w; add(b, PP, j, w); K += w * mulb(g1, F2(13)); }      // softmax numerators below 2^13
        for (int f : {LA1, LA2, LA3, LA4, LA5, LA7}) { auto h = hw(f); Nn += sum(h, 0, h.size()) * le[(size_t)b]; }
        std::vector<E4> w6((size_t)LH); for (int x = 0; x < LH; x++) { w6[(size_t)x] = W(b, LA6, x >> ub) * ez[(size_t)(x & (U_ - 1))]; K -= w6[(size_t)x]; Nn += w6[(size_t)x]; }
        for (int j = 0; j < p.lhu; j++) { wl += W(b, LA6, j); K += W(b, LA6, j) * mulb(g1, SRp); }
        rows(lin, b, FI, w6, mask[(size_t)b]);
        {   // per head: u = 2 sum_{s<=t} P - 8192 + t in [0, 2 t + 1], both sides below 2^10. With P < 2^13 this makes 2 TOT P + a = 8192 EX + TOT hold over the integers for t <= 508
            std::vector<E4> w89((size_t)LH); const E4 c8 = I((i64)t - 8192), c9 = I(8192 + (i64)t + 1);
            for (int x = 0; x < LH; x++) { const E4 a8 = W(b, LA8, x >> ub) * ez[(size_t)(x & (U_ - 1))], a9 = W(b, LA9, x >> ub) * ez[(size_t)(x & (U_ - 1))]; w89[(size_t)x] = (a8 - a9) + (a8 - a9); K += a8 * c8 + a9 * c9; Nn += a8 + a9; }
            for (int j = 0; j < p.lhu; j++) for (int f : {LA8, LA9}) { wl += W(b, f, j); K += W(b, f, j) * mulb(g1, F2(10)); }
            rows(lin, b, PP, w89, mask[(size_t)b]);
        }
        // normalisations
        for (int m_ = 0; m_ < M; m_++) for (int j = 0; j < du; j++) {
            const int x = m_ * du + j, i = b * M + m_; const E4 w1 = W(b, LN1, x), w2 = W(b, LN2, x), w3 = W(b, LN3, x), w4 = W(b, LN4, x), w5 = W(b, LN5, x), v4 = mulb(w4, iN);
            add(b, XS, x, m_ ? w1 : w1 + kap * w1); c1[(size_t)i] += w1 * gh + w2 * g1; l1.push_back({(int)aU(b, XT, x), neg(w1)}); i1.push_back(i);
            add(b, XT, x, w2); add(b, HLO, x, w3 - v4); l2.push_back({(int)aU(b, XS, x), v4}); i2.push_back(i); l3.push_back({(int)aU(b, HH, x), neg(v4)}); i3.push_back(i); c3[(size_t)i] += v4 * gh; add(b, HH, x, w5);
            K += w2 * (I(512) + I(T_XT) * g4) + w3 * mulb(g1, F2(p.kN)) + w5 * (I(512) + I(1024) * g1); wl += w1 + w2 + w3 + w4 + w5; Nn += w1 + w2 + w3 + w4 + w5;
        }
        // projections, rotary embedding
        for (int x = 0; x < L * pu; x++) { const E4 w1 = W(b, LP1, x), w2 = W(b, LP2, x), w3 = W(b, LP3, x); add(b, PLO, x, w1 - mulb(w2, iP)); add(b, PY, x, w3); add(b, Py, x, g1 * w3); K += w1 * mulb(g1, F2(p.kP)) + w3 * I(T_C10) * g4; wl += w1 + w2 + w3; Nn += w1 + w2 + w3; }
        for (int x = 0; x < L * fu; x++) { const E4 w = W(b, LP4, x); const int l = x / fu; add(b, Py, l * pu + du + kvu + x % fu, w); add(b, SIL, x, g1 * w); K += w * (I(l) * g2 + I(T_S) * g4); wl += w; Nn += w; }
        std::vector<E4> rz(u); { const int16_t *cs = cos_ + t * 64, *sn = sin_ + t * 64; for (size_t i = 0; i < u; i++) { const size_t e = i & 63; rz[i] = I(cs[e]) * ez[i] + (e < 32 ? I(sn[e + 32]) * ez[i + 32] : I(-sn[e - 32]) * ez[i - 32]); } }
        const Inner irz = mk(rz); Piece pr{0, ub, irz, {}}; const int nk = du + kvu;
        for (int l = 0; l < L; l++) for (int q = 0; q < du; q++) { const E4 w = W(b, LR1, l * nk + q), a = mulb(w, F2(p.srq[(size_t)l])); pr.bl.push_back({(u32)(aU(b, Py, l * pu + q) * u), w}); add(b, RP, l * nk + q, neg(a)); K += a * gh; }
        lin.p.push_back(pr);
        for (int r = 0; r < kvu; r++) {
            std::vector<E4> a(u, E0), ek(u, E0), ev(u, E0); for (size_t i = 0; i < u; i++) { const bool isk = r * U_ + (int)i < kvn; a[i] = isk ? rz[i] : ez[i]; (isk ? ek : ev)[i] = ez[i]; }
            Piece p1{0, ub, mk(a), {}}, p2{0, ub, mk(ek), {}}, p3{0, ub, mk(ev), {}}; const E4 sk = sum(ek, 0, u), sv = sum(ev, 0, u); Piece p4{2 + sc.rq, ub, iez, {}};
            for (int l = 0; l < L; l++) { const E4 w = W(b, LR1, l * nk + du + r), wk = mulb(w, F2(p.srk[(size_t)l])); p1.bl.push_back({(u32)(aU(b, Py, l * pu + du + r) * u), w}); const u32 rp = (u32)(aU(b, RP, l * nk + du + r) * u); p2.bl.push_back({rp, neg(wk)}); p3.bl.push_back({rp, neg(w)}); K += gh * (wk * sk + w * sv);
                p4.bl.push_back({(u32)((t * L + l) * kvu + r) << ub, g1 * W(b, LR2, l * nk + du + r)}); }
            for (auto *q : {&p1, &p2, &p3, &p4}) lin.p.push_back(*q);
        }
        for (int x = 0; x < L * nk; x++) { const E4 w = W(b, LR2, x); add(b, RP, x, w); if (x % nk < du) add(b, RQ, x / nk * du + x % nk, g1 * w); K += w * I(T_C12) * g4; wl += w + W(b, LR1, x); Nn += w + W(b, LR1, x); }
        // attention output, gated product, residual additions
        OmO[(size_t)b].resize((size_t)LH); const int hpu = U_ / 64;
        for (int x = 0; x < L * du; x++) { const E4 w = W(b, LO1, x), v = W(b, LO2, x); const int i = b * M + 2 * (x / du); add(b, ORM, x, k1 * w); c6[(size_t)i] += w * (g1 + kap * h2); l6.push_back({(int)aU(b, OO, x), neg(kap * w)}); i6.push_back(i); add(b, OO, x, v); K += v * (I(512) + I(1024) * g1); wl += w + v; Nn += w + v; }
        for (int x = 0; x < LH; x++) OmO[(size_t)b][(size_t)x] = kap * W(b, LO1, x / hpu) * eh6[(size_t)(x % hpu)];
        for (int x = 0; x < L * fu; x++) { const E4 w = W(b, LG1, x), v = W(b, LG2, x); const int i = b * M + 2 * (x / fu) + 1; add(b, PRM, x, k1 * w); c6[(size_t)i] += w * (g1 + kap * h2); l6.push_back({(int)aU(b, PQ, x), neg(kap * w)}); i6.push_back(i); add(b, PQ, x, v); K += v * (I(512) + I(1024) * g1); wl += w + v; Nn += w + v; }
        for (int x = 0; x < 2 * L * du; x++) { wl += W(b, LX1, x); Nn += W(b, LX1, x); K += W(b, LX1, x) * I(12) * g4; }
        for (int x = 0; x < p.nA * du; x++) { const E4 w = W(b, LX2, x); const int m_ = y.apos[(size_t)(x / du)], a = p.a[(size_t)m_]; add(b, XS, m_ * du + x % du, w); add(b, XSP, x, neg(mulb(w, F2(a)))); K += mulb(w, F2(a)) * gh; wl += w; Nn += w; }
        for (int x = 0; x < p.nA * du; x++) {                                // XSP + 2^19 = 2^10 XSH + low limb, both limbs below 2^10
            const E4 w3 = W(b, LX3, x), w4 = W(b, LX4, x); add(b, XSH, x, w3 - mulb(w4, F2(10))); add(b, XSP, x, w4); K += (w3 + w4) * mulb(g1, F2(10)) + w4 * I(1 << 19); wl += w3 + w4; Nn += w3 + w4; }
        // logits
        E4 lu = E0; for (int j = 0; j < p.Vu; j++) { const E4 w = W(b, LL1, j), v = W(b, LL2, j), q = kap * w; const int lo = j * U_, top = std::min(U_, p.V - lo); const E4 in = top == U_ ? E1 : sum(ez, 0, (size_t)top); add(b, DLO, j, out ? w + q : w); add(b, DHI, j, out ? v + mulb(q, SRp) : v); K += w * mulb(g1, SRp) + v * mulb(g1, F2(13)); wl += w + v; Nn += (w + v) * in;
            if (out) { lu += q * in; const int c = std::min(std::max(sc.next - lo, 0), U_); if (c) K += q * (c == U_ ? E1 : sum(ez, 0, (size_t)c)); } }
        if (out) singles(lin, {{(u32)(aU(b, S_LU, 0) * u), neg(lu)}});
        for (u32 j = 0; j < y.seln; j++) { const E4 w = W(b, LSEL, (int)j); dz[(u32)b * y.UA + y.sel0 + j] += w; K += w * (g1 + g1); wl += w; Nn += w; }
        // scalars
        for (int j = 0; j < p.mu; j++) {
            const E4 eM = sum(ez, 0, (size_t)std::min(U_, std::max(0, M - j * U_))), eL = sum(ez, 0, (size_t)std::min(U_, std::max(0, 2 * L - j * U_))), gS = mulb(g1, SRp);
            auto w = [&](int f) { const E4 v = W(b, f, j); wl += v; Nn += v * (f >= C9 && f <= C10H ? eL : eM); return v; }; auto S4 = [&](int f, int a, int b_, int c, int d, int tag) { const E4 v = w(f); add(b, a, j, v); add(b, b_, j, g1 * v); add(b, c, j, g2 * v); add(b, d, j, g3 * v); K += v * I(tag) * g4; };
            auto R2_ = [&](int f, int a) { const E4 v = w(f); add(b, a, j, v); K += v * gS; };
            S4(C1, S_SH, S_PWSH, S_SGA, S_THA, 9); S4(C2, S_S, S_PWS, S_SGB, S_THB, 9); S4(C4, S_MANT, S_JX, S_SLO, S_SHI, T_Q); S4(C9, S_SP, S_PWSP, S_SGO, S_THO, 10);
            { const E4 v = w(C3); add(b, S_JX, j, v); add(b, S_SH, j, v); add(b, S_S, j, neg(v)); add(b, S_EH, j, g1 * v); K += v * (I(10) * eM + I(11) * g4); }
            { const E4 v = w(C5L); add(b, S_SUM, j, v); add(b, S_SLO, j, neg(v)); add(b, S_DLH, j, neg(mulb(v, SRp))); K += v * gS; } R2_(C5H, S_DLH);
            { const E4 v = w(C6L); add(b, S_SHI, j, v); add(b, S_SUM, j, neg(v)); add(b, S_DHH, j, neg(mulb(v, SRp))); K += v * gS; } R2_(C6H, S_DHH);
            { const E4 v = w(C7L); add(b, S_SXA, j, v); add(b, S_THA, j, neg(v)); add(b, S_HIA, j, neg(mulb(v, SRp))); K += v * gS; } R2_(C7H, S_HIA);
            { const E4 v = w(C8L); add(b, S_THB, j, neg(v)); add(b, S_HIB, j, neg(mulb(v, SRp))); K += v * gS; for (int i = 0; i < U_ && j * U_ + i < M; i++) { x2.push_back({(u32)(aU(b, S_SXB, j) * u) + (u32)i, v * ez[(size_t)i]}); j2.push_back(b * M + j * U_ + i); } } R2_(C8H, S_HIB);
            { const E4 v = w(C9B); add(b, S_SP, j, neg(v)); add(b, S_ES, j, g1 * v); K += v * I(11) * g4; }
            { const E4 v = w(C11); add(b, S_S, j, v); K += v * (I(-(i64)p.kN - 1) + mulb(g1, F2(5))); }      // normalisation shift above kN
            { const E4 v = w(C10L); add(b, S_SREM, j, v); add(b, S_THO, j, neg(v)); add(b, S_HIO, j, neg(mulb(v, SRp))); K += v * gS; for (int i = 0; i < U_ && j * U_ + i < 2 * L; i++) { x6.push_back({(u32)(aU(b, S_SOUT, j) * u) + (u32)i, v * ez[(size_t)i]}); j6.push_back(b * M + j * U_ + i); } } R2_(C10H, S_HIO);
        }
        // weights of the rows of every matrix product
        for (int x = 0; x < L * pu; x++) { const E4 v = mulb(W(b, LP2, x), iP); (x % pu < nk ? wATT : wMLP)[(size_t)b].push_back(v); }
        for (int l = 0; l < L; l++) for (int j = 0; j < du; j++) { wO[(size_t)b].push_back(W(b, LX1, 2 * l * du + j)); wD[(size_t)b].push_back(W(b, LX1, (2 * l + 1) * du + j)); }
        for (int j = 0; j < p.Vu; j++) wLM[(size_t)b].push_back(out ? kap * W(b, LL1, j) : E0);
        for (int j = 0; j < du; j++) wET[(size_t)b].push_back(neg(kap * W(b, LN1, j)));
    }
    // table side: public part in the clear, model columns as claims about the model vectors
    E4 Kt = E0, wt = E0; Claim cm; cm.name = "multiplicities"; Piece pm{0, ub, iez, {}};
    for (u32 q = 0; q < y.UT; q++) { const E4 &w = WT[(size_t)B * y.UL + q]; wt += w; pm.bl.push_back({(u32)((y.aMult + q) * u), w}); }
    if (P) { std::vector<E4> part((size_t)y.UT);
#pragma omp parallel for schedule(static)
      for (u32 q = 0; q < y.UT; q++) part[q] = dotb(EZ, tpub->k[0].p + q * u, u) + g1 * dotb(EZ, tpub->k[1].p + q * u, u) + g2 * dotb(EZ, tpub->k[2].p + q * u, u) + g3 * dotb(EZ, tpub->k[3].p + q * u, u) + g4 * dotb(EZ, tpub->tg.p + q * u, u);
      for (u32 q = 0; q < y.UT; q++) Kt += WT[(size_t)B * y.UL + q] * part[q]; }
    Kt = S.clear(Kt);                                                     // a public number; the public tables are tiles of the weight commitment, which prove it at the end
    auto mvl = [&](int tf, int mf, const E4 &g) { for (u32 q = 0; q < y.mn[mf]; q++) dz[y.aMV + y.m[mf] + q] += g * WT[(size_t)B * y.UL + y.t[tf] + q]; };
    mvl(T_S, M_SIL, g1);
    { Piece q{0, ub, iez, {}}; for (u32 i = 0; i < y.aUnits; i++) if (dz[i] != E0) q.bl.push_back({(u32)(i * u), dz[i]}); lin.p.push_back(q); }
    cm.p.push_back(pm); cm.v = aff(Nn) - Pc; S.claim(cm);
    const Aff RHS = aff(al * (wl + wt) + (E1 - wl - wt) - Kt - K) - Qc; const E4 tR = al * (wl + wt) + (E1 - wl - wt) - Kt - K - tQ;

    // ---------------- stage 1: products of a scalar per instance with a linear form of its cells
    static const int SCA[6] = {S_PWSH, S_MANT, S_PWS, S_EH, S_ES, S_PWSP}; std::vector<Group> G; E4 vlin = E0, t2 = E0; EA ph; const E4 two = E1 + E1;
    std::vector<E4> wa((size_t)(B * L * pu)), wb = wa; for (int b = 0; b < B; b++) for (int x = 0; x < L * pu; x++) { const E4 w = W(b, LP2, x); wb[(size_t)(b * L * pu + x)] = mulb(w, iP); wa[(size_t)(b * L * pu + x)] = mulb(w * gh + W(b, LP3, x) * g2, iP); }
    auto mP = [&](int x) { return 2 * (x / pu) + (x % pu >= du + kvu); };
    if (P) {
        vlin = truth(lin); Group g; g.n = n1m; g.deg = 2; g.coef = E1; for (int k = 0; k < 12; k++) { g.f.emplace_back((size_t)1 << n1m); g.f.back().zero(); }
        std::vector<E4> U1 = c1, U2((size_t)1 << n1m, E0), U3 = c3, U4 = U2, U5 = U2, U6 = c6;
        auto acc = [&](const Lin &l, const std::vector<int> &ix, std::vector<E4> &U) { std::vector<E4> r(l.size());
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < l.size(); i++) r[i] = l[i].second * dotb(EZ, A + (size_t)l[i].first * u, u);
            for (size_t i = 0; i < l.size(); i++) U[(size_t)ix[i]] += r[i]; };
        acc(l1, i1, U1); acc(l2, i2, U2); acc(l3, i3, U3); acc(l6, i6, U6);
        for (size_t i = 0; i < x2.size(); i++) U2[(size_t)j2[i]] += mulb(x2[i].second, A[x2[i].first]); for (size_t i = 0; i < x6.size(); i++) U6[(size_t)j6[i]] += mulb(x6[i].second, A[x6[i].first]);
        const u32 *PW = A + (size_t)(y.aMV + y.m[M_PW]) * u, *PA = A + (size_t)(y.aMV + y.m[M_PWA]) * u;
        std::vector<E4> r4((size_t)(B * L * pu)), r5((size_t)(B * 2 * L * du));
#pragma omp parallel for schedule(static)
        for (int x = 0; x < B * L * pu; x++) { const u32 *pw = PW + (size_t)(x % (L * pu)) * u, *Y = cell(x / (L * pu), PY, x % (L * pu)); VE a = vz(), c = vz(); for (size_t i = 0; i < u; i += 16) { VE e = vemb(eld(EZ.c, i), vld(pw + i)); a = a + e; c = c + vemb(e, vld(Y + i)); } r4[(size_t)x] = wa[(size_t)x] * esum(a) - wb[(size_t)x] * esum(c); }
        for (int x = 0; x < B * L * pu; x++) U4[(size_t)(x / (L * pu) * M + mP(x % (L * pu)))] += r4[(size_t)x];
        for (int x = 0; x < B * 2 * L * du; x++) { const int b = x / (2 * L * du), q = x % (2 * L * du), m_ = q / du; const E4 w = W(b, LX1, q); const u32 *pw = PA + (size_t)q * u; E4 s = E0; const u32 *xn = cell(b, XS, q + du), *xo = cell(b, XS, q); u32 sc = F2(-p.a[(size_t)m_]); if (p.a[(size_t)m_] > 0) { int k = 0; while (y.apos[(size_t)k] != m_) k++; xo = cell(b, XSP, k * du + q % du); sc = R1; }
            for (size_t i = 0; i < u; i++) s += mulb(ez[i], pw[i]) * (gh - ef(fsub(xn[i], fmul(sc, xo[i])))); U5[(size_t)(b * M + m_)] += w * s; }
        for (int b = 0; b < B; b++) for (int m_ = 0; m_ < M; m_++) for (int k = 0; k < 6; k++) g.f[(size_t)(2 * k)].set((size_t)(b * M + m_), ef(cell(b, SCA[k])[m_]));
        const std::vector<E4> *UU[6] = {&U1, &U2, &U3, &U4, &U5, &U6}; for (int k = 0; k < 6; k++) { for (size_t i = 0; i < UU[k]->size(); i++) g.f[(size_t)(2 * k + 1)].set(i, (*UU[k])[i]); g.m.push_back({E1, {2 * k, 2 * k + 1}}); }
        Group h; h.n = n1h; h.deg = 2; h.coef = E1; h.f.emplace_back((size_t)1 << n1h); h.f.emplace_back((size_t)1 << n1h); for (auto &f : h.f) f.zero(); h.m.push_back({E1, {0, 1}});
        const EA SG = to_ea(sig);
#pragma omp parallel for schedule(static)
        for (int x = 0; x < B * LH; x++) { const int b = x / LH, q = x % LH; h.f[0].set((size_t)x, ef(cell(b, TOT)[q])); const E4 a = hw3[(size_t)b][(size_t)q], c = hw4[(size_t)b][(size_t)q]; h.f[1].set((size_t)x, a + c + two * (c - a) * dotb(SG, cell(b, PP) + (size_t)q * (size_t)T, (size_t)T)); }
        E4 tot = E0; for (Group *q : {&g, &h}) { q->claim = E0; for (size_t i = 0; i < (size_t)1 << q->n; i++) for (auto &o : q->m) q->claim += q->f[(size_t)o.f[0]].at(i) * q->f[(size_t)o.f[1]].at(i); tot += q->claim; }
        t2 = tR - vlin - tot; G.push_back(std::move(g)); G.push_back(std::move(h));
    }
    const M1 ml = S.send(vlin), mt = S.send(t2); lin.v = ml.a; S.claim(lin);
    Aff c = batched(S, G, n1, 2, RHS - ml.a - mt.a, s1); std::vector<M1> fa, fu_; Aff rhs; const u32 i2_ = F2(-1);
    for (int k = 0; k < 6; k++) { fa.push_back(S.send(P ? G[0].f[(size_t)(2 * k)].at(0) : E0)); fu_.push_back(S.send(P ? G[0].f[(size_t)(2 * k + 1)].at(0) : E0)); rhs = rhs + ef(fpow(i2_, (u64)(n1 - n1m))) * S.mul(fa.back(), fu_.back()); }
    fa.push_back(S.send(P ? G[1].f[0].at(0) : E0)); fu_.push_back(S.send(P ? G[1].f[1].at(0) : E0)); rhs = rhs + ef(fpow(i2_, (u64)(n1 - n1h))) * S.mul(fa.back(), fu_.back()); S.zero(c - rhs);
    const std::vector<E4> em = eq_table(s1.data() + (n1 - n1m), n1m), eh = eq_table(s1.data() + (n1 - n1h), n1h);
    // claims about the scalars and the linear forms at the point of stage 1
    auto inst = [&](int fam, int only, const char *nm, const Aff &v) { Claim q; q.name = nm; std::vector<std::pair<u32, E4>> l; for (int b = 0; b < B; b++) for (int m_ = 0; m_ < M; m_++) if (only < 0 || (m_ < 2 * L && m_ % 2 == only)) l.push_back({(u32)(aU(b, fam, 0) * u) + (u32)m_, em[(size_t)(b * M + m_)]}); singles(q, l); q.v = v; return q; };
    for (int k = 0; k < 6; k++) S.claim(inst(SCA[k], -1, "scalar", fa[(size_t)k].a));
    { Claim q; q.name = "tot"; std::vector<std::pair<u32, E4>> l; for (int b = 0; b < B; b++) for (int x = 0; x < LH; x++) l.push_back({(u32)(aU(b, TOT, 0) * u) + (u32)x, eh[(size_t)(b * LH + x)]}); singles(q, l); q.v = fa[6].a; S.claim(q);
      q.name = "tot = sum of exp"; q.v = Aff(); for (int b = 0; b < B; b++) { std::vector<E4> w(eh.begin() + b * LH, eh.begin() + (b + 1) * LH); for (auto &v : w) v = neg(v); rows(q, b, EX, w, mask[(size_t)b]); } S.claim(q); }
    auto ulin = [&](const std::vector<E4> &cst, const Lin &l, const std::vector<int> &ix, const std::vector<std::pair<u32, E4>> &x, const std::vector<int> &jx, const M1 &v, const char *nm) {
        Claim q; q.name = nm; E4 k = E0; for (size_t i = 0; i < cst.size(); i++) k += em[i] * cst[i]; Piece r{0, ub, iez, {}}; for (size_t i = 0; i < l.size(); i++) r.bl.push_back({(u32)((size_t)l[i].first * u), l[i].second * em[(size_t)ix[i]]}); q.p.push_back(r);
        std::vector<std::pair<u32, E4>> s; for (size_t i = 0; i < x.size(); i++) s.push_back({x[i].first, x[i].second * em[(size_t)jx[i]]}); if (!s.empty()) singles(q, s); q.v = v.a - aff(k); S.claim(q); };
    ulin(c1, l1, i1, {}, {}, fu_[0], "U1"); ulin({}, l2, i2, x2, j2, fu_[1], "U2"); ulin(c3, l3, i3, {}, {}, fu_[2], "U3"); ulin(c6, l6, i6, x6, j6, fu_[5], "U6");
    { Claim q; q.name = "U8"; E4 k = E0; for (int b = 0; b < B; b++) { std::vector<E4> w((size_t)LH); for (int x = 0; x < LH; x++) { const E4 e = eh[(size_t)(b * LH + x)], a = hw3[(size_t)b][(size_t)x], d = hw4[(size_t)b][(size_t)x]; k += e * (a + d); w[(size_t)x] = two * e * (d - a); } rows(q, b, PP, w, sig); } q.v = fu_[6].a - aff(k); S.claim(q); }
    om = S.chal(); Claim q1 = inst(S_SUM, -1, "sum of squares", Aff()), q2 = inst(S_SXA, -1, "largest x (a)", Aff()), q3 = inst(S_SXB, -1, "largest x (b)", Aff()), q4 = inst(S_SOUT, 0, "largest o", Aff()), q5 = inst(S_SOUT, 1, "largest pq", Aff());
    for (int k = 0; k < 2; k++) { Claim r = inst(S_SREM, k, "", Aff()); for (auto &v : r.p[0].bl) v.second *= om; (k ? q5 : q4).p.push_back(r.p[0]); }
    std::vector<M1> fx; for (Claim *q : {&q1, &q2, &q3, &q4, &q5}) { fx.push_back(S.send(truth(*q))); q->v = fx.back().a; S.claim(*q); }
    S.tm["stage1"] += tnow() - tk1.t; tk1.t = tnow();

    // ---------------- stage 2: everything that is a sum over cells
    Tick tk2(S, "stage2"); std::vector<E4> be(1, E1); { E4 b0 = S.chal(); for (int i = 0; i < 8; i++) be.push_back(be.back() * b0); }
    const int NG = 9; const int cnt[NG] = {im.n, L * fu, L * p.au, L * du, L * pu, 2 * L * du, M * du, L * du, L * fu}; int ng[NG]; n2 = 0; for (int i = 0; i < NG; i++) { ng[i] = lb + clog2((u64)cnt[i]) + ub; n2 = std::max(n2, ng[i]); }
    Aff cl2 = mt.a + be[1] * fu_[3].a + be[2] * fu_[4].a; for (int i = 0; i < 5; i++) cl2 = cl2 + be[(size_t)i + 3] * fx[(size_t)i].a;
    std::vector<UGroup> UG; G.clear(); EA HD; const EA *Cez = &EZ; Buf<u32> ow; auto at = [&](int, int b, int unit) { return ((size_t)unit << lb) + (size_t)b; };      // units of all columns interleaved
    if (P) {
        { Tick t3(S, "pass"); pass(ez.data(), VT); if (CH.at(CH_TILE)) VT.set((size_t)CH.a, VT.at((size_t)CH.a) + E1); }
        static const int na[NG] = {2, 2, 3, 3, 2, 2, 6, 4, 4}, dg[NG] = {3, 3, 4, 4, 3, 3, 4, 4, 4}; UG.resize((size_t)NG); for (int i = 0; i < NG; i++) UG[(size_t)i].init(ng[i] - ub, dg[i], (size_t)cnt[i] << lb, na[i]);
        UG[4].coef = be[1]; UG[5].coef = be[2]; UG[7].coef = be[6]; UG[8].coef = be[7]; auto term = [&](int g, const EA *C, std::vector<int> f) { UTerm t; if (g != 0 && g != 2 && g != 3) t.W.assign(UG[(size_t)g].N, E0); t.C = C; t.S = std::move(f); UG[(size_t)g].t.push_back(std::move(t)); };
        { std::vector<E4> had(1, E1); for (int i = 0; i < ub; i++) { std::vector<E4> q(had.size() * 2); const E4 f = E1 - z[(size_t)(nu + i)] - z[(size_t)(nu + i)]; for (size_t j = 0; j < had.size(); j++) { q[2 * j] = had[j]; q[2 * j + 1] = had[j] * f; } had.swap(q); } HD = to_ea(had); }
        term(0, nullptr, {0, 1}); term(1, &HD, {0, 1}); term(2, nullptr, {0, 1, 2}); term(3, nullptr, {0, 1, 2}); term(4, Cez, {0}); term(4, Cez, {0, 1}); term(5, Cez, {0}); term(5, Cez, {0, 1}); term(6, nullptr, {0, 0}); term(6, nullptr, {2, 3, 1}); term(6, nullptr, {4, 5, 1}); for (int g : {7, 8}) { term(g, nullptr, {0, 1, 2}); term(g, nullptr, {0, 1, 3}); }
        // own rows: folded weights, their one-hot input, attention weights, residual steps, unit vectors spread over cells
        const size_t LA = (size_t)L * (size_t)p.au, LD = (size_t)L * (size_t)du, LF_ = (size_t)L * (size_t)fu, per = (size_t)im.n * 4 + 1 + LA * 8 + LD * 8 + 2 * LD + 4 * (size_t)M * (size_t)du + 2 * LD + 2 * LF_; ow.init(per * u * (size_t)B, false);
        const u32 *PW = A + (size_t)(y.aMV + y.m[M_PW]) * u, *PA = A + (size_t)(y.aMV + y.m[M_PWA]) * u; const EA E6 = to_ea(ez6), SG = to_ea(sig);
        for (int b = 0; b < B; b++) {
            const StCol &sc = st.c[(size_t)b]; const int nrow = st.r[(size_t)sc.rq].n; const u32 *Dq = D[(size_t)sc.rq]; u32 *o0 = ow.p + per * u * (size_t)b, *o1 = o0 + (size_t)im.n * 4 * u, *o2 = o1 + u, *o3 = o2 + LA * 8 * u, *o4 = o3 + LD * 8 * u, *o5 = o4 + 2 * LD * u, *o6 = o5 + 4 * (size_t)M * (size_t)du * u, *o7 = o6 + 2 * LD * u; auto er = [&](int g, int k, int x) -> URow & { return UG[(size_t)g].f[(size_t)k][at(g, b, x)]; }; auto wt = [&](int g, int m, int x) -> E4 & { return UG[(size_t)g].t[(size_t)m].W[at(g, b, x)]; };
            // matrix products: v = row-weighted tiles, IN = the vectors that enter
            struct J_ { int in, tile; const E4 *w; int nr, step; }; std::vector<J_> js;
            for (int l = 0; l < L; l++) { for (int c_ = 0; c_ < du; c_++) { js.push_back({im.at(W_ATT, l, c_), tl.at(W_ATT, l, 0, c_), &wATT[(size_t)b][(size_t)(l * nk_())], nk_(), du}); js.push_back({im.at(W_MLP, l, c_), tl.at(W_MLP, l, 0, c_), &wMLP[(size_t)b][(size_t)(l * 2 * fu)], 2 * fu, du}); js.push_back({im.at(W_O, l, c_), tl.at(W_O, l, 0, c_), &wO[(size_t)b][(size_t)(l * du)], du, du}); } for (int c_ = 0; c_ < fu; c_++) js.push_back({im.at(W_D, l, c_), tl.at(W_D, l, 0, c_), &wD[(size_t)b][(size_t)(l * du)], du, 1}); }
            for (int c_ = 0; c_ < du; c_++) js.push_back({im.at(W_LM, 0, c_), tl.at(W_LM, 0, 0, c_), wLM[(size_t)b].data(), p.Vu, du}); for (int c_ = 0; c_ < p.Vu; c_++) js.push_back({im.at(W_ET, 0, c_), tl.at(W_ET, 0, 0, c_), wET[(size_t)b].data(), du, 1});
#pragma omp parallel for schedule(dynamic, 8)
            for (size_t k = 0; k < js.size(); k++) { const J_ &q = js[k]; u32 *o = o0 + (size_t)q.in * 4 * u; VE s[32]; for (size_t i0 = 0; i0 < u; i0 += 512) { const size_t e = std::min<size_t>(512, u - i0); for (auto &x : s) x = vz(); for (int r = 0; r < q.nr; r++) { const VE w = eset(q.w[r]); const size_t v = (size_t)(q.tile + r * q.step) * u + i0; for (size_t i = 0; i < e; i += 16) s[i / 16] = s[i / 16] + w * eld(VT.c, v + i); } for (size_t i = 0; i < e; i += 16) for (size_t c_ = 0; c_ < 4; c_++) vst(o + c_ * u + i0 + i, s[i / 16].c[c_]); } er(0, 0, q.in) = {o, true}; }
            for (int l = 0; l < L; l++) { for (int c_ = 0; c_ < du; c_++) { er(0, 1, im.at(W_ATT, l, c_)).p = cell(b, HH, 2 * l * du + c_); er(0, 1, im.at(W_MLP, l, c_)).p = cell(b, HH, (2 * l + 1) * du + c_); er(0, 1, im.at(W_O, l, c_)).p = cell(b, OO, l * du + c_); } for (int c_ = 0; c_ < fu; c_++) er(0, 1, im.at(W_D, l, c_)).p = cell(b, PQ, l * fu + c_); }
            for (int c_ = 0; c_ < du; c_++) er(0, 1, im.at(W_LM, 0, c_)).p = cell(b, HH, 2 * L * du + c_); memset(o1, 0, u * 4); o1[(size_t)sc.tok & (u - 1)] = R1; er(0, 1, im.at(W_ET, 0, sc.tok >> ub)).p = o1;
            auto hot = [&](u32 *o, const u32 *e1, int hs, int x) { for (size_t i = 0; i < u; i += 32) { const size_t q = ((size_t)x * u + i) >> 5; const V v = VSET(fsub(e1[q], e1[(size_t)hs + q])); vst(o + i, v); vst(o + i + 16, v); } }; auto low = [&](u32 *o, const u32 *e2) { for (size_t i = 0; i < u; i += 32) memcpy(o + i, e2, 128); };
#pragma omp parallel for schedule(static)
            for (int x = 0; x < L * fu; x++) { const int l = x / fu, hs = p.e1p / 2; const E4 e = em[(size_t)(b * M + 2 * l + 1)]; wt(1, 0, x) = kap * W(b, LG1, x); er(1, 0, x).p = cell(b, SIL, x); er(1, 1, x).p = cell(b, Py, l * pu + du + kvu + fu + x % fu); wt(8, 0, x) = e; wt(8, 1, x) = om * e; u32 *o = o7 + (size_t)x * 2 * u; hot(o, cell(b, E1P) + l * p.e1p, hs, x % fu); low(o + u, cell(b, E2P) + l * 32); er(8, 0, x).p = o; er(8, 1, x).p = o + u; er(8, 2, x).p = cell(b, PQ, x); er(8, 3, x).p = cell(b, PRM, x); }
            // attention: scores and mix. The committed key and value rows folded over positions and over dimensions
            const int kvs = L * p.KV; std::vector<EA> Kh((size_t)kvs), Vh((size_t)kvs);
#pragma omp parallel for schedule(static)
            for (int x = 0; x < kvs; x++) { const int l = x / p.KV, g = x % p.KV; Kh[(size_t)x].init(64); Vh[(size_t)x].init((size_t)T); Kh[(size_t)x].zero(); Vh[(size_t)x].zero(); VE k_[4] = {vz(), vz(), vz(), vz()}; for (int s = 0; s < nrow; s++) { const u32 *d0 = Dq + (size_t)(s * L + l) * (size_t)(2 * kvn) + g * 64; const VE w = eset(sig[(size_t)s]); for (size_t i = 0; i < 4; i++) k_[i] = k_[i] + vemb(w, vld(d0 + 16 * i)); Vh[(size_t)x].set((size_t)s, dotb(E6, d0 + kvn, 64)); } for (size_t i = 0; i < 4; i++) est(Kh[(size_t)x].c, 16 * i, k_[i]); }
#pragma omp parallel for schedule(static)
            for (int x = 0; x < LH; x++) { const int l = x / H, g = x % H / p.hh; const E4 w = neg(hw1[(size_t)b][(size_t)x]), v = OmO[(size_t)b][(size_t)x]; const EA &kh = Kh[(size_t)(l * p.KV + g)], &vh = Vh[(size_t)(l * p.KV + g)];
                { const size_t c0 = (size_t)x * 64, U = c0 / u, j = c0 % u; u32 *a = o3 + U * 8 * u; for (size_t k = 0; k < 4; k++) for (size_t i = 0; i < 64; i++) { a[k * u + j + i] = w.c[k]; a[(4 + k) * u + j + i] = kh.c[k][i]; } }
                for (int s = 0; s < T; s++) { const size_t c0 = (size_t)x * (size_t)T + (size_t)s, U = c0 / u, j = c0 % u; u32 *a = o2 + U * 8 * u; for (size_t k = 0; k < 4; k++) { a[k * u + j] = s <= sc.t ? v.c[k] : 0; a[(4 + k) * u + j] = vh.c[k][s]; } } }
            for (int x = 0; x < (int)LA; x++) { er(2, 0, x) = {o2 + (size_t)x * 8 * u, true}; er(2, 1, x).p = cell(b, PP, x); er(2, 2, x) = {o2 + ((size_t)x * 8 + 4) * u, true}; } for (int x = 0; x < L * du; x++) { er(3, 0, x) = {o3 + (size_t)x * 8 * u, true}; er(3, 1, x).p = cell(b, RQ, x); er(3, 2, x) = {o3 + ((size_t)x * 8 + 4) * u, true}; }
            for (int x = 0; x < L * pu; x++) { const E4 e = em[(size_t)(b * M + mP(x))]; wt(4, 0, x) = e * wa[(size_t)(b * L * pu + x)]; wt(4, 1, x) = neg(e * wb[(size_t)(b * L * pu + x)]); er(4, 0, x).p = PW + (size_t)x * u; er(4, 1, x).p = cell(b, PY, x); }
#pragma omp parallel for schedule(static)
            for (int x = 0; x < 2 * L * du; x++) { const int m_ = x / du; const E4 e = em[(size_t)(b * M + m_)] * W(b, LX1, x); wt(5, 0, x) = e * gh; wt(5, 1, x) = neg(e); er(5, 0, x).p = PA + (size_t)x * u; const u32 *xn = cell(b, XS, x + du), *xo = cell(b, XS, x); u32 k = F2(-p.a[(size_t)m_]); if (p.a[(size_t)m_] > 0) { int q = 0; while (y.apos[(size_t)q] != m_) q++; xo = cell(b, XSP, q * du + x % du); k = R1; } u32 *o = o4 + (size_t)x * u; for (size_t i = 0; i < u; i += 16) vst(o + i, vsub(vld(xn + i), vmul(VSET(k), vld(xo + i)))); er(5, 1, x).p = o; }
#pragma omp parallel for schedule(static)
            for (int x = 0; x < M * du; x++) { const int m_ = x / du; const E4 e = em[(size_t)(b * M + m_)]; for (int k = 0; k < 3; k++) wt(6, k, x) = be[(size_t)k + 3] * e; er(6, 0, x).p = cell(b, XT, x); er(6, 1, x).p = cell(b, XS, x); u32 *o = o5 + (size_t)x * 4 * u; for (int k = 0; k < 2; k++) { hot(o + (size_t)(2 * k) * u, cell(b, k ? E1B : E1A) + m_ * p.e1, p.d / 32, x % du); low(o + (size_t)(2 * k + 1) * u, cell(b, k ? E2B : E2A) + m_ * 32); er(6, 2 + 2 * k, x).p = o + (size_t)(2 * k) * u; er(6, 3 + 2 * k, x).p = o + (size_t)(2 * k + 1) * u; } }
            for (int x = 0; x < L * du; x++) { const int l = x / du; const E4 e = em[(size_t)(b * M + 2 * l)]; wt(7, 0, x) = e; wt(7, 1, x) = om * e; u32 *o = o6 + (size_t)x * 2 * u; hot(o, cell(b, E1O) + l * p.e1, p.d / 32, x % du); low(o + u, cell(b, E2O) + l * 32); er(7, 0, x).p = o; er(7, 1, x).p = o + u; er(7, 2, x).p = cell(b, OO, x); er(7, 3, x).p = cell(b, ORM, x); }
        }
        E4 tot = E0; for (UGroup &g : UG) { E4 s = E0;
#pragma omp parallel
            { E4 q = E0;
#pragma omp for schedule(dynamic, 8) nowait
              for (size_t U = 0; U < g.N; U++) for (auto &t : g.t) { bool no = false; for (int k : t.S) no |= !g.f[(size_t)k][U].p; if (no) continue; VE a = vz(); for (size_t j = 0; j < u; j += 16) { VE v = uld(g.f[(size_t)t.S[0]][U], j, u); for (size_t k = 1; k < t.S.size(); k++) v = v * uld(g.f[(size_t)t.S[k]][U], j, u); a = a + (t.C ? v * eld(t.C->c, j) : v); } q += t.W.empty() ? esum(a) : t.W[U] * esum(a); }
#pragma omp critical
              s += q; }
            g.claim = s; tot += g.coef * s; }
        E4 want = t2 + be[1] * fu_[3].truth + be[2] * fu_[4].truth; for (int i = 0; i < 5; i++) want += be[(size_t)i + 3] * fx[(size_t)i].truth;
        OWN(tot == want, "stage 2: the prover's own claims do not add up");
    }
    c = batched_units(S, UG, G, n2, ub, 4, cl2, s2); static const int nT[NG] = {1, 1, 1, 1, 2, 2, 3, 2, 2};                      // weights in front of the arrays
    // values of every array at the point of stage 2, and what they must add up to
    auto fv = [&](int g, int k) { return S.send(P ? G[(size_t)g].f[(size_t)(nT[g] + k)].at(0) : E0); };
    std::vector<std::vector<E4>> s2p; for (int g = 0; g < NG; g++) { const E4 *q = s2.data() + (n2 - ng[g]); const int k = ng[g] - ub - lb; std::vector<E4> v(q + k, q + k + lb); v.insert(v.end(), q, q + k); v.insert(v.end(), q + k + lb, q + ng[g]); s2p.push_back(v); } auto pt2 = [&](int g) { return s2p[(size_t)g].data(); };      // column number, unit, cell
    const std::vector<E4> esT = eq_table(pt2(2) + (ng[2] - lT), lT);
    const std::vector<E4> es = eq_table(s2.data() + (n2 - ub), ub), es6 = eq_table(s2.data() + (n2 - 6), 6); const Inner ies = mk(es); E4 ezs = E1, hz = E1; for (int i = 0; i < ub; i++) { const E4 &a = z[(size_t)(nu + i)], &e = s2[(size_t)(n2 - ub + i)], ae = a * e; ezs *= eq1(a, e); hz *= E1 - ae - ae; }
    std::vector<std::vector<E4>> eU; for (int g = 0; g < NG; g++) eU.push_back(eq_table(pt2(g), ng[g] - ub)); auto eu = [&](int g, int b, int x) -> const E4 & { return eU[(size_t)g][((size_t)b << (ng[g] - ub - lb)) + (size_t)x]; };
    auto scl = [&](int g) { return ef(fpow(i2_, (u64)(n2 - ng[g]))); };
    const std::vector<E4> eb2 = eq_table(pt2(2), lb), eb3 = eq_table(pt2(3), lb), lh2 = eq_table(pt2(2) + lb, ng[2] - lb - lT), lh3 = eq_table(pt2(3) + lb, ng[3] - lb - 6);
    E4 w1 = E0, w2 = E0, w3 = E0, a4 = E0, b4 = E0, b5 = E0, w6 = E0, w7 = E0, w8 = E0;
    for (int b = 0; b < B; b++) {
        E4 o = E0, a = E0; for (int x = 0; x < LH; x++) { o += OmO[(size_t)b][(size_t)x] * lh2[(size_t)x]; a += hw1[(size_t)b][(size_t)x] * lh3[(size_t)x]; } w2 += eb2[(size_t)b] * o * sum(esT, 0, (size_t)st.c[(size_t)b].t + 1); w3 -= eb3[(size_t)b] * a;
        for (int x = 0; x < L * fu; x++) { w1 += W(b, LG1, x) * eu(1, b, x); w8 += em[(size_t)(b * M + 2 * (x / fu) + 1)] * eu(8, b, x); }
        for (int x = 0; x < L * pu; x++) { const E4 e = eu(4, b, x) * em[(size_t)(b * M + mP(x))]; a4 += e * wa[(size_t)(b * L * pu + x)]; b4 += e * wb[(size_t)(b * L * pu + x)]; }
        for (int x = 0; x < 2 * L * du; x++) b5 += eu(5, b, x) * em[(size_t)(b * M + x / du)] * W(b, LX1, x);
        for (int x = 0; x < M * du; x++) w6 += eu(6, b, x) * em[(size_t)(b * M + x / du)];
        for (int x = 0; x < L * du; x++) w7 += eu(7, b, x) * em[(size_t)(b * M + 2 * (x / du))];
    }
    w1 *= kap * hz; a4 *= ezs; b4 *= ezs; b5 *= ezs;
    const M1 vW = fv(0, 0), vI = fv(0, 1), vS_ = fv(1, 0), vU = fv(1, 1), vP = fv(2, 1), vV = fv(2, 2), vR = fv(3, 1), vK = fv(3, 2), vPW = fv(4, 0), vY = fv(4, 1), vPA = fv(5, 0), vB = fv(5, 1), vXT = fv(6, 0), vXS = fv(6, 1);
    M1 ea[4][2]; for (int k = 0; k < 4; k++) for (int i = 0; i < 2; i++) ea[k][i] = k < 2 ? fv(6, 2 + 2 * k + i) : fv(5 + k, i);                   // unit vectors of the four selections
    const M1 vO = fv(7, 2), vOr = fv(7, 3), vQ = fv(8, 2), vQr = fv(8, 3); M1 et[4]; for (int k = 0; k < 4; k++) { et[k] = S.send(ea[k][0].truth * ea[k][1].truth); S.zero(S.mul(ea[k][0], ea[k][1]) - et[k].a); }
    const Aff p0 = S.mul(vW, vI), p1_ = S.mul(vS_, vU), p2_ = S.mul(vP, vV), p3_ = S.mul(vR, vK), p4_ = S.mul(vPW, vY), p5_ = S.mul(vPA, vB), p6 = S.mul(vXT, vXT), p7 = S.mul(et[0], vXS), p8 = S.mul(et[1], vXS), p9 = S.mul(et[2], vO), p10 = S.mul(et[2], vOr), p11 = S.mul(et[3], vQ), p12 = S.mul(et[3], vQr);
    Aff r2 = scl(0) * p0 + scl(1) * w1 * p1_ + scl(2) * w2 * p2_ + scl(3) * w3 * p3_ + scl(4) * be[1] * (a4 * vPW.a - b4 * p4_) + scl(5) * be[2] * (gh * b5 * vPA.a - b5 * p5_)
        + scl(6) * w6 * (be[3] * p6 + be[4] * p7 + be[5] * p8) + scl(7) * be[6] * w7 * (p9 + om * p10) + scl(8) * be[7] * w8 * (p11 + om * p12);
    S.zero(c - r2);
    // ---------------- the values as claims about cells
    auto uc = [&](const char *nm, const Aff &v, const Inner &in) { Claim q; q.name = nm; q.v = v; q.p.push_back({0, ub, in, {}}); return q; };
    auto fam = [&](int g, int fm, int cnt_, const char *nm, const M1 &v, auto &&unit) { Claim q = uc(nm, v.a, ies); for (int b = 0; b < B; b++) for (int x = 0; x < cnt_; x++) q.p[0].bl.push_back({(u32)(aU(b, fm, unit(x)) * u), eu(g, b, x)}); S.claim(q); };
    auto id = [](int x) { return x; };
    std::vector<E4> ct((size_t)tl.N, E0);
    {
      for (int b = 0; b < B; b++) { auto f = [&](int in, int t0, const std::vector<E4> &w, size_t o, int nr, int step) { const E4 e = eu(0, b, in); for (int r = 0; r < nr; r++) ct[(size_t)(t0 + r * step)] += e * w[o + (size_t)r]; }; const size_t B_ = (size_t)b;
          for (int l = 0; l < L; l++) { for (int k = 0; k < du; k++) { f(im.at(W_ATT, l, k), tl.at(W_ATT, l, 0, k), wATT[B_], (size_t)(l * nk_()), nk_(), du); f(im.at(W_MLP, l, k), tl.at(W_MLP, l, 0, k), wMLP[B_], (size_t)(l * 2 * fu), 2 * fu, du); f(im.at(W_O, l, k), tl.at(W_O, l, 0, k), wO[B_], (size_t)(l * du), du, du); } for (int k = 0; k < fu; k++) f(im.at(W_D, l, k), tl.at(W_D, l, 0, k), wD[B_], (size_t)(l * du), du, 1); }
          for (int k = 0; k < du; k++) f(im.at(W_LM, 0, k), tl.at(W_LM, 0, 0, k), wLM[B_], 0, p.Vu, du); for (int k = 0; k < p.Vu; k++) f(im.at(W_ET, 0, k), tl.at(W_ET, 0, 0, k), wET[B_], 0, du, 1); }
    }
    { E4 k = E0; Claim q = uc("matrix inputs", Aff(), ies); auto &bl = q.p[0].bl; for (int b = 0; b < B; b++) { auto f = [&](int in, int fm, int x) { bl.push_back({(u32)(aU(b, fm, x) * u), eu(0, b, in)}); };
        for (int l = 0; l < L; l++) { for (int j = 0; j < du; j++) { f(im.at(W_ATT, l, j), HH, 2 * l * du + j); f(im.at(W_MLP, l, j), HH, (2 * l + 1) * du + j); f(im.at(W_O, l, j), OO, l * du + j); } for (int j = 0; j < fu; j++) f(im.at(W_D, l, j), PQ, l * fu + j); } for (int j = 0; j < du; j++) f(im.at(W_LM, 0, j), HH, 2 * L * du + j);
        const int tk = st.c[(size_t)b].tok; k += eu(0, b, im.at(W_ET, 0, tk >> ub)) * es[(size_t)(tk & (U_ - 1))]; } q.v = vI.a - aff(k); S.claim(q); }
    fam(1, SIL, L * fu, "silu", vS_, id); fam(1, Py, L * fu, "up", vU, [&](int x) { return x / fu * pu + du + kvu + fu + x % fu; }); fam(2, PP, L * p.au, "p", vP, id); fam(3, RQ, L * du, "rotated q", vR, id);
    for (int kv = 0; kv < 2; kv++) {                                      // keys and values of the whole prefix, straight from the request commitments
        const int g = kv ? 2 : 3, tail = kv ? lT : 6, lb_ = ng[g] - lb - tail - p.lH; const std::vector<E4> el = eq_table(pt2(g) + lb, lb_), eg = eq_table(pt2(g) + lb + lb_, lKV); Claim q; q.name = kv ? "values of the prefix" : "keys of the prefix"; q.v = (kv ? vV : vK).a;
        for (int r = 0; r < kvu; r++) { std::vector<E4> in(u, E0); for (size_t i = 0; i < u; i++) { const int x = r * U_ + (int)i; if ((x >= kvn) == (kv == 1)) in[i] = eg[(size_t)(x % kvn / 64)] * (kv ? ez6 : es6)[(size_t)(x & 63)]; } const Inner ii = mk(in);
            for (int b = 0; b < B; b++) { const StCol &sc = st.c[(size_t)b]; Piece o{2 + sc.rq, ub, ii, {}}; for (int s = 0; s < st.r[(size_t)sc.rq].n; s++) { const E4 a = (kv ? eb2 : eb3)[(size_t)b] * (kv ? esT : sig)[(size_t)s]; for (int l = 0; l < L; l++) o.bl.push_back({(u32)((s * L + l) * kvu + r) << ub, a * el[(size_t)l]}); } q.p.push_back(o); } }
        S.claim(q);
    }
    { Claim q = uc("PW", vPW.a, ies), r = uc("PWA", vPA.a, ies); for (int x = 0; x < L * pu; x++) { E4 k = E0; for (int b = 0; b < B; b++) k += eu(4, b, x); q.p[0].bl.push_back({(u32)((y.aMV + y.m[M_PW] + (u32)x) * u), k}); } for (int x = 0; x < 2 * L * du; x++) { E4 k = E0; for (int b = 0; b < B; b++) k += eu(5, b, x); r.p[0].bl.push_back({(u32)((y.aMV + y.m[M_PWA] + (u32)x) * u), k}); } S.claim(q); S.claim(r); }
    fam(4, PY, L * pu, "Y", vY, id);
    { Claim q = uc("residual step", vB.a, ies); for (int b = 0; b < B; b++) for (int x = 0; x < 2 * L * du; x++) { const int m_ = x / du, a = p.a[(size_t)m_]; const E4 e = eu(5, b, x); q.p[0].bl.push_back({(u32)(aU(b, XS, x + du) * u), e}); int k = 0; if (a > 0) { while (y.apos[(size_t)k] != m_) k++; q.p[0].bl.push_back({(u32)(aU(b, XSP, k * du + x % du) * u), neg(e)}); } else q.p[0].bl.push_back({(u32)(aU(b, XS, x) * u), neg(mulb(e, F2(-a)))}); } S.claim(q); }
    fam(6, XT, M * du, "xt", vXT, id); fam(6, XS, M * du, "x", vXS, id); fam(7, OO, L * du, "o", vO, id); fam(7, ORM, L * du, "o remainder", vOr, id); fam(8, PQ, L * fu, "pq", vQ, id); fam(8, PRM, L * fu, "pq remainder", vQr, id);
    // the four selections: unit vectors with a sign, their sums, their signs
    { const int k5 = ub - 5, nh = U_ / 32; const Inner ih = mk(eq_table(s2.data() + (n2 - ub), k5)), il = mk(eq_table(s2.data() + (n2 - 5), 5)), o1 = mk(std::vector<E4>((size_t)nh, E1)), o5 = mk(std::vector<E4>(32, E1));
      const int f1[4] = {E1A, E1B, E1O, E1P}, f2[4] = {E2A, E2B, E2O, E2P}, sg[4] = {S_SGA, S_SGB, S_SGO, S_SGO}, gr[4] = {6, 6, 7, 8};
      for (int k = 0; k < 4; k++) {
          const int cu_ = k == 3 ? fu : du, len = k == 3 ? p.e1p : p.e1, ni = k < 2 ? M : L; auto mi = [&](int i) { return k < 2 ? i : 2 * i + (k == 3); };
          Claim q1_, q2_, s1_, s2_, s3_; q1_.name = "unit vector, high"; q2_.name = "unit vector, low"; s1_.name = s2_.name = "unit vector sums to 1"; s3_.name = "sign"; q1_.v = ea[k][0].a; q2_.v = ea[k][1].a; E4 one = E0;
          Piece p1{0, k5, ih, {}}, p2{0, 5, il, {}}, p3{0, k5, o1, {}}, p4{0, 5, o5, {}}, p5{0, k5, o1, {}}; std::vector<std::pair<u32, E4>> sv;
          for (int b = 0; b < B; b++) for (int i = 0; i < ni; i++) { const u32 c1_ = (u32)(aU(b, f1[k], 0) * u) + (u32)(i * len), c2_ = (u32)(aU(b, f2[k], 0) * u) + (u32)(i * 32); const E4 e = em[(size_t)(b * M + mi(i))]; E4 s = E0; one += e;
              for (int j = 0; j < cu_; j++) { const E4 &v = eu(gr[k], b, i * cu_ + j); s += v; p1.bl.push_back({c1_ + (u32)(j * nh), v}); p1.bl.push_back({c1_ + (u32)(len / 2 + j * nh), neg(v)}); for (int h = 0; h < 2; h++) p3.bl.push_back({c1_ + (u32)(h * len / 2 + j * nh), e}); p5.bl.push_back({c1_ + (u32)(len / 2 + j * nh), neg(e)}); }
              p2.bl.push_back({c2_, s}); p4.bl.push_back({c2_, e}); sv.push_back({(u32)(aU(b, sg[k], 0) * u) + (u32)mi(i), e}); }
          q1_.p = {p1}; q2_.p = {p2}; s1_.p = {p3}; s2_.p = {p4}; s1_.v = s2_.v = aff(one); s3_.p = {p5}; singles(s3_, sv); for (Claim *r : {&q1_, &q2_, &s1_, &s2_, &s3_}) S.claim(*r);
      } }
    // public facts about cells: position 0 is the fixed first token; the served token has distance 0 to the largest logit
    { E4 ch = S.chal(), k = E1; Claim q = uc("first column", Aff(), ies); for (size_t r = 0; r < st.r.size(); r++) { Piece o{2 + (int)r, ub, ies, {}}; for (int x = 0; x < L * kvu; x++) { o.bl.push_back({(u32)(x * U_), k}); q.p[0].bl.push_back({(u32)((y.aMV + y.m[M_KV0] + (u32)x) * u), neg(k)}); k *= ch; } q.p.push_back(o); } S.claim(q);
      Claim r; r.name = "served token"; std::vector<std::pair<u32, E4>> l; for (int b = 0; b < B; b++) if (st.c[(size_t)b].out) for (int f : {DLO, DHI}) { l.push_back({(u32)(aU(b, f, 0) * u) + (u32)st.c[(size_t)b].next, k}); k *= ch; } if (!l.empty()) { singles(r, l); S.claim(r); }
// the tiles: matrix products and model vectors in one claim about sum_i ct[i] <es, tile i>; with jw > 0 a short sumcheck folds stacks of 2^jw tiles
      Claim mvq; mvq.name = "model vectors"; Piece a{0, ub, ies, {}}; std::vector<E4> cf; for (int i = 0; i < tl.nmv; i++) { cf.push_back(k); k *= ch; } for (u32 i = 0; i < y.UM; i++) a.bl.push_back({(u32)((y.aMV + i) * u), cf[i / (u32)U_] * ez[i % (u32)U_]}); mvq.p.push_back(a); const M1 mm = S.send(truth(mvq)); mvq.v = mm.a; S.claim(mvq);
      const E4 th = S.chal(), th2 = th * th; for (int i = 0; i < tl.nmv; i++) ct[(size_t)tl.at(W_MV, 0, i, 0)] += th * cf[(size_t)i]; Aff val = vW.a + th * mm.a + aff(th2 * Kt); const size_t Ls = (size_t)1 << p.jw, Hs = ((size_t)tl.N + Ls - 1) >> p.jw; auto pos = [&](int i) { return ((size_t)i & (Ls - 1)) * Hs + ((size_t)i >> p.jw); };
      struct Pr { Inner in; std::vector<E4> c, T; int lo, hi; }; std::vector<Pr> pr; { Pr a_{ies, std::vector<E4>(Ls * Hs, E0), {}, 0, tl.N}; for (int i = 0; i < tl.N; i++) a_.c[pos(i)] = ct[(size_t)i]; pr.push_back(std::move(a_)); }
      const E4 gp[5] = {E1, g1, g2, g3, g4}; for (int q = 0; q < tl.nq; q++) { std::vector<E4> w(u, E0); for (int f = 0; f < NTF; f++) for (u32 j = 0; j < y.t[f + 1] - y.t[f]; j++) { const size_t U = tl.ts[f] + j; if (U / u == (size_t)q) w[U % u] = WT[(size_t)B * y.UL + y.t[f] + j]; } Pr a_{mk(w), std::vector<E4>(Ls * Hs, E0), {}, tl.tb0, tl.N}; for (int j = 0; j < 5; j++) a_.c[pos(tl.at(W_TB, 0, j * tl.nq + q, 0))] = th2 * gp[j]; pr.push_back(std::move(a_)); }
      if (P && p.jw) for (Pr &a_ : pr) { a_.T.assign(Ls * Hs, E0); const EA in = to_ea(*a_.in);
#pragma omp parallel for schedule(static)
          for (int i = a_.lo; i < a_.hi; i++) a_.T[pos(i)] = dotee(in.c, 0, VT.c, (size_t)i * u, u); }
      for (int i = 0; i < p.jw; i++) { const size_t h = Hs << (p.jw - i - 1); E4 co[3] = {E0, E0, E0}; if (P) for (Pr &a_ : pr) for (size_t x = 0; x < h; x++) { const E4 c0 = a_.c[x], c1 = a_.c[x + h] - c0, t0 = a_.T[x], t1 = a_.T[x + h] - t0; co[0] += c0 * t0; co[1] += c0 * t1 + c1 * t0; co[2] += c1 * t1; } val = S.round(val, P ? co : nullptr, 2, tw); const E4 r = tw.back(); for (Pr &a_ : pr) for (size_t x = 0; x < h; x++) { a_.c[x] += r * (a_.c[x + h] - a_.c[x]); if (P) a_.T[x] += r * (a_.T[x + h] - a_.T[x]); } }
      Claim wq; wq.name = "weights"; wq.v = val; for (Pr &a_ : pr) { Piece o{1, ub, a_.in, {}}; for (size_t i = 0; i < Hs; i++) if (a_.c[i] != E0) o.bl.push_back({(u32)(i * u), a_.c[i]}); wq.p.push_back(o); } S.claim(wq); }
}
