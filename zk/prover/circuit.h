// The statement in numbers: dimensions, public parameters, where every witness cell and every lookup lives, the lookup
// tables, the model vectors and the tiling of the weight matrices. PROTOCOL.md section 3 describes the same thing in words.
#pragma once
#include "code.h"
#include "exptab.h"
#include <atomic>
#include <stdexcept>
#include <string>
extern "C" {
#include "ivl.h"
}
// Test hook: a prover that cheats in one place and ignores its own consistency checks. kind 0: honest. Never touches the verifier.
enum CheatKind { CH_NONE, CH_CELL, CH_MULT, CH_MODEL, CH_PRODUCT, CH_SEND, CH_CLEAR, CH_REQUEST, CH_TILE, CH_FOLDED, CH_NEXT, CH_TOKEN, CH_POSITION, CH_WORD, CH_VECTOR, CH_WORD2, CH_BLIND, CH_RXOLD, CH_SOFT, CH_XSP, CH_NORM9 };   // CH_RXOLD: residual remainders looked up in the general table, which allows shifts above RXS
// CH_SOFT, CH_XSP, CH_NORM9: the three coordinated alternative witnesses of the independent review (softmax numerators moved by 1/2,
// another remainder for a rescaled residual, a normalisation at shift kN - 1). REC: record mode, the column's own key and value rows and its
// argmax are written instead of checked, so that a request can be committed that agrees with a cheating witness.
static int REC = 0, REC_NEXT = -1, REC_CNT = 0;
struct Cheat { int kind = 0; i64 a = 0, b = 0, n = 0; bool at(int k) const { return kind == k; } }; static Cheat CH;

struct Pub {                                                             // public parameters; hashed into the verification key
    int ub, L, d, f, H, KV, V, T;                                         // u = 2^ub is one Hadamard block; T = context capacity, a power of two
    int kP, kN, xtmax, bos;                                               // limb splits, bound of the truncated residual, first token
    int lc, ln, padU;                                                     // main code: log2 of row length and domain, random units per row
    int maxD, mD, exD, qD;                                                // request matrix, fixed while serving: most rows, random rows (one per proof), log2 inverse rate, queries
    int qs, qw, qi, gs, gi, ga;                                           // queries: main code, weights, inner levels; bits of proof of work: before them, inner, before the lookup challenge
    int m1, kf, li, mf;                                                   // inner levels: log2 row length of the first, bits folded per later level, log2 inverse rate, log2 length sent in the clear
    int Tw;                                                               // context capacity of the lookup tables stored with the weights; T can be anything up to it
    int lnw, padw, jw, qr;                                                // weight code: log2 of the domain, random coefficients per row, log2 of the tiles stacked in one column, queries of its one-time check
    int padD, al;                                                         // random units per row of the request matrix; families start at multiples of this many units
    std::vector<int> a, srq, srk, sidx;                                   // static shifts: residual (2L), rotary q and k (L), softmax index (L)
    // derived
    int u, M, du, fu, kvu, pu, Vu, au, mu, SR, kp, nA, NC, KZ, lT, lH, hh, e1, e1p, lhu;
    // The integers of a key in the order in which it is stored and hashed, each with the range that this code can work with. A verifier gets them from the
    // provider: `ranges` and `relations` look at them before the first shift, division, product or allocation. The upper ends leave room above every model
    // measured or extrapolated here, and keep each number that `derive`, `Layout` and `Tiles` compute for one column within 31 bits. lnw above 24 is for sizes
    // only (key false in `derive`). mf >= 4: the prover encodes and folds 16 elements at a time, and with a shorter last vector it wrote past its arrays.
    struct Int { const char *name; int Pub::*at; int lo, hi; };
    static constexpr int NI = 36;
    static const Int *ints() {
        static const Int t[NI] = {{"ub", &Pub::ub, 6, 14}, {"L", &Pub::L, 1, 128}, {"d", &Pub::d, 64, 1 << 14}, {"f", &Pub::f, 64, 1 << 16}, {"H", &Pub::H, 1, 256}, {"KV", &Pub::KV, 1, 256}, {"V", &Pub::V, 1, 1 << 20}, {"T", &Pub::T, 2, 1 << 13},
            {"kP", &Pub::kP, 1, 14}, {"kN", &Pub::kN, 1, 14}, {"xtmax", &Pub::xtmax, 1, 507}, {"bos", &Pub::bos, 0, 1 << 20}, {"lc", &Pub::lc, 6, 24}, {"ln", &Pub::ln, 6, 24}, {"padU", &Pub::padU, 1, 1 << 18},
            {"maxD", &Pub::maxD, 1, 1 << 12}, {"mD", &Pub::mD, 1, 1 << 12}, {"exD", &Pub::exD, 0, 18}, {"qD", &Pub::qD, 1, 1 << 12}, {"qs", &Pub::qs, 1, 1 << 12}, {"qw", &Pub::qw, 1, 1 << 12}, {"qi", &Pub::qi, 1, 1 << 12},
            {"gs", &Pub::gs, 0, 64}, {"gi", &Pub::gi, 0, 64}, {"ga", &Pub::ga, 0, 64}, {"m1", &Pub::m1, 6, 24}, {"kf", &Pub::kf, 1, 10}, {"li", &Pub::li, 0, 18}, {"mf", &Pub::mf, 4, 16}, {"Tw", &Pub::Tw, 2, 1 << 13},
            {"lnw", &Pub::lnw, 6, 40}, {"padw", &Pub::padw, 0, 1 << 24}, {"jw", &Pub::jw, 0, 8}, {"qr", &Pub::qr, 1, 1 << 12}, {"padD", &Pub::padD, 1, 1 << 18}, {"al", &Pub::al, 1, 64}};
        return t;
    }
    static void refuse(const std::string &s) { throw std::runtime_error("unsupported key: " + s); }
    void ranges() const { for (int i = 0; i < NI; i++) { const Int &k = ints()[i]; if (this->*k.at < k.lo || this->*k.at > k.hi) refuse(k.name + (" = " + std::to_string(this->*k.at))); } }
    void relations(bool key) const {                                      // what the integers must have to do with each other, in 64 bits; sizes that need the layout: `key_sizes` in commit.h
        const i64 U = (i64)1 << ub; auto two = [](i64 x) { return x > 0 && !(x & (x - 1)); };
        if ((i64)a.size() != 2 * (i64)L || (i64)srq.size() != L || (i64)srk.size() != L || (i64)sidx.size() != L) refuse("static shifts");
        if ((i64)H * 64 != d || d % U || !two(d / U) || f % U || H % KV || (i64)KV * 128 % U) refuse("shape of the model");
        if (!two(T) || !two(Tw) || T > Tw || (i64)H * T % U) refuse("context");
        if (bos >= V) refuse("first token");
        if (m1 < ub || lc < m1 || lc - m1 > 10 || ln < lc || (key && lnw > 24) || m1 + li > 24) refuse("lengths of the codes");
        if (((i64)1 << (lc - ub)) - padU < 1 || (((i64)1 << (lc - ub)) - padU) % al || padw % U) refuse("row width");
        if (padU * U < (i64)qs + 16 /* Arg::NM */ || padD * U < (i64)mD * qD) refuse("too little padding for the queries");
    }
    void derive(bool key = true) {                                       // key false: a copy at the capacity of the stored tables, which no proof uses
        ranges(); relations(key);
        u = 1 << ub; M = 2 * L + 1; du = d / u; fu = f / u; kvu = 2 * KV * 64 / u; pu = du + kvu + 2 * fu; Vu = (V + u - 1) / u; lT = clog2((u64)T); lH = clog2((u64)H);
        au = H * T / u; mu = (M + u - 1) / u; SR = std::max(14, 13 + lT - 7); kp = 13 + lT - SR; NC = 22 - kP; KZ = 10; hh = H / KV; e1 = 2 * d / 32; e1p = 2 * (u / 32) << clog2((u64)fu); lhu = (L * H + u - 1) / u;
        nA = 0; for (int x : a) nA += x > 0;
        // ranges that keep every rounding step unique modulo p (PROTOCOL.md, section 7.3): residual shifts, rotary shifts, softmax index, truncated residual
        for (int x : a) if (x > 10 || x < -20) throw std::runtime_error("unsupported shape");
        for (int l = 0; l < (int)srq.size(); l++) if (srq[(size_t)l] < 0 || srq[(size_t)l] > 17 || srk[(size_t)l] < 0 || srk[(size_t)l] > 17 || sidx[(size_t)l] < 5 || sidx[(size_t)l] > 11) throw std::runtime_error("unsupported shape");
        // Two limbs of SR bits must leave every negative number of a check outside their range: that fails from SR = 16 on (T >= 1024), where the
        // interval of the reciprocal root and every smallest-shift witness accept anything. And the sum of d squares below 2^18 must stay below
        // p - 2^(2 SR), or two entries of T_Q accept the same sum (d = 4096 at T = 512, any d >= 8192). PROTOCOL.md, section 7.3.
        if (key && (SR > 15 || ((u64)d << 18) + ((u64)1 << (2 * SR)) > (u64)P)) throw std::runtime_error("unsupported shape");
    }
    void absorb(Tr &t) const {
        for (int v : {ub, L, d, f, H, KV, V, T, kP, kN, xtmax, bos, lc, ln, padU, maxD, mD, exD, qD, qs, qw, qi, gs, gi, ga, m1, kf, li, mf, Tw, lnw, padw, jw, qr, padD, al}) t.num((u32)v);
        for (auto *w : {&a, &srq, &srk, &sidx}) for (int v : *w) t.num((u32)v);
    }
};
// ---------------------------------------------------------------- witness families of one column, in units
enum AF { XS, XT, HH, HLO, PY, Py, PLO, SIL, RP, RQ, OO, ORM, PQ, PRM, XSP, JJ, FI, EX, PP, QH, QK, DLO, DHI, E1A, E2A, E1B, E2B, E1O, E2O, E1P, E2P, MX, TOT,
    S_SH, S_PWSH, S_S, S_PWS, S_EH, S_MANT, S_JX, S_SLO, S_SHI, S_SUM, S_SGA, S_SXA, S_THA, S_HIA, S_SGB, S_SXB, S_THB, S_HIB, S_DLH, S_DHH,
    S_SP, S_PWSP, S_ES, S_SGO, S_THO, S_SOUT, S_SREM, S_HIO, S_LU, XSH, NAF };   // XSH: high limb of the rescaled residual, so that |XSP| < 2^19
// ---------------------------------------------------------------- lookups of one column, in units
enum LF { LA1, LA2, LA3, LA4, LA5, LN1, LN2, LN3, LN4, LN5, LP1, LP2, LP3, LP4, LR1, LR2, LO1, LO2, LX1, LX2, LG1, LG2, LL1, LL2, LSEL, LA6,
    C1, C2, C3, C4, C5L, C5H, C6L, C6H, C7L, C7H, C8L, C8H, C9, C9B, C10L, C10H,
    LA7, LA8, LA9, LX3, LX4, C11, NLF };   // softmax numerators < 2^13; their sum per head within t of 4096 (two sides); rescaled residual limbs; normalisation shift > kN
enum TF { T_R, T_XT, T_C10, T_C12, T_S, T_X, T_Z, T_P, T_Q, T_M, T_RX, NTF };   // T_RX: remainders of residual steps, shifts up to RXS only (tag 12)
static const int RXS = 11;                                              // largest shift of a residual step: with xtmax <= 475 a residual step has one solution modulo p
enum MF { M_PW, M_PWA, M_SIL, M_KV0, M_EX, M_QLO, M_QHI, NMF };
static const u64 MOST = (u64)1 << 22;                                    // units of all columns of a proof
struct Layout {                                                          // families of cells, lookups and model vectors start at multiples of p.al units: with 8, a contract's sums over them share a few small tables
    u32 a[NAF + 1], l[NLF + 1], t[NTF + 1], m[NMF + 1], an[NAF], ln[NLF], mn[NMF]; u32 UA, UL, UT, UM, sel0, seln;                                                  // first units; sizes without the gaps
    int B; u32 aMult, aMV, aPad, aUnits, leafUnits; int DU, rowsA; u32 padUnits;
    std::vector<int> apos;                                               // instances with a rounding residual shift
    Layout(const Pub &p, int B_, int npad) : B(B_) {
        const u32 AL = (u32)p.al; auto up8 = [AL](u32 x) { return (x + AL - 1) / AL * AL; }; const u32 L = (u32)p.L, M = (u32)p.M, du = (u32)p.du, fu = (u32)p.fu, u = (u32)p.u; auto cu = [&](u64 n) { return (u32)((n + u - 1) / u); };
        u32 n[NAF]; n[XS] = n[XT] = n[HH] = n[HLO] = M * du; n[PY] = n[Py] = n[PLO] = L * (u32)p.pu; n[SIL] = n[PQ] = n[PRM] = L * fu; n[RP] = L * (du + (u32)p.kvu); n[RQ] = n[OO] = n[ORM] = L * du; n[XSP] = (u32)p.nA * du;
        n[JJ] = n[FI] = n[EX] = n[PP] = n[QH] = n[QK] = L * (u32)p.au; n[DLO] = n[DHI] = (u32)p.Vu; n[E1A] = n[E1B] = cu((u64)M * (u32)p.e1); n[E2A] = n[E2B] = cu((u64)M * 32); n[E1O] = cu((u64)L * (u32)p.e1); n[E2O] = n[E2P] = cu((u64)L * 32); n[E1P] = cu((u64)L * (u32)p.e1p);
        n[MX] = n[TOT] = (u32)p.lhu; for (int i = S_SH; i <= S_LU; i++) n[i] = (u32)p.mu; n[XSH] = (u32)p.nA * du;
        DU = (1 << (p.lc - p.ub)) - p.padU; if ((u32)DU % AL) throw std::runtime_error("row width"); a[0] = 0; for (int i = 0; i < NAF; i++) { an[i] = n[i]; a[i + 1] = a[i] + up8(n[i]); } UA = (a[NAF] + (u32)DU - 1) / (u32)DU * (u32)DU;             // every column starts a new matrix row
        sel0 = a[E1A]; seln = a[E2P + 1] - a[E1A];
        u32 k[NLF]; for (int i = LA1; i <= LA5; i++) k[i] = L * (u32)p.au; for (int i = LN1; i <= LN5; i++) k[i] = M * du; k[LP1] = k[LP2] = k[LP3] = L * (u32)p.pu; k[LP4] = L * fu; k[LR1] = k[LR2] = L * (du + (u32)p.kvu);
        k[LO1] = k[LO2] = L * du; k[LX1] = 2 * L * du; k[LX2] = (u32)p.nA * du; k[LG1] = k[LG2] = L * fu; k[LL1] = k[LL2] = (u32)p.Vu; k[LSEL] = seln; k[LA6] = (u32)p.lhu; for (int i = C1; i <= C10H; i++) k[i] = (u32)p.mu;
        k[LA7] = L * (u32)p.au; k[LA8] = k[LA9] = (u32)p.lhu; k[LX3] = k[LX4] = (u32)p.nA * du; k[C11] = (u32)p.mu;
        l[0] = 0; for (int i = 0; i < NLF; i++) { ln[i] = k[i]; const u32 e = l[i] + k[i], q = i + 1 < NLF && k[i + 1] >= 4 * AL ? 4 * AL : AL; l[i + 1] = (e + q - 1) / q * q; }            // large families of lookups start at multiples of 4 al: sums over two of them can share tables
        const u32 al = (u32)std::max(p.al, p.T / p.u); UL = (l[NLF] + al - 1) / al * al;                    // keeps every score family aligned to whole key ranges
        u32 e[NTF] = {cu((u64)2 << p.SR), cu(11 * 1024), cu((u64)p.NC * 4096), cu(8192), cu((u64)L * 1024), cu(65536), cu((u64)2 << p.KZ), cu((u64)1 << (2 * p.kp)), cu(4096), cu(129), cu((u64)2 << RXS)};
        t[0] = 0; for (int i = 0; i < NTF; i++) t[i + 1] = t[i] + e[i]; UT = t[NTF];
        u32 q[NMF] = {L * (u32)p.pu, 2 * L * du, cu((u64)L * 1024), L * (u32)p.kvu, cu(8192), cu(4096), cu(4096)};                                             // part of the weight commitment, so always in steps of 8
        m[0] = 0; for (int i = 0; i < NMF; i++) { mn[i] = q[i]; m[i + 1] = m[i] + (q[i] + 7) / 8 * 8; } UM = m[NMF];
        for (int i = 0; i < 2 * p.L; i++) if (p.a[(size_t)i] > 0) apos.push_back(i);
        // The columns of a proof have at most 2^22 units of cells together, and as many of lookups: with that, no key makes a verifier need much more than a
        // gigabyte or a few seconds. And every cell needs a 32-bit number.
        if ((u64)B * UA > MOST || (u64)B * UL > MOST) throw std::runtime_error("too many cells for one proof");
        padUnits = cu((u64)npad * 4); aMult = (u32)B * UA; aMV = aMult + up8(UT); aPad = aMV + UM; aUnits = aPad + padUnits; leafUnits = (u32)B * UL + UT;
        rowsA = (int)((aUnits + (u32)DU - 1) / (u32)DU);
        if (((u64)rowsA * (u32)DU * u) >> 32 || ((u64)leafUnits * u) >> 32) throw std::runtime_error("too many cells for one proof");
    }
};
// ---------------------------------------------------------------- weight tiles: u x u blocks; rows of a tile share the lookup point
enum MATS { W_ATT, W_MLP, W_O, W_D, W_LM, W_ET, W_MV, W_TB };                // .., model vectors, public lookup tables (cell number down, unit number across)
struct Tiles {
    int L, per, nlm, net, NI, nmv, tb0, nq, ntb, N; u32 ts[NTF + 1]; const Pub &p;            // NI: tiles of small integers; nq: tiles per table column, five columns; ts: first unit of every stored table
    Tiles(const Pub &q, const Layout &y) : L(q.L), p(q) { per = (q.du + q.kvu + 2 * q.fu + q.du) * q.du + q.du * q.fu; nlm = q.Vu * q.du; net = q.du * q.Vu; NI = L * per + nlm + net; nmv = (int)((y.UM + (u32)q.u - 1) / (u32)q.u); const int st = 1 << q.jw; tb0 = (NI + nmv + st - 1) / st * st; { Pub c = q; c.T = q.Tw; c.derive(false); const Layout z(c, 1, 4); for (int i = 0; i <= NTF; i++) ts[i] = z.t[i]; } nq = (int)((ts[NTF] + (u32)q.u - 1) / (u32)q.u); ntb = 5 * nq; N = tb0 + ntb;
        if ((i64)N * (nq + 1) > 1 << 24) throw std::runtime_error("too many tiles"); }     // the last step of the script holds nq + 1 numbers for every tile
    int at(int mat, int l, int ru, int cu) const {                       // tile number of block (ru, cu)
        const int du = p.du, fu = p.fu, r1 = du + p.kvu, r2 = r1 + 2 * fu;
        switch (mat) {
        case W_ATT: return l * per + ru * du + cu;
        case W_MLP: return l * per + (r1 + ru) * du + cu;
        case W_O: return l * per + (r2 + ru) * du + cu;
        case W_D: return l * per + (r2 + du) * du + cu * du + ru;             // column by column, so that du tiles in a row share everything but the row
        case W_LM: return L * per + ru * du + cu;
        case W_ET: return L * per + nlm + cu * du + ru;
        case W_MV: return NI + ru;
        default: return tb0 + ru;
        }
    }
};
// units of the matrix-product inputs: per layer h(2l), h(2l+1), o, pq, padded to a power of two; then the last h, then the one-hot token vector
struct InMap { int du, fu, L, per, n; InMap(const Pub &p) : du(p.du), fu(p.fu), L(p.L), per(1 << clog2((u64)(3 * p.du + p.fu))), n(p.L * per + p.du + p.Vu) {}
    int at(int mat, int l, int cu) const { switch (mat) { case W_ATT: return l * per + cu; case W_MLP: return l * per + du + cu; case W_O: return l * per + 2 * du + cu; case W_D: return l * per + 3 * du + cu; case W_LM: return L * per + cu; default: return L * per + du + cu; } } };

// ---------------------------------------------------------------- scalar rules shared by witness, tables and tests
INL i64 rsh(i64 v, int k) { return k > 0 ? (v + ((i64)1 << (k - 1))) >> k : v * ((i64)1 << -k); }
INL int yrange(int s) { return s <= 18 ? 2048 : s == 19 ? 2032 : s == 20 ? 1016 : 508; }       // 2 R 2^s < p: quotient and remainder are unique modulo p, whatever the weights are
INL i64 hf_(int k) { return k > 0 ? (i64)1 << (k - 1) : 0; }
INL i64 thrA(int s, int sg) { return s == 0 ? -((i64)1 << 20) : sg ? ((i64)1 << (s + 8)) + hf_(s - 1) + 1 : ((i64)1 << (s + 8)) - hf_(s - 1); }  // sg*v - thr >= 0 iff v does not fit in 10 bits at shift s-1
static inline u32 thrO(int s, int sg) { u32 h = fpow2(s - 1); return fadd(fint(thrA(s, sg)), sg ? fsub(0, h) : h); }

// tuple of table entry i; all tables of the proof system in one place (model-dependent columns come from the model vectors)
// interval of sums of squares S whose reciprocal root has mantissa 256 + mi and exponent -(jn + 2); intervals of one jn do not overlap
static inline void qbounds(int d, int jn, int mi, i64 &lo, i64 &hi) {
    const int aj = jn + 2, mt = 256 + std::min(mi, 256); const __int128 P4 = (__int128)d << (2 * (9 + aj)); hi = std::min((i64)d << (2 * aj), (i64)(P4 / ((i64)(2 * mt - 1) * (2 * mt - 1)))); lo = ((i64)d << (2 * (aj - 1))) + 1;
    if (mt < 512) lo = std::max(lo, (i64)(P4 / ((i64)(2 * mt + 1) * (2 * mt + 1))) + 1);
}
struct Tup { u32 k[4]; int tag; };
struct ModelVec { std::vector<u32> v; const u32 *f(const Layout &y, const Pub &p, int fam) const { return v.data() + (size_t)y.m[fam] * (size_t)p.u; } };
static Tup table_entry(const Pub &p, const Layout &y, const ModelVec &mv, int tf, u32 i) {
    Tup r = {{0, 0, 0, 0}, tf}; auto F = [](i64 v) { return fint(v); };
    switch (tf) {
    case T_R: if (i < 2) { r.k[0] = fpow2((int)i - 2); r.k[1] = fpow2((int)i - 1); } else { int s = 31 - __builtin_clz(i); if (i >> (p.SR + 1)) { i = 2; s = 1; } r.k[0] = F((i64)i - ((i64)1 << s)); r.k[1] = fpow2(s); } break;
    case T_XT: { u32 sh = i >> 10, v = i & 1023; if (sh > 10) { sh = 0; v = 512; } if (sh == 10 && std::abs((int)v - 512) > p.xtmax) v = 512; r.k[0] = F(v); r.k[1] = fpow2((int)sh); break; }
    case T_C10: { u32 c = i >> 12, w = i & 4095; if ((int)c >= p.NC) c = 0; const int s = p.kP + (int)c, R = yrange(s); int Y = (int)w - 2048; if (Y < -R || Y >= R) Y = (int)(w & 255); r.k[0] = F(Y); r.k[1] = F(std::min(511, std::max(-512, Y))); r.k[2] = fpow2((int)c); break; }
    case T_C12: { int R = (int)i - 4096; if (i > 8191) R = 0; r.k[0] = F(R); r.k[1] = F(std::min(2047, std::max(-2048, R))); break; }
    case T_S: { u32 l = i >> 10; if ((int)l >= p.L) { l = 0; i &= 1023; } r.k[0] = F((int)(i & 1023) - 512); r.k[1] = mv.f(y, p, M_SIL)[i]; r.k[2] = F(l); break; }
    case T_X: i &= 65535; if (i == 65535) { r.k[1] = R1; r.k[2] = F(4096); } else { r.k[0] = F(i); r.k[2] = i < 8192 ? F(EXPTAB[std::max<int>(0, 4095 - (int)((i + 1) >> 1))]) : 0; } break;                                  // (j, is the maximum, exp): public
    case T_Z: { if (i >> (p.KZ + 1)) i = 0; if (i < 16) { r.k[1] = R1; r.k[2] = fpow2((int)i); } else { int k = 31 - __builtin_clz(i); r.k[0] = F((i64)i - ((i64)1 << k) + 1); r.k[2] = fpow2(k); } break; }   // remainders 1..half, or 0 for the maximum
    case T_P: { i &= (1u << (2 * p.kp)) - 1; r.k[0] = F(_pext_u32(i, 0xaaaaaaaau)); r.k[1] = F(_pext_u32(i, 0x55555555u)); break; }      // digits interleaved: smaller tables are prefixes
    case T_Q: { i &= 4095; const int jn = (int)(i >> 9), mi = (int)(i & 511); r.k[0] = F(256 + std::min(mi, 256)); r.k[1] = F(jn); i64 lo, hi; qbounds(p.d, jn, mi, lo, hi); r.k[2] = F(lo); r.k[3] = F(hi); break; }
    case T_RX: { i &= (2u << RXS) - 1; if (i < 2) { r.k[0] = fpow2((int)i - 2); r.k[1] = fpow2((int)i - 1); } else { const int s = 31 - __builtin_clz(i); r.k[0] = F((i64)i - ((i64)1 << s)); r.k[1] = fpow2(s); } r.tag = 12; break; }
    default: { if (i > 128) i = 0; if (i < 88) { int s = (int)(i % 44) >> 1, g = i & 1; r.k[0] = F(s); r.k[1] = fpow2(s); r.k[2] = F(g); r.k[3] = i < 44 ? fint(thrA(s, g)) : thrO(s, g); r.tag = i < 44 ? 9 : 10; } else { int v = (int)i - 108; r.k[0] = F(v); r.k[1] = fpow2(v); r.tag = 11; } }
    }
    return r;
}
// the model vectors: numbers of the model that the circuit reads outside a matrix product
static ModelVec build_mv(const Model &m, const Pub &p, const Layout &y, const int16_t *K0, const int16_t *V0 /* [L][KV][hd] of BOS at position 0 */) {
    ModelVec mv; const size_t u = (size_t)p.u; mv.v.assign((size_t)y.UM * u, 0); auto at = [&](int f) { return mv.v.data() + (size_t)y.m[f] * u; };
    const int kv = p.KV * 64;
    for (int l = 0; l < p.L; l++) {
        const Layer &q = m.lay[l]; u32 *w = at(M_PW) + (size_t)l * (size_t)p.pu * u;
        for (int r = 0; r < p.d; r++) w[r] = fpow2(q.c_q[r]);
        for (int r = 0; r < kv; r++) { w[p.d + r] = fpow2(q.c_k[r]); w[p.d + kv + r] = fpow2(q.c_v[r]); }
        for (int r = 0; r < p.f; r++) { w[p.d + 2 * kv + r] = fpow2(q.c_g[r]); w[p.d + 2 * kv + p.f + r] = fpow2(q.c_u[r]); }
        u32 *b = at(M_PWA) + (size_t)(2 * l) * (size_t)p.d; for (int r = 0; r < p.d; r++) { b[r] = fpow2(q.c_o[r]); b[p.d + r] = fpow2(q.c_d[r]); }
        for (int i = 0; i < 1024; i++) at(M_SIL)[l * 1024 + i] = fint(q.silu[i]);
        for (int i = 0; i < kv; i++) { at(M_KV0)[l * 2 * kv + i] = fint(K0[l * kv + i]); at(M_KV0)[l * 2 * kv + kv + i] = fint(V0[l * kv + i]); }
    }
    for (int j = 0; j < 8192; j++) at(M_EX)[j] = fint(m.exp_tab[std::max(0, 4095 - ((j + 1) >> 1))]);
    for (int jn = 0; jn < 8; jn++) for (int mi = 0; mi < 512; mi++) { i64 lo, hi; qbounds(p.d, jn, mi, lo, hi); at(M_QLO)[jn * 512 + mi] = fint(lo); at(M_QHI)[jn * 512 + mi] = fint(hi); }   // kept in place, unused: the table is public
    return mv;
}
