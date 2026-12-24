// Public parameters of a model, taken from its integer description.
#pragma once
#include "witness.h"
struct Params { int T, kP, kN, xtmax, bos, lc, ln, padU, maxD, mD, exD, qD, qs, qw, qi, gs, gi, ga, m1, kf, li, mf, Tw, lnw, padw, jw, qr, padD, al; };
static Pub make_pub(const Model &m, const Params &q) {
    Pub p; p.u = m.hb; p.ub = clog2((u64)m.hb); p.L = m.L; p.d = m.d; p.f = m.f; p.H = m.H; p.KV = m.KV; p.V = m.V; p.T = q.T; p.kP = q.kP; p.kN = q.kN; p.xtmax = q.xtmax; p.bos = q.bos;
    p.lc = q.lc; p.ln = q.ln; p.padU = q.padU; p.maxD = q.maxD; p.mD = q.mD; p.exD = q.exD; p.qD = q.qD; p.qs = q.qs; p.qw = q.qw; p.qi = q.qi; p.gs = q.gs; p.gi = q.gi; p.ga = q.ga; p.m1 = q.m1; p.kf = q.kf; p.li = q.li; p.mf = q.mf; p.lnw = q.lnw; p.padw = q.padw; p.Tw = q.Tw; p.jw = q.jw; p.qr = q.qr; p.padD = q.padD; p.al = q.al;
    for (int l = 0; l < m.L; l++) { p.a.push_back(m.lay[l].sh_a1); p.a.push_back(m.lay[l].sh_a2); p.srq.push_back(m.lay[l].sh_rq); p.srk.push_back(m.lay[l].sh_rk); p.sidx.push_back(m.lay[l].sh_idx); }
    const bool any = !p.al; if (any) p.al = 1; p.derive(); if (any) { const Layout y(p, 1, 4); p.al = 8; const Layout z(p, 1, 4); if (clog2(z.leafUnits) > clog2(y.leafUnits)) p.al = 1; } return p;      // 0: 8 unless the gaps cost the lookup tree another level
}
