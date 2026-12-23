// One script for prover and verifier. Every prover message is hidden by a one-time pad that sits in the witness commitment, so the
// script keeps each value as "public number plus linear form in the pads" and collects the checks as linear equations.
#pragma once
#include "witness.h"
#include <map>
#include <memory>
struct Aff { E4 v = E0; std::vector<std::pair<int, E4>> t; };              // v + sum of c * pad[i]
static Aff operator+(Aff a, const Aff &b) { a.v += b.v; a.t.insert(a.t.end(), b.t.begin(), b.t.end()); return a; }
static Aff operator*(const E4 &c, Aff a) { a.v *= c; for (auto &x : a.t) x.second *= c; return a; }
static Aff operator-(const Aff &a, const Aff &b) { return a + (neg(E1) * b); }
static Aff aff(const E4 &v) { Aff a; a.v = v; return a; }
struct M1 { Aff a; int id = -1; E4 truth = E0; };                          // a single message: public value minus its own pad

struct Piece { int src, k; std::shared_ptr<std::vector<E4>> in; std::vector<std::pair<u32, E4>> bl; };   // blocks of 2^k cells: weight = coefficient * in[i]
struct Power { int src; u32 x; size_t n; };                                // cells j < n with weight x^j: a codeword position
struct Claim { std::vector<Piece> p; Aff v; const char *name; std::vector<Power> q; };   // <weights, committed cells> = v

#define OWN(c, w) do { if (!(c) && !CH.kind) throw std::runtime_error(w); } while (0)
struct Reject : std::runtime_error { using std::runtime_error::runtime_error; };
#define CHECK(c, w) do { if (!(c)) throw Reject(w); } while (0)

struct Sess {
    bool prover, dry = false; Tr tr; Wr w; Rd rd{0, 0}; int npad = 0, NP = 0;   // NP: first index of the products of pads
    std::vector<E4> pad; std::vector<std::pair<int, int>> trip; std::vector<Aff> eqs; std::vector<Claim> cl; std::map<std::string, double> tm;
    std::vector<int> sent; bool logging = false; std::map<std::string, std::vector<u32>> log;                 // for tests: pads in the order of use; values a verifier sees, by kind
    void note(const char *n, const u32 *v, size_t k) { if (logging) for (size_t i = 0; i < k; i++) log[n].push_back(frM(v[i])); }
    explicit Sess(bool p) : prover(p) {}
    E4 chal() { if (dry) return ei(7 + npad); const E4 r = tr.chal(); note("challenges", r.c, 4); return r; }
    E4 clear(E4 v) { if (dry) return E0; if (prover && CH.at(CH_CLEAR) && CH.n++ == CH.a) v += E1; E4 r = v; if (prover) w.e4(v); else r = rd.e4(); note("clear values", r.c, 4); tr.e4(r); return r; }   // a value that is uniform by itself
    void vec(std::vector<E4> &v) {                                         // a vector in the clear, laid out like rows over the extension
        if (dry) return; const int n = (int)v.size(); if (prover) for (E4 &x : v) if (CH.at(CH_CLEAR) && CH.n++ == CH.a) x += E1;
        for (int b = 0; b < 4 * n; b++) { int j, e; wide_at(n, b, j, e); u32 &x = v[(size_t)j].c[e]; if (prover) { u8 o[4]; put32(o, frM(x)); w.raw(o, 4); } else x = rd.f(); tr.num(frM(x)); } for (const E4 &x : v) note("clear values", x.c, 4);
    }
    void root(u8 *h) { if (dry) return; if (prover) w.raw(h, 32); else memcpy(h, rd.take(32), 32); tr.bytes(h, 32); }
    void pow(int bits) { if (dry || !bits) return; if (prover) w.n8(tr.grind(bits)); else CHECK(tr.check(rd.n8(), bits), "proof of work"); }
    M1 send(E4 truth) {
        if (prover && CH.at(CH_SEND) && npad == CH.a) truth += E1; M1 m; m.id = npad++; sent.push_back(m.id); m.truth = truth;
        if (!dry) { E4 x; if (prover) { x = truth + pad[(size_t)m.id]; w.e4(x); } else x = rd.e4(); note("masked messages", x.c, 4); tr.e4(x); m.a.v = x; }
        m.a.t.push_back({m.id, neg(E1)}); return m;
    }
    Aff mul(const M1 &a, const M1 &b) {                                    // product of two messages: the product of their pads is committed too
        int k = NP + (int)trip.size(); trip.push_back({a.id, b.id}); Aff r; r.v = a.a.v * b.a.v; r.t = {{b.id, neg(a.a.v)}, {a.id, neg(b.a.v)}, {k, E1}}; return r;
    }
    void zero(const Aff &a) { eqs.push_back(a); }
    // sumcheck, verifier side of one round; m: coefficients 0, 2, .., deg of the round polynomial
    static Aff next(const Aff &c, const std::vector<M1> &m, const E4 &r) {
        Aff o = r * c + (E1 - r - r) * m[0].a; E4 q = r; for (size_t k = 1; k < m.size(); k++) { q *= r; o = o + (q - r) * m[k].a; } return o;
    }
    Aff round(const Aff &c, const E4 *coef, int deg, std::vector<E4> &pt) {  // coef: all deg + 1 true coefficients (prover) or null
        std::vector<M1> m; for (int k = 0; k <= deg; k++) if (k != 1) m.push_back(send(coef ? coef[k] : E0)); E4 r = chal(); pt.push_back(r); return next(c, m, r);
    }
    void claim(Claim c) { cl.push_back(std::move(c)); }
};
static double tnow() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }
struct Tick { Sess &s; const char *n; double t; Tick(Sess &s_, const char *n_) : s(s_), n(n_), t(tnow()) {} ~Tick() { s.tm[n] += tnow() - t; } };
