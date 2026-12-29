// C interface: public parameters, weight and request commitments, prove, verify.
#include "setup.h"
#include "open.h"
#include "register.h"
#include "fastpass.h"
#include <chrono>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Plan { int NP = 0, npad = 0; };                                    // pads used by the script, then their products
struct Public {                                                          // all a verifier needs besides the statement
    Pub p; std::vector<int16_t> cs, sn; std::unique_ptr<TabCache> tp, tw; std::map<int, Plan> plan; std::map<int, std::vector<std::pair<int, int>>> trips; std::string msg; bool logging = false; std::map<std::string, std::vector<u32>> log;
    void init(const int16_t *c, const int16_t *s, bool key = true) { if (key) key_sizes(p); cs.assign(c, c + p.T * 64); sn.assign(s, s + p.T * 64); Layout y(p, 1, 4); tp = std::make_unique<TabCache>(p, y, nullptr); Pub q = p; q.T = p.Tw; q.derive(false); const Layout z(q, 1, 4); tw = std::make_unique<TabCache>(q, z, nullptr); }
    const Plan &get(int B) {                                              // dry run of the script: counts pads and products
        auto it = plan.find(B); if (it != plan.end()) return it->second;
        Layout y(p, B, 4); Stmt st; st.r.push_back({{0}, 1, 0}); for (int b = 0; b < B; b++) st.c.push_back({0, 0, 0, 0, 1}); Sess S(false); S.dry = true; Proto q(p, y, st, S, tp.get()); q.cos_ = cs.data(); q.sin_ = sn.data(); q.run(); Arg a(p, y, st, S, q); a.triples(); Plan r; r.NP = S.npad; r.npad = r.NP + (int)S.trip.size(); return plan[B] = r;
    }
};
struct Ctx : Public { const Model *m; ModelVec mv; std::unique_ptr<TabCache> tf; WeightCom wc; bool have = false; std::unique_ptr<Layout> y1; std::unique_ptr<WeightView> wv; std::unique_ptr<FastPass> fp; double sec = 0; std::map<std::string, double> tm; std::vector<u8> proof; std::vector<int> sent;
    void pass(const E4 *e, EA &o) const { if (fp) fp->run(e, o); else wv->pass_plain(e, o); } };
struct ReqIn { const int16_t *K, *V; const u8 *seed; int32_t n, Tmax, use; };        // use: which of the random rows of this commitment the proof consumes
struct ColIn { int32_t rq, t, tok, next, out; };
// a token number comes from outside, and the witness uses it as a row of the embedding or of the output matrix
static bool tokens_ok(const Pub &p, const int32_t *tok, int n) { for (int i = 0; i < n; i++) if (tok[i] < 0 || tok[i] >= p.V) return false; return true; }
// the commitment reads keys and values of n positions, of which there are Tmax; a proof can be about T of them at most
static void request_ok(const Pub &p, const ReqIn &r) { if (r.n < 1 || r.n > p.T || r.n > r.Tmax) throw std::runtime_error("bad request"); }
static bool statement_ok(const Pub &p, const Stmt &st) {                  // plain checks the script relies on
    if (st.r.empty() || st.c.empty() || st.r.size() > 64 || st.c.size() > 64) return false; for (auto &r : st.r) if (r.n < 1 || r.n > p.T || r.use < 0 || r.use >= p.mD) return false; for (auto &k : st.c) if (k.t > 508) return false;   // softmax sums are unique only for at most 509 attended positions (PROTOCOL.md 7.3)
    for (auto &c : st.c) if (c.rq < 0 || c.rq >= (int)st.r.size() || c.t < 1 || c.t >= st.r[(size_t)c.rq].n || c.tok < 0 || c.tok >= p.V || c.next < 0 || c.next >= p.V || (c.out != 0 && c.out != 1)) return false;
    i64 nr = 0, nc = 0; for (auto &r : st.r) nr += r.n; for (auto &c : st.c) nc += st.r[(size_t)c.rq].n; return (u64)std::max(nr, nc) * (u64)(p.L * p.kvu) <= 2 * MOST;      // units of keys and values that the checks run over
}
extern "C" {
// The key holds the first T rows of the model's rotary tables. A model with fewer positions has no such rows, and what follows its tables in memory are its weights
Ctx *sz_new(const Model *m, const Params *q, const int16_t *K0, const int16_t *V0) {
    try { if (q->T > m->N) Pub::refuse("T = " + std::to_string(q->T) + ", but the model has only " + std::to_string(m->N) + " positions"); auto c = std::make_unique<Ctx>(); c->m = m; c->p = make_pub(*m, *q); c->init(m->cos_, m->sin_); Layout y(c->p, 1, 4); c->mv = build_mv(*m, c->p, y, K0, V0); c->tf = std::make_unique<TabCache>(c->p, y, &c->mv); c->y1 = std::make_unique<Layout>(c->p, 1, 4); c->wv = std::make_unique<WeightView>(*m, c->p, c->mv, *c->y1, *c->tw); return c.release(); } catch (const std::exception &e) { fprintf(stderr, "sz_new: %s\n", e.what()); return nullptr; }
}
void sz_free(Ctx *c) { delete c; }
const char *sz_msg(Public *c) { return c->msg.c_str(); }
// public parameters as integers, for a verifier that never sees the model
int sz_pub(const Ctx *c, int32_t *o) {
    const Pub &p = c->p; int n = 0; for (int v : {p.ub, p.L, p.d, p.f, p.H, p.KV, p.V, p.T, p.kP, p.kN, p.xtmax, p.bos, p.lc, p.ln, p.padU, p.maxD, p.mD, p.exD, p.qD, p.qs, p.qw, p.qi, p.gs, p.gi, p.ga, p.m1, p.kf, p.li, p.mf, p.Tw, p.lnw, p.padw, p.jw, p.qr, p.padD, p.al}) o[n++] = v;
    for (auto *w : {&p.a, &p.srq, &p.srk, &p.sidx}) for (int v : *w) o[n++] = v; return n;
}
// derived sizes: rows of witness, of folded weights; data cells per row; coefficients per weight row and bound used per proof; row-fold rounds; tiles; leaves; pads; cells per column
int sz_shape(Public *c, int B, i64 *o) { try { const Pub &p = c->p; const Plan pl = c->get(B); Layout y(p, B, pl.npad); Stmt st; st.r.push_back({{0}, 1, 0}); for (int b = 0; b < B; b++) st.c.push_back({0, 0, 0, 0, 1}); Sess S(false); S.dry = true; Proto q(p, y, st, S, nullptr); Arg a(p, y, st, S, q); int n = 0; for (i64 v : {(i64)y.rowsA, (i64)a.rows2, (i64)a.w, (i64)a.KW, (i64)a.rows2 * (i64)a.w, (i64)a.K0, (i64)q.tl.N, (i64)y.leafUnits * p.u, (i64)pl.NP, (i64)pl.npad, (i64)y.UA * p.u, (i64)y.UL * p.u, (i64)y.UT * p.u, (i64)y.UM * p.u, (i64)p.u}) o[n++] = v; return n; } catch (const std::exception &e) { c->msg = e.what(); return -1; } }
static Public *vnew_(const int32_t *o, const int16_t *cs, const int16_t *sn, bool key) {
    try { auto c = std::make_unique<Public>(); Pub &p = c->p; int n = 0; for (; n < Pub::NI; n++) p.*Pub::ints()[n].at = o[n]; p.ranges();        // L decides how much is read next
        p.a.assign(o + n, o + n + 2 * p.L); n += 2 * p.L; for (auto *w : {&p.srq, &p.srk, &p.sidx}) { w->assign(o + n, o + n + p.L); n += p.L; } p.derive(key); c->init(cs, sn, key); return c.release(); } catch (const std::exception &e) { fprintf(stderr, "sz_vnew: %s\n", e.what()); return nullptr; }
}
Public *sz_vnew(const int32_t *o, const int16_t *cs, const int16_t *sn) { return vnew_(o, cs, sn, true); }
// sizes of a shape that need not be a key: tools/extrapolate.py asks for models wider than the key check of Pub::derive allows. No handle leaves this
// function, so nothing can be proven or verified for such a shape
int sz_sizes(const int32_t *o, int B, i64 *out) {
    if (o[7] < 1 || o[7] > 1 << 13) return -1; const std::vector<int16_t> z((size_t)o[7] * 64); std::unique_ptr<Public> c(vnew_(o, z.data(), z.data(), false)); return c ? sz_shape(c.get(), B, out) : -1;
}
void sz_vfree(Public *c) { delete c; }
int sz_weights_make(Ctx *c, const char *dir, double *t) { try { WeightCom::make(*c->wv, dir, t); return 0; } catch (const std::exception &e) { c->msg = e.what(); return -1; } }
int sz_weights_load(Ctx *c, const char *dir, u8 *root) { try { c->wc.load(c->p, c->wv->tl, dir); memcpy(root, c->wc.root, 32); c->have = true; return 0; } catch (const std::exception &e) { c->msg = e.what(); return -1; } }
// packs the weights for the fast pass; returns the bytes used, 0 if the machine or the weights do not allow it
i64 sz_pack(Ctx *c) { c->fp = std::make_unique<FastPass>(*c->wv); if (!c->fp->prepare()) { c->fp.reset(); return 0; } return (i64)c->fp->bytes; }
// both versions of the pass on random challenges: 0 if equal; t: seconds of each
int sz_pass_test(Ctx *c, double *t) {
    if (!c->fp) return -1; const size_t u = (size_t)c->p.u; Rng r; std::vector<E4> e(u); r.fill((u32 *)e.data(), 4 * u); EA a((size_t)c->wv->tl.N * u), b((size_t)c->wv->tl.N * u); double s = now(); c->wv->pass_plain(e.data(), a); t[0] = now() - s; s = now(); c->fp->run(e.data(), b); t[1] = now() - s;
    size_t bad = 0; std::vector<size_t> k(4, 0); const Tiles &tl = c->wv->tl; for (size_t i = 0; i < a.n; i++) if (a.at(i) != b.at(i)) { bad++; const int q = (int)(i / u); k[q < tl.L * tl.per ? 0 : q < tl.L * tl.per + tl.nlm ? 1 : q < tl.NI ? 2 : 3]++; } if (bad) fprintf(stderr, "layers %zu head %zu embedding %zu vectors %zu\n", k[0], k[1], k[2], k[3]); return (int)bad;
}
// commitment to a request, as made while serving; info: rows, log2 length, seconds for encoding and hashing
int sz_commit(Ctx *c, const ReqIn *r, u8 *root, double *info) { try { double a = now(); request_ok(c->p, *r); ReqCom q; q.make(c->p, r->K, r->V, r->n, r->Tmax, r->seed); memcpy(root, q.o.root(), 32); info[0] = q.R; info[1] = q.lc; info[2] = now() - a; return 0; } catch (const std::exception &e) { c->msg = e.what(); return -1; } }
// direct check of one column: every lookup tuple must be the table entry the witness names. 0 ok, 1 unprovable, 2 wrong
int sz_check(Ctx *c, const int32_t *tok, const int16_t *K, const int16_t *V, int n, int Tmax, const int32_t *ts, const int32_t *outs, int B) {
    const Pub &p = c->p; if (n < 1 || n > p.T || n > Tmax || B < 1 || B > 64) { c->msg = "bad request"; return 3; } for (int b = 0; b < B; b++) if (ts[b] < 1 || ts[b] >= n || !tokens_ok(p, tok + ts[b], 2)) { c->msg = "bad column"; return 3; } Layout y(p, B, 4); WitGen w(*c->m, p, y); std::vector<Col> C((size_t)B); for (int b = 0; b < B; b++) { C[(size_t)b].t = ts[b]; C[(size_t)b].rq = 0; C[(size_t)b].tok = tok[ts[b]]; C[(size_t)b].next = tok[ts[b] + 1]; C[(size_t)b].out = outs[b]; }
    double a = now(); try { w.run(C, {{K, V, n, Tmax}}); } catch (const Unprovable &e) { c->msg = e.what(); return 1; } c->sec = now() - a;
    std::vector<Tup> tb((size_t)y.UT * (size_t)p.u); for (int f = 0; f < NTF; f++) for (u32 i = 0; i < (y.t[f + 1] - y.t[f]) * (u32)p.u; i++) tb[(size_t)y.t[f] * (size_t)p.u + i] = table_entry(p, y, c->mv, f, i);
    size_t cnt = 0;
    for (Col &k : C) for (int f = 0; f < NLF; f++) for (u32 j = 0; j < y.ln[f]; j++) {
        WitGen::LU q = w.unit(k, f, (int)j); const u32 *ix = k.ix.p + (size_t)(y.l[f] + j) * (size_t)p.u; const int nk = p.du + p.kvu;
        for (int i = 0; i < p.u; i++) { if (ix[i] == ~0u) continue; cnt++; const Tup &e = tb[ix[i]]; bool ok = e.tag == q.tag;
            for (int z = 0; z < 4; z++) { u32 v = fadd(q.k[z] ? q.k[z][i] : 0, q.cst[z]); if (f == LR2 && z == 1 && (int)j % nk >= p.du) { int kvi = ((int)j % nk - p.du) * p.u + i, kv = p.KV * 64, l = (int)j / nk, g = (kvi % kv) / 64; const int16_t *S = kvi < kv ? K : V; v = fint(S[(((size_t)l * (size_t)p.KV + (size_t)g) * (size_t)Tmax + (size_t)k.t) * 64 + (size_t)(kvi % 64)]); } ok &= v == e.k[z]; }
            if (!ok) { char s[200]; snprintf(s, 200, "lookup family %d unit %u cell %d misses table %d (tag %d)", f, j, i, e.tag, q.tag); c->msg = s; return 2; } }
    }
    char s[200]; snprintf(s, 200, "%zu lookups, %u cells, %u lookup units, %u table units, %u model units, witness %.1f ms", cnt, y.UA * (u32)p.u, y.UL, y.UT, y.UM, 1e3 * c->sec); c->msg = s; return 0;
}
// one-time proof that the weight commitment is well formed; use: which of its four random rows is consumed
i64 sz_register(Ctx *c, int use) { try { if (!c->have || use < 0 || use > 3) throw std::runtime_error("no weight commitment loaded"); const double t = now(); Sess S(true); registration(c->p, *c->tw, c->wv->tl, S, &c->wc, [&](const E4 *e, EA &o) { c->pass(e, o); }, c->wc.root, use); c->proof = std::move(S.w.b); c->sec = now() - t; return (i64)c->proof.size(); } catch (const std::exception &e) { c->msg = e.what(); return -2; } }
int sz_check_register(Public *c, const u8 *root, int use, const u8 *proof, size_t len) { try { CHECK(use >= 0 && use < 4, "bad statement"); Layout y(c->p, 1, 4); Tiles tl(c->p, y); Sess S(false); S.rd = Rd{proof, proof + len}; registration(c->p, *c->tw, tl, S, nullptr, nullptr, root, use); c->msg = "accepted"; return 1; } catch (const std::exception &e) { c->msg = e.what(); return 0; } }
// can the circuit express these columns? Witness only, in batches; code 0 yes, 1 no (reasons are appended to the message)
int sz_coverage(Ctx *c, const int32_t *tok, const int32_t *next, const int16_t *K, const int16_t *V, int n, int Tmax, int t0, int t1, int32_t *code) {
    const Pub &p = c->p; if (n < 1 || n > p.T || n > Tmax || t0 < 1 || t1 > n || !tokens_ok(p, tok + t0, t1 - t0) || !tokens_ok(p, next + t0, t1 - t0)) { c->msg = "bad request"; return -1; } int bad = 0; c->msg.clear(); const int B = 8; Layout yb(p, B, 4), y1(p, 1, 4); WitGen wb(*c->m, p, yb), w1(*c->m, p, y1);
    for (int a = t0; a < t1; a += B) {
        const int k = std::min(B, t1 - a); auto fill = [&](Col &q, int t) { q.t = t; q.rq = 0; q.tok = tok[t]; q.next = next[t]; q.out = true; }; bool ok = k == B;
        if (ok) { std::vector<Col> C((size_t)B); for (int b = 0; b < B; b++) fill(C[(size_t)b], a + b); try { wb.run(C, {{K, V, n, Tmax}}); } catch (const Unprovable &) { ok = false; } }
        for (int b = 0; b < k; b++) { code[a + b] = 0; if (ok) continue; std::vector<Col> C(1); fill(C[0], a + b); try { w1.run(C, {{K, V, n, Tmax}}); } catch (const Unprovable &e) { code[a + b] = 1; bad++; c->msg += std::string(e.what()) + ";"; } }
    }
    return bad;
}
// returns the length of the proof, -1 if a column cannot be expressed, -2 on any other error; roots: 32 bytes per request, output
i64 sz_prove(Ctx *c, const ReqIn *rq, int nr, const ColIn *co, int B, u8 *roots) {
    try {
        const double t0 = now(); const Pub &p = c->p; if (!c->have) throw std::runtime_error("no weight commitment loaded"); const Plan pl = c->get(B); Layout y(p, B, pl.npad); const size_t u = (size_t)p.u; Sess S(true); Rng rng; double ta = now(); auto lap = [&](const char *n) { const double t = now(); S.tm[n] += t - ta; ta = t; };
        Stmt st; memcpy(st.wroot, c->wc.root, 32); std::vector<std::unique_ptr<ReqCom>> rc; std::vector<Req> R;
        for (int r = 0; r < nr; r++) { request_ok(p, rq[r]); rc.push_back(std::make_unique<ReqCom>()); rc.back()->make(p, rq[r].K, rq[r].V, rq[r].n, rq[r].Tmax, rq[r].seed); StReq s; memcpy(s.root, rc.back()->o.root(), 32); memcpy(roots + 32 * r, s.root, 32); s.n = rq[r].n; s.use = rq[r].use; st.r.push_back(s); R.push_back({rq[r].K, rq[r].V, rq[r].n, rq[r].Tmax}); }
        for (int b = 0; b < B; b++) st.c.push_back({co[b].rq, co[b].t, co[b].tok, co[b].next, co[b].out}); if (!statement_ok(p, st)) throw std::runtime_error("bad statement"); lap("requests");
        WitGen w(*c->m, p, y); std::vector<Col> C((size_t)B); for (int b = 0; b < B; b++) { Col &k = C[(size_t)b]; k.t = co[b].t; k.rq = co[b].rq; k.tok = co[b].tok; k.next = co[b].next; k.out = co[b].out; } if (CH.at(CH_NEXT)) st.c[0].next = (st.c[0].next + (int)CH.a) % p.V; if (CH.at(CH_TOKEN)) st.c[0].tok = (st.c[0].tok + (int)CH.a) % p.V; if (CH.at(CH_POSITION)) st.c[0].t += (int)CH.a;      // the statement moves, the witness does not
        w.run(C, R); lap("witness");
        Buf<u32> A((size_t)y.rowsA * (size_t)y.DU * u); std::vector<u32> cnt((size_t)y.UT * u, 0);
        for (int b = 0; b < B; b++) { memcpy(A.p + (size_t)b * y.UA * u, C[(size_t)b].A.p, (size_t)y.UA * u * 4); for (size_t i = 0; i < C[(size_t)b].ix.n; i++) if (C[(size_t)b].ix[i] != ~0u) cnt[C[(size_t)b].ix[i]]++; }
        for (size_t i = 0; i < cnt.size(); i++) A[(size_t)y.aMult * u + i] = fint(cnt[i]); memcpy(A.p + (size_t)y.aMV * u, c->mv.v.data(), c->mv.v.size() * 4);
        if (CH.at(CH_CELL)) { u32 &x = A[(size_t)y.a[CH.a] * u + (size_t)CH.b]; x = fadd(x, R1); } if (CH.at(CH_MULT)) { u32 &x = A[(size_t)y.aMult * u + (size_t)CH.a]; x = fadd(x, R1); } if (CH.at(CH_MODEL)) { u32 &x = A[(size_t)y.aMV * u + (size_t)CH.a]; x = fadd(x, R1); }
        std::vector<u32> rnd((size_t)pl.NP * 4); rng.fill(rnd.data(), rnd.size()); S.pad.resize((size_t)pl.npad); for (int i = 0; i < pl.NP; i++) for (int e = 0; e < 4; e++) S.pad[(size_t)i].c[e] = rnd[(size_t)(4 * i + e)]; S.NP = pl.NP; S.w.b.reserve(1 << 20);
        // the script tells which pads get multiplied; it is replayed dry once per batch size and remembered with the plan
        { auto &t = c->trips[B]; /* per context: a static cache keyed by address once returned another context's pairs */ if (t.empty()) { Stmt s2; s2.r.push_back({{0}, 1, 0}); for (int b = 0; b < B; b++) s2.c.push_back({0, 0, 0, 0, 1}); Sess D(false); D.dry = true; D.NP = pl.NP; Proto q(p, y, s2, D, c->tp.get()); q.cos_ = c->cs.data(); q.sin_ = c->sn.data(); q.run(); Arg a(p, y, s2, D, q); a.triples(); t = D.trip; }
          for (size_t i = 0; i < t.size(); i++) S.pad[(size_t)pl.NP + i] = S.pad[(size_t)t[i].first] * S.pad[(size_t)t[i].second]; if (CH.at(CH_PRODUCT)) S.pad[(size_t)pl.NP + (size_t)CH.a] += E1; }
        for (int i = 0; i < pl.npad; i++) memcpy(A.p + (size_t)y.aPad * u + 4 * (size_t)i, S.pad[(size_t)i].c, 16);
        if (CH.at(CH_REQUEST)) { u32 &x = rc[0]->D[(size_t)CH.a]; x = fadd(x, R1); }                                          // the witness uses other rows than the commitment holds
        Proto q(p, y, st, S, c->tp.get()); q.cos_ = c->cs.data(); q.sin_ = c->sn.data(); q.wg = &w; q.C = &C; for (auto &r : rc) q.D.push_back(r->D.p); q.A = A.p; q.tab = c->tf.get(); q.mv = &c->mv; q.m = c->m; Arg a(p, y, st, S, q); a.wc = &c->wc; a.rng = &rng; for (auto &r : rc) a.rc.push_back(r.get());
        q.pass = [&](const E4 *e, EA &o) { o.init(p.jw ? (size_t)q.tl.N * u : (size_t)(a.rows2 + 1) * a.w); c->pass(e, o); }; lap("assemble"); a.run();
        if (S.npad != pl.NP) throw std::runtime_error("pad plan"); c->proof = std::move(S.w.b); c->tm = S.tm; c->sent = S.sent; c->sec = now() - t0; return (i64)c->proof.size();
    } catch (const Unprovable &e) { c->msg = e.what(); return -1; } catch (const std::exception &e) { c->msg = e.what(); return -2; }
}
// for tests: pads used by the last proof; values of one kind that a verifier saw (kind null: switch logging on or off)
int sz_sent(const Ctx *c, int32_t *o) { if (o) std::copy(c->sent.begin(), c->sent.end(), o); return (int)c->sent.size(); }
i64 sz_log(Public *c, const char *kind, int on, u32 *o) { if (!kind) { c->logging = on; return 0; } auto &v = c->log[kind]; if (o) std::copy(v.begin(), v.end(), o); return (i64)v.size(); }
void sz_rec(int on) { REC = on; REC_NEXT = -1; REC_CNT = 0; }                // test hook: record mode (circuit.h)
int sz_rec_next() { return REC_NEXT; }
int sz_rec_cnt() { return REC_CNT; }
void sz_cheat(int kind, i64 a, i64 b) { CH = Cheat{kind, a, b, 0}; }
int sz_families(Ctx *c, int B, i64 *o) { Layout y(c->p, B, 4); for (int i = 0; i < NAF; i++) { o[2 * i] = y.a[i] * (i64)c->p.u; o[2 * i + 1] = (i64)y.an[i] * c->p.u; } return NAF; }
void sz_proof(const Ctx *c, u8 *o) { memcpy(o, c->proof.data(), c->proof.size()); }
double sz_time(Ctx *c, const char *n) { if (!n) return c->sec; auto it = c->tm.find(n); return it == c->tm.end() ? 0 : it->second; }
const char *sz_times(Ctx *c) { c->msg.clear(); char s[100]; for (auto &x : c->tm) { snprintf(s, 100, "%s=%.4f;", x.first.c_str(), x.second); c->msg += s; } return c->msg.c_str(); }
// 1 accepted, 0 rejected (sz_msg says why)
int sz_verify(Public *c, const u8 *wroot, const u8 *roots, const int32_t *n, const int32_t *use, int nr, const ColIn *co, int B, const u8 *proof, size_t len) {
    try {
        const Pub &p = c->p; Stmt st; memcpy(st.wroot, wroot, 32); for (int r = 0; r < nr; r++) { StReq s; memcpy(s.root, roots + 32 * r, 32); s.n = n[r]; s.use = use[r]; st.r.push_back(s); } for (int b = 0; b < B; b++) st.c.push_back({co[b].rq, co[b].t, co[b].tok, co[b].next, co[b].out}); CHECK(statement_ok(p, st), "bad statement");
        const Plan pl = c->get(B); Layout y(p, B, pl.npad); Sess S(false); S.NP = pl.NP; S.logging = c->logging; S.rd = Rd{proof, proof + len}; Proto q(p, y, st, S, c->tp.get()); q.cos_ = c->cs.data(); q.sin_ = c->sn.data(); Arg a(p, y, st, S, q); a.run(); CHECK(S.npad == pl.NP, "pad plan"); if (c->logging) c->log = std::move(S.log); c->msg = "accepted"; return 1;
    } catch (const std::exception &e) { c->msg = e.what(); return 0; }
}
}
