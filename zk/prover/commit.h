// Randomness, the commitment to a request (made while serving) and the commitment to the weights (made once).
#pragma once
#include "pass.h"
#include <memory>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>
struct Rng {                                                             // AES-128 in counter mode; rejection gives exactly uniform field elements
    __m512i rk[11]; std::atomic<u64> next{1};
    explicit Rng(const u8 *seed = nullptr) {                              // without a seed: from the operating system
        alignas(16) u8 k[16]; if (seed) memcpy(k, seed, 16); else if (getrandom(k, 16, 0) != 16) throw std::runtime_error("no randomness");
        __m128i a = _mm_load_si128((const __m128i *)k); auto ex = [&](__m128i g) { g = _mm_shuffle_epi32(g, 0xff); a = _mm_xor_si128(a, _mm_slli_si128(a, 4)); a = _mm_xor_si128(a, _mm_slli_si128(a, 8)); return a = _mm_xor_si128(a, g); };
        rk[0] = _mm512_broadcast_i32x4(a);
#define RK_(i, c) rk[i] = _mm512_broadcast_i32x4(ex(_mm_aeskeygenassist_si128(a, c)))
        RK_(1, 1); RK_(2, 2); RK_(3, 4); RK_(4, 8); RK_(5, 16); RK_(6, 32); RK_(7, 64); RK_(8, 128); RK_(9, 27); RK_(10, 54);
#undef RK_
    }
    void fill(u32 *o, size_t n) { fill_at(next++, o, n); }
    void fill_at(u64 stream, u32 *o, size_t n) const {
        size_t k = 0; __m512i ctr = _mm512_set_epi64((i64)stream, 3, (i64)stream, 2, (i64)stream, 1, (i64)stream, 0); const __m512i one = _mm512_set_epi64(0, 4, 0, 4, 0, 4, 0, 4), msk = VSET(0x7fffffff), pp = VSET(P); alignas(64) u32 t[16];
        while (k < n) {
            __m512i b[4]; for (auto &x : b) { x = _mm512_xor_si512(ctr, rk[0]); ctr = _mm512_add_epi64(ctr, one); }
            for (int r = 1; r < 10; r++) for (auto &x : b) x = _mm512_aesenc_epi128(x, rk[r]);
            for (auto &x : b) { x = _mm512_and_si512(_mm512_aesenclast_epi128(x, rk[10]), msk); const __mmask16 ok = _mm512_cmplt_epu32_mask(x, pp); const size_t c = (size_t)__builtin_popcount(ok); if (k + 16 <= n) { _mm512_storeu_si512(o + k, _mm512_maskz_compress_epi32(ok, x)); k += c; } else { _mm512_store_si512(t, _mm512_maskz_compress_epi32(ok, x)); for (size_t i = 0; i < c && k < n; i++) o[k++] = t[i]; } }
        }
    }
    void fill_par(u32 *o, size_t n) { const size_t bl = 1 << 16; const u64 s = next.fetch_add((n + bl - 1) / bl);
#pragma omp parallel for schedule(static) if (n > bl)
        for (size_t i = 0; i < n; i += bl) fill_at(s + i / bl, o + i, std::min(bl, n - i)); }
};
// ---------------------------------------------------------------- one request: the keys and values of all its positions
// A row holds whole positions as far as they fit, so that sums over the prefix repeat row by row for the verifier; at least padD units stay for random cells
static int req_w(const Pub &p, int lc) { const int m = (1 << (lc - p.ub)) - p.padD, k = p.L * p.kvu; return m < k ? m : m - m % k; }
static int req_rows(const Pub &p, int n, int lc) { const int w = req_w(p, lc); return (int)(((i64)n * p.L * p.kvu + w - 1) / w); }
static int req_lc(const Pub &p, int n) { int lc = std::max(p.m1, p.ub + clog2((u64)p.padD + 1)); while (req_rows(p, n, lc) > p.maxD) lc++; return lc; }
struct ReqCom {
    int n = 0, lc = 0, R = 0; size_t w = 0, np = 0; Buf<u32> D, pad, mk; Oracle o;     // D: rows of w data cells; pad: np random cells per row; mk: mD random rows over the extension
    // K, V: [L][KV][Tmax][64]; the secret seed gives the padding, so the codeword can be dropped and rebuilt
    void make(const Pub &p, const int16_t *K, const int16_t *V, int n_, int Tmax, const u8 seed[32], bool encode = true) {
        n = n_; lc = req_lc(p, n); R = req_rows(p, n, lc); w = (size_t)req_w(p, lc) * (size_t)p.u; np = ((size_t)1 << lc) - w; D.init((size_t)R * w); pad.init((size_t)R * np); const size_t kv = (size_t)p.KV * 64, L = (size_t)p.L, G = (size_t)p.KV;
#pragma omp parallel for schedule(static)
        for (int s = 0; s < n; s++) for (size_t l = 0; l < L; l++) for (size_t g = 0; g < G; g++) for (int v = 0; v < 2; v++) {
            const int16_t *q = (v ? V : K) + ((l * G + g) * (size_t)Tmax + (size_t)s) * 64; u32 *o_ = D.p + ((size_t)s * L + l) * 2 * kv + (size_t)v * kv + g * 64;
            for (int i = 0; i < 64; i += 16) vst(o_ + i, vint(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(q + i)))));
        }
        const size_t used = (size_t)n * L * 2 * kv; memset(D.p + used, 0, ((size_t)R * w - used) * 4);
        if (!encode) return;
        u8 k[32]; kk_hash(seed, 32, k); Rng r(k);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < R; i++) r.fill_at((u64)i, pad.p + (size_t)i * np, np);
        const size_t C = (size_t)1 << lc; mk.init((size_t)(4 * p.mD) * C, false);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < 4 * p.mD; i++) r.fill_at((u64)(1 << 20) + (u64)i, mk.p + (size_t)i * C, C);
        std::vector<RowSrc> src; for (int i = 0; i < R; i++) src.push_back({D.p + (size_t)i * w, pad.p + (size_t)i * np, w}); for (int i = 0; i < 4 * p.mD; i++) src.push_back({mk.p + (size_t)i * C, nullptr, C}); o.commit(src, lc, lc + p.exD);
    }
};
// ---------------------------------------------------------------- the weights
// Tile i = h 2^jw + l gives rows l u .. l u + u - 1, coefficients h u .. h u + u - 1; then padw random coefficients per row, and 16 rows
// that are random throughout (four over the extension, one per registration proof). One leaf = one position of all rows.
struct WeightShape { size_t u, W, R, H, K; int ln, lb; WeightShape(const Pub &p, int ntiles) : u((size_t)p.u), W(u << p.jw), R(W + 16), H(((size_t)ntiles + ((size_t)1 << p.jw) - 1) >> p.jw), K(H * u + (size_t)p.padw), ln(p.lnw), lb(std::min(20, p.lnw - 1)) { if (K > (size_t)1 << ln) throw std::runtime_error("weight domain too small"); } };
// The rest of what a key must meet (the other part: Pub::ranges and Pub::relations): the weights fit into their code, and so do the longest request and the
// folded row of the registration proof. `root` knows codes of at most 2^24 positions.
static void key_sizes(const Pub &p) {
    const Layout y(p, 1, 4); const Tiles tl(p, y); const WeightShape z(p, tl.N); const int lK = clog2(z.K), m = std::max(p.mf, lK - 5), lr = req_lc(p, p.T);
    if (p.mf > lK || m + p.li > 24 || lr + p.exD > 24 || lr - p.m1 > 10) Pub::refuse("lengths of the codes");
}
struct WeightCom {
    std::unique_ptr<WeightShape> s; u8 root[32]; const u8 *leaf = 0, *tree = 0; const u32 *pad = 0, *mask = 0; size_t ml = 0, mt = 0, mp = 0, mm = 0;
    ~WeightCom() { if (leaf) munmap((void *)leaf, ml); if (tree) munmap((void *)tree, mt); if (pad) munmap((void *)pad, mp); if (mask) munmap((void *)mask, mm); }
    static void *map(const std::string &f, size_t n, bool create) {
        int fd = open(f.c_str(), create ? O_RDWR | O_CREAT | O_TRUNC : O_RDONLY, 0600); if (fd < 0) throw std::runtime_error("cannot open " + f); if (create && ftruncate(fd, (off_t)n)) throw std::runtime_error("cannot size " + f);
        void *q = mmap(0, n, create ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0); close(fd); if (q == MAP_FAILED) throw std::runtime_error("cannot map " + f); return q;
    }
    void shape(const Pub &p, const Tiles &tl) { s = std::make_unique<WeightShape>(p, tl.N); ml = s->R * 4 << s->ln; mt = (size_t)64 << s->ln; mp = s->W * (size_t)p.padw * 4; mm = 16 * s->K * 4; }
    void load(const Pub &p, const Tiles &tl, const std::string &dir) { shape(p, tl); leaf = (const u8 *)map(dir + "/w.leaf", ml, false); tree = (const u8 *)map(dir + "/w.tree", mt, false); pad = (const u32 *)map(dir + "/w.pad", mp, false); mask = (const u32 *)map(dir + "/w.mask", mm, false); memcpy(root, tree + 32, 32); madvise((void *)leaf, ml, MADV_RANDOM); madvise((void *)tree, mt, MADV_RANDOM); }
    static void make(const WeightView &wv, const std::string &dir, double *t) {
        WeightCom c; const Pub &p = wv.p; c.shape(p, wv.tl); const WeightShape &z = *c.s; const size_t u = z.u, C = (size_t)1 << z.lb, N = (size_t)1 << z.ln, padw = (size_t)p.padw, D = z.H * u; const int B = 1 << (z.ln - z.lb); NTT.prepare(z.lb); auto now_ = [] { return omp_get_wtime(); }; double t0 = now_();
        u8 *lf = (u8 *)map(dir + "/w.leaf", c.ml, true); u32 *pd = (u32 *)map(dir + "/w.pad", c.mp, true), *mk = (u32 *)map(dir + "/w.mask", c.mm, true); Rng rng; rng.fill_par(pd, z.W * padw); rng.fill_par(mk, 16 * z.K);
        std::vector<u8> tr(c.mt); u8 *lv = tr.data() + 32 * N; Buf<u32> big; big.init(z.R * C); const u32 w = ::root(z.ln);                    // big: groups of 16 rows, position by position
        for (int b = 0; b < B; b++) {
            const u32 g = fpow(w, (u64)b), gC = fpow(g, C); std::vector<u32> cs(C); { u32 a = R1; for (size_t j = 0; j < C; j++) { cs[j] = a; a = fmul(a, g); } }
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t G = 0; G < z.R / 16; G++) {
                V *a = (V *)(big.p + G * 16 * C); for (size_t j = 0; j < C; j++) a[j] = _mm512_setzero_si512(); std::vector<int32_t> tmp(16 * u); std::vector<u32> tf(16 * u); const size_t r0 = 16 * G, lo = r0 / u;
                for (size_t o = 0; o < z.K; o += u) {                     // block of u coefficients times g^o, wrapped modulo x^C - g^C
                    const size_t q = o % C, tile = ((o / u) << p.jw) + lo; const V f = VSET(fpow(gC, o / C)); V m[16];
                    if (r0 >= z.W) for (size_t r = 0; r < 16; r++) memcpy(tf.data() + r * u, mk + r * z.K + o, u * 4);
                    else if (o >= D) for (size_t r = 0; r < 16; r++) memcpy(tf.data() + r * u, pd + (r0 + r) * padw + (o - D), u * 4);
                    else if (tile < (size_t)wv.tl.N) wv.rows16((int)tile, (int)(r0 % u), tmp.data(), tf.data()); else continue;
                    for (size_t j = 0; j < u; j += 16) { for (int r = 0; r < 16; r++) m[r] = vld(tf.data() + (size_t)r * u + j); Oracle::transpose(m); for (size_t k = 0; k < 16; k++) a[q + j + k] = vadd(a[q + j + k], vmul(m[k], f)); }
                }
                for (size_t j = 0; j < C; j++) a[j] = vmul(a[j], VSET(cs[j]));
                NTT.dif(a, z.lb);
            }
            if (t) t[0] += now_() - t0; t0 = now_();
            const V sw = _mm512_set4_epi32(0x0c0d0e0f, 0x08090a0b, 0x04050607, 0x00010203); const size_t len = 4 * z.R, st = (len + 1 + 135) / 136 * 136;
#pragma omp parallel
            {
                std::vector<u8> bf(8 * st + 64);
#pragma omp for schedule(static)
                for (size_t k = 0; k < C; k += 8) {
                    for (size_t q = 0; q < 8; q++) for (size_t G = 0; G < z.R / 16; G++) _mm512_storeu_si512(bf.data() + q * st + 64 * G, _mm512_shuffle_epi8(vfrM(_mm512_load_si512(big.p + (G * C + k + q) * 16)), sw));
                    for (size_t q = 0; q < 8; q++) memcpy(lf + (((size_t)b << z.lb) + k + q) * len, bf.data() + q * st, len);
                    kk_rows8(bf.data(), st, len, 8, lv + 32 * (((size_t)b << z.lb) + k)); cut(lv + 32 * (((size_t)b << z.lb) + k), 8);
                }
            }
            if (t) t[1] += now_() - t0; t0 = now_();
        }
        Oracle::build_nodes(tr.data(), N); int fd = open((dir + "/w.tree").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600); size_t o = 0; while (o < tr.size()) { ssize_t k = write(fd, tr.data() + o, tr.size() - o); if (k <= 0) throw std::runtime_error("write failed"); o += (size_t)k; } close(fd);
        munmap(lf, c.ml); munmap(pd, c.mp); munmap(mk, c.mm); if (t) t[2] += now_() - t0;
    }
    // folded data of all rows: tiles already folded inside (T: one row of u values per tile), then over the stack with e, padding with e x ez
    void fold(const Pub &p, const EA &T, size_t nt, const std::vector<E4> &e, const std::vector<E4> &ez, EA &V) const {
        const size_t u = s->u, L = e.size(), padw = (size_t)p.padw, D = s->H * u;
        if (L > 1)
#pragma omp parallel for schedule(static)
            for (size_t h = 0; h < s->H; h++) for (size_t j = 0; j < u; j += 16) { VE a = vz(); for (size_t l = 0; l < L; l++) { const size_t i = h * L + l; if (i < nt) a = a + eset(e[l]) * eld(T.c, i * u + j); } est(V.c, h * u + j, a); }
        std::vector<E4> f(s->W); for (size_t l = 0; l < L; l++) for (size_t r = 0; r < u; r++) f[l * u + r] = e[l] * ez[r];
#pragma omp parallel for schedule(static)
        for (size_t b = 0; b < padw; b += 512) { const size_t n = std::min<size_t>(512, padw - b); VE a[32]; for (auto &x : a) x = vz(); for (size_t r = 0; r < s->W; r++) { const VE g = eset(f[r]); const u32 *q = pad + r * padw + b; for (size_t j = 0; j < n; j += 16) a[j / 16] = a[j / 16] + vemb(g, vld(q + j)); } for (size_t j = 0; j < n; j += 16) est(V.c, D + b + j, a[j / 16]); }
    }
};
// opened positions of the weight matrix; returns the folded value of each: rows weighted by e x ez, random rows by powers of X if use >= 0
static std::vector<E4> open_weights(Sess &S, const WeightShape &z, const WeightCom *wc, const u8 *root, const std::vector<u32> &ix, const std::vector<E4> &e, const std::vector<E4> &ez, int use) {
    const size_t len = 4 * z.R, N = (size_t)1 << z.ln; std::vector<u8> h; std::vector<E4> r; if (S.prover) { for (u32 i : ix) { const uintptr_t a = (uintptr_t)(wc->leaf + (size_t)i * len) & ~(uintptr_t)4095; madvise((void *)a, len + 4096, MADV_WILLNEED); for (size_t n = N + i; n > 1; n >>= 1) madvise((void *)((uintptr_t)(wc->tree + 32 * (n ^ 1)) & ~(uintptr_t)4095), 4096, MADV_WILLNEED); } }
    for (u32 i : ix) {
        const u8 *b = S.prover ? wc->leaf + (size_t)i * len : S.rd.take(len); if (S.prover) S.w.raw(b, len); else { CHECK(!S.rd.bad, "short proof"); h.resize(h.size() + 32); kk_hash(b, len, h.data() + h.size() - 32); cut(h.data() + h.size() - 32); }
        E4 s = E0; for (size_t l = 0; l < e.size(); l++) { E4 a = E0; for (size_t q = 0; q < z.u; q++) { const u32 v = get32(b + 4 * (l * z.u + q)); CHECK(v < P, "not canonical"); a += mulb(ez[q], toM(v)); } s += e[l] * a; }
        for (size_t q = 0; q < 16; q++) { const u32 v = get32(b + 4 * (z.W + q)); CHECK(v < P, "not canonical"); if (use >= 0 && (int)(q / 4) == use) { E4 x = ef(toM(v)); for (size_t k = 0; k < q % 4; k++) x = mulX(x); s += x; } }
        r.push_back(s);
    }
    if (S.logging) for (size_t k = 0; k < std::min<size_t>(ix.size(), 10); k++) for (size_t q = 0; q < z.R; q++) { const u32 v = toM(get32(S.rd.p - (ix.size() - k) * len + 4 * q)); S.note("weight columns", &v, 1); }
    if (S.prover) mp_open(wc->tree, N, ix, S.w.b); else CHECK(mp_check(root, N, ix, h, S.rd), "weight opening"); return r;
}
