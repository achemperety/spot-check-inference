// Fiat-Shamir transcript, Reed-Solomon encoding by NTT, Merkle trees with multiproofs. Everything hashed is Keccak-256 over
// big-endian canonical field elements, so that an EVM contract can follow.
#pragma once
#include "kb.h"
#include <algorithm>
#include <functional>
#include <omp.h>
extern "C" {
#include "keccak.h"
}
INL int clog2(u64 x) { int k = 0; while (((u64)1 << k) < x) k++; return k; }
INL void put32(u8 *o, u32 v) { v = __builtin_bswap32(v); memcpy(o, &v, 4); }
INL u32 get32(const u8 *o) { u32 v; memcpy(&v, o, 4); return __builtin_bswap32(v); }

struct Tr {                                                             // transcript: st <- H(st || absorbed bytes) at every squeeze
    u8 st[32]; std::vector<u8> buf;
    Tr() { memset(st, 0, 32); }
    void bytes(const void *p, size_t n) { buf.insert(buf.end(), (const u8 *)p, (const u8 *)p + n); }
    void num(u32 v) { u8 b[4]; put32(b, v); bytes(b, 4); }
    void e4(const E4 &a) { for (int k = 0; k < 4; k++) num(frM(a.c[k])); }
    void squeeze() { std::vector<u8> m(st, st + 32); m.insert(m.end(), buf.begin(), buf.end()); kk_hash(m.data(), m.size(), st); buf.clear(); }
    E4 chal() { squeeze(); E4 r; for (int k = 0; k < 4; k++) { u64 v = 0; for (int i = 0; i < 8; i++) v = v << 8 | st[8 * k + i]; r.c[k] = toM((u32)(v % P)); } return r; }
    static int zeros(const u8 *d) { int n = 0; for (int i = 0; i < 8; i++) { if (!d[i]) { n += 8; continue; } return n + __builtin_clz((u32)d[i]) - 24; } return n; }
    void nonce(u64 v) { u8 b[8]; for (int i = 0; i < 8; i++) b[i] = (u8)(v >> (56 - 8 * i)); bytes(b, 8); squeeze(); }
    bool pow_ok(u64 v, int bits) { nonce(v); return zeros(st) >= bits; }
    u64 grind(int bits) {                                                // 8 hashes at a time per thread
        squeeze(); u64 found = ~0ull;
#pragma omp parallel
        {
            const int id = omp_get_thread_num(), nt = omp_get_num_threads(); u8 m[8 * 40], d[8 * 32];
            for (u64 b = (u64)id; ; b += (u64)nt) {
                u64 f;
#pragma omp atomic read
                f = found;
                if (f <= b * 8) break;
                for (int i = 0; i < 8; i++) { memcpy(m + 40 * i, st, 32); u64 v = b * 8 + (u64)i; for (int j = 0; j < 8; j++) m[40 * i + 32 + j] = (u8)(v >> (56 - 8 * j)); }
                kk_many(m, 40, 40, 8, d, 0);
                for (int i = 0; i < 8; i++) if (zeros(d + 32 * i) >= bits) {
#pragma omp critical
                    if (b * 8 + (u64)i < found) found = b * 8 + (u64)i;
                    break;
                }
            }
        }
        nonce(found); return found;
    }
    bool check(u64 v, int bits) { squeeze(); return pow_ok(v, bits); }
    std::vector<u32> indices(int q, int logn) {                          // q positions, sorted, without repetition
        std::vector<u32> r;
        for (int i = 0; i < q; i++) { if (i % 8 == 0) squeeze(); r.push_back(get32(st + 4 * (i % 8)) & (u32)((1u << logn) - 1)); }
        std::sort(r.begin(), r.end()); r.erase(std::unique(r.begin(), r.end()), r.end()); return r;
    }
};

// ---------------------------------------------------------------- NTT of 16 interleaved columns, natural order in, bit-reversed order out
struct Ntt {
    std::vector<std::vector<u32>> tw;                                     // per level lg: w^j, w^2j, w^3j for j < 2^(lg-2)
    u32 I;
    void prepare(int lg) {
        if ((int)tw.size() > lg) return;
        size_t old = tw.size(); tw.resize((size_t)lg + 1); I = root(2);
        for (size_t l = std::max<size_t>(old, 2); l <= (size_t)lg; l++) {
            const size_t q = (size_t)1 << (l - 2); const u32 w = root((int)l), w2 = fmul(w, w), w3 = fmul(w2, w); tw[l].resize(3 * q);
            u32 a = R1, b = R1, c = R1; for (size_t j = 0; j < q; j++) { tw[l][3 * j] = a; tw[l][3 * j + 1] = b; tw[l][3 * j + 2] = c; a = fmul(a, w); b = fmul(b, w2); c = fmul(c, w3); }
        }
    }
    void dif(V *a, int lg) const {
        if (lg == 0) return;
        if (lg == 1) { V u = a[0], v = a[1]; a[0] = vadd(u, v); a[1] = vsub(u, v); return; }
        const size_t q = (size_t)1 << (lg - 2); const u32 *t = tw[(size_t)lg].data(); const V vi = VSET(I);
        for (size_t j = 0; j < q; j++, t += 3) {
            V a0 = a[j], a1 = a[j + q], a2 = a[j + 2 * q], a3 = a[j + 3 * q];
            V s02 = vadd(a0, a2), d02 = vsub(a0, a2), s13 = vadd(a1, a3), d13 = vmul(vsub(a1, a3), vi);
            a[j] = vadd(s02, s13);
            if (j) { a[j + q] = vmul(vsub(s02, s13), VSET(t[1])); a[j + 2 * q] = vmul(vadd(d02, d13), VSET(t[0])); a[j + 3 * q] = vmul(vsub(d02, d13), VSET(t[2])); }
            else { a[j + q] = vsub(s02, s13); a[j + 2 * q] = vadd(d02, d13); a[j + 3 * q] = vsub(d02, d13); }
        }
        if (lg > 3 || lg == 3) for (int k = 0; k < 4; k++) dif(a + (size_t)k * q, lg - 2);
    }
};
static Ntt NTT;
INL u32 bitrev(u32 x, int n) { u32 r = 0; for (int i = 0; i < n; i++) r |= ((x >> i) & 1u) << (n - 1 - i); return r; }
// position i of the code of length 2^ln over messages of at most 2^lc coefficients: i = coset * 2^lc + k; evaluation point below
static inline u32 rs_exp(u32 i, int lc, int ln) { return (i >> lc) + (bitrev(i & ((1u << lc) - 1), lc) << (ln - lc)); }
static inline u32 rs_point(u32 i, int lc, int ln) { return fpow(root(ln), rs_exp(i, lc, ln)); }

struct RowSrc { const u32 *a = 0, *b = 0; size_t na = 0; };                // coefficients 0..na-1 from a, the rest from b (null: zeros)
// Tree nodes are Keccak-256 cut to 26 bytes: collisions still cost 2^104, and proofs shrink by a tenth. In memory they fill 32 bytes, the rest zero.
static const size_t HB = 26;
INL void cut(u8 *d, size_t n = 1) { for (size_t i = 0; i < n; i++) memset(d + 32 * i + HB, 0, 32 - HB); }
struct Oracle {                                                          // R committed rows, encoded and hashed column by column
    int R = 0, lc = 0, ln = 0; V *cw = 0; size_t G = 0; u8 *tree = 0; u8 root_[32];
    Oracle() {} Oracle(const Oracle &) = delete; Oracle &operator=(const Oracle &) = delete; ~Oracle() { big_free(cw); big_free(tree); }
    const u8 *root() const { return root_; }
    V *col(size_t g, size_t i) const { return cw + (g << ln) + i; }
    void commit(const std::vector<const u32 *> &src, int lc_, int ln_) { std::vector<RowSrc> v; for (auto q : src) v.push_back({q, nullptr, (size_t)1 << lc_}); commit(v, lc_, ln_); }
    void commit(const std::vector<RowSrc> &src, int lc_, int ln_) {        // 2^lc Montgomery coefficients per row
        R = (int)src.size(); lc = lc_; ln = ln_; G = (size_t)(R + 15) / 16; const size_t C = (size_t)1 << lc, N = (size_t)1 << ln; const int B = 1 << (ln - lc);
        NTT.prepare(lc); big_free(cw); cw = (V *)big_alloc<u8>(G * N * 64);
        std::vector<std::vector<u32>> cos((size_t)B); const u32 w = ::root(ln);
        for (int b = 1; b < B; b++) { cos[(size_t)b].resize(C); u32 g = fpow(w, (u64)b), a = R1; for (size_t j = 0; j < C; j++) { cos[(size_t)b][j] = a; a = fmul(a, g); } }
#pragma omp parallel for schedule(dynamic, 1) collapse(2)
        for (size_t g = 0; g < G; g++) for (int b = 0; b < B; b++) {
            V *a = col(g, (size_t)b << lc); RowSrc s[16]; for (int r = 0; r < 16; r++) if (16 * g + (size_t)r < (size_t)R) s[r] = src[16 * g + (size_t)r];
            for (size_t j = 0; j < C; j += 16) {
                V m[16]; for (int r = 0; r < 16; r++) { const RowSrc &q = s[r]; m[r] = j < q.na ? (q.a ? vld(q.a + j) : _mm512_setzero_si512()) : q.b ? vld(q.b + (j - q.na)) : _mm512_setzero_si512(); }
                transpose(m); for (int k = 0; k < 16; k++) a[j + (size_t)k] = b ? vmul(m[k], VSET(cos[(size_t)b][j + (size_t)k])) : m[k];
            }
            NTT.dif(a, lc);
        }
        hash();
    }
    static void transpose(V m[16]) {
        V t[16];
        for (int i = 0; i < 16; i += 2) { t[i] = _mm512_unpacklo_epi32(m[i], m[i + 1]); t[i + 1] = _mm512_unpackhi_epi32(m[i], m[i + 1]); }
        for (int i = 0; i < 16; i += 4) { m[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]); m[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]); m[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]); m[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]); }
        for (int i = 0; i < 4; i++) { t[i] = _mm512_shuffle_i32x4(m[i], m[i + 4], 0x88); t[i + 4] = _mm512_shuffle_i32x4(m[i], m[i + 4], 0xdd); t[i + 8] = _mm512_shuffle_i32x4(m[i + 8], m[i + 12], 0x88); t[i + 12] = _mm512_shuffle_i32x4(m[i + 8], m[i + 12], 0xdd); }
        for (int i = 0; i < 4; i++) { m[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88); m[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd); m[i + 4] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0x88); m[i + 12] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0xdd); }
    }
    void leaf(size_t i, u8 *out) const {                                  // canonical big-endian bytes of column i, padded up to a multiple of 64
        const V sw = _mm512_set4_epi32(0x0c0d0e0f, 0x08090a0b, 0x04050607, 0x00010203);
        for (size_t g = 0; g < G; g++) _mm512_storeu_si512(out + 64 * g, _mm512_shuffle_epi8(vfrM(_mm512_load_si512(col(g, i))), sw));
    }
    void hash() {
        const size_t N = (size_t)1 << ln, len = 4 * (size_t)R, st = (std::max(64 * G, len + 1) + 135) / 136 * 136 + 136; big_free(tree); tree = big_alloc<u8>(64 * N);
        u8 *lv = tree + 32 * N;                                    // heap order: node k has children 2k and 2k+1, leaves from N
#pragma omp parallel
        {
            std::vector<u8> b(8 * st);
#pragma omp for schedule(static)
            for (size_t i = 0; i < N; i += 8) { size_t c = std::min<size_t>(8, N - i); for (size_t j = 0; j < c; j++) leaf(i + j, b.data() + j * st); kk_rows8(b.data(), st, len, c, lv + 32 * i); cut(lv + 32 * i, c); }
        }
        build_nodes(tree, N); memcpy(root_, tree + 32, 32);
    }
    static void build_nodes(u8 *t, size_t N) {
        for (size_t n = N / 2; n >= 1; n /= 2) {
            const size_t bl = 512;
#pragma omp parallel for schedule(static) if (n > 2048)
            for (size_t s = 0; s < n; s += bl) { const size_t c = std::min(bl, n - s); kk_many(t + 64 * (n + s), 64, 64, c, t + 32 * (n + s), 0); cut(t + 32 * (n + s), c); }
        }
    }
};
// Multiproof for a sorted set of leaves, path by path from the left: leaf i climbs alone to the level where its subtree meets that of leaf i + 1
// and waits there; on the way it takes up the subtrees that wait for it. Siblings come in the order in which a verifier with a stack needs them.
static int mp_meet(const std::vector<u32> &ix, size_t i, int d) { return i + 1 < ix.size() ? 31 - __builtin_clz(ix[i] ^ ix[i + 1]) : d; }
static void mp_open(const u8 *tree, size_t N, const std::vector<u32> &ix, std::vector<u8> &out) {
    const int d = clog2(N); std::vector<int> wait;
    for (size_t i = 0; i < ix.size(); i++) {
        const int b = mp_meet(ix, i, d); int v = 0; auto climb = [&](int to) { for (; v < to; v++) { const u8 *s = tree + 32 * (((N + ix[i]) >> v) ^ 1); out.insert(out.end(), s, s + HB); } };
        while (!wait.empty() && wait.back() < b) { climb(wait.back()); v = wait.back() + 1; wait.pop_back(); } climb(b); wait.push_back(b);
    }
}
struct Rd {                                                              // proof reader
    const u8 *p, *e; bool bad = false; size_t left() const { return (size_t)(e - p); }
    const u8 *take(size_t n) { if ((size_t)(e - p) < n) { bad = true; static u8 z[65536]; return n <= sizeof z ? z : p; } const u8 *r = p; p += n; return r; }
    u32 f() { u32 v = get32(take(4)); if (v >= P) { bad = true; v = 0; } return toM(v); }
    E4 e4() { E4 r; for (int k = 0; k < 4; k++) r.c[k] = f(); return r; }
    u64 n8() { const u8 *b = take(8); u64 v = 0; for (int i = 0; i < 8; i++) v = v << 8 | b[i]; return v; }
};
static bool mp_check(const u8 *root, size_t N, const std::vector<u32> &ix, const std::vector<u8> &h, Rd &rd) {     // h: 32 bytes per index
    if (ix.empty()) return false; const int d = clog2(N); struct W { int lev; u8 h[32]; }; std::vector<W> wait; W c;
    for (size_t i = 0; i < ix.size(); i++) {
        const int b = mp_meet(ix, i, d); int v = 0; u8 m[64]; memcpy(c.h, &h[32 * i], 32); memset(m, 0, 64);
        auto climb = [&](int to) { for (; v < to; v++) { const int r = ix[i] >> v & 1 ? 32 : 0; memcpy(m + r, c.h, 32); memcpy(m + (32 - r), rd.take(HB), HB); memset(m + (32 - r) + HB, 0, 32 - HB); kk_hash(m, 64, c.h); cut(c.h); } };
        while (!wait.empty() && wait.back().lev < b) { climb(wait.back().lev); memcpy(m, wait.back().h, 32); memcpy(m + 32, c.h, 32); kk_hash(m, 64, c.h); cut(c.h); v = wait.back().lev + 1; wait.pop_back(); }
        climb(b); if (rd.bad) return false; c.lev = b; wait.push_back(c);
    }
    return !memcmp(c.h, root, 32);
}
// ---------------------------------------------------------------- rows over the extension
// Two rows share 32 bytes of a leaf. Read as a big-endian word, its even 32-bit pieces are the first row's coefficients, its odd ones the second
// row's, lowest coefficient at the bottom: a contract gets both elements, ready to multiply, with two masks. A row without a partner takes 16 bytes.
static inline void wide_at(int n, int b, int &j, int &e) { const int t = b / 8 * 2; if (t + 1 < n) { j = t + 1 - (b & 1); e = 3 - (b & 7) / 2; } else { j = t; e = 3 - (b & 3); } }      // base row b of 4 n: coefficient e of row j
static std::vector<E4> wide_read(const u32 *c, int n) { std::vector<E4> r((size_t)n); for (int b = 0; b < 4 * n; b++) { int j, e; wide_at(n, b, j, e); r[(size_t)j].c[e] = c[b]; } return r; }
struct Wr {                                                              // proof writer
    std::vector<u8> b;
    void raw(const void *p, size_t n) { b.insert(b.end(), (const u8 *)p, (const u8 *)p + n); }
    void e4(const E4 &a) { u8 o[16]; for (int k = 0; k < 4; k++) put32(o + 4 * k, frM(a.c[k])); raw(o, 16); }
    void n8(u64 v) { u8 o[8]; for (int i = 0; i < 8; i++) o[i] = (u8)(v >> (56 - 8 * i)); raw(o, 8); }
};
