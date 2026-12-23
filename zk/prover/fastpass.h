// The weight pass on AMX. Weights are kept as (low byte, two high bits packed four to a byte) of w + 512, the embedding as three bytes
// of x + 2^23; the challenge values are cut into four signed byte digits per coordinate. 1.25 bytes are read per weight.
#pragma once
#include "pass.h"
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__AMX_INT8__)
#ifndef PFD
#define PFD 5120
#endif
struct FastPass {
    const WeightView &wv; const Pub &p; const Tiles &tl; size_t u, jb, rb; std::vector<size_t> off; u8 *buf = 0; size_t bytes = 0; bool ok = false;
    explicit FastPass(const WeightView &w) : wv(w), p(w.p), tl(w.tl), u((size_t)w.p.u), jb(u / 16), rb(u / 64) {}
    FastPass(const FastPass &) = delete; ~FastPass() { free(buf); }
    int nint() const { return tl.NI; } bool emb(int i) const { return i >= tl.L * tl.per + tl.nlm; } int lmrow(int i) const { i -= tl.L * tl.per; return i >= 0 && i < tl.nlm ? i / p.du : -1; }
    bool prepare() {
        if (u < 64 || syscall(SYS_arch_prctl, 0x1023, 18)) return false;
        off.resize((size_t)nint() + 1); for (int i = 0; i < nint(); i++) off[(size_t)i + 1] = off[(size_t)i] + jb * rb * (emb(i) ? 3072 : 1280); bytes = off.back(); buf = (u8 *)aligned_alloc(2 << 20, (bytes + (2 << 20)) & ~(size_t)((2 << 20) - 1)); madvise(buf, bytes, 14); std::atomic<bool> good{true};
#pragma omp parallel
        {
            std::vector<int32_t> t(u * u);
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < nint(); i++) {
                wv.tile(i, t.data()); const int lr = lmrow(i); if (lr >= 0) for (size_t r = 0; r < u && lr * (int)u + (int)r < p.V; r++) for (size_t j = 0; j < u; j++) t[r * u + j] >>= wv.m.c_lm[(size_t)lr * u + r];
                u8 *o = buf + off[(size_t)i]; const bool e = emb(i);
                for (size_t J = 0; J < jb; J++) for (size_t R = 0; R < rb; R++, o += e ? 3072 : 1280) { if (!e) memset(o + 1024, 0, 256);
                    for (size_t q = 0; q < 16; q++) for (size_t j = 0; j < 16; j++) for (size_t k = 0; k < 4; k++) { const int32_t x = t[(R * 64 + 4 * q + k) * u + J * 16 + j]; const size_t z = q * 64 + j * 4 + k;
                        if (e) { const u32 v = (u32)(x + (1 << 23)); if (x < -(1 << 23) || x >= 1 << 23) good = false; o[z] = (u8)v; o[1024 + z] = (u8)(v >> 8); o[2048 + z] = (u8)(v >> 16); }
                        else { const u32 v = (u32)(x + 512); if (v > 1023) good = false; o[z] = (u8)v; o[1024 + (q / 4) * 64 + j * 4 + k] |= (u8)((v >> 8) << (2 * (q % 4))); } } }
            }
        }
        return ok = good;
    }
    void digits(const E4 *ez, int8_t *a, E4 &sum) const {                 // [rb][16 = 4 coordinates x 4 digits][64]
        sum = E0; for (size_t r = 0; r < u; r++) { sum += ez[r]; for (int k = 0; k < 4; k++) { i64 v = ez[r].c[k]; for (int d = 0; d < 4; d++) { int g = d < 3 ? (int)(int8_t)(v & 255) : (int)v; a[(r / 64) * 1024 + (size_t)(4 * k + d) * 64 + r % 64] = (int8_t)g; v = (v - g) >> 8; } } }
    }
    void run(const E4 *ez, EA &VT) const {
        struct alignas(64) Cfg { u8 pal = 1, start = 0, res[14] = {0}; u16 cb[16] = {0}; u8 rows[16] = {0}; } cfg; for (int i = 0; i < 6; i++) { cfg.cb[i] = 64; cfg.rows[i] = 16; }
        const int nl = p.Vu; std::vector<int8_t> dg0((size_t)(nl + 1) * rb * 1024 + 64); int8_t *dg = (int8_t *)(((uintptr_t)dg0.data() + 63) & ~(uintptr_t)63); std::vector<E4> sm((size_t)nl + 1);
#pragma omp parallel for schedule(static)
        for (int s = 0; s <= nl; s++) { std::vector<E4> e(ez, ez + u); if (s < nl) for (size_t r = 0; r < u && (size_t)s * u + r < (size_t)p.V; r++) e[r] = mulb(e[r], fpow2(wv.m.c_lm[(size_t)s * u + r])); digits(e.data(), dg + (size_t)s * rb * 1024, sm[(size_t)s]); }
#pragma omp parallel
        {
            __asm__ volatile("" ::: "memory"); _tile_loadconfig(&cfg); alignas(64) u8 hb[1024]; alignas(64) i32 c[3][256]; const __m512i m3 = _mm512_set1_epi8(3); const V p8 = VSET(toM(256)); std::vector<u32> mt(u * u);
#pragma omp for schedule(dynamic, 8)
            for (int i = 0; i < tl.N; i++) {
                if (i >= nint()) { wv.fieldtile(i, mt.data()); for (size_t j = 0; j < u; j += 16) { VE s = vz(); for (size_t r = 0; r < u; r++) s = s + vemb(eset(ez[r]), vld(mt.data() + r * u + j)); est(VT.c, (size_t)i * u + j, s); } continue; }
                const u8 *b = buf + off[(size_t)i]; const bool e = emb(i); const int lr = lmrow(i); const size_t s = (size_t)(lr >= 0 ? lr : nl); const int8_t *a = dg + s * rb * 1024; const E4 cor = mulb(sm[s], fint(e ? -(1 << 23) : -512));
                for (size_t J = 0; J < jb; J++) {
                    _tile_zero(0); _tile_zero(1); if (e) _tile_zero(5);
                    for (size_t R = 0; R < rb; R++, b += e ? 3072 : 1280) {
                        for (int q = 0; q < (e ? 48 : 20); q++) _mm_prefetch((const char *)b + PFD + 64 * q, _MM_HINT_T0);
                        _tile_loadd(2, a + R * 1024, 64); _tile_loadd(3, b, 64); _tile_dpbsud(0, 2, 3);
                        if (e) { _tile_loadd(4, b + 1024, 64); _tile_dpbsud(1, 2, 4); _tile_loadd(4, b + 2048, 64); _tile_dpbsud(5, 2, 4); continue; }
                        for (int q = 0; q < 4; q++) { const __m512i x = _mm512_load_si512(b + 1024 + 64 * q); _mm512_store_si512(hb + 256 * q, _mm512_and_si512(x, m3)); _mm512_store_si512(hb + 256 * q + 64, _mm512_and_si512(_mm512_srli_epi16(x, 2), m3)); _mm512_store_si512(hb + 256 * q + 128, _mm512_and_si512(_mm512_srli_epi16(x, 4), m3)); _mm512_store_si512(hb + 256 * q + 192, _mm512_and_si512(_mm512_srli_epi16(x, 6), m3)); }
                        __asm__ volatile("" ::: "memory"); _tile_loadd(4, hb, 64); _tile_dpbsud(1, 2, 4);              // gcc does not know that tile loads read memory
                    }
                    _tile_stored(0, c[0], 64); _tile_stored(1, c[1], 64); if (e) _tile_stored(5, c[2], 64);
                    auto fld = [](V x) { return _mm512_mask_add_epi32(x, _mm512_movepi32_mask(x), x, VSET(P)); };
                    for (int k = 0; k < 4; k++) {                         // digits of the challenge, then planes of the weights, by Horner
                        V r = _mm512_setzero_si512();
                        for (int d = 3; d >= 0; d--) { V t = _mm512_add_epi32(_mm512_load_si512(c[0] + (4 * k + d) * 16), _mm512_slli_epi32(_mm512_load_si512(c[1] + (4 * k + d) * 16), 8)); if (e) t = fld(_mm512_load_si512(c[0] + (4 * k + d) * 16)); else t = fld(t);
                            if (e) t = vadd(t, vmul(vadd(fld(_mm512_load_si512(c[1] + (4 * k + d) * 16)), vmul(fld(_mm512_load_si512(c[2] + (4 * k + d) * 16)), p8)), p8)); r = d == 3 ? t : vadd(vmul(r, p8), t); }
                        vst(VT.c[k] + (size_t)i * u + J * 16, vadd(r, VSET(cor.c[k])));
                    }
                }
            }
            _tile_release();
        }
    }
};
#else
struct FastPass { explicit FastPass(const WeightView &) {} size_t bytes = 0; bool ok = false; bool prepare() { return false; } void run(const E4 *, EA &) const {} };
#endif
