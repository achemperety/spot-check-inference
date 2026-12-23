// Question 1: other ways to bind the proof to the request root. Times, on random data of the right size:
//  - a plain Keccak-256 tree and a Poseidon2 tree over the key and value rows (commitment while serving);
//  - the sumchecks a layered (GKR) argument needs to prove those hashes inside the proof. No witness commitment, no wiring sums: a lower bound.
// Poseidon2 over KoalaBear, width 16, x^3, 8 external and 20 internal rounds; round constants are pseudo-random (they do not affect time).
#include "gkr.h"
#include <cstdio>
typedef V S16[16];
static u32 RCe[8][16], RCi[20], Di[16];
INL void m4(V *x) { V a = vadd(x[0], x[1]), b = vadd(x[2], x[3]), c = vadd(vadd(x[1], x[1]), b), d = vadd(vadd(x[3], x[3]), a), e = vadd(vadd(b, b), vadd(b, b)), f = vadd(vadd(a, a), vadd(a, a)); V t5 = vadd(d, f), t4 = vadd(c, e); x[0] = vadd(d, t4); x[1] = t4; x[2] = vadd(c, t5); x[3] = t5; }
INL void ext(V *s) { for (int i = 0; i < 16; i += 4) m4(s + i); V t[4]; for (int j = 0; j < 4; j++) t[j] = vadd(vadd(s[j], s[4 + j]), vadd(s[8 + j], s[12 + j])); for (int i = 0; i < 16; i++) s[i] = vadd(s[i], t[i & 3]); }
INL V cube(V x) { return vmul(vmul(x, x), x); }
static void poseidon2(V *s) {
    ext(s); for (int r = 0; r < 4; r++) { for (int i = 0; i < 16; i++) s[i] = cube(vadd(s[i], VSET(RCe[r][i]))); ext(s); }
    for (int r = 0; r < 20; r++) { s[0] = cube(vadd(s[0], VSET(RCi[r]))); V t = s[0]; for (int i = 1; i < 16; i++) t = vadd(t, s[i]); for (int i = 0; i < 16; i++) s[i] = vadd(t, vmul(s[i], VSET(Di[i]))); }
    for (int r = 4; r < 8; r++) { for (int i = 0; i < 16; i++) s[i] = cube(vadd(s[i], VSET(RCe[r][i]))); ext(s); }
}
// sumcheck over N points of eq(z, x) * prod of `deg` arrays (all rounds), the unit of work of every layer; returns seconds
static double sumcheck(size_t N, int deg) {
    const int n = clog2(N); std::vector<EA> f((size_t)deg); for (auto &a : f) { a.init(N);
#pragma omp parallel for
        for (size_t i = 0; i < N; i++) { u64 x = i * 0x9e3779b97f4a7c15ull; for (int k = 0; k < 4; k++) { x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ull; a.c[k][i] = (u32)(x >> 34) % P; } } }
    std::vector<E4> z((size_t)n, ei(12345)); const EqSplit eq(z.data(), n); double t = tnow(); E4 r = ei(7); volatile u32 sink = 0;
    for (int i = 0; i < n; i++) {
        const size_t h = N >> (i + 1); if (h < 16) break; const VE vr = eset(r); E4 acc[4] = {E0, E0, E0, E0};
#pragma omp parallel if (h > 1024)
        { VE s[5]; for (auto &x : s) x = vz();
#pragma omp for schedule(static) nowait
          for (size_t x = 0; x < h; x += 16) { const VE w = eld(eq.l.c, x & (((size_t)1 << std::min(eq.lo, std::max(4, n - i - 1))) - 1)); VE lo[5], d[5]; for (int j = 0; j < deg; j++) { lo[j] = eld(f[(size_t)j].c, x); d[j] = eld(f[(size_t)j].c, x + h) - lo[j]; } for (int e = 0; e < deg; e++) { VE p = w; for (int j = 0; j < deg; j++) { p = p * lo[j]; } s[e] = s[e] + p; for (int j = 0; j < deg; j++) lo[j] = lo[j] + d[j]; } }
#pragma omp critical
          for (int e = 0; e < std::min(deg, 4); e++) acc[e] += esum(s[e]); }
        sink = sink + acc[0].c[0]; r = r * r + acc[0];
#pragma omp parallel for schedule(static) if (h > 1024)
        for (size_t x = 0; x < h; x += 16) for (auto &a : f) { const VE l = eld(a.c, x); est(a.c, x, l + vr * (eld(a.c, x + h) - l)); }
    }
    return tnow() - t;
}
int main(int c, char **v) {
    const int T = c > 1 ? atoi(v[1]) : 127, L = 22, kv = 512; const size_t vals = (size_t)T * L * kv; for (auto &r : RCe) for (u32 &x : r) x = (u32)rand() % P; for (u32 &x : RCi) x = (u32)rand() % P; for (u32 &x : Di) x = (u32)rand() % P;
    // Keccak: 10-bit values in 2 bytes, one leaf per position, binary tree above
    std::vector<u8> raw(vals * 2, 7), dg(64 * 1024); double tk = 1e9; for (int k = 0; k < 5; k++) { double t = tnow(); kk_many(raw.data(), (size_t)L * kv * 2, (size_t)L * kv * 2, (size_t)T, dg.data() + 32 * 128, 1); for (int n = 64; n; n /= 2) kk_many(dg.data() + 64 * n, 64, 64, (size_t)n, dg.data() + 32 * n, 0); tk = std::min(tk, tnow() - t); }
    // Poseidon2 sponge, rate 8, three 10-bit values per element
    const size_t perms = (vals / 3 + 7) / 8 + 256, batches = (perms + 15) / 16; double tp = 1e9; V guard = _mm512_setzero_si512(); for (int k = 0; k < 5; k++) { double t = tnow();
#pragma omp parallel
        { V s[16]; for (int i = 0; i < 16; i++) s[i] = VSET(i + 1); V g = _mm512_setzero_si512();
#pragma omp for
          for (size_t b = 0; b < batches; b++) { s[0] = vadd(s[0], VSET(b & 1023)); poseidon2(s); g = _mm512_xor_si512(g, s[3]); }
#pragma omp critical
          guard = _mm512_xor_si512(guard, g); } tp = std::min(tp, tnow() - t); }
    // Poseidon2 in the proof: external rounds: 8 layers of 16 cubes per permutation; internal rounds: 20 layers of 1 cube, 15 values carried linearly
    const size_t Np = (size_t)1 << clog2(perms); double a = sumcheck(Np * 16, 3), b = sumcheck(Np, 3), gp = (8 * a + 20 * b) * (double)perms / (double)Np;
    // Keccak in the proof, bits as +-1: per round, column parity (320 products of 5), its mix (320 of 2), theta (1600 of 2), chi (1600 of 3)
    const size_t kperms = (size_t)T * (((size_t)L * kv * 2 + 136) / 136) + 128, M = 1 << 10; double k5 = sumcheck(M * 512, 5), k2 = sumcheck(M * 512, 2), t2 = sumcheck(M * 2048, 2), t3 = sumcheck(M * 2048, 3), gk = 24 * ((k5 + k2) * 320 / 512 + (t2 + t3) * 1600 / 2048) * (double)kperms / (double)M;
    printf("{\"positions\": %d, \"values\": %zu, \"keccak_tree_s\": %.6f, \"poseidon2_tree_s\": %.6f, \"poseidon2_perms\": %zu, \"poseidon2_proof_s\": %.4f, \"keccak_perms\": %zu, \"keccak_proof_s\": %.4f, \"guard\": %d}\n", T, vals, tk, tp, perms, gp, kperms, gk, _mm512_reduce_add_epi32(guard) & 1);
}
