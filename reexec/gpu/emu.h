/* A CPU emulator for the CUDA subset used in ivg.cu, so that the logic of every kernel is tested before it meets a GPU.
 *
 * Every CUDA thread is a fiber. Fibers of a block run in a random order between synchronisation points, shared memory is
 * filled with garbage before each block and has guard zones, warp operations insist that all 32 lanes execute the same
 * one. The FP16 product stops the program if a partial sum could exceed 2^24 in any order of addition, i.e. if an FP32
 * accumulator could round. What the emulator cannot show: the timing, the true memory model, and faults in the hardware or
 * in nvcc. */
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

#define __global__ static
#define __device__
#define __host__
#define __forceinline__ inline __attribute__((always_inline))
#define __restrict__ __restrict

struct dim3 { int x, y, z; dim3(int a = 1, int b = 1, int c = 1) : x(a), y(b), z(c) {} };
struct alignas(8) int2 { int x, y; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
static inline int2 make_int2(int a, int b) { return {a, b}; }
static inline uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
static inline int4 make_int4(int a, int b, int c, int d) { return {a, b, c, d}; }
static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }

extern "C" void emu_switch(void **save, void *load);
__asm__(".text\n.globl emu_switch\n.type emu_switch,@function\nemu_switch:\n"
        "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
        "movq %rsp,(%rdi)\nmovq %rsi,%rsp\n"
        "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");

namespace emu {
[[noreturn]] static inline void die(const char *s) { fprintf(stderr, "emulator: %s\n", s); abort(); }
enum { RUN = 0, WARP = 1, BLOCK = 2, DONE = 3 };
struct Warp { int n = 0; const void *op = nullptr; const void *arg[32]; alignas(16) uint8_t buf[32 * 16]; };
struct Fiber { void *sp; char *stack; int state, tid; Warp *w; };
struct Machine {
    std::vector<Fiber> f;
    std::vector<Warp> w;
    void *main_sp;
    std::function<void()> *body;
    dim3 bi, bd, gd;
    char *shared = nullptr;
    size_t shcap = 0;
    std::mt19937 rng{12345};
};
static thread_local Machine *M;
static thread_local Fiber *cur;
static const size_t STACK = 128 * 1024;

static inline void yield(int st) { Fiber *c = cur; c->state = st; emu_switch(&c->sp, M->main_sp); }
static void entry() { (*M->body)(); cur->state = DONE; void *dummy; emu_switch(&dummy, M->main_sp); die("resumed a finished thread"); }

/* rendezvous of one warp; the last lane to arrive runs `f(args)` */
template <class F> static inline void warp_op(const void *op, const void *arg, F f) {
    Fiber *c = cur;
    Warp *w = c->w;
    if (w->n && w->op != op) die("lanes of a warp execute different warp operations");
    w->op = op;
    w->arg[c->tid & 31] = arg;
    if (++w->n == 32) {
        f(w);
        w->n = 0;
        int base = c->tid & ~31;
        for (int i = 0; i < 32; i++) M->f[base + i].state = RUN;
    } else yield(WARP);
}

static void launch(dim3 g, int nt, size_t shb, std::function<void()> body) {
    if (nt % 32) die("block size must be a multiple of 32");
    if (nt > 1024 || shb > 65536) die("a block of this size does not fit a GPU");
    const long blocks = (long)g.x * g.y * g.z;
#pragma omp parallel
    {
        if (!M) M = new Machine;
        Machine &m = *M;
        while ((int)m.f.size() < nt) { Fiber x{}; x.stack = (char *)aligned_alloc(64, STACK); m.f.push_back(x); }
        if ((int)m.w.size() < nt / 32) m.w.resize(nt / 32);
        if (m.shcap < shb + 128) { free(m.shared); m.shcap = shb + 4096; m.shared = (char *)aligned_alloc(64, (m.shcap + 63) & ~63ul); }
        m.body = &body; m.bd = dim3(nt); m.gd = g;
        std::vector<int> order(nt);
#pragma omp for schedule(dynamic, 1)
        for (long b = 0; b < blocks; b++) {
            m.bi = dim3((int)(b % g.x), (int)(b / g.x % g.y), (int)(b / g.x / g.y));
            memset(m.shared, 0xA5 ^ (int)(b & 0x3f), shb + 128);
            for (int i = 0; i < nt; i++) {
                Fiber &x = m.f[i];
                x.tid = i; x.state = RUN; x.w = &m.w[i / 32]; x.w->n = 0;
                void **sp = (void **)(x.stack + STACK - 64);
                *--sp = nullptr;              /* keeps rsp = 8 mod 16 at entry */
                *--sp = (void *)&entry;
                for (int k = 0; k < 6; k++) *--sp = nullptr;
                x.sp = sp;
                order[i] = i;
            }
            /* random order of warps, and of lanes inside a warp */
            for (int i = nt / 32 - 1; i > 0; i--) { int j = (int)(m.rng() % (i + 1)); if (i != j) for (int k = 0; k < 32; k++) std::swap(order[i * 32 + k], order[j * 32 + k]); }
            for (int k = 0; k < nt; k += 32) for (int i = 31; i > 0; i--) std::swap(order[k + i], order[k + m.rng() % (i + 1)]);
            int done = 0;
            while (done < nt) {
                int ran = 0, atb = 0;
                done = 0;
                for (int o = 0; o < nt; o++) {
                    Fiber &x = m.f[order[o]];
                    if (x.state == RUN) { cur = &x; emu_switch(&m.main_sp, x.sp); ran++; }
                    atb += x.state == BLOCK; done += x.state == DONE;
                }
                if (!ran) {
                    if (atb && atb + done == nt) { for (int i = 0; i < nt; i++) if (m.f[i].state == BLOCK) m.f[i].state = RUN; }
                    else die("deadlock: lanes wait at different barriers");
                }
            }
            for (size_t i = shb; i < shb + 128; i++) if ((uint8_t)m.shared[i] != (uint8_t)(0xA5 ^ (int)(b & 0x3f))) die("write beyond shared memory");
        }
    }
}
template <class T> static inline T shfl(T v, int src) {
    static_assert(sizeof(T) <= 16, "");
    static const char op = 0;
    warp_op(&op, &v, [](Warp *w) { for (int i = 0; i < 32; i++) memcpy(w->buf + 16 * i, w->arg[i], sizeof(T)); });
    T r;
    memcpy(&r, cur->w->buf + 16 * (src & 31), sizeof(T));
    return r;
}
}  // namespace emu

#define threadIdx (dim3(emu::cur->tid, 0, 0))
#define blockIdx (emu::M->bi)
#define blockDim (emu::M->bd)
#define gridDim (emu::M->gd)
#define SHARED_BASE (emu::M->shared)
static inline void __syncthreads() { emu::yield(emu::BLOCK); }
static inline void __syncwarp() { static const char op = 0; emu::warp_op(&op, nullptr, [](emu::Warp *) {}); }
template <class T> static inline T __shfl_sync(unsigned, T v, int src) { return emu::shfl(v, src); }
template <class T> static inline T __shfl_xor_sync(unsigned, T v, int m) { return emu::shfl(v, (emu::cur->tid & 31) ^ m); }
static inline int __any_sync(unsigned, int p) {
    struct Arg { int p, r; } a{p, 0};
    static const char op = 0;
    emu::warp_op(&op, &a, [](emu::Warp *w) {
        int o = 0;
        for (int i = 0; i < 32; i++) o |= ((const Arg *)w->arg[i])->p != 0;
        for (int i = 0; i < 32; i++) ((Arg *)w->arg[i])->r = o;
    });
    return a.r;
}
static inline int atomicAdd(int *p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static inline unsigned atomicAnd(unsigned *p, unsigned v) { return __atomic_fetch_and(p, v, __ATOMIC_RELAXED); }
static inline unsigned atomicOr(unsigned *p, unsigned v) { return __atomic_fetch_or(p, v, __ATOMIC_RELAXED); }
static inline int __clz(int v) { return v ? __builtin_clz((unsigned)v) : 32; }

/* ---- the tensor-core instructions used in ivg.cu, with the register layouts of the PTX manual ---- */
static inline void mma_s8(int *c, unsigned a, unsigned b) {
    struct Arg { int *c; unsigned a, b; } arg{c, a, b};
    static const char op = 0;
    emu::warp_op(&op, &arg, [](emu::Warp *w) {
        int A[8][16], B[16][8];
        for (int t = 0; t < 32; t++) {
            const Arg *g = (const Arg *)w->arg[t];
            for (int j = 0; j < 4; j++) { A[t / 4][4 * (t % 4) + j] = (int8_t)(g->a >> (8 * j)); B[4 * (t % 4) + j][t / 4] = (int8_t)(g->b >> (8 * j)); }
        }
        for (int t = 0; t < 32; t++) for (int i = 0; i < 2; i++) {
            int s = 0;
            for (int k = 0; k < 16; k++) s += A[t / 4][k] * B[k][2 * (t % 4) + i];
            int *p = ((const Arg *)w->arg[t])->c + i;
            *p = (int)((unsigned)*p + (unsigned)s);
        }
    });
}
static inline float half_value(unsigned h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? ldexpf((float)(1024 + m), e - 25) : ldexpf((float)m, -24);
    return h & 0x8000 ? -v : v;
}
static inline unsigned half_bits(float v) { /* of an integer below 2048 in magnitude, or NaN */
    if (v != v) return 0x7e00;
    const int a = abs((int)v);
    if ((float)(int)v != v || a > 2047) emu::die("FP16 result is not a small integer");
    if (!a) return 0;
    const int e = 31 - __builtin_clz(a);
    return (v < 0 ? 0x8000u : 0u) | (unsigned)(e + 15) << 10 | ((unsigned)a << (10 - e) & 1023u);
}
static inline unsigned hsub2(unsigned a, unsigned b) {
    return half_bits(half_value(a & 0xffff) - half_value(b & 0xffff)) | half_bits(half_value(a >> 16) - half_value(b >> 16)) << 16;
}
static inline void mma_f16(float *c, unsigned a0, unsigned a1, unsigned b) {
    struct Arg { float *c; unsigned a0, a1, b; } arg{c, a0, a1, b};
    static const char op = 0;
    emu::warp_op(&op, &arg, [](emu::Warp *w) {
        float A[16][8], B[8][8];
        for (int t = 0; t < 32; t++) {
            const Arg *g = (const Arg *)w->arg[t];
            for (int j = 0; j < 2; j++) {
                A[t / 4][2 * (t % 4) + j] = half_value((g->a0 >> (16 * j)) & 0xffff);
                A[t / 4 + 8][2 * (t % 4) + j] = half_value((g->a1 >> (16 * j)) & 0xffff);
                B[2 * (t % 4) + j][t / 4] = half_value((g->b >> (16 * j)) & 0xffff);
            }
        }
        for (int t = 0; t < 32; t++) for (int i = 0; i < 4; i++) {
            float *p = ((const Arg *)w->arg[t])->c + i;
            float s = *p, up = 0, dn = 0; /* the largest and the smallest sum of any subset of the eight products */
            for (int k = 0; k < 8; k++) { const float x = A[t / 4 + 8 * (i / 2)][k] * B[k][2 * (t % 4) + i % 2]; s += x; (x > 0 ? up : dn) += x; }
            if (*p + up > 16777216.0f || *p + dn < -16777216.0f) emu::die("an FP32 accumulator could round"); /* never for NaN: tokens that do not exist */
            *p = s;
        }
    });
}
