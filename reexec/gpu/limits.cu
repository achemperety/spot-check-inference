/* What the card itself can sustain, for the question what limits the speed: tensor cores fed from registers only (FP16 and int8), and
 * reads from memory and from the L2 cache; and what a launch costs. Every loop runs for some seconds; clock and power are sampled
 * meanwhile. Prints JSON.
 *   nvcc -arch=sm_75 -O3 -std=c++17 gpu/limits.cu -o limits && ./limits 0 */
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>
#include <atomic>
typedef uint32_t u32;
#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA: %s, line %d\n", cudaGetErrorString(_e), __LINE__); exit(1); } } while (0)
enum { ACC = 8 };
/* operands are 10-bit integers (FP16) or digits (int8) that change from step to step, as in the real kernels */
__global__ void k_f16(int it, u32 *out) {
    float c[ACC][4];
    u32 a[4][2], b[4];
    for (int i = 0; i < ACC; i++) for (int j = 0; j < 4; j++) c[i][j] = 0;
    for (int i = 0; i < 4; i++) {
        u32 h = (threadIdx.x + 1) * 2654435761u * (i + 3) ^ blockIdx.x * 40503u, x[3];
        for (int j = 0; j < 3; j++) { /* two integers of 10 bits as FP16 numbers, see Fp16::unpack in ivg.cu */
            asm("sub.f16x2 %0, %1, %2;" : "=r"(x[j]) : "r"((h & 0x03ff03ffu) | 0x64006400u), "r"(0x66006600u));
            h = h * 1664525u + 1013904223u;
        }
        a[i][0] = x[0]; a[i][1] = x[1]; b[i] = x[2];
    }
    for (int n = 0; n < it; n++) {
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int i = 0; i < ACC; i++)
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[k][0]), "r"(a[k][1]), "r"(b[(k + i) & 3]));
    }
    float s = 0;
    for (int i = 0; i < ACC; i++) for (int j = 0; j < 4; j++) s += c[i][j];
    out[blockIdx.x * blockDim.x + threadIdx.x] = *(u32 *)&s;
}
__global__ void k_i8(int it, u32 *out) {
    int c[ACC][2];
    u32 a[4], b[4];
    for (int i = 0; i < ACC; i++) c[i][0] = c[i][1] = 0;
    for (int i = 0; i < 4; i++) { u32 h = (threadIdx.x + 1) * 2654435761u * (i + 3) ^ blockIdx.x * 40503u; a[i] = h & 0x3f3f3f3fu; b[i] = (h * 1664525u + 1013904223u) & 0x3f3f3f3fu; }
    for (int n = 0; n < it; n++) {
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
            for (int i = 0; i < ACC; i++)
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+r"(c[i][0]), "+r"(c[i][1]) : "r"(a[k]), "r"(b[(k + i) & 3]));
    }
    int s = 0;
    for (int i = 0; i < ACC; i++) s += c[i][0] + c[i][1];
    out[blockIdx.x * blockDim.x + threadIdx.x] = (u32)s;
}
/* blocks read disjoint slices of n words of 16 bytes, reps times, each time the slice of their neighbour, so that nothing is in L1 */
__global__ void k_read(const uint4 *__restrict__ p, size_t n, int reps, u32 *out) {
    const size_t T = (size_t)gridDim.x * blockDim.x;
    u32 s = 0;
    for (int r = 0; r < reps; r++) {
        const size_t t = (size_t)((blockIdx.x + r) % gridDim.x) * blockDim.x + threadIdx.x;
        for (size_t i = t; i + 3 * T < n; i += 4 * T) {
            const uint4 a = p[i], b = p[i + T], c = p[i + 2 * T], d = p[i + 3 * T];
            s += a.x ^ b.y ^ c.z ^ d.w ^ a.w ^ b.z ^ c.y ^ d.x ^ (u32)r;
        }
    }
    out[(size_t)blockIdx.x * blockDim.x + threadIdx.x] = s;
}
__global__ void k_null(u32 *out) { if (blockIdx.x == 1u << 30) out[0] = 1; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char **argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    const double secs = argc > 2 ? atof(argv[2]) : 6;
    CK(cudaSetDevice(dev));
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, dev));
    const int SM = p.multiProcessorCount;
    u32 *out; uint4 *buf;
    const size_t big = (size_t)1 << 30;
    CK(cudaMalloc(&out, 4 * 1024 * 1024)); CK(cudaMalloc(&buf, big)); CK(cudaMemset(buf, 37, big));
    printf("{\"device\": \"%s\", \"sm\": %d", p.name, SM);
    auto smi = [&](std::atomic<bool> &stop, std::vector<std::pair<double, double>> &v) {
        while (!stop) {
            char cmd[200], line[200];
            snprintf(cmd, sizeof cmd, "nvidia-smi --id=%d --query-gpu=clocks.sm,power.draw --format=csv,noheader,nounits", dev);
            FILE *f = popen(cmd, "r");
            double c, w;
            if (f) { if (fgets(line, sizeof line, f) && sscanf(line, "%lf, %lf", &c, &w) == 2) v.push_back({c, w}); pclose(f); }
        }
    };
    auto run = [&](const char *name, const char *unit, double per_call, auto launch) {
        launch(); CK(cudaDeviceSynchronize());
        std::atomic<bool> stop{false};
        std::vector<std::pair<double, double>> v;
        const double w0 = now();
        while (now() - w0 < secs / 2) { launch(); CK(cudaDeviceSynchronize()); } /* reach the steady clock first */
        std::thread t([&] { smi(stop, v); });
        const double t0 = now();
        long n = 0;
        while (now() - t0 < secs) { launch(); CK(cudaDeviceSynchronize()); n++; }
        const double dt = now() - t0;
        stop = true; t.join();
        std::vector<double> c, w;
        for (auto &x : v) { c.push_back(x.first); w.push_back(x.second); }
        std::sort(c.begin(), c.end()); std::sort(w.begin(), w.end());
        printf(", \"%s\": {\"%s\": %.3f, \"clock_mhz\": %.0f, \"power_w\": %.1f}", name, unit, n * per_call / dt * 1e-12, c.empty() ? 0 : c[c.size() / 2], w.empty() ? 0 : w[w.size() / 2]);
        fflush(stdout);
    };
    const int bl = SM * 2, th = 256, it = 20000; /* 16 warps per SM */
    const double mma = (double)bl * (th / 32) * it * 4 * ACC * 1024;
    run("tensor cores, FP16", "T_MAC_per_s", mma, [&] { k_f16<<<bl, th>>>(it, out); });
    run("tensor cores, int8", "T_MAC_per_s", mma, [&] { k_i8<<<bl, th>>>(it, out); });
    const size_t n = big / 16, T4 = (size_t)SM * 4 * 256 * 4, T1 = (size_t)SM * 512 * 4, small = 2 * T1; /* 2.6 MB stay in the L2 cache */
    run("memory read", "TB_per_s", (double)(n / T4 * T4) * 16, [&] { k_read<<<SM * 4, 256>>>(buf, n, 1, out); });
    run("L2 read", "TB_per_s", (double)small * 16 * 2000, [&] { k_read<<<SM, 512>>>(buf, small, 2000, out); });
    { /* empty kernels in a chain, each waiting for the one before: time per kernel, and the part of it the host spends */
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        double host = 0, all = 0;
        const int K = 1000, R = 200;
        for (int r = -20; r < R; r++) {
            const double t0 = now();
            for (int i = 0; i < K; i++) k_null<<<dim3(128), 128, 0, st>>>(out);
            const double t1 = now();
            CK(cudaStreamSynchronize(st));
            if (r >= 0) { host += t1 - t0; all += now() - t0; }
        }
        printf(", \"empty kernel, 128 blocks\": {\"us_per_launch\": %.3f, \"host_us_per_launch\": %.3f}", all / K / R * 1e6, host / K / R * 1e6);
    }
    printf("}\n");
}
