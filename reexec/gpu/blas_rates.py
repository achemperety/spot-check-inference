"""What this card reaches with NVIDIA's own BLAS on the matrix shapes of the model: FP16 products (the least vLLM has to do) and
int8 products with int32 accumulation (one of the three the exact engine needs). Reference only; decides no verdict.
Prints and stores seconds for all 22 layers plus the LM head, at 32 and at 8,192 rows."""
import argparse
import ctypes as C
import glob
import json
import os
import time

import torch

SH = {"qkv": (2560, 2048), "o": (2048, 2048), "gate-up": (11264, 2048), "down": (2048, 5632)}
R16F, R8I, R32I, OP_N, OP_T, COMP_32F, COMP_32I = 2, 3, 10, 0, 1, 68, 72  # library_types.h, cublas_api.h


def blas():
    import importlib.util
    roots = [os.path.join(os.path.dirname(torch.__file__), "lib")] + [os.path.join(p, "cublas", "lib") for p in (importlib.util.find_spec("nvidia").submodule_search_locations if importlib.util.find_spec("nvidia") else [])]
    f = [g for r in roots for g in glob.glob(r + "/libcublas.so.*")] or glob.glob("/usr/local/cuda/lib64/libcublas.so.*")
    lib = C.CDLL(f[0])
    h = C.c_void_p()
    assert lib.cublasCreate_v2(C.byref(h)) == 0
    return lib, h, f[0]


def gemm(lib, h, kind, W, X, Y, M, N, K):
    a, b = (C.c_float(1.0), C.c_float(0.0)) if kind == "fp16" else (C.c_int(1), C.c_int(0))
    t, ot, ct = (R16F, R16F, COMP_32F) if kind == "fp16" else (R8I, R32I, COMP_32I)
    r = lib.cublasGemmEx(h, OP_T, OP_N, M, N, K, C.byref(a), C.c_void_p(W.data_ptr()), t, K, C.c_void_p(X.data_ptr()), t, K, C.byref(b), C.c_void_p(Y.data_ptr()), ot, M, ct, 99)        # CUBLAS_GEMM_DEFAULT_TENSOR_OP
    assert r == 0, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.cuda.set_device(a.dev)
    lib, h, name = blas()
    res = {"library": os.path.basename(name), "torch": torch.__version__}
    for kind in ("fp16", "int8"):
        dt = torch.float16 if kind == "fp16" else torch.int8
        big = lambda *s: (torch.randint(-16, 16, s, device="cuda", dtype=torch.int8)).to(dt)  # noqa: E731
        W = {k: [big(M, K) for _ in range(22 if kind == "fp16" else 11)] for k, (M, K) in SH.items()}   # distinct buffers: no layer finds its weights cached
        lm = big(32000, 2048)
        for N in (32, 8192):
            X = {K: big(N, K) for K in (2048, 5632)}
            Y = torch.empty((N, 32000 if N == 32 else 11264), dtype=torch.float16 if kind == "fp16" else torch.int32, device="cuda")

            def run():
                for l in range(22):
                    for k, (M, K) in SH.items():
                        gemm(lib, h, kind, W[k][l % len(W[k])], X[K], Y, M, N, K)
                if N == 32:
                    gemm(lib, h, kind, lm, X[2048], Y, 32000, N, 2048)
            reps = 60 if N == 32 else 3
            run(); torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                t = time.perf_counter()
                for _ in range(reps):
                    run()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) / reps)
            mac = N * (22 * sum(M * K for M, K in SH.values()) + (32000 * 2048 if N == 32 else 0))
            s = sorted(ts)[2]
            res[f"{kind} N={N}"] = {"seconds": s, "T_MAC_per_s": mac / s / 1e12, "GB_per_s_weights": mac / N * (2 if kind == "fp16" else 1) / s / 1e9}
            print(kind, N, res[f"{kind} N={N}"], flush=True)
        del W, lm
        torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


main()
