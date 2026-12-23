"""P1, P2, P4, S1, S2, B1, C1, X1, X2, X4 (with serving.json), X5 and the chain profile's proving time.
Requests of T tokens (T - 32 prompt, 32 generated), n = T - 1 committed positions; columns drawn from 1..n-1 with a fixed generator.
Every proof is verified; proofs are kept in bench/results/proofs for V1 (one thread, another process). Medians over repetitions."""
import os
import resource
import time

import numpy as np
from common import OUT, REAL, model, prompt_of, save, sz
from spotzk import protocol as pt

m = model()
rng = np.random.default_rng(2026)
PD = os.path.join(OUT, "proofs")
os.makedirs(PD, exist_ok=True)
res = dict(P1={}, B1={}, columns_accepted=0, columns_rejected=0, peak_rss_gb_after_first_proof=None)


def prove(pr, ver, reqs, cols, tag=None):
    for r in reqs:
        r.rq.used = 0
    t0 = time.perf_counter()
    out = pr.prove([r.rq for r in reqs], cols)
    wall = time.perf_counter() - t0
    if out is None:
        return None
    proof, roots = out
    t1 = time.perf_counter()
    ok = ver.verify(roots, [r.n for r in reqs], cols, proof, [0] * len(reqs))
    vt = time.perf_counter() - t1
    res["columns_accepted" if ok else "columns_rejected"] += len(cols)
    if tag:
        np.savez(os.path.join(PD, tag + ".npz"), proof=np.frombuffer(proof, np.uint8), roots=np.frombuffer(b"".join(roots), np.uint8),
                 ns=np.array([r.n for r in reqs]), cols=np.array(cols), pub=ver_pub[0]["pub"], cos=ver_pub[0]["cos"], sin=ver_pub[0]["sin"],
                 wroot=np.frombuffer(ver_pub[0]["wroot"], np.uint8))
    return dict(native_s=pr.sec, wall_s=wall, verify_s=vt, bytes=len(proof), accepted=bool(ok), times=dict(pr.times))


def column(s):
    t = int(rng.integers(1, min(s.n, 509)))                     # positions up to 508 (PROTOCOL.md 7.3)
    return s.column(t)


ver_pub = [None]
for T in (128, 64, 256, 512):
    pr = sz.Prover(m, "real", T=T, weights=os.path.join(REAL, "w"))
    ver_pub[0] = pr.public()
    ver = sz.Verifier(ver_pub[0])
    reqs = [pt.serve(m, prompt_of(i, T - 32), 32, T) for i in range(7)]
    com = []
    for s in reqs:                                                  # B1: the commitment made while serving
        pr.commit(s.rq)
        com.append(pr.commit_info["sec"])
    res["B1"][T] = dict(median_s=float(np.median(com[1:])), runs=com, rows=pr.commit_info["rows"], lc=pr.commit_info["lc"])
    prove(pr, ver, [reqs[0]], [column(reqs[0])])                    # warm-up: page cache of the weight codeword, allocations
    runs = []
    for k, s in enumerate(reqs[1:]):
        r = prove(pr, ver, [s], [column(s)], tag=f"client_T{T}_{k}")
        if r is None:
            continue
        runs.append(r)
        if res["peak_rss_gb_after_first_proof"] is None:
            res["peak_rss_gb_after_first_proof"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        print("P1", T, {k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items() if k_ != "times"}, flush=True)
    res["P1"][T] = dict(median_native_s=float(np.median([r["native_s"] for r in runs])), median_wall_s=float(np.median([r["wall_s"] for r in runs])),
                        median_bytes=float(np.median([r["bytes"] for r in runs])), runs=runs)
    if T == 128:
        # P2, X2: more columns of the same request in one proof
        s = reqs[1]
        res["P2"] = {}
        for B in (1, 2, 4, 8):
            rr = []
            for rep in range(3):
                ts = sorted(rng.choice(np.arange(1, s.n), B, replace=False))
                rr.append(prove(pr, ver, [s], [s.column(int(t)) for t in ts]))
            res["P2"][B] = dict(median_native_s=float(np.median([r["native_s"] for r in rr])), bytes=float(np.median([r["bytes"] for r in rr])), runs=rr)
            print("P2", B, res["P2"][B]["median_native_s"], flush=True)
        # X5: eight requests, one column each, one proof
        rr = []
        for rep in range(3):
            group = [pt.serve(m, prompt_of(20 + 8 * rep + j, T - 32), 32, T) for j in range(8)]
            cols = [(j, *column(g)[1:]) for j, g in enumerate(group)]
            rr.append(prove(pr, ver, group, cols))
        res["X5"] = dict(median_native_s=float(np.median([r["native_s"] for r in rr])), per_request_s=float(np.median([r["native_s"] for r in rr])) / 8, runs=rr)
        print("X5", res["X5"]["per_request_s"], flush=True)
    sz.lib().sz_free(sz.vp(pr.h))
    pr.h = None

# the chain profile: same commitments, rate 1/16 for the prover's own matrices, 28 bits of grinding
T = 128
pr = sz.Prover(m, "real-chain", T=T, weights=os.path.join(REAL, "w"))
ver_pub[0] = pr.public()
ver = sz.Verifier(ver_pub[0])
rr = []
for k in range(3):
    s = pt.serve(m, prompt_of(40 + k, T - 32), 32, T)
    rr.append(prove(pr, ver, [s], [column(s)], tag=f"chain_T{T}_{k}"))
    print("chain", {k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in rr[-1].items() if k_ != "times"}, flush=True)
res["chain"] = dict(median_native_s=float(np.median([r["native_s"] for r in rr])), median_bytes=float(np.median([r["bytes"] for r in rr])), runs=rr)
save("proving", res)
