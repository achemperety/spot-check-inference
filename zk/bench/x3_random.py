"""X3: proving time of one column as a function of model size, measured on random-weight models of at most 0.1 G weights built by the
prototype's exporter (same recipe as the real model), T = 128. Records the shape and the time of every part of the prover, so that a
formula fitted on these models can be compared with the real model's measured P1 (analysis in tools/report_tables.py)."""
import os
import shutil
import sys
import time

import numpy as np
from common import ROOT, prompt_of, save, sz
from spotzk import protocol as pt

sys.path.insert(0, os.path.join(ROOT, "tools"))
import random_model  # noqa: E402

WORK = os.environ.get("SPOT_X3", os.path.join(ROOT, "data", "x3"))
MODELS = [("r1", 4000, 512, 1536, 2, 8, 4), ("r2", 8000, 512, 1536, 6, 8, 4), ("r3", 8000, 1024, 2560, 4, 16, 4),
          ("r4", 4000, 1024, 2560, 6, 16, 4), ("r5", 2000, 2048, 5632, 2, 32, 4)]
res = {}
for name, V, D, I, L, NH, KV in MODELS:
    d = os.path.join(WORK, name)
    t0 = time.time()
    path = random_model.make(name, V, D, I, L, NH, KV, d)
    m = sz.load_model(path)
    m.accelerate(1)
    weights = L * (2 * D * D + 2 * KV * 64 * D + 3 * I * D) + 2 * V * D
    base = sz.Prover(m, "real", T=128, lc=15, ln=17)          # rows of 2^15 cells: small witness matrices need rows enough for the request's fold
    K = sz.core.shape(base.h)["weight_coeffs"]
    lnw = int(np.ceil(np.log2(K))) + 2
    sz.lib().sz_free(sz.vp(base.h))
    pr = sz.Prover(m, "real", T=128, lnw=lnw, lc=15, ln=17)
    wd = os.path.join(d, "w")
    t1 = time.time()
    pr.make_weights(wd)
    make_s = time.time() - t1
    pr.load_weights(wd)
    ver = sz.Verifier(pr.public())
    sh = sz.core.shape(pr.h)
    rng = np.random.default_rng(7)
    runs = []
    for i in range(4):
        s = pt.serve(m, prompt_of(i, 96) % V, 32, 128)
        s.rq.used = 0
        col = s.column(int(rng.integers(1, s.n)))
        proof, roots = pr.prove([s.rq], [col])
        ok = ver.verify(roots, [s.n], [col], proof, [0])
        if i:
            runs.append(dict(native_s=pr.sec, bytes=len(proof), accepted=bool(ok), times=dict(pr.times)))
    res[name] = dict(V=V, D=D, I=I, L=L, NH=NH, KV=KV, weights=weights, lnw=lnw, lc=15, shape=sh, weight_commitment_s=make_s,
                     median_native_s=float(np.median([r["native_s"] for r in runs])), runs=runs)
    print(name, weights, res[name]["median_native_s"], "accepted", all(r["accepted"] for r in runs), "%.0f s" % (time.time() - t0), flush=True)
    sz.lib().sz_free(sz.vp(pr.h))
    del m
    shutil.rmtree(wd, ignore_errors=True)                     # the codeword is large; the model file stays
save("x3_random", res)
