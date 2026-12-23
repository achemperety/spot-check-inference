"""V1: the client's verification time with one thread, on the proofs that proving.py kept. Medians of 5 checks per proof."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import glob  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
from common import OUT, save, sz  # noqa: E402

res = {}
for f in sorted(glob.glob(os.path.join(OUT, "proofs", "*.npz"))):
    z = np.load(f)
    ver = sz.Verifier(dict(pub=z["pub"], cos=z["cos"], sin=z["sin"], wroot=z["wroot"].tobytes()))
    roots = [z["roots"][32 * i:32 * i + 32].tobytes() for i in range(len(z["ns"]))]
    cols = [tuple(int(x) for x in c) for c in z["cols"]]
    proof = z["proof"].tobytes()
    ts, ok = [], True
    for _ in range(5):
        t0 = time.perf_counter()
        ok &= bool(ver.verify(roots, [int(n) for n in z["ns"]], cols, proof, [0] * len(roots)))
        ts.append(time.perf_counter() - t0)
    res[os.path.basename(f)[:-4]] = dict(median_s=float(np.median(ts)), accepted=ok, bytes=len(proof))
    print(os.path.basename(f), res[os.path.basename(f)[:-4]], flush=True)
save("verify1", res)
