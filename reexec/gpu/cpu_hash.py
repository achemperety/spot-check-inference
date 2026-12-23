"""What hashing the job on the CPU instead would cost: time of one v2 commitment of 383 rows with all cores, times 32 requests."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))
from ivl.engine import IntModel, Trace  # noqa: E402
from ivl.v2 import V2  # noqa: E402

m = IntModel(sys.argv[1])
tr, s, r = Trace(m, 384, x=False, ext=False), V2(m), np.random.default_rng(0)
for a, b in ((tr.K, 2048), (tr.V, 512), (tr.O, 512), (tr.HF, 512)):
    a[...] = r.integers(-b, b, a.shape)
s.commit(tr, 383)
t = []
for _ in range(9):
    a = time.perf_counter(); s.commit(tr, 383); t.append(time.perf_counter() - a)
res = {"cores": os.cpu_count(), "seconds_per_request": float(np.median(t)), "seconds_per_job_of_32": 32 * float(np.median(t)), "build": m.lib.ivl_build().decode() if hasattr(m.lib, "ivl_build") else None}
print(json.dumps(res))
if len(sys.argv) > 2:
    json.dump(res, open(sys.argv[2], "w"))
