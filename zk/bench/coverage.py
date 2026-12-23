"""C6: which columns of the harness prompts can the circuit not express?"""
from common import *  # noqa: F401,F403
from common import np, pt, save, sequences, sz, time, model, os, REAL
import ctypes as C
from ivl.engine import F_LM_ALL, ptr

m = model()
pr = sz.Prover(m, "real", T=256)
p, g = sequences()
seq = np.concatenate([p, g], 1)
T = seq.shape[1]
bad, reasons, t0 = [], {}, time.time()
for i in range(len(seq)):
    tr = sz.core.Trace(m, T, x=False, ext=False)
    tok = np.ascontiguousarray(seq[i])
    tr.forward(tok, F_LM_ALL)
    nx = np.ascontiguousarray(tr.ARG[:T], np.int32)
    code = np.zeros(T, np.int32)
    n = sz.lib().sz_coverage(sz.vp(pr.h), ptr(tok), ptr(nx), ptr(tr.K), ptr(tr.V), T, T, 1, T, ptr(code))
    if n:
        for w in pr.msg().split(";")[:-1]:
            reasons[w] = reasons.get(w, 0) + 1
        bad += [(i, int(t)) for t in np.nonzero(code)[0]]
    if i % 8 == 7:
        print(i + 1, "prompts", (i + 1) * (T - 1), "columns", len(bad), "not provable", reasons, "%.0f s" % (time.time() - t0), flush=True)
save("coverage", dict(columns=len(seq) * (T - 1), bad=bad, reasons=reasons, rows_compared=len(seq) * (T - 1) * 2 * m.L * m.KV * 64))
