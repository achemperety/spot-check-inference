"""D1-D4: which columns of a cheating provider's request the committed model cannot prove. A column is caught when the witness
generator of the committed model refuses it because a committed key or value row, or the served next token, differs from what the
committed model computes. Requests of 96 prompt and 32 generated tokens (n = 127 committed positions, columns 1..126, T = 128);
the float draft uses the harness's reference continuation, which follows the full 128-token prompts: 128 + 32 tokens, T = 256."""
import sys
import time

import numpy as np
from common import model, save, sequences, sz
from spotzk import protocol as pt

from ivl.attacks import QKV, flip_attention, full_trace, run_model, single_token

NP = int(sys.argv[1]) if len(sys.argv) > 1 else 16              # prompts for the single-column attacks
ND = 4                                                          # prompts for the whole-model attacks
GEN, LAYER, AT = 32, 11, 16

m = model()
w4 = model("tinyllama_w4", fast=False)
L = m.L
pr = sz.Prover(m, "real", T=128)
pr256 = None
prompts, ref = sequences()
shift = m.variant([(m, (l + 1) % L) for l in range(L)])
one = m.variant([(w4 if l == LAYER else m, l) for l in range(L)])
qkv = m.variant([(w4, l, QKV) if l == LAYER else (m, l) for l in range(L)])
CAUGHT = ("key row differs", "value row differs", "next token is not the first largest logit")


def drafted(src, p, g, i):
    tk = run_model(src, m, p, g)[0] if src is not None else np.concatenate([prompts[i], ref[i, :g]]).astype(np.int32)
    return tk, full_trace(m, tk, len(tk) - 1)


ATT = {"A1 another model (layers shifted by one)": (ND, lambda p, g, i: run_model(shift, m, p, g)),
       "A2 4-bit weights": (ND, lambda p, g, i: run_model(w4, m, p, g)),
       "A3 one layer 4-bit": (ND, lambda p, g, i: run_model(one, m, p, g)),
       "A3q Q, K, V of one layer 4-bit": (ND, lambda p, g, i: run_model(qkv, m, p, g)),
       "A4 one generated token changed": (NP, lambda p, g, i: single_token(m, p, g, AT)[:2]),
       "A4c one attention output altered": (NP, lambda p, g, i: (lambda r: r and r[:2])(flip_attention(m, p, g, AT))),
       "A5 4-bit draft, honest pass": (NP, lambda p, g, i: drafted(w4, p, g, i)),
       "A5f float draft, honest pass": (NP, lambda p, g, i: drafted(None, p, g, i))}


def check(served, ts, pr):
    """0 consistent, 1 caught, 3 outside the circuit's range (honest-provider failure), per column; batches of 8, single columns on a refusal."""
    out = {}

    def run(cols):
        tt = np.array(cols, np.int32)
        oo = np.array([int(t + 1 >= served.plen) for t in cols], np.int32)
        q = served.rq
        return sz.lib().sz_check(sz.vp(pr.h), sz.ptr(served.tokens), sz.ptr(q.K), sz.ptr(q.V), served.n, q.Tmax, sz.ptr(tt), sz.ptr(oo), len(cols))
    for a in range(0, len(ts), 8):
        b = ts[a:a + 8]
        if len(b) == 8 and run(b) == 0:
            out.update({t: 0 for t in b})
            continue
        for t in b:
            r = run([t])
            if r == 0:
                out[t] = 0
            else:
                w = pr.msg()
                out[t] = 1 if any(c in w for c in CAUGHT) else 3
                if out[t] == 3:
                    print("   column", t, "outside range:", w, flush=True)
    return out


res, t0 = {}, time.time()
for name, (k, make) in ATT.items():
    rows = []
    for i in range(k):
        p = prompts[i].copy() if name.startswith("A5f") else prompts[i, :96].copy()
        if name.startswith("A5f") and pr256 is None:
            sz.lib().sz_free(sz.vp(pr.h)); pr.h = None
            pr256 = sz.Prover(m, "real", T=256)
        use = pr256 if name.startswith("A5f") else pr
        got = make(p, GEN, i)
        if not got:
            rows.append(dict(prompt=i, skipped=True))
            continue
        tk, tr = got
        s = pt.Served(tk, len(p), tr.K, tr.V)
        c = check(s, list(range(1, s.n)), use)
        bad = sorted(t for t, v in c.items() if v == 1)
        rng_ = sorted(t for t, v in c.items() if v == 3)
        hon = run_model(m, m, p, GEN)[0][len(p):] if name.startswith("A5") else None
        rows.append(dict(prompt=i, plen=len(p), columns=s.n - 1, caught=len(bad), outside=len(rng_), caught_at=bad[:20],
                         changed_tokens=int((tk[len(p):] != hon).sum()) if hon is not None else None))
        print(name, rows[-1], "%.0f s" % (time.time() - t0), flush=True)
    res[name] = rows
save("detection", dict(gen=GEN, layer=LAYER, at=AT, attacks=res))
