"""Metric F2: exact integer reciprocal-RMS rule against the harness's float64 expression."""
import ctypes as C, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))
from ivl.engine import load_lib


def harness(S, d, sh):
    rms = np.sqrt(np.maximum(S, 1) / d) * 2.0 ** sh        # qfid/static_int.py, rmsnorm()
    inv = 1.0 / rms
    k = np.floor(np.log2(inv)) - 8
    return np.rint(inv / 2.0 ** k).astype(np.int64), k.astype(np.int64)


def ours(lib, S, d):
    m, k = C.c_int32(), C.c_int32()
    out = np.empty((len(S), 2), np.int64)
    for i, s in enumerate(S.tolist()):
        lib.ivl_rsqrt(s, d, C.byref(m), C.byref(k))
        out[i] = m.value, k.value
    return out[:, 0], out[:, 1]


def cases(d, n_random, seed=1):
    top = d * 512 * 512
    rng = np.random.default_rng(seed)
    b = {0, 1, 2, 3, d - 1, d, d + 1, top, top - 1}
    for m in range(256, 514):                 # S around every rounding boundary (2m-1)/2 of the mantissa, every exponent
        for j in range(-12, 8):
            num, den = d * 4 ** (9 - j) if j <= 9 else 0, (2 * m - 1) ** 2
            s0 = num // den
            b.update(s for s in range(s0 - 2, s0 + 4) if 0 <= s <= top)
    for e in range(-6, 12):                   # powers of four times d: exponent boundaries
        s0 = int(d * 4.0 ** e)
        b.update(s for s in range(s0 - 2, s0 + 3) if 0 <= s <= top)
    b = np.array(sorted(b), np.int64)
    r = np.concatenate([rng.integers(0, top + 1, n_random // 2), np.exp(rng.uniform(0, np.log(top), n_random - n_random // 2)).astype(np.int64)])
    return b, r


def run(lib, n_random=1_000_000, dims=(2048, 256)):
    res = {}
    for d in dims:
        b, r = cases(d, n_random if d == dims[0] else n_random // 10)
        S = np.concatenate([b, r])
        m, k = ours(lib, S, d)
        bad = 0
        for sh in range(0, 12):               # the shift enters the harness expression but only moves the exponent
            hm, hk = harness(S, d, sh)
            bad += int(np.count_nonzero((hm != m) | (hk != k - sh)))
        res[d] = {"boundary": len(b), "random": len(r), "shifts": 12, "mismatches": bad}
    return res


if __name__ == "__main__":
    r = run(load_lib(), int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000)
    print(r, "PASS" if not sum(v["mismatches"] for v in r.values()) else "FAIL")
