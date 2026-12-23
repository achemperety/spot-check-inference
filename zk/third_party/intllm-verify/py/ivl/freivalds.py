"""Optional light verifier: checks a whole token column without holding the weights.

For every matrix W the verifier keeps one secret random vector r over F_p, p = 2^61 - 1, and the projection r W. The
provider adds the raw int32 accumulators a = W x to the opening. They are checked by <r, a> = <r W, x> (mod p), which a
wrong a passes with probability 1/p, and everything between the products is recomputed as usual. The provider must
never learn r, so this check convinces only the party that holds it: it can trigger a full check, not a dispute.
"""
import ctypes as C

import numpy as np

from . import tree as T
from .engine import ptr
from .tree import multiproof_root, pack, rice_dec, rice_enc, unpack
from .wire import Malformed, Reader, Recorder

P61 = (1 << 61) - 1
MATS = ("wo", "wg", "wu", "wd")


def _bind(lib):
    P, L = C.c_void_p, C.c_long
    lib.fr_dot32.argtypes = lib.fr_dot16.argtypes = [P, P, L]
    lib.fr_dot32.restype = lib.fr_dot16.restype = C.c_uint64
    lib.fr_project.argtypes = [P, L, L, P, P]
    lib.ivl_pm_given.argtypes = [P, C.c_int, P, C.c_int32] + [P] * 7
    return lib


class LightKey:
    """Secret vectors and projections: about 2 MB for TinyLlama, instead of 2.2 GB of weights."""

    def __init__(self, m, rng):
        lib = _bind(m.lib)
        self.r = {n: rng.integers(0, P61, max(m.d, m.f), dtype=np.uint64) for n in MATS}
        self.w = {}
        for l in range(m.L):
            for n in MATS:
                W = m.t[f"{n}.{l}"]
                p = np.empty(W.shape[1], np.uint64)
                lib.fr_project(ptr(W), W.shape[0], W.shape[1], ptr(self.r[n]), ptr(p))
                self.w[n, l] = p
        self.bytes = sum(p.nbytes for p in self.w.values()) + sum(r.nbytes for r in self.r.values())


def _acc_bytes(a):
    """Accumulators on the wire: low 10 bits raw, the rest Rice coded."""
    return pack((a & 1023).astype(np.int32), 10).tobytes() + rice_enc(a >> 10, 22)


def open_light(m, scheme, tree, tr, n, t, tokens):
    """Ordinary column opening plus the embedding row (the light client has no table) and all accumulators."""
    base = scheme.open(tree, tr, n, [("C", t, ())], tokens)
    x = m.embed([tokens[t]])
    out = []
    for l in range(m.L):
        o = np.ascontiguousarray(tr.O[l, t][None])
        accs = {}

        def mul(nm, v, rows):
            y = np.empty((1, rows), np.int32)
            W = m.t[f"{nm}.{l}"]
            m.lib.ivl_gemm(ptr(W), rows, W.shape[1], ptr(v), 1, ptr(y), rows)
            accs[nm] = y[0]
            return y[0]
        h, pq, xo = np.empty((1, m.d), np.int16), np.empty((1, m.f), np.int16), np.empty((1, m.d), np.int32)
        ao = mul("wo", o, m.d)
        z = np.zeros(m.f, np.int32)
        _bind(m.lib).ivl_pm_given(m.ref, l, ptr(x), int(tr.SO[l, t]), ptr(ao), ptr(z), ptr(z), ptr(z), ptr(h), ptr(pq), ptr(xo))
        ag, au = mul("wg", h, m.f), mul("wu", h, m.f)
        m.lib.ivl_pm_given(m.ref, l, ptr(x), int(tr.SO[l, t]), ptr(ao), ptr(ag), ptr(au), ptr(z), ptr(h), ptr(pq), ptr(xo))
        ad = mul("wd", pq, m.d)
        m.lib.ivl_pm_given(m.ref, l, ptr(x), int(tr.SO[l, t]), ptr(ao), ptr(ag), ptr(au), ptr(ad), ptr(h), ptr(pq), ptr(xo))
        x = xo.copy()
        out += [_acc_bytes(accs[k]) for k in MATS]
    return base, b"".join(out)


def verify_light(m, key, scheme, root, n, t, tokens, base, accs):
    """m is used for shapes, static shifts and tables only; no weight matrix is touched."""
    src, tau, lib = Reader(base, scheme.rice), scheme.tau(n), m.lib
    if len(tokens) != n + 1 or not 0 <= t < n or not 0 <= tokens[t] < m.V:
        return False
    try:
        scheme._read(src, [("C", t, ())])
    except Malformed:
        return False
    s = src.seen[("s", t)].astype(np.int32) & 255
    x, pos, S, H = m.embed([tokens[t]]), 0, [], []
    h, pq, xo = np.empty((1, m.d), np.int16), np.empty((1, m.f), np.int16), np.empty((1, m.d), np.int32)
    for l in range(m.L):
        a = {}
        for nm in MATS:
            k = m.d if nm in ("wo", "wd") else m.f
            nb = k * 10 // 8
            if pos + nb > len(accs):                    # the unpacker trusts its caller
                return False
            lo = unpack(accs[pos:pos + nb], k, 10, np.int32) & 1023
            r = rice_dec(accs, pos + nb, k, 22)
            if r is None:
                return False
            a[nm], pos = np.ascontiguousarray((r[0] << 10) + lo, np.int32), r[1]
        o = src.seen[("o", l, t)]
        lib.ivl_pm_given(m.ref, l, ptr(x), int(s[l]) >> 2, *(ptr(a[k]) for k in MATS), ptr(h), ptr(pq), ptr(xo))
        for nm, v in (("wo", o), ("wg", h), ("wu", h), ("wd", pq)):
            if lib.fr_dot32(ptr(key.r[nm]), ptr(a[nm]), len(a[nm])) != lib.fr_dot16(ptr(key.w[nm, l]), ptr(v), v.size):
                return False
        S.append(scheme.slot_o(tau, l, t, 0) + np.arange(m.KV))
        H.append(scheme.o_leaves(o[None], s[l:l + 1] >> 2, s[l:l + 1] & 3)[0])
        x, xo = xo, x
    hf = m.norm(np.ascontiguousarray(x))[0]
    S.append(scheme.slot_o(tau, m.L, t, 0) + np.arange(m.KV))
    H.append(src.seen[("h", t)])
    if not np.array_equal(scheme.o_leaves(hf, np.zeros(1, int), np.zeros(1, int))[0], H[-1]):
        return False
    k = T.merge_known(S, H)
    return k is not None and pos == len(accs) and multiproof_root(2, scheme.depth(n), scheme.ranges(n), k[0], k[1], src.rest()) == root
