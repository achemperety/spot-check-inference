"""Check C1: every GPU kernel against a CPU reference, on random operands and on the extremes.

  python gpu/test_kernels.py --lib gpu/libivg_emu.so --model data/tiny/tiny.imodel            (emulator)
  python gpu/test_kernels.py --lib libivg_cuda.so --model tinyllama.imodel --dev 0 --full     (GPU, every shape and row count)

The references are the functions of the CPU engine where it has them (norm, rotation, attention, activation through ivl_pm's
parts) and otherwise 64-bit formulas written out in this file. Prints one line per group and a JSON summary; exit code 1 if any
integer differs."""
import argparse
import ctypes as C
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
sys.path.insert(0, HERE)
import ivg  # noqa: E402
from ivl.engine import IntModel, ptr  # noqa: E402


def rs(v, k):
    """round(v / 2^k) in 64 bits, elementwise, any sign of k"""
    v, k = np.asarray(v, np.int64), np.asarray(k, np.int64)
    kp = np.maximum(k, 1)
    return np.where(k > 0, (v + (np.int64(1) << (kp - 1))) >> kp, v * (np.int64(1) << np.maximum(-k, 0)))


def sat(v, b):
    return np.clip(v, -(1 << (b - 1)), (1 << (b - 1)) - 1)


class Tests:
    def __init__(self, a):
        self.lib, self.m, self.full = ivg.load(a.lib), IntModel(a.model), a.full
        self.rng, self.res, self.bad = np.random.default_rng(a.seed), {}, 0
        self.maxrows = a.maxrows
        self.g = ivg.Gpu(self.m, self.lib, a.dev, B=2, Tmax=512, maxrows=self.maxrows, maxlm=min(self.maxrows, 4096), formats=7)
        self.variants, self.pairs, self.cases, self.only, self.kinds = a.variants, a.pairs, [], tuple(a.only.split(",")), a.kinds

    def note(self, group, bad, cells):
        r = self.res.setdefault(group, {"cases": 0, "integers": 0, "differing": 0})
        r["cases"] += 1; r["integers"] += int(cells); r["differing"] += int(bad)
        self.bad += int(bad)

    # ---- scalar rules (host build of the same source)
    def scalars(self):
        L, E = self.lib, self.m.lib
        r = self.rng
        for _ in range(20000):
            hi, lo = sorted(int(x) >> int(r.integers(0, 31)) for x in r.integers(-2**31, 2**31, 2))[::-1]
            b = int(r.choice([10, 12]))
            self.note("scalar minshift", L.ivg_h_minshift(hi, lo, b) != E.ivl_minshift(hi, lo, b), 1)
        for v in [1, 2, 3, 511, 512, 513, 1023, 1024, 2**30, 2**31 - 1]:
            for a, c in ((v, 0), (0, -v), (v, -v), (0, -v - 1 if v < 2**31 - 1 else -v)):
                for b in (10, 12):
                    self.note("scalar minshift", L.ivg_h_minshift(a, c, b) != E.ivl_minshift(a, c, b), 1)
        m1, k1, m2, k2 = C.c_int(), C.c_int(), C.c_int(), C.c_int()
        S = np.concatenate([r.integers(0, 2**31, 20000), 2 ** r.integers(0, 31, 5000), [0, 1, 2, 3, 2047, 2048, 2049, 2**29, 2**31 - 1], np.arange(8192)])
        for s in S:
            for d in (self.m.d,):
                L.ivg_h_rsqrt(int(s), d, C.byref(m1), C.byref(k1)); E.ivl_rsqrt(C.c_int64(int(s)), C.c_int64(d), C.byref(m2), C.byref(k2))
                self.note("scalar rsqrt", (m1.value, k1.value) != (m2.value, k2.value), 2)
        for _ in range(20000):
            a, k = int(r.integers(-2**31, 2**31)) >> int(r.integers(0, 32)), int(r.integers(-31, 40))
            b = int(r.choice([10, 12, 20, 30]))
            self.note("scalar shift", L.ivg_h_rs(a, k, -(1 << (b - 1)), (1 << (b - 1)) - 1) != int(sat(rs(a, k), b)), 1)
        for _ in range(60000):
            D = 2 * int(r.integers(1, 512 * 4096 + 1))
            tot = D // 2
            e = int(r.integers(0, min(4096, tot) + 1))
            for num in (e * 8192 + tot, (e * 8192 + tot) // D * D, max((e * 8192 + tot) // D * D - 1, 0)):
                self.note("scalar division", L.ivg_h_div(num, D) != num // D, 1)

    # ---- matrix products
    def operands(self, N, K, how, W=None):
        r = self.rng
        if how == "random":
            return r.integers(-512, 512, (N, K), np.int16)
        if how == "max":
            return np.full((N, K), 511, np.int16)
        if how == "min":
            return np.full((N, K), -512, np.int16)
        if how == "sign":       # largest possible |sum|: the sign pattern of one weight row
            s = np.where(W[r.integers(0, len(W), N)] >= 0, 511, -512).astype(np.int16)
            s[1::2] = -1 - s[1::2]
            return s
        if how == "window":     # sums as close to 2^24 as the rules for emptying the FP32 accumulators allow: x = a w on one window
            thr, x = np.empty(((len(W) + 15) // 16, 8), np.int32), np.zeros((N, K), np.int16)
            self.lib.ivg_interval(self.g.c, *self.at, ptr(thr))
            for n in range(N):
                j, m = int(r.integers(1, 8)), int(r.integers(0, len(W)))
                L = 64 << j
                a = 16 * int(r.integers(0, max(K - L, 0) // 16 + 1))
                w = np.zeros(K)
                w[a:a + L] = W[m, a:a + L]
                most = max((w[b:b + 256]**2).sum() for b in range(0, K, 256))       # what info[].x is made of
                x[n] = np.clip(np.trunc(w * np.sqrt(min(float(thr[m // 16, j]), 2.0**30) / max(1.0, most))), -511, 511) * r.choice([-1, 1])
            return x
        if how == "ramp":       # x = a w for whole rows and many sizes of a: sums that grow steadily, from harmless to far above 2^24 (k_long)
            w = W[r.integers(0, len(W), N)].astype(np.float64)
            a = np.exp(r.uniform(np.log(0.02), np.log(5), (N, 1)))
            return np.clip(np.rint(a * w + r.normal(0, 3, w.shape)), -512, 511).astype(np.int16) * r.choice([-1, 1], (N, 1)).astype(np.int16)
        if how == "level":      # sums as large as the bound of a doubled window allows (k_long): x = a w, where w is among the rows of largest norm
            big = np.stack([(W[:, b:b + 256].astype(np.float64)**2).sum(1) for b in range(0, K, 256)]).max(0)
            m = np.argsort(big)[-max(1, len(W) // 20):][r.integers(0, max(1, len(W) // 20), N)]
            a = 9.7e6 / 2**int(r.integers(0, 6)) / np.sqrt(big.max() * big[m])
            return np.clip(np.trunc(a[:, None] * W[m]), -511, 511).astype(np.int16) * r.choice([-1, 1], (N, 1)).astype(np.int16)
        if how == "small":      # tokens of moderate norm, for which the longer windows are used
            return np.clip(np.rint(r.normal(0, r.uniform(5, 150), (N, K))), -512, 511).astype(np.int16)
        x = np.zeros((N, K), np.int16)      # one-hot
        x[np.arange(N), r.integers(0, K, N)] = r.choice([-512, 511], N)
        return x

    def gemm(self, short=False):
        """every matrix shape with the kernels set by tune(); short: a few row counts, the same operands for every kernel"""
        if short and self.cases:
            for q in self.cases:
                self.check(q)
            return
        m = self.m
        Ns = [1, 17, 32, 70] if short else [1, 2, 15, 16, 17, 32, 33, 64, 70] + ([5, 8, 31, 48, 65, 127, 128, 129, 255, 256, 1000, 2049] if self.full else [])
        layers = [0] if short else sorted({0, m.L - 1} | ({m.L // 2} if self.full else set()))
        mats = [q for q in [(k, l) for k in range(4) for l in layers] + [(4, 0)] if q[0] in self.kinds]
        for kind, l in mats:
            names = ("lm",) if kind == 4 else ivg.KINDS[kind]
            W = np.concatenate([m.t[n if kind == 4 else f"{n}.{l}"] for n in names]).astype(np.int64)
            c = np.concatenate([m.t[ivg.CK[n] if kind == 4 else f"{ivg.CK[n]}.{l}"] for n in names]).astype(np.int64)
            self.at = (kind, l)
            for N in Ns + ([self.maxrows] if self.full and not short and kind == 2 and l == 0 else []):
                hows = ["random", "max", "min", "sign", "onehot", "small", "window", "ramp", "level"] if N in (1, 17, 32, 33, 70) else ["random", "window", "ramp", "level"]
                if N > self.maxrows or kind == 4 and N > self.g.maxlm:
                    continue
                for how in hows:
                    q = self.case(kind, l, W, c, self.operands(N, W.shape[1], how, W), how)
                    self.check(q)
                    if short:
                        self.cases.append(q)

    def acc(self, W, X):
        """exact products by float64 (sums below 2^53)"""
        if getattr(self, "_key", None) is not W:
            self._key, self._wf = W, W.astype(np.float64)
        return (X.astype(np.float64) @ self._wf.T).astype(np.int64)

    def case(self, kind, l, W, c, X, how):
        """operands, exponents, what is added, and the expected result: (kind, l, X, e, mode, sh, x0, ref)"""
        N, M, r = len(X), len(W), self.rng
        A = self.acc(W, X)
        assert np.abs(A).max() < 2**31
        if kind in (0, 2):
            e = r.integers(-12, 1, N).astype(np.int32)
            if how != "random":
                e[:] = int(r.integers(-45, -15) if how == "sign" else r.integers(-12, 14))         # also shifts of 0 and below, and above 32
            return kind, l, X, e, 0, 0, None, sat(rs(A, c[None] - e[:, None]), 10).astype(np.int32)
        if kind in (1, 3):
            s, sh = r.integers(0, r.choice([6, 20]), N).astype(np.int32), int(r.integers(-1, 6))      # up to 5: right shifts only
            x0 = r.integers(-2**19, 2**19, (N, M), np.int32)
            if how in ("max", "min"):
                x0[:] = 2**19 - 1 if how == "max" else -2**19
            return kind, l, X, s, 1, sh, x0, sat(rs(x0, sh) + rs(A, c[None] - s[:, None]), 20).astype(np.int32)
        return kind, l, X, np.zeros(N, np.int32), 2, 0, None, np.argmax(A << c[None], axis=1).astype(np.int32)      # numpy returns the first maximum

    def alike(self):
        """matrices whose rows are nearly the same: then all sums of a token are large together, and the lists of k_long run full"""
        m, r = self.m, self.rng
        for v in LONGSUM:
            self.g.tune(small=v, large=v)
            for kind in (1, 2, 3):
                names = ivg.KINDS[kind]
                W0, c0 = [m.t[f"{n}.0"] for n in names], [m.t[f"{ivg.CK[n]}.0"] for n in names]
                row = r.integers(-200, 201, W0[0].shape[1])
                W = [np.clip(row * r.choice([-1, 1], (len(w), 1)) + r.integers(-60, 61, w.shape), -512, 511).astype(np.int16) for w in W0]
                self.g._matrix(kind, 0, W, c0)
                Wa, c = np.concatenate(W).astype(np.int64), np.concatenate(c0).astype(np.int64)
                for N in (17, 70, 128):
                    a = np.exp(r.uniform(np.log(0.1), np.log(3), (N, 1)))
                    self.check(self.case(kind, 0, Wa, c, np.clip(np.rint(a * row), -512, 511).astype(np.int16), "random"), "products of nearly equal rows")
                self.g._matrix(kind, 0, W0, c0)

    def plain(self):
        """the yardstick without emptying must be the same product: equal wherever no sum can pass 2^24"""
        m = self.m
        for v in PLAIN:
            self.g.tune(small=v, large=v)
            for kind in range(5):
                names = ("lm",) if kind == 4 else ivg.KINDS[kind]
                W = np.concatenate([m.t[n if kind == 4 else f"{n}.0"] for n in names]).astype(np.int64)
                c = np.concatenate([m.t[ivg.CK[n] if kind == 4 else f"{ivg.CK[n]}.0"] for n in names]).astype(np.int64)
                for N in (1, 32, 70):
                    X = self.rng.integers(-8, 9, (N, W.shape[1]), np.int16)
                    assert (np.abs(W).sum(1) * 8).max() <= 2**24
                    self.check(self.case(kind, 0, W, c, X, "random"), "plain FP16 products, small operands")

    def check(self, q, name=None):
        kind, l, X, e, mode, sh, x0, ref = q
        out = np.empty_like(ref)
        assert self.lib.ivg_test_gemm(self.g.c, kind, l, len(X), ptr(X), ptr(e), mode, sh, None if x0 is None else ptr(x0), ptr(out)) == 0
        self.note(name or f"gemm {('qkv', 'o', 'gate-up', 'down', 'lm')[kind]}", (out != ref).sum(), ref.size)

    def lm_ties(self):
        """all-equal logits and planted equal maxima: the lowest index must win"""
        m = self.m
        K, V = m.d, m.V
        for N in (1, 17, 33):
            out = np.empty(N, np.int32)
            X = np.zeros((N, K), np.int16)              # every logit is 0
            assert self.lib.ivg_test_gemm(self.g.c, 4, 0, N, ptr(X), ptr(np.zeros(N, np.int32)), 2, 0, None, ptr(out)) == 0
            self.note("argmax ties", (out != 0).sum(), N)
        W, c = m.t["lm"].copy(), m.t["c_lm"].copy()
        r = self.rng
        for trial in range(4):                          # duplicate one row at several places with the same shift
            w2, c2 = W.copy(), c.copy()
            idx = np.sort(r.choice(V, 7, replace=False))
            row = r.integers(-512, 512, K).astype(np.int16)
            w2[idx], c2[idx] = row, int(c.max()) + (trial & 1)
            self.g._matrix(4, 0, [w2], [c2])
            X = np.stack([np.clip(np.sign(row) * 511, -512, 511)] * 3 + [r.integers(-512, 512, K)] * 2).astype(np.int16)
            out = np.empty(len(X), np.int32)
            assert self.lib.ivg_test_gemm(self.g.c, 4, 0, len(X), ptr(X), ptr(np.zeros(len(X), np.int32)), 2, 0, None, ptr(out)) == 0
            ref = np.argmax(self.acc(w2.astype(np.int64), X) << c2.astype(np.int64)[None], axis=1)
            assert (ref[:3] == idx[0]).all()
            self.note("argmax ties", (out != ref).sum(), len(X))
        self.g._matrix(4, 0, [W], [c])

    # ---- row functions
    def o_rows(self, a):
        """requantised attention rows and their exponents from the CPU engine"""
        o, s, g = np.empty(a.shape, np.int16), np.empty(len(a), np.int32), C.c_int32()
        a = np.ascontiguousarray(a, np.int32)
        for i in range(len(a)):
            s[i] = self.m.lib.ivl_o_row(self.m.ref, a[i].ctypes.data_as(C.c_void_p), o[i].ctypes.data_as(C.c_void_p), None, C.byref(g))
        return o, s

    def rows(self):
        m, r, lib = self.m, self.rng, self.lib
        for N in (1, 3, 16, 17, 40):
            for how in range(8):
                x = r.integers(-2**19, 2**19, (N, m.d), np.int32) >> r.integers(0, 19, (N, 1), np.int32)
                if how == 1: x[:] = 0
                if how == 2: x[:] = 2**19 - 1
                if how == 3: x[:] = -2**19
                if how == 4: x[:] = 0; x[np.arange(N), r.integers(0, m.d, N)] = r.choice([-2**19, 2**19 - 1, 1, -1], N)
                if how == 5: x = np.sign(x) * (2**19 - 1)
                if how == 6: x[:] = r.integers(-3, 4, x.shape)
                h2, e2 = m.norm(x)
                for fmt in (0, 1, 2):
                    h, e = np.empty_like(x), np.empty(N, np.int32)
                    lib.ivg_test_rows(self.g.c, 0, fmt, 0, N, ptr(x), ptr(h), ptr(e))
                    self.note("norm", (h != h2).sum() + (e != e2).sum(), h.size + N)
        od, KV = m.od, m.KV
        for N in (1, 17, 40):
            for how in range(7):
                a = r.integers(-2**21, 2**21, (N, od), np.int32) >> r.integers(0, 21, (N, 1), np.int32)
                if how == 1: a[:] = 0
                if how == 2: a[:] = 2**21
                if how == 3: a[:] = -2**21
                if how == 4: a = r.integers(-512, 512, a.shape).astype(np.int32)        # no shift needed
                if how == 5: a = r.integers(-300, 300, a.shape).astype(np.int32); a[np.arange(N), r.integers(0, od, N)] = r.choice([-513, -512, 511, 512, 40000], N)
                if how == 6: a = np.repeat(r.integers(-2**20, 2**20, (N, od // KV), np.int32), KV, 0).reshape(N, od)   # equal groups: the lowest one
                o2, s2 = self.o_rows(a)
                for fmt in (0, 1, 2):
                    o, s = np.empty_like(a), np.empty(N, np.int32)
                    lib.ivg_test_rows(self.g.c, 1, fmt, 0, N, ptr(a), ptr(o), ptr(s))
                    self.note("attention output row", (o != o2).sum() + (s != s2).sum(), o.size + N)
        hb = m.hdr["cfg"]["had_block"]
        for l in (0, m.L - 1):
            tab = m.t[f"silu.{l}"].astype(np.int64)
            for N in (1, 17, 33):
                for how in range(4):
                    y = r.integers(-512, 512, (N, 2 * m.f), np.int32)
                    if how == 1: y[:] = 511
                    if how == 2: y[:, :m.f] = 511; y[:, m.f:] = -512
                    if how == 3: y[:] = 0; y[:, 5] = 100; y[:, m.f + 5] = 3
                    p = (tab[y[:, :m.f] + 512] * y[:, m.f:]).reshape(N, -1, hb)
                    n = 1
                    while n < hb:                                   # Hadamard transform, written out
                        p = p.reshape(N, -1, 2, n)
                        p = np.concatenate([p[:, :, :1] + p[:, :, 1:], p[:, :, :1] - p[:, :, 1:]], 2)
                        n *= 2
                    p = p.reshape(N, m.f)
                    s2 = np.array([m.lib.ivl_minshift(int(v.max()), int(v.min()), 10) for v in p], np.int32)
                    for fmt in (0, 1, 2):
                        q, s = np.empty((N, m.f), np.int32), np.empty(N, np.int32)
                        lib.ivg_test_rows(self.g.c, 2, fmt, l, N, ptr(y), ptr(q), ptr(s))
                        self.note("activation and block transform", (q != rs(p, s2[:, None])).sum() + (s != s2).sum(), q.size + N)

    # ---- rotation, cache, attention
    def attention(self, mode):
        """mode 0: all rows at once, as in a prefill; 1, 2, 4: row after row, as in decode steps, with that many warps per head group"""
        m, r = self.m, self.rng
        M = (m.H + 2 * m.KV) * 64
        for l in sorted({0, m.L - 1}):
            q_ = m.hdr["layers"][l]
            for N, how in [(1, 0), (2, 1), (16, 0), (17, 2), (33, 0), (64, 3), (100, 0)] + ([(128, 4), (257, 0), (512, 0), (512, 3), (400, 2)] if self.full else [(300, 0), (512, 4)] if self.m.L < 4 else []):
                y = r.integers(-512, 512, (N, M), np.int16)
                if how == 1: y[:] = 511
                if how == 2: y[:] = -512
                if how == 3: y[:, :] = y[:1, :]                       # equal keys: a flat softmax
                if how == 4: y = (y >> 6).astype(np.int16)
                fmt = int(r.integers(0, 3))
                q, k, v, av, o, so = (np.empty(s, np.int32) for s in ((N, m.H, 64), (m.KV, N, 64), (m.KV, N, 64), (N, m.od), (N, m.od), (N,)))
                assert self.lib.ivg_test_attn(self.g.c, l, N, ptr(y), mode, fmt, ptr(q), ptr(k), ptr(v), ptr(av), ptr(o), ptr(so)) == 0
                Y = y.reshape(N, -1, 64).astype(np.int64)
                cs, sn = m.t["cos"][:N, None].astype(np.int64), m.t["sin"][:N, None].astype(np.int64)
                a = np.concatenate([Y[..., :32] * cs[..., :32] - Y[..., 32:] * sn[..., :32], Y[..., 32:] * cs[..., 32:] + Y[..., :32] * sn[..., 32:]], -1)
                q2 = sat(rs(a[:, :m.H], q_["sh_rq"]), 12)
                k2 = sat(rs(a[:, m.H:m.H + m.KV], q_["sh_rk"]), 12).transpose(1, 0, 2)
                v2 = Y[:, m.H + m.KV:].transpose(1, 0, 2)
                self.note("rotation and caches", (q != q2).sum() + (k != k2).sum() + (v != v2).sum(), q.size + k.size + v.size)
                ref = m.attn_rows(l, np.arange(N), q2.astype(np.int16).reshape(N, -1), np.ascontiguousarray(k2.astype(np.int16)), np.ascontiguousarray(v2.astype(np.int16)))
                self.note("attention (scores, softmax, mix)", (av != ref).sum(), av.size)
                o2, s2 = self.o_rows(ref)
                self.note("attention output row", (o != o2).sum() + (so != s2).sum(), o.size + N)

    # ---- leaf packing and the hash tree
    def pack(self, v, tail):
        """one leaf message: gd fields of 10 bits, then the tail fields, most significant bit first (SPEC.md section 3), from Python integers"""
        n = 0
        for x in list(v) + list(tail):
            n = n << 10 | (int(x) & 1023)
        b = 10 * (len(v) + 4)
        return n.to_bytes(b // 8, "big")

    def capture(self):
        m, r = self.m, self.rng
        stride = (m.gd * 10 // 8 + 5 + 7) & ~7
        for N in (1, 5):
            for how in range(3):
                x = r.integers(-2**19, 2**19, (N, m.d), np.int32) >> (3 * how)
                a = r.integers(-2**21, 2**21, (N, m.od), np.int32) >> (6 * how)
                for what, inp in ((0, x), (1, a)):
                    msg = np.zeros((N, 4, stride), np.uint8)
                    assert self.lib.ivg_test_capture(self.g.c, what, N, ptr(inp), ptr(msg)) == stride
                    for i in range(N):
                        if what == 0:
                            row, tail = m.norm(inp[i:i + 1])[0][0], (0, 0, 0, 0)
                        else:
                            row, g2 = np.empty(m.od, np.int16), C.c_int32()
                            s = m.lib.ivl_o_row(m.ref, inp[i].ctypes.data_as(C.c_void_p), row.ctypes.data_as(C.c_void_p), None, C.byref(g2))
                            tail = (s, g2.value, 0, 0)
                        for p in range(m.KV):
                            want = self.pack(row[p * m.gd:(p + 1) * m.gd], tail)
                            got = msg[i, p].tobytes()
                            self.note("leaf messages", sum(u != v for u, v in zip(got, want + bytes(stride - len(want)))), stride)

    def tree(self):
        """roots of random traces against the CPU commitment, for many row counts, one and two requests at a time"""
        from ivl.engine import Trace
        from ivl.tree import LIB
        from ivl.v2 import V2
        m, r = self.m, self.rng
        s, stride, body = V2(m), (m.gd * 10 // 8 + 5 + 7) & ~7, m.gd * 10 // 8
        ns = [1, 2, 4, 5, 16, 17, 100] + ([3, 15, 63, 64, 65, 255, 256, 257, 383, 511, 512] if self.full else [])
        for n in ns:
            ref = []
            for slot in (0, 1):
                tr = Trace(m, n, x=False, ext=False)
                for a, b in ((tr.K, 2048), (tr.V, 512), (tr.O, 512), (tr.HF, 512)):
                    a[...] = r.integers(-b, b, a.shape)
                    if slot:
                        a.reshape(-1)[:7] = [b - 1, -b, -1, 0, 1, b - 1, -b]
                tr.SO[...] = r.integers(0, 32, tr.SO.shape); tr.GS[...] = r.integers(0, m.KV, tr.GS.shape)
                rows = np.concatenate([tr.O.reshape(m.L * n, m.od), tr.HF.reshape(n, m.od)]).reshape(-1, m.gd)
                tail = np.zeros((len(rows), 4), np.int16)
                tail[:m.L * n * m.KV, 0], tail[:m.L * n * m.KV, 1] = np.repeat(tr.SO.reshape(-1), m.KV), np.repeat(tr.GS.reshape(-1), m.KV)
                msg = np.zeros(((m.L + 1) * n, 4, stride), np.uint8)
                buf = np.zeros(stride + 64, np.uint8)
                for i in range(len(rows)):
                    LIB.cm_pack16(ptr(rows[i]), C.c_long(m.gd), 10, ptr(buf)); LIB.cm_pack16(ptr(tail[i]), C.c_long(4), 10, C.c_void_p(buf.ctypes.data + body))
                    msg[i // m.KV, i % m.KV, :body + 5] = buf[:body + 5]
                assert self.lib.ivg_test_load(self.g.c, slot, n, ptr(np.ascontiguousarray(tr.K)), ptr(np.ascontiguousarray(tr.V)), ptr(msg[:m.L * n]), ptr(np.ascontiguousarray(msg[m.L * n:]))) == 0
                ref.append(s.commit(tr, n).root.hex())
            for slots in ([0], [1], [1, 0]):
                got = self.g.roots(slots, n)
                self.note("hash tree (roots)", sum(a != ref[q] for a, q in zip(got, slots)), len(slots))

    def run(self):
        t0 = time.time()
        jobs = [("scalars", self.scalars), ("rows", self.rows)] + [(f"attention, mode {k}", lambda k=k: self.attention(k)) for k in (0, 1, 2, 4)]
        jobs += [("leaf messages", self.capture), ("hash tree", self.tree), ("lm ties", self.lm_ties)]
        for small, large in self.pairs:                     # as in serving: one kernel up to 32 rows, one above; every row count
            def f(small=small, large=large):
                self.g.tune(small=small, large=large)
                self.gemm()
            jobs.append((f"gemm {small} {large}", f))
        for v in self.variants:                             # every other compiled matrix kernel on a few row counts
            def f(v=v):
                self.g.tune(small=v, large=v)
                self.gemm(short=True)
            jobs.append((f"gemm {v}, short", f))
        if self.variants:
            jobs += [("nearly equal rows", self.alike), ("plain FP16, small operands", self.plain)]
        for name, f in jobs:
            if not name.startswith(self.only):
                continue
            t = time.time()
            f()
            print(f"{name:28s} {time.time() - t:7.1f} s   differing so far: {self.bad}", flush=True)
        print(json.dumps(self.res, indent=1))
        return {"build": self.lib.ivg_build().decode(), "groups": self.res, "differing": self.bad, "seconds": time.time() - t0, "full": self.full}


PAIRS = [(ivg.settings()["small"], ivg.settings()["large"])]                    # the kernels in use
VARIANTS = [[0, 1, 2, 4, 1, 1, 3], [0, 1, 2, 1, 1, 4, 3], [0, 1, 2, 2, 1, 4, 3], [0, 1, 2, 2, 1, 1, 3], [0, 2, 2, 4, 2, 1, 0], [0, 2, 2, 4, 2, 1, 3],
            [1, 1, 2, 4, 1, 1, 3], [1, 1, 2, 1, 1, 4, 3], [1, 1, 2, 2, 1, 4, 3], [1, 1, 2, 4, 1, 4, 3], [1, 1, 2, 4, 1, 2, 3], [1, 1, 2, 2, 1, 2, 3], [1, 1, 2, 1, 1, 1, 3], [1, 1, 2, 1, 1, 2, 3],
            [1, 2, 2, 4, 1, 1, 3], [1, 2, 2, 2, 1, 1, 3], [1, 2, 2, 1, 1, 4, 3], [1, 2, 2, 2, 1, 4, 3], [1, 2, 2, 1, 1, 2, 3], [1, 2, 2, 2, 1, 2, 3],
            [1, 2, 2, 4, 1, 1, 4], [1, 2, 2, 2, 1, 1, 4], [1, 2, 2, 1, 1, 4, 4], [1, 2, 2, 2, 1, 4, 4], [1, 2, 2, 2, 1, 2, 4],
            [1, 4, 2, 2, 1, 1, 4], [1, 4, 2, 1, 1, 1, 4], [1, 4, 2, 1, 1, 2, 4], [1, 4, 2, 1, 1, 4, 4], [1, 4, 2, 2, 1, 1, 0], [1, 4, 2, 1, 1, 1, 0], [1, 4, 2, 1, 1, 2, 0], [1, 4, 2, 1, 1, 4, 0],
            [1, 2, 4, 4, 2, 1, 0], [1, 2, 4, 4, 2, 1, 1], [1, 2, 4, 4, 1, 1, 0], [1, 4, 4, 4, 2, 1, 5], [1, 4, 4, 4, 1, 1, 5], [1, 4, 4, 2, 2, 1, 5]]
LONGSUM = [v for v in VARIANTS if v[6] == 5]
PLAIN = [[2, 1, 2, 4, 1, 1, 3], [2, 1, 2, 1, 1, 4, 3], [2, 1, 2, 2, 1, 4, 3], [2, 2, 4, 4, 2, 1, 0], [2, 2, 4, 4, 2, 1, 1], [2, 4, 4, 4, 2, 1, 0]]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--maxrows", type=int, default=2304)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--pairs", type=json.loads, default=PAIRS)
    ap.add_argument("--variants", type=json.loads, default=VARIANTS)
    ap.add_argument("--only", default="", help="names of the tests to run start with one of these, separated by commas")
    ap.add_argument("--kinds", type=json.loads, default=[0, 1, 2, 3, 4], help="matrices for the tests named gemm: 0 q k v, 1 o, 2 gate-up, 3 down, 4 lm head")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = Tests(a).run()
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    sys.exit(1 if r["differing"] else 0)
