"""Scheme v1: the design fixed in PREREGISTRATION.md section 2.

One 4-ary keccak tree over 128-byte leaves of big-endian lanes. Per layer: K and V rows, then per token a scalar leaf,
the attention output row and the residual row. Units: PM(t,l), A(t,l,g), O(t).
"""
import math

import numpy as np

from .tree import Ranges, Tree, leaves128, merge_known, multiproof_root
from .wire import Malformed, Reader, Recorder

EXT_BITS = 24


class V1:
    name, a = "v1", 2

    def __init__(self, m):
        self.m = m
        self.nX, self.nO = m.d * 4 // 128, m.od * 2 // 128
        if m.hd != 64 or m.d % 64:
            raise ValueError("scheme v1 takes heads of 64 values and rows of a multiple of 64; this model has others")
        # A token has slots 64 to 127 for its output row and 128 to 255 for its residual row. A longer row would run into
        # the next one, and of two leaves in one slot the root covers only one.
        if self.nO > 64 or self.nX > 128:
            raise ValueError("scheme v1 has room for rows of at most 4,096 values; this model has wider ones")
        # Every layer takes a 64th of the tree. The leaves of further layers would lie outside it, and the root does not change with what lies there.
        if m.L > 64:
            raise ValueError("scheme v1 has room for 64 layers; this model has more")

    def tau(self, n):
        return max(1, math.ceil(math.log(max(n, 2), 4) - 1e-9))

    def depth(self, n):
        return self.tau(n) + 8

    # ---- slots
    def _kv(self, tau, l, which, g, t):
        return ((l * 4) << (2 * (tau + 4))) + ((which * self.m.KV + g) << (2 * tau)) + t

    def _cell(self, tau, l, t):
        return ((l * 4 + 1) << (2 * (tau + 4))) + t * 256

    def ranges(self, n):
        m, tau = self.m, self.tau(n)
        kv = np.array([self._kv(tau, l, w, g, 0) for l in range(m.L) for w in (0, 1) for g in range(m.KV)], np.uint64)
        c = (np.array([self._cell(tau, l, 0) for l in range(m.L)], np.uint64)[:, None] + np.arange(n, dtype=np.uint64) * np.uint64(256)).ravel()
        u = lambda x: np.uint64(x)  # noqa: E731
        return Ranges(np.concatenate([kv, c, c + u(64), c + u(128)]), np.concatenate([kv + u(n), c + u(1), c + u(64 + self.nO), c + u(128 + self.nX)]))

    def scal(self, tr, n):
        m = self.m
        s = np.zeros((m.L, n, 32), np.int32)
        s[:, :, 0] = tr.SO[:, :n]
        s[:, :, 1:1 + 2 * m.KV] = tr.EXT[:, :n].reshape(m.L, n, 2 * m.KV)
        return s

    def commit(self, tr, n):
        """Leaves and tree of the first n rows of a trace."""
        m, tau = self.m, self.tau(n)
        slots, hs = [], []
        scal = self.scal(tr, n)
        t = np.arange(n, dtype=np.uint64)
        cs = np.concatenate([[0], 64 + np.arange(self.nO), 128 + np.arange(self.nX)]).astype(np.uint64)
        for l in range(m.L):
            for w, A in ((0, tr.K), (1, tr.V)):
                for g in range(m.KV):
                    slots.append(np.uint64(self._kv(tau, l, w, g, 0)) + t)
                    hs.append(leaves128(A[l, g, :n]))
            cell = np.empty((n, len(cs), 32), np.uint8)
            cell[:, 0] = leaves128(scal[l])
            cell[:, 1:1 + self.nO] = leaves128(tr.O[l, :n]).reshape(n, self.nO, 32)
            cell[:, 1 + self.nO:] = leaves128(tr.X[l, :n]).reshape(n, self.nX, 32)
            slots.append((np.uint64(self._cell(tau, l, 0)) + (t[:, None] << np.uint64(8)) + cs).ravel())
            hs.append(cell.reshape(-1, 32))
        return Tree(2, self.depth(n), np.concatenate(slots), np.concatenate(hs))

    # ---- the prover's row lookup
    def lookup(self, tr):
        def f(key):
            k = key[0]
            if k == "X":
                return tr.X[key[1], key[2]]
            if k == "O":
                return tr.O[key[1], key[2]]
            if k == "S":
                return np.concatenate([[tr.SO[key[1], key[2]]], tr.EXT[key[1], key[2]].ravel()])
            if k == "K":
                return tr.K[key[1], key[2], :key[3] + 1]
            return tr.V[key[1], key[2], key[3]]
        return f

    # ---- unit checks. src: Recorder or Reader. Each returns (ok, slots, hashes) of the leaves it pins down
    def _x(self, src, l, t, tokens):
        """Residual row entering layer l at token t, and its known leaves (none for layer 0: the token itself)."""
        m = self.m
        if l == 0:
            return m.embed([tokens[t]]), [], []
        x = src.row(("X", l - 1, t), m.d, m.hdr["bits"]["resid"], np.int32)
        return x[None], [self._cell(self.tau_, l - 1, t) + 128 + np.arange(self.nX)], [leaves128(x)]

    def _s(self, src, l, t):
        s = src.row(("S", l, t), 1 + 2 * self.m.KV, EXT_BITS, np.int32)
        if not 0 <= s[0] < 31:
            raise Malformed("bad shift")
        leaf = np.zeros(32, np.int32)
        leaf[:len(s)] = s
        return s, np.array([self._cell(self.tau_, l, t)]), leaves128(leaf)

    def check_pm(self, src, t, l, tokens):
        m = self.m
        x, S, H = self._x(src, l, t, tokens)
        o = src.row(("O", l, t), m.od, 10)
        s, sl, sh = self._s(src, l, t)
        if src.prover:
            K, V, xo = src.tr.K[l, :, t:t + 1], src.tr.V[l, :, t:t + 1], src.tr.X[l, t][None]
        else:
            h, eh = m.norm(x)
            K, V = m.kv(l, h, eh, [t])
            xo = m.pm(l, x, o[None], [s[0]])
        c = self._cell(self.tau_, l, t)
        S += [sl, c + 64 + np.arange(self.nO), c + 128 + np.arange(self.nX)]
        H += [sh, leaves128(o), leaves128(xo)]
        for w, A in ((0, K), (1, V)):
            S.append(np.array([self._kv(self.tau_, l, w, g, t) for g in range(m.KV)]))
            H.append(leaves128(A))
        return True, S, H

    def check_a(self, src, t, l, g, tokens):
        m = self.m
        x, S, H = self._x(src, l, t, tokens)
        s, sl, sh = self._s(src, l, t)
        K = src.row(("K", l, g, t), (t + 1) * m.hd, 12).reshape(t + 1, m.hd)
        h, eh = m.norm(x)
        rq = m.q(l, h, eh, [t], g, g + 1)
        p = m.attn_p(l, t, rq, K)
        nz = np.flatnonzero(p.any(axis=0))
        V = np.zeros((t + 1, m.hd), np.int16)
        V[nz] = src.rowsV(l, g, nz) if src.prover else src.row(("VV", l, g, t), len(nz) * m.hd, 10).reshape(len(nz), m.hd)
        av = m.attn_mix(t, p, V)
        ext = s[1:].reshape(m.KV, 2)
        so = int(s[0])
        ok = int(av.max()) == ext[g, 0] and int(av.min()) == ext[g, 1]
        ok &= 0 <= so < 31 and m.lib.ivl_minshift(int(ext[:, 0].max()), int(ext[:, 1].min()), 10) == so
        k1, v1 = m.kv(l, h, eh, [t], g, g + 1)
        ok &= bool(np.array_equal(k1[0, 0], K[t])) and (t not in nz or bool(np.array_equal(v1[0, 0], V[t])))
        if not 0 <= so < 31:
            return False, S, H
        o = ((av.astype(np.int64) + ((1 << so) >> 1)) >> so)
        o = np.clip(o, -512, 511).astype(np.int16)
        nh = m.H // m.KV
        S += [sl, self._kv(self.tau_, l, 0, g, 0) + np.arange(t + 1), self._kv(self.tau_, l, 1, g, 0) + nz,
              self._cell(self.tau_, l, t) + 64 + g * nh + np.arange(nh)]
        H += [sh, leaves128(K), leaves128(V[nz]), leaves128(o)]
        return bool(ok), S, H

    def check_o(self, src, t, tokens):
        m = self.m
        x, S, H = self._x(src, m.L, t, tokens)
        if src.prover:
            return True, S, H
        return int(m.lm_argmax(m.norm(x)[0])[0]) == int(tokens[t + 1]), S, H

    def _run(self, src, n, units, tokens):
        self.tau_ = self.tau(n)
        ok, S, H = True, [], []
        for u in units:
            f = {"PM": self.check_pm, "A": self.check_a, "O": self.check_o}[u[0]]
            r, s, h = f(src, *u[1:], tokens)
            ok &= r
            S += s
            H += h
        return ok, S, H

    def open(self, tree, tr, n, units, tokens):
        src = Recorder(self.lookup(tr))
        src.tr = tr

        def rowsV(l, g, nz):
            a = tr.V[l, g, nz]
            return src.row_raw(a, 10)

        def row_raw(a, bits):
            from .tree import pack
            src.parts.append(pack(np.ascontiguousarray(a), bits).tobytes())
            return a
        src.rowsV, src.row_raw = rowsV, row_raw
        _, S, H = self._run(src, n, units, tokens)
        S = np.unique(np.concatenate(S).astype(np.uint64))
        return src.bytes() + tree.prove(S).tobytes()

    def verify(self, root, n, units, tokens, opening):
        """True iff every unit recomputes and all rows, sent or recomputed, sit under `root`."""
        src = Reader(opening)
        try:
            if len(tokens) != n + 1 or n > self.m.N or np.min(tokens) < 0 or np.max(tokens) >= self.m.V:
                return False
            ok, S, H = self._run(src, n, units, tokens)
            if not ok:
                return False
            k = merge_known(S, H)
            if k is None:
                return False
            return multiproof_root(2, self.depth(n), self.ranges_(n), k[0], k[1], src.rest()) == root
        except (Malformed, ValueError, IndexError):
            return False

    _rc = {}

    def ranges_(self, n):
        if n not in self._rc:
            self._rc[n] = self.ranges(n)
        return self._rc[n]
