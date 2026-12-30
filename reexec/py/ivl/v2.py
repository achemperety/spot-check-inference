"""Scheme v2 (DEVIATIONS.md, entry 3): commit K, V and attention outputs only; check whole token columns.

Tree: 4-ary keccak-256, depth lam + tau + 2. A layer owns 16 * 4^tau slots in four quadrants: K[g][t], V[g][t],
O[t][part], empty. Pseudo-layer L holds the final normalised rows HF[t][part] in its O quadrant.

Units
  C(t; pairs)  recompute token t through all layers from its committed attention outputs; HF(t) must match. For every
               (l, g) in `pairs` also recompute k, v and the attention of group g at layer l from the K, V prefix.
  O(t)         argmax of the logits of HF(t) must be token t+1.

An opening holds only committed data, never something the verifier has to take from his own computation: for a column it
includes the digests of HF(t). So the multiproof can be checked first, and a failed unit under a good multiproof is a
fault that the provider's signature on the root proves to anybody.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .engine import ptr
from .tree import LIB, Ranges, Tree, merge_known, multiproof_root, packed_leaves
from . import tree as _tree
from .wire import Malformed, Reader, Recorder


def witness_group(ext, so, lib):
    """Lowest group whose extremes do not fit at shift so - 1; 0 if so = 0."""
    if so == 0:
        return 0
    return next(g for g, (a, b) in enumerate(ext) if lib.ivl_minshift(int(a), int(b), 10) >= so)


@dataclass
class Finding:
    """Verdict on one opening. If `authentic`, all of it sits under the signed root and each fault is provable."""
    authentic: bool = False
    faults: list = field(default_factory=list)      # ("HF", t, part) | ("K" | "V" | "O", l, g, t) | ("T", t)
    nodes: dict = field(default_factory=dict)       # nodes of the provider's trace tree, if asked for
    rows: dict = field(default_factory=dict)        # decoded rows by wire key

    @property
    def ok(self):
        return self.authentic and not self.faults


class V2:
    name, a = "v2", 2

    def __init__(self, m, rice=True):
        self.rice = rice
        if m.d != m.od or m.KV > 4 or m.hd != 64:            # with more key-value heads two leaves would share a slot, and the root covers only one of them
            raise ValueError("scheme v2 takes heads of 64 values, as many as fill a row, and at most four key-value heads; this model has others")
        self.m = m
        self.lam = math.ceil(math.log(m.L + 1, 4) - 1e-9)
        self.bK, self.bV, self.bO = m.hd * 12 // 8, m.hd * 10 // 8, m.gd * 10 // 8 + 5
        self._rc = {}

    def tau(self, n):
        return max(1, math.ceil(math.log(max(n, 2), 4) - 1e-9))

    def depth(self, n):
        return self.lam + self.tau(n) + 2

    def slot_kv(self, tau, l, w, g, t):
        return (((l * 4 + w) * 4 + g) << (2 * tau)) + t

    def slot_o(self, tau, l, t, part):
        return ((l * 4 + 2) << (2 * tau + 2)) + 4 * t + part

    def ranges(self, n):
        if n not in self._rc:
            m, tau = self.m, self.tau(n)
            kv = np.array([self.slot_kv(tau, l, w, g, 0) for l in range(m.L) for w in (0, 1) for g in range(m.KV)], np.uint64)
            o = (np.array([self.slot_o(tau, l, 0, 0) for l in range(m.L + 1)], np.uint64)[:, None] + np.arange(n, dtype=np.uint64) * np.uint64(4)).ravel()
            self._rc[n] = Ranges(np.concatenate([kv, o]), np.concatenate([kv + np.uint64(n), o + np.uint64(m.KV)]))
        return self._rc[n]

    def slots(self, n):
        m, tau = self.m, self.tau(n)
        t = np.arange(n)
        ot = (4 * t[:, None] + np.arange(m.KV)).ravel()
        out = []
        for l in range(m.L):
            for w in (0, 1):
                for g in range(m.KV):
                    out.append(self.slot_kv(tau, l, w, g, 0) + t)
            out.append(self.slot_o(tau, l, 0, 0) + ot)
        out.append(self.slot_o(tau, m.L, 0, 0) + ot)
        return np.concatenate(out).astype(np.uint64)

    def commit(self, tr, n):
        m = self.m
        S = self.slots(n)
        H = np.empty((len(S), 32), np.uint8)
        _tree.LIB.cm_v2_leaves(m.L, m.KV, m.hd, m.gd, n, tr.Tmax, ptr(tr.K), ptr(tr.V), ptr(tr.O), ptr(tr.SO), ptr(tr.GS), ptr(tr.HF), ptr(H))
        return Tree(2, self.depth(n), S, H)

    # ---- leaves of single rows
    def o_leaves(self, o, so, gs):
        """o [k, od], so, gs [k] -> digests [k, KV, 32]"""
        k = len(o)
        tail = np.zeros((k * self.m.KV, 4), np.int16)
        tail[:, 0], tail[:, 1] = np.repeat(so, self.m.KV), np.repeat(gs, self.m.KV)
        return packed_leaves(np.ascontiguousarray(o).reshape(k * self.m.KV, self.m.gd), 10, self.bO, tail).reshape(k, self.m.KV, 32)

    def lookup(self, tr, tree):
        def f(key):
            k = key[0]
            if k == "o":
                return tr.O[key[1], key[2]]
            if k == "s":
                return (tr.SO[:, key[1]] << 2 | tr.GS[:, key[1]]).astype(np.int16)
            if k == "h":
                s0 = self.slot_o(self.tau_, self.m.L, key[1], 0)
                return np.frombuffer(b"".join(tree.node(0, s0 + j) for j in range(self.m.KV)), np.uint8).reshape(-1, 32)
            if k == "K":
                return tr.K[key[1], key[2], :key[3] + 1]
            if k == "V":
                return tr.V[key[1], key[2]][self._src.nz]
            return tr.HF[key[1]]
        return f

    # ---- parse one opening; everything that needs no matrix product
    def _read(self, src, units):
        m = self.m
        cols, outs = [u for u in units if u[0] == "C"], [u[1] for u in units if u[0] == "O"]
        for u in cols:
            for l in range(m.L):
                src.row(("o", l, u[1]), m.od, 10)
            h = src.row(("s", u[1]), m.L, 8)
            if not src.prover and (h.min() < 0 or (h >> 2).max() > 31 or (h & 3).max() >= m.KV):      # shift and group must be possible values
                raise Malformed("bad header")
            src.digests(("h", u[1]), m.KV)
        return cols, outs

    def _pairs(self, src, j, u, l, h, eh):
        """Attention units of column j at layer l. h, eh: its normalised row. Returns (faults, slots, hashes)."""
        m, t, S, H, F = self.m, u[1], [], [], []
        prs = sorted({g for (ll, g) in u[2] if ll == l})
        if not prs:
            return F, S, H
        s = src.row(("s", t), m.L, 8)
        so, gs = int(s[l]) >> 2, int(s[l]) & 3
        o = src.row(("o", l, t), m.od, 10).reshape(m.KV, m.gd)
        for g in prs:
            K = src.row(("K", l, g, t), (t + 1) * m.hd, 12).reshape(t + 1, m.hd)
            rq = m.q(l, h, eh, [t], g, g + 1)
            p = m.attn_p(l, t, rq, K)
            used = p.any(axis=0)
            used[t] = True                  # this unit is the only check of V[t], whether a head reads it or not
            nz = np.flatnonzero(used)
            V = np.zeros((t + 1, m.hd), np.int16)
            src.nz = nz                     # the provider looks up exactly the rows the verifier will ask for
            V[nz] = src.row(("V", l, g, t), len(nz) * m.hd, 10).reshape(len(nz), m.hd)
            if not src.prover:
                av = m.attn_mix(t, p, V)
                need = m.lib.ivl_minshift(int(av.max()), int(av.min()), 10)
                ok = need <= so <= 31 and (need == so if g == gs and so else True) and (need < so if g < gs else True) and (so > 0 or gs == 0)
                k1, v1 = m.kv(l, h, eh, [t], g, g + 1)
                F += [("K", l, g, t)] * (not np.array_equal(k1[0, 0], K[t])) + [("V", l, g, t)] * (not np.array_equal(v1[0, 0], V[t]))
                F += [("O", l, g, t)] * (not (ok and np.array_equal((av + ((1 << so) >> 1)) >> so, o[g])))
            S += [self.slot_kv(self.tau_, l, 0, g, 0) + np.arange(t + 1), self.slot_kv(self.tau_, l, 1, g, 0) + nz]
            H += [packed_leaves(K, 12, self.bK), packed_leaves(V[nz], 10, self.bV)]
        return F, S, H

    def open(self, tree, tr, n, units, tokens):
        m = self.m
        self.tau_ = self.tau(n)
        src = self._src = Recorder(self.lookup(tr, tree), self.rice)
        cols, outs = self._read(src, units)
        S = []
        x = [m.embed([tokens[u[1]]]) for u in cols]
        need = max([l for u in cols for (l, _) in u[2]], default=-1)
        for l in range(need + 1):          # the provider replays the column only as far as an attention unit needs it
            for j, u in enumerate(cols):
                if any(ll == l for (ll, _) in u[2]):
                    h, eh = m.norm(x[j])
                    S += self._pairs(src, j, u, l, h, eh)[1]
            if l < need:
                for j, u in enumerate(cols):
                    x[j] = m.pm(l, x[j], tr.O[l, u[1]][None], [tr.SO[l, u[1]]])
        for t in outs:
            if t not in [u[1] for u in cols]:
                src.row(("HF", t), m.d, 10)
        parts = np.arange(m.KV)
        S += [self.slot_o(self.tau_, l, u[1], 0) + parts for u in cols for l in range(m.L + 1)]
        S += [self.slot_o(self.tau_, m.L, t, 0) + parts for t in outs]
        if not S:
            return b""
        return src.bytes() + tree.prove(np.unique(np.concatenate(S).astype(np.uint64))).tobytes()

    def examine(self, items, nodes=False):
        """items: (root, n, units, tokens, opening) of several requests; all columns share one pass over the weights.
        Returns one Finding each. An opening that cannot be read or does not lead to the root is not authentic."""
        m, st, out = self.m, [], [Finding() for _ in items]
        zero = np.zeros(1, int)
        for i, (root, n, units, tokens, opening) in enumerate(items):
            src = Reader(opening, self.rice)
            try:
                if len(tokens) != n + 1 or n > m.N or np.min(tokens) < 0 or np.max(tokens) >= m.V:
                    raise Malformed("tokens")
                cols, outs = self._read(src, units)
            except Malformed:
                src = None
                cols, outs = [], []
            st.append([src, cols, outs, [], []])
        J = [(i, u) for i, s in enumerate(st) for u in s[1]]
        HFv = {}
        if J:
            x = m.embed([items[i][3][u[1]] for i, u in J])
            sv = np.stack([st[i][0].seen[("s", u[1])] for i, u in J]).astype(np.int32) & 255
            so, gs = sv >> 2, sv & 3
            for l in range(m.L):
                o = np.stack([st[i][0].seen[("o", l, u[1])] for i, u in J])
                for j, (i, u) in enumerate(J):
                    if st[i][0].bad or not any(ll == l for (ll, _) in u[2]):
                        continue
                    self.tau_ = self.tau(items[i][1])
                    h, eh = m.norm(x[j:j + 1])
                    try:
                        F, S, H = self._pairs(st[i][0], j, u, l, h, eh)
                    except Malformed:
                        st[i][0].bad = True
                        continue
                    out[i].faults += F
                    st[i][3] += S
                    st[i][4] += H
                lv = self.o_leaves(o, so[:, l], gs[:, l])
                for j, (i, u) in enumerate(J):
                    st[i][3].append(self.slot_o(self.tau(items[i][1]), l, u[1], 0) + np.arange(m.KV))
                    st[i][4].append(lv[j])
                x = m.pm(l, x, o, so[:, l])
            hf, _ = m.norm(x)
            lv = self.o_leaves(hf, np.zeros(len(J), int), np.zeros(len(J), int))
            for j, (i, u) in enumerate(J):
                sent = st[i][0].seen[("h", u[1])]
                wrong = np.flatnonzero((lv[j] != sent).any(1))
                if len(wrong):
                    out[i].faults.append(("HF", u[1], int(wrong[0])))
                HFv[(i, u[1])] = None if len(wrong) else hf[j]          # without the committed row its token cannot be checked
                st[i][3].append(self.slot_o(self.tau(items[i][1]), m.L, u[1], 0) + np.arange(m.KV))
                st[i][4].append(sent)
        Q = []
        for i, (src, cols, outs, S, H) in enumerate(st):
            for t in outs:
                if (i, t) not in HFv and not src.bad:
                    try:
                        HFv[(i, t)] = src.row(("HF", t), m.d, 10)
                    except Malformed:
                        src.bad = True
                        break
                    S.append(self.slot_o(self.tau(items[i][1]), m.L, t, 0) + np.arange(m.KV))
                    H.append(self.o_leaves(HFv[(i, t)][None], zero, zero)[0])
                if not src.bad and HFv[(i, t)] is not None:
                    Q.append((i, t))
        if Q:
            for (i, t), a in zip(Q, m.lm_argmax(np.stack([HFv[q] for q in Q]))):
                if int(a) != int(items[i][3][t + 1]):
                    out[i].faults.append(("T", t))
        for i, (src, cols, outs, S, H) in enumerate(st):
            if src is None or src.bad:
                out[i] = Finding()
                continue
            if not S:
                out[i].authentic = not len(src.b)
                continue
            try:
                k, n = merge_known(S, H), items[i][1]
                seen = out[i].nodes if nodes else None
                out[i].authentic = k is not None and multiproof_root(2, self.depth(n), self.ranges(n), k[0], k[1], src.rest(), seen) == items[i][0]
                out[i].rows = src.seen
            except (Malformed, IndexError):
                out[i] = Finding()
        return out

    def verify_many(self, items):
        return [f.ok for f in self.examine(items)]

    def verify(self, root, n, units, tokens, opening):
        return self.verify_many([(root, n, units, tokens, opening)])[0]
