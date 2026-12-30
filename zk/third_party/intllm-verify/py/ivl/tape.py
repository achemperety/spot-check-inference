"""Tapes: every intermediate value of one unit, its Merkle tree, and proofs of single steps.

`Tape` computes the values with numpy from the committed trace (optionally with one injected fault that propagates, as a
cheating provider would do). `prove_step` recomputes one element from opened operand leaves only; it is the reference
for contracts/src/StepVM.sol, which must consume the same bytes in the same order.
"""
import ctypes as C

import numpy as np

from . import tree as T
from .engine import ptr
from .program import AO, COL, HF, KA, KV, OUT, lg2

LENGTH = 0xFFFFFFFF          # lane that asks for the length a leaf must have, 0 for an unused slot


def rs(v, k):
    v = np.asarray(v, np.int64)
    k = np.asarray(k, np.int64)
    pos, neg = np.maximum(k, 0), np.maximum(-k, 0)
    return ((v + np.where(pos > 0, np.int64(1) << np.maximum(pos - 1, 0), 0)) >> pos) << neg


def sat(v, b):
    return np.clip(v, -(1 << (b - 1)), (1 << (b - 1)) - 1)


def had(n):
    h = np.array([[1]], np.int64)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def token_depth(n_tokens):
    return lg2(-(-n_tokens // 32)) + 1 >> 1


def token_tree(tokens):
    a = np.zeros(-(-len(tokens) // 32) * 32, np.int32)
    a[:len(tokens)] = tokens
    b = T.pack(a, 32).reshape(-1, 128)
    t = T.Tree(2, token_depth(len(tokens)), np.arange(len(b)), T.many(b))
    t.data = b
    return t


class Tape:
    def __init__(self, P, unit, layer, g, t, tr, tokens, fault=None):
        """fault: (tensor name, element, delta) or None; for column tensors (name, element, delta, region)."""
        self.P, self.m = P, P.m
        self.unit, self.layer, self.g, self.t = unit, layer, g, t
        self.tr, self.tokens, self.fault = tr, tokens, fault
        self.v = {}
        self._gen()

    # ---- values
    def _put(self, ten, a):
        """Store tensor values; inject the fault if it is aimed here. Running tensors carry the fault forward."""
        a = np.asarray(a, np.int64).copy()
        f = self.fault
        if f and f[0] == ten.name and (ten.unit != COL or len(f) < 4 or f[3] == ten.layer):
            i, dl = f[1], f[2]
            k = ten.kind
            row = {"DOT": 1 << ten.p0, "TT": 1 << ten.p0, "MIX": 1 << ten.p0, "SQ": ten.p0}.get(k)
            if row:                                                      # running sums: later partial sums move along
                end = i - i % row + (ten.p1 if k == "DOT" else row)
                a[i:end] += dl
            elif k in ("MM", "MX", "AM"):
                step, per = (1, 1 << ten.p0) if k == "MX" else (2, 2 * ten.p0 if k == "MM" else len(a))
                a[i] += dl
                for j in range(i + step, i - i % per + per, step):       # later running extremes see the wrong one
                    a[j] = min(a[j], a[j - 2]) if k == "MM" and i & 1 else max(a[j], a[j - step])
                    if k == "AM" and not i & 1 and a[j] == a[i]:
                        a[j + 1] = a[i + 1]
            else:
                a[i] += dl
        self.v[ten.idx] = a
        return a

    def _dot(self, ten, x, off=0, rows=None):
        P, W = self.P, self.m.t[ten.const]
        rows = W.shape[0] if rows is None else rows
        x = np.ascontiguousarray(x, np.int16)
        out = np.empty(rows << ten.p0, np.int32)
        T.LIB.tp_dot(C.c_void_p(W.ctypes.data + off * W.shape[1] * 2), rows, W.shape[1], 1 << P.q, 1 << ten.p0, ptr(x), ptr(out))
        return self._put(ten, out)

    def _last(self, ten, a):
        return a.reshape(-1, 1 << ten.p0)[:, ten.p1 - 1]

    def _mm(self, ten, x, chunk):
        c = x.reshape(-1, ten.p0, chunk)
        mm = np.stack([np.maximum.accumulate(c.max(-1), 1), np.minimum.accumulate(c.min(-1), 1)], -1)
        return self._put(ten, mm.ravel())

    def _norm(self, g, x):
        m = self.m
        mm = self._mm(g("mm"), x, 128)
        sh = m.lib.ivl_minshift(int(mm[-2]), int(mm[-1]), 10)
        sq = self._put(g("sq"), np.cumsum((rs(x, sh) ** 2).reshape(-1, 128).sum(1)))
        a, k = C.c_int32(), C.c_int32()
        m.lib.ivl_rsqrt(max(int(sq[-1]), 1), m.d, C.byref(a), C.byref(k))
        s = m.lib.ivl_minshift(int(mm[-2]) * a.value, int(mm[-1]) * a.value, 10)
        return self._put(g("np"), [a.value, s, k.value - sh + s])

    def _gen(self):
        P, m, tr, t, l0 = self.P, self.m, self.tr, self.t, self.layer
        by = P.by
        c = lambda nm: m.t[nm].astype(np.int64)  # noqa: E731
        if self.unit == OUT:
            g = lambda nm: by[(OUT, 0, nm)]  # noqa: E731
            hf = self._put(g("hf"), tr.HF[t])
            al = self._dot(g("al"), hf)
            lg = self._put(g("lg"), self._last(g("al"), al) << c("c_lm"))
            pad = np.concatenate([lg, np.full(-len(lg) % 16, np.iinfo(np.int64).min)]).reshape(-1, 16)
            mx, ix = pad.max(1), pad.argmax(1) + 16 * np.arange(len(pad))
            best = np.maximum.accumulate(mx)
            first = np.maximum.accumulate(np.where(np.concatenate([[True], best[1:] > best[:-1]]), np.arange(len(mx)), 0))
            am = self._put(g("am"), np.stack([best, ix[first]], -1).ravel())
            self._put(g("tok"), [am[-1]])
            return self._finish()
        g = lambda nm: by[(COL, 0, nm)]  # noqa: E731
        x = self._put(g("x0"), m.t["E"][self.tokens[t]])
        for l in range(m.L if self.unit == HF else l0):
            g = lambda nm, r=l + 1: by[(COL, r, nm)]  # noqa: E731
            o2 = self._put(g("o2"), tr.O[l, t])
            so = self._put(g("so"), [tr.SO[l, t]])[0]
            ao = self._dot(g("ao"), sat(o2, 16))
            bo = self._put(g("bo"), sat(rs(self._last(g("ao"), ao), c(f"c_o.{l}") - so), 32))
            x1 = self._put(g("x1"), sat(rs(x, g("x1").s0) + bo, 20))
            n = self._norm(g, x1)
            h2 = self._put(g("h2"), sat(rs(x1 * n[0], n[1]), 10))
            q = []
            for a, y, cc in (("ag", "gq", "c_g"), ("au", "uq", "c_u")):
                acc = self._dot(g(a), h2)
                q.append(self._put(g(y), sat(rs(self._last(g(a), acc), c(f"{cc}.{l}") - n[2]), 10)))
            pr = self._put(g("pr"), sat(c(f"silu.{l}")[q[0] + 512] * q[1], 20))
            hi = P.hb >> 5
            ha = self._put(g("ha"), np.swapaxes(pr.reshape(-1, hi, 32) @ had(32), 1, 2).ravel())
            hc = self._put(g("hc"), np.swapaxes(ha.reshape(-1, 32, hi) @ had(hi), 1, 2).ravel())
            mp = self._mm(g("mp"), hc, 32)
            sp = self._put(g("sp"), [m.lib.ivl_minshift(int(mp[-2]), int(mp[-1]), 10)])[0]
            pq = self._put(g("pq"), sat(rs(hc, sp), 10))
            ad = self._dot(g("ad"), pq)
            bd = self._put(g("bd"), sat(rs(self._last(g("ad"), ad), c(f"c_d.{l}") - sp), 32))
            x = self._put(g("x2"), sat(rs(x1, g("x2").s0) + bd, 20))
        if self.unit == HF:
            g = lambda nm: by[(HF, 0, nm)]  # noqa: E731
            n = self._norm(g, x)
            hf = np.zeros((m.KV, m.gd + 4), np.int64)
            hf[:, :m.gd] = sat(rs(x * n[0], n[1]), 10).reshape(m.KV, m.gd)
            self._put(g("HF"), hf.ravel())
            return self._finish()
        g = lambda nm: by[(KA, l0, nm)]  # noqa: E731
        n = self._norm(g, x)
        h1 = self._put(g("h1"), sat(rs(x * n[0], n[1]), 10))
        u = self.unit
        g = lambda nm: by[(u, l0, nm)]  # noqa: E731
        cs, sn = c("cos")[t], c("sin")[t]

        def rope(y, sh):
            y = y.reshape(-1, 64)
            r = np.concatenate([-y[:, 32:], y[:, :32]], 1)
            return sat(rs(y * cs + r * sn, sh), 12).ravel()
        if u == KV:
            o = self.g * m.hd
            for a, nm in (("ak", "k"), ("av", "v")):
                acc = self._dot(g(a), h1, o, m.hd)
                y = sat(rs(self._last(g(a), acc), c(f"c_{nm}.{l0}")[o:o + m.hd] - n[2]), 10)
                if nm == "k":
                    y = self._put(g("yk"), y)
                    self._put(g("K"), rope(y, g("K").s0))
                else:
                    self._put(g("V"), y)
            return self._finish()
        S, H, gh, hd = P.S, m.H, m.H // m.KV, m.hd
        yq = self._put(g("yq"), sat(rs(self._last(g("aq"), self._dot(g("aq"), h1)), c(f"c_q.{l0}") - n[2]), 10))
        rq = self._put(g("rq"), rope(yq, g("rq").s0)).reshape(H, hd)
        sc = np.zeros((H, S), np.int64)
        KK, VV = tr.K[l0, :, :t + 1].astype(np.int64), tr.V[l0, :, :t + 1].astype(np.int64)
        for h in range(H):
            sc[h, :t + 1] = KK[h // gh] @ rq[h]
        sc = self._put(g("sc"), sc.ravel()).reshape(H, S)
        big = np.where(np.arange(S) <= t, sc, np.iinfo(np.int64).min).reshape(H, -1, 32).max(-1)
        mx = self._put(g("mx"), np.maximum.accumulate(big, 1).ravel()).reshape(H, -1)
        i = np.clip(rs(sc - mx[:, -1:], g("ex").s0), -4095, 0)
        ex = self._put(g("ex"), np.where(np.arange(S) <= t, c("exp_tab")[i + 4095], 0).ravel()).reshape(H, S)
        tt = self._put(g("tt"), np.cumsum(ex.reshape(H, -1, 64).sum(-1), 1).ravel()).reshape(H, -1)
        tot = tt[:, -1:]
        pp = self._put(g("pp"), ((2 * ex * 4096 + tot) // (2 * tot)).ravel()).reshape(H, S)
        Vz = np.zeros((m.KV, S, hd), np.int64)
        Vz[:, :t + 1] = VV
        mix = np.empty((H, hd, S // 4), np.int64)
        for h in range(H):
            mix[h] = np.cumsum((pp[h][:, None] * Vz[h // gh]).reshape(S // 4, 4, hd).sum(1), 0).T
        mix = self._put(g("mix"), mix.ravel())
        avf = self._put(g("avf"), mix.reshape(-1, S // 4)[:, -1])
        m3 = self._mm(g("m3"), avf, 32).reshape(m.KV, -1)
        ms = self._put(g("ms"), [m.lib.ivl_minshift(int(r[-2]), int(r[-1]), 10) for r in m3])
        sog = self._put(g("sog"), [ms.max(), ms.argmax()])
        out = np.zeros((m.KV, m.gd + 4), np.int64)
        out[:, :m.gd] = sat(rs(avf, sog[0]), 10).reshape(m.KV, m.gd)
        out[:, m.gd], out[:, m.gd + 1] = sog[0], sog[1]
        self._put(g("O"), out.ravel())
        self._finish()

    def values(self, name):
        return self.v[self.P.by[(self.unit, self.layer if self.unit in (KV, AO) else 0, name)].idx]

    def end_in(self, rows):
        """Overwrite the output tensors: a tape must end in the committed leaf. rows: {tensor name: values}."""
        for nm, a in rows.items():
            ten = self.P.by[(self.unit, self.layer if self.unit in (KV, AO) else 0, nm)]
            self.v[ten.idx] = np.asarray(a, np.int64).ravel().copy()
        self._finish()

    # ---- leaves and tree
    def lanes(self, ten):
        return self.m.gd + 4 if ten.wide else 1 << ten.lg

    def _finish(self):
        self.ten = {t.idx: t for t in self.P.tensors(self.unit, self.layer)}
        assert set(self.ten) == set(self.v), set(self.ten) ^ set(self.v)
        slots, hs, self.data = [], [], {}
        for i in sorted(self.v, key=lambda i: self.ten[i].base):
            t, a = self.ten[i], self.v[i]
            n = self.lanes(t) * t.leaves
            if len(a) < n:
                a = self.v[i] = np.concatenate([a, np.zeros(n - len(a), np.int64)])
            if t.bits != 64 and not np.array_equal(a, sat(a, t.bits)):          # rows that the other side opened may be anything
                raise ValueError(f"{t.name}: a value outside its number format")
            if t.bits == 64:
                b = a.astype(">i8").view(np.uint8)
            elif t.bits == 32:
                b = a.astype(">i4").view(np.uint8)
            else:
                b = T.pack(a.astype(np.int32), t.bits)
            self.data[i] = b.reshape(t.leaves, -1)
            slots.append(np.arange(t.base, t.base + t.leaves))
            hs.append(T.many(self.data[i], True))
        self.tree = T.Tree(1, self.P.D, np.concatenate(slots), np.concatenate(hs))
        self.root = self.tree.root

    def value(self, slot, lane):
        t = self.P.find(slot, self.unit, self.layer)
        return int(self.v[t.idx][(slot - t.base) * self.lanes(t) + lane]) if t.idx in self.v else None

    def leaf(self, slot):
        t = self.P.find(slot, self.unit, self.layer)
        return self.data[t.idx][slot - t.base].tobytes() if t.idx in self.v else b""

    def output(self):
        """Trace-format rows this tape ends in: {'K': row, 'V': row} / (o row, s_o, g*) / HF row / token."""
        m, f = self.m, lambda nm, u=self.unit, l=self.layer: self.v[self.P.by[(u, l if u in (KV, AO) else 0, nm)].idx]
        if self.unit == KV:
            return {"K": f("K").astype(np.int16), "V": f("V").astype(np.int16)}
        if self.unit == OUT:
            return int(f("tok")[0])
        a = f("O" if self.unit == AO else "HF").reshape(m.KV, m.gd + 4)
        return a[:, :m.gd].astype(np.int16).ravel(), int(a[0, m.gd]), int(a[0, m.gd + 1])


def lane(b, bits, i):
    """Signed big-endian bit field i of a leaf: what StepVM reads with one mload and a shift."""
    v = int.from_bytes(b, "big") >> (len(b) * 8 - bits * (i + 1)) & ((1 << bits) - 1)
    return v - (1 << bits) if v >> (bits - 1) else v


class StepProver:
    """Builds the proof of one element: directory entry, disputed leaf, operand leaves, each with its Merkle path.

    tape: the prover's own tape. It supplies the operand values, which equal the other party's to the left of the first
    difference. tape_tree, trace_tree: anything with node() and path() for the trees the operands must open against."""

    def __init__(self, tape, scheme, trace_tree, n, tok_tree, tape_tree=None):
        self.tp, self.P, self.m, self.tree = tape, tape.P, tape.m, tape_tree or tape.tree
        self.sc, self.tt, self.n, self.tok = scheme, trace_tree, n, tok_tree
        self.tau = scheme.tau(n)
        self._ct = {}

    def ctx(self, slot, ln):
        tp = self.tp
        return (tp.unit << 248 | tp.layer << 240 | tp.g << 232 | tp.t << 96 | self.n << 64 | slot << 32 | ln).to_bytes(32, "big")

    # ---- operand openings, appended to the proof in the order they are asked for
    def _tape(self, slot, bits, i):
        if slot == self.slot:
            return lane(self.own, bits, i)
        b = self.tp.leaf(slot)
        if self._cur != ("t", slot):
            self.blob.append(b + b"".join(self.tree.path(slot)))
            self._cur = ("t", slot)
        return lane(b, bits, i)

    def _open(self, o, i):
        """Element i of tape tensor o."""
        return self._tape(o.base + (i >> o.lg), o.bits, i & ((1 << o.lg) - 1))

    def _leafvals(self, o, k):
        b, s = None, o.base + k
        self._tape(s, o.bits, 0)
        b = self.own if s == self.slot else self.tp.leaf(s)
        return [lane(b, o.bits, j) for j in range(1 << o.lg)]

    def _const(self, name, slot):
        if name not in self._ct:
            self._ct[name] = self.P.const_tree(name)
        tr, ix, data = self._ct[name]
        b = data[ix[slot] if ix else slot].tobytes()
        self.blob.append(b + b"".join(tr.path(slot)))
        return b

    def _trace(self, slot, data):
        self.blob.append(data + b"".join(self.tt.path(slot)))
        return data

    def prove(self, slot, ln, own=None):
        """own: contents of the disputed leaf as the other party published it."""
        P, m, tp, t = self.P, self.m, self.tp, self.tp.t
        e = P.find(slot, tp.unit, tp.layer)
        self.slot, self._cur, self.own = slot, None, b""
        self.blob = [e.idx.to_bytes(2, "big") + P.entries[e.idx] + b"".join(P.dir.path(e.idx))]
        used = P.used(e, tp.unit, tp.layer)
        if ln == LENGTH:
            return (((m.gd + 4) * 10 if e.wide else e.bits << e.lg) // 8 if used else 0), b"".join(self.blob)
        assert used
        self.own = tp.leaf(slot) if own is None else own
        self.blob.append(self.own)
        v = self._value(e, slot - e.base, ln)
        return int(v), b"".join(self.blob)

    def _value(self, e, k, ln):
        P, m, tp, t, kd = self.P, self.m, self.tp, self.tp.t, e.kind
        i, a, b = (k << e.lg) + ln, e.a, e.b
        R, Q = (lambda v, s: int(rs(v, s))), (lambda v, w: int(sat(v, w)))
        lmask = 63
        gh = m.H // m.KV
        if not e.wide and i >= e.n:
            return 0
        if kd == "COPYO":
            part, ln2 = (0, m.gd) if e.s0 else (i // m.gd, i % m.gd)
            l = e.p0
            row = (tp.tr.HF[t] if l == m.L else tp.tr.O[l, t]).reshape(m.KV, m.gd)[part]
            tail = np.array([0, 0, 0, 0] if l == m.L else [tp.tr.SO[l, t], tp.tr.GS[l, t], 0, 0], np.int16)
            return lane(self._trace(self.sc.slot_o(self.tau, l, t, part), T.pack(np.concatenate([row, tail]), 10).tobytes()), 10, ln2)
        if kd == "EMB":
            d = self.tok.data[t >> 5].tobytes()
            self.blob.append(d + b"".join(self.tok.path(t >> 5)))
            tok = lane(d, 32, t & 31)
            return lane(self._const("E", tok * (m.d >> 6) + (i >> 6)), 20, i & lmask)
        if kd == "DOT":
            r, c = i >> e.p0, i & ((1 << e.p0) - 1)
            if c >= e.p1:
                return 0
            off = tp.g * m.hd if e.s0 else 0
            w = self._const(e.const, ((r + off) << e.p0) + c)
            x = self._leafvals(a, c)
            s = sum(lane(w, 10, j) * x[j] for j in range(1 << P.q))
            return s + (lane(self.own, 32, ln - 1) if c else 0)
        if kd == "REQ":
            acc, sc = self._open(a, (i << e.p0) + e.p1 - 1), self._open(b, e.s1)
            ci = i + (tp.g * m.hd if e.s0 else 0)
            return Q(R(acc, lane(self._const(e.const, ci >> 6), 16, ci & lmask) - sc), e.bits)
        if kd == "ADD":
            return Q(R(self._open(a, i), e.s0) + self._open(b, i), e.bits)
        if kd == "MM":
            c, w = i >> 1, i & 1
            x = self._leafvals(a, c)
            v = min(x) if w else max(x)
            if c % e.p0:
                p = self._open(e, i - 2)
                v = min(v, p) if w else max(v, p)
            return v
        if kd == "SQ":
            x = self._leafvals(a, i)
            j = 2 * e.p0 - 2
            sh = m.lib.ivl_minshift(self._open(b, j), self._open(b, j + 1), 10)
            return sum(R(v, sh) ** 2 for v in x) + (self._open(e, i - 1) if i else 0)
        if kd == "NP":
            j = 2 * e.p0 - 2
            mx, mn = self._open(a, j), self._open(a, j + 1)
            S = self._open(b, e.p0 - 1)
            am, ak = C.c_int32(), C.c_int32()
            m.lib.ivl_rsqrt(max(S, 1), m.d, C.byref(am), C.byref(ak))
            s = m.lib.ivl_minshift(mx * am.value, mn * am.value, 10)
            return (am.value, s, ak.value - m.lib.ivl_minshift(mx, mn, 10) + s)[i]
        if kd == "MAP":
            if e.s0 == 2:
                if ln >= m.gd:
                    return 0
                i = k * m.gd + ln
            x = self._open(a, i)
            if e.s0 == 1:
                return Q(R(x, self._open(b, 0)), 10)
            return Q(R(x * self._open(b, 0), self._open(b, 1)), 10)
        if kd == "LUT":
            j = self._open(a, i) + 512
            u = self._open(b, i)
            return Q(lane(self._const(e.const, j >> 6), 10, j & lmask) * u, 20)
        if kd in ("HADA", "HADB"):
            hb = e.p0 - 5                                                 # log2 of the outer factor
            blk, r = i >> e.p0, i & ((1 << e.p0) - 1)
            if kd == "HADA":
                j, ih = r >> hb, r & ((1 << hb) - 1)
                n, src = 32, (blk << e.p0) + (ih << 5)
            else:
                j, jl = r >> 5, r & 31
                n, src = 1 << hb, (blk << e.p0) + (jl << hb)
            x = [self._open(a, src + q) for q in range(n)]
            return sum(-v if bin(q & j).count("1") & 1 else v for q, v in enumerate(x))
        if kd == "SH":
            j = 2 * e.p0 * (i + 1) - 2
            return m.lib.ivl_minshift(self._open(a, j), self._open(a, j + 1), 10)
        if kd == "ROPE":
            j = i & 63
            y0, y1 = self._open(a, i), self._open(a, i ^ 32)
            cs = self._const("cs", t)
            return Q(R(y0 * lane(cs, 12, j) + (y1 if j >= 32 else -y1) * lane(cs, 12, 64 + j), e.s0), 12)
        if kd == "SCORE":
            h, s = i >> e.p0, i & ((1 << e.p0) - 1)
            if s > t:
                return 0
            x = self._leafvals(a, h)
            g = h // e.p1
            kb = self._trace(self.sc.slot_kv(self.tau, tp.layer, 0, g, s), T.pack(tp.tr.K[tp.layer, g, s], 12).tobytes())
            return sum(x[j] * lane(kb, 12, j) for j in range(64))
        if kd == "MX":
            h, c = i >> e.p0, i & ((1 << e.p0) - 1)
            v = [self._open(e, i - 1)] if c else []
            if 32 * c <= t:
                x = self._leafvals(a, i)
                v += [x[j] for j in range(32) if 32 * c + j <= t]
            return max(v)
        if kd == "EXP":
            h, s = i >> e.p0, i & ((1 << e.p0) - 1)
            if s > t:
                return 0
            A = self._open(a, i)
            M = self._open(b, ((h + 1) << b.p0) - 1)
            j = min(max(R(A - M, e.s0), -4095), 0) + 4095
            return lane(self._const("exp", j >> 6), 16, j & lmask)
        if kd == "TT":
            c = i & ((1 << e.p0) - 1)
            return sum(self._leafvals(a, i)) + (self._open(e, i - 1) if c else 0)
        if kd == "PROB":
            x = self._open(a, i)
            tot = self._open(b, ((i >> e.p0) + 1 << b.p0) - 1)
            return (2 * x * 4096 + tot) // (2 * tot)
        if kd == "MIX":
            el, c = i >> e.p0, i & ((1 << e.p0) - 1)
            h, j = el >> 6, el & 63
            p = [self._open(a, (h << e.p0 + 2) + 4 * c + q) for q in range(4)]
            v = 0
            if any(p):
                g = h // e.p1
                s0 = self.sc.slot_kv(self.tau, tp.layer, 1, g, 4 * c)
                for q in range(4):
                    if p[q]:
                        vb = T.pack(tp.tr.V[tp.layer, g, 4 * c + q], 10).tobytes()
                        self.blob.append(vb)
                        v += p[q] * lane(vb, 10, j)
                    else:
                        self.blob.append(self.tt.node(0, s0 + q))
                self.blob.append(b"".join(self.tt.path(s0)[3:]))
                self._cur = None
            return v + (self._open(e, i - 1) if c else 0)
        if kd == "LAST":
            return self._open(a, ((i + 1) << e.p0) - 1)
        if kd == "SOG":
            x = [self._open(a, q) for q in range(e.p0)]
            return max(x) if i == 0 else x.index(max(x))
        if kd == "OUTO":
            if ln >= m.gd + 2:
                return 0
            if ln >= m.gd:
                return self._open(b, ln - m.gd)
            x = self._open(a, k * m.gd + ln)
            return Q(R(x, self._open(b, 0)), 10)
        if kd == "LMSH":
            acc = self._open(a, (i << e.p0) + e.p1 - 1)
            return acc << lane(self._const("c_lm", i >> 6), 16, i & lmask)
        if kd == "AM":
            c, w = i >> 1, i & 1
            x = self._leafvals(a, c)[:max(0, min(16, e.p0 - 16 * c))]
            mx, ix = max(x), 16 * c + x.index(max(x))
            if c:
                pm, pi = self._open(e, 2 * c - 2), self._open(e, 2 * c - 1)
                if pm >= mx:
                    mx, ix = pm, pi
            return ix if w else mx
        if kd == "TOK":
            return self._open(a, 2 * e.p0 - 1)
        raise NotImplementedError(kd)
