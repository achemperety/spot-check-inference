"""The dispute program of a model: which tensors a tape holds, where, and how each element is computed.

A tape is the complete list of intermediate values of one unit, laid out in one binary keccak tree. Every tensor has a
directory entry (96 bytes): kind of step, unit, layer, slot range, lane format, operand slots, static shifts, and the
root of the constant subtree (weights, tables) it reads. The model root commits to the directory and the parameters, so
the step contract needs no knowledge of the architecture.

Units: KV(l, g, t)   k and v rows of one group      (tape: column 0..l-1, then norm, k, v)
       AO(l, t)      attention output row           (column 0..l-1, then norm, q, softmax, mix)
       HF(t)         final normalised row           (whole column, then norm)
       OUT(t)        next token                     (logits of HF(t), argmax)
"""
from dataclasses import dataclass

import numpy as np

from . import tree as T
from .engine import ptr

KINDS = ("COPYO", "EMB", "DOT", "REQ", "ADD", "MM", "SQ", "NP", "MAP", "LUT", "HADA", "HADB", "SH", "ROPE", "SCORE", "MX",
         "EXP", "TT", "PROB", "MIX", "LAST", "SOG", "OUTO", "LMSH", "AM", "TOK", "ZERO")
K = {k: i + 1 for i, k in enumerate(KINDS)}
# Units are bits; an entry carries the mask of units it applies to. COL = column part, shared by KV, AO and HF.
KV, AO, HF, OUT = 1, 2, 4, 8
COL, KA = KV | AO | HF, KV | AO
UNIT = {KV: "KV", AO: "AO", HF: "HF", OUT: "OUT"}


def lg2(n):
    k = 0
    while (1 << k) < n:
        k += 1
    return k


@dataclass
class Ten:
    name: str
    unit: int            # mask of units
    layer: int           # column part: region (0 = embedding, l + 1 = layer l); else the target layer; 255 = any
    kind: str
    n: int               # elements
    bits: int
    lg: int              # log2 lanes per leaf (lanes of an OUTO/HF leaf: gd + 4)
    a: "Ten" = None
    b: "Ten" = None
    const: str = None
    s0: int = 0
    s1: int = 0
    p0: int = 0
    p1: int = 0
    wide: bool = False   # leaves in the trace's O format
    base: int = 0
    idx: int = 0


class Program:
    def __init__(self, m, q=None, encode=True):
        """q: log2 of the terms in one dot-product step (default 8, 256 terms). encode=False: layout only, no directory
        and no weight trees; enough to compute tapes of a model that nobody has published."""
        self.m = m
        hb = m.hdr["cfg"]["had_block"]
        self.hb, self.beta = hb, lg2(hb)
        self.q = q or (8 if m.d % 256 == 0 and m.f % 256 == 0 else 6)      # lanes of a weight leaf (log2)
        self.S = m.N                                                # keys an attention tape has room for
        ch = 1 << self.q
        self.C, self.Cf = m.d // ch, m.f // ch
        self.lC, self.lCf = lg2(self.C), lg2(self.Cf)
        self.lam = lg2(m.L + 1) + 1 >> 1
        self.tens, self.by, self.const = [], {}, {}
        self._build()
        if encode:
            self._encode()

    # ---- layout
    def _add(self, name, unit, layer, kind, n, bits, lg, **kw):
        t = Ten(name, unit, layer, kind, n, bits, lg, **kw)
        t.leaves = n if t.wide else -(-n >> lg)
        t.base, self.cur = self.cur, self.cur + t.leaves
        t.idx = len(self.tens)
        self.tens.append(t)
        self.by[(unit, layer, name)] = t
        return t

    def _norm(self, u, l, x):
        """max/min, sum of squares, (mant, shift, exponent) of a residual row x."""
        p = self.m.d >> 7
        mm = self._add("mm", u, l, "MM", 2 * p, 32, 5, a=x, p0=p)
        sq = self._add("sq", u, l, "SQ", p, 32, 5, a=x, b=mm, p0=p)
        return self._add("np", u, l, "NP", 3, 32, 2, a=mm, b=sq, p0=p)

    def _build(self):
        m, A, q = self.m, self._add, self.q
        d, f, hd = m.d, m.f, m.hd
        lay = m.hdr["layers"]
        self.cur = 0
        x = A("x0", COL, 0, "EMB", d, 20, 7, const="E")
        self.xs = [x]
        for l in range(m.L):
            r, s = l + 1, lay[l]
            o2 = A("o2", COL, r, "COPYO", d, 10, q, p0=l)
            so = A("so", COL, r, "COPYO", 1, 32, 0, p0=l, s0=1)
            ao = A("ao", COL, r, "DOT", d << self.lC, 32, 5, a=o2, const=f"wo.{l}", p0=self.lC, p1=self.C)
            bo = A("bo", COL, r, "REQ", d, 32, 5, a=ao, b=so, const=f"c_o.{l}", p0=self.lC, p1=self.C)
            x1 = A("x1", COL, r, "ADD", d, 20, 7, a=x, b=bo, s0=s["sh_a1"])
            np_ = self._norm(COL, r, x1)
            h2 = A("h2", COL, r, "MAP", d, 10, q, a=x1, b=np_)
            ag = A("ag", COL, r, "DOT", f << self.lC, 32, 5, a=h2, const=f"wg.{l}", p0=self.lC, p1=self.C)
            au = A("au", COL, r, "DOT", f << self.lC, 32, 5, a=h2, const=f"wu.{l}", p0=self.lC, p1=self.C)
            gq = A("gq", COL, r, "REQ", f, 10, 6, a=ag, b=np_, const=f"c_g.{l}", p0=self.lC, p1=self.C, s1=2)
            uq = A("uq", COL, r, "REQ", f, 10, 6, a=au, b=np_, const=f"c_u.{l}", p0=self.lC, p1=self.C, s1=2)
            pr = A("pr", COL, r, "LUT", f, 20, 5, a=gq, b=uq, const=f"silu.{l}")
            ha = A("ha", COL, r, "HADA", f, 32, 5, a=pr, p0=self.beta)
            hc = A("hc", COL, r, "HADB", f, 32, 5, a=ha, p0=self.beta)
            mp = A("mp", COL, r, "MM", 2 * (f >> 5), 32, 5, a=hc, p0=f >> 5)
            sp = A("sp", COL, r, "SH", 1, 32, 0, a=mp, p0=f >> 5)
            pq = A("pq", COL, r, "MAP", f, 10, q, a=hc, b=sp, s0=1)
            ad = A("ad", COL, r, "DOT", d << self.lCf, 32, 5, a=pq, const=f"wd.{l}", p0=self.lCf, p1=self.Cf)
            bd = A("bd", COL, r, "REQ", d, 32, 5, a=ad, b=sp, const=f"c_d.{l}", p0=self.lCf, p1=self.Cf)
            x = A("x2", COL, r, "ADD", d, 20, 7, a=x1, b=bd, s0=s["sh_a2"])
            self.xs.append(x)
        self.tail = self.cur
        ends = {}
        lS, gh = lg2(self.S), m.H // m.KV
        if 1 << lS != self.S:
            raise ValueError("the dispute program needs a model whose number of positions is a power of two")
        for l in range(m.L):
            s, C = lay[l], dict(p0=self.lC, p1=self.C)
            self.cur = self.tail
            np_ = self._norm(KA, l, self.xs[l])
            h1 = A("h1", KA, l, "MAP", d, 10, q, a=self.xs[l], b=np_)
            after = self.cur
            ak = A("ak", KV, l, "DOT", hd << self.lC, 32, 5, a=h1, const=f"wk.{l}", s0=1, **C)
            yk = A("yk", KV, l, "REQ", hd, 10, 6, a=ak, b=np_, const=f"c_k.{l}", s0=1, s1=2, **C)
            A("K", KV, l, "ROPE", hd, 12, 6, a=yk, const="cs", s0=s["sh_rk"])
            av = A("av", KV, l, "DOT", hd << self.lC, 32, 5, a=h1, const=f"wv.{l}", s0=1, **C)
            A("V", KV, l, "REQ", hd, 10, 6, a=av, b=np_, const=f"c_v.{l}", s0=1, s1=2, **C)
            ends[KV] = self.cur
            self.cur = after
            aq = A("aq", AO, l, "DOT", d << self.lC, 32, 5, a=h1, const=f"wq.{l}", **C)
            yq = A("yq", AO, l, "REQ", d, 10, 6, a=aq, b=np_, const=f"c_q.{l}", s1=2, **C)
            rq = A("rq", AO, l, "ROPE", d, 12, 6, a=yq, const="cs", s0=s["sh_rq"])
            sc = A("sc", AO, l, "SCORE", m.H << lS, 32, 5, a=rq, p0=lS, p1=gh)
            mx = A("mx", AO, l, "MX", m.H << (lS - 5), 32, 5, a=sc, p0=lS - 5)
            ex = A("ex", AO, l, "EXP", m.H << lS, 16, 6, a=sc, b=mx, const="exp", s0=s["sh_idx"], p0=lS)
            tt = A("tt", AO, l, "TT", m.H << (lS - 6), 32, 5, a=ex, p0=lS - 6)
            pp = A("pp", AO, l, "PROB", m.H << lS, 16, 6, a=ex, b=tt, p0=lS)
            mix = A("mix", AO, l, "MIX", d << (lS - 2), 32, 5, a=pp, p0=lS - 2, p1=gh)
            avf = A("avf", AO, l, "LAST", d, 32, 5, a=mix, p0=lS - 2)
            m3 = A("m3", AO, l, "MM", 2 * (d >> 5), 32, 5, a=avf, p0=m.gd >> 5)
            ms = A("ms", AO, l, "SH", m.KV, 32, 2, a=m3, p0=m.gd >> 5)
            sog = A("sog", AO, l, "SOG", 2, 32, 1, a=ms, p0=m.KV)
            A("O", AO, l, "OUTO", m.KV, 10, 0, a=avf, b=sog, wide=True)
            ends[AO] = self.cur
        self.cur = self.tail
        np_ = self._norm(HF, 0, self.xs[m.L])
        A("HF", HF, 0, "MAP", m.KV, 10, 0, a=self.xs[m.L], b=np_, s0=2, wide=True)
        ends[HF] = self.cur
        self.cur = self.tail
        h = A("hf", OUT, 0, "COPYO", d, 10, q, p0=m.L)
        al = A("al", OUT, 0, "DOT", m.V << self.lC, 32, 5, a=h, const="lm", p0=self.lC, p1=self.C)
        lg = A("lg", OUT, 0, "LMSH", m.V, 64, 4, a=al, const="c_lm", p0=self.lC, p1=self.C)
        am = A("am", OUT, 0, "AM", 2 * -(-m.V >> 4), 64, 4, a=lg, p0=m.V)
        A("tok", OUT, 0, "TOK", 1, 32, 0, a=am, p0=-(-m.V >> 4))
        ends[OUT] = self.cur
        self.D = lg2(max(ends.values()) + 1)
        for u, e in ends.items():                      # everything behind a tail must be empty
            self.cur = e
            z = A("zero", u, 255, "ZERO", 1, 32, 0)
            z.leaves = (1 << self.D) - e
        self.ends = ends

    # ---- constants: (leaf slots, leaf bytes, depth) of each constant subtree
    def const_leaves(self, name):
        m, q = self.m, self.q
        k = name.split(".")[0]
        if k in ("wq", "wk", "wv", "wo", "wg", "wu", "lm"):
            W = m.t[name]
            return np.arange(W.shape[0] * self.C), T.pack(W, 10).reshape(-1, (1 << q) * 10 // 8), lg2(W.shape[0]) + self.lC
        if k == "wd":
            W = m.t[name]
            s = ((np.arange(W.shape[0])[:, None] << self.lCf) + np.arange(self.Cf)).ravel()
            return s, T.pack(W, 10).reshape(-1, (1 << q) * 10 // 8), lg2(W.shape[0]) + self.lCf
        if k == "E":
            b = T.pack(m.t["E"], 20).reshape(-1, 160)
            return np.arange(len(b)), b, lg2(m.V) + lg2(m.d >> 6)
        if k == "cs":
            v = np.concatenate([m.t["cos"], m.t["sin"]], 1)
            b = T.pack(v, 12).reshape(m.N, -1)
        elif k == "silu":
            b = T.pack(m.t[name], 10).reshape(-1, 80)
        else:                                          # row constants, exponential table: 16-bit lanes, 64 per leaf
            v = (m.t["exp_tab"] if k == "exp" else m.t[name]).astype(np.int16)
            v = np.concatenate([v, np.zeros(-len(v) % 64, np.int16)])
            b = T.pack(v, 16).reshape(-1, 128)
        return np.arange(len(b)), b, lg2(len(b))

    def const_tree(self, name):
        s, b, depth = self.const_leaves(name)
        return T.Tree(1, depth, s, T.many(b, True)), dict(zip(s.tolist(), range(len(s)))) if name.startswith("wd") else None, b

    CONST_FMT = {"E": (20, 6), "cs": (12, 7), "silu": (10, 6)}

    def const_fmt(self, name):
        k = name.split(".")[0]
        if k[0] == "w" or k == "lm":
            return 10, self.q
        return self.CONST_FMT.get(k, (16, 6))

    # ---- directory
    def _check_shifts(self):
        """The engine shifts 64-bit numbers, the contract 256-bit ones. They agree as long as no accumulator (32 bits) moves
        left by more than 32. A requantisation moves right by constant - b, where b is at most floor(log4 d) + 2 for the
        exponent of a norm and at most 31 for a row shift. Refuse to publish a model that could go beyond."""
        for t in self.tens:
            if t.kind == "REQ":
                b = lg2(self.m.d) // 2 + 2 if t.b.kind == "NP" else 31
                if int(np.min(self.m.t[t.const])) - b < -32:
                    raise ValueError(f"{t.const}: shift constant too small")

    def _encode(self):
        m = self.m
        self._check_shifts()
        self.croot = {}
        for name in {t.const for t in self.tens if t.const}:
            tr, _, _ = self.const_tree(name)
            self.croot[name] = (tr.root, tr.depth)
        rows = []
        for t in self.tens:
            cb, cl = self.const_fmt(t.const) if t.const else (0, 0)
            root, dep = self.croot[t.const] if t.const else (b"\0" * 32, 0)
            w0 = bytes([K[t.kind], t.unit, t.layer, t.bits, t.lg])
            w0 += t.base.to_bytes(4, "big") + t.leaves.to_bytes(4, "big") + t.n.to_bytes(4, "big")
            w0 += t.s0.to_bytes(2, "big", signed=True) + t.s1.to_bytes(2, "big", signed=True)
            w0 += t.p0.to_bytes(4, "big") + t.p1.to_bytes(4, "big") + bytes([dep, cb, cl])
            w1 = b"".join((o.base.to_bytes(4, "big") + bytes([o.bits, o.lg])) if o else b"\0" * 6 for o in (t.a, t.b)) + b"\0" * 20
            assert len(w0) == 32 and len(w1) == 32
            rows.append(w0 + w1 + root)
        self.entries = rows
        self.dir = T.Tree(1, lg2(len(rows)), np.arange(len(rows)), T.many(np.frombuffer(b"".join(rows), np.uint8).reshape(-1, 96)))
        # parameters the contracts need: L, KV, lam, D, directory depth, d, gd, tail
        self.params = (bytes([m.L, m.KV, self.lam, self.D, self.dir.depth]) + m.d.to_bytes(4, "big") + m.gd.to_bytes(4, "big")
                       + m.hd.to_bytes(2, "big") + self.tail.to_bytes(4, "big")).rjust(32, b"\0")
        self.root = T.keccak(self.dir.root + self.params)      # the model root, `vkHash` on-chain

    def out_slot(self, unit, which, part=0):
        """Tape slot of the leaf that equals the disputed trace leaf."""
        t = {(KV, "K"): (KV, 0, "K"), (KV, "V"): (KV, 0, "V"), (AO, "O"): (AO, 0, "O"), (HF, "O"): (HF, 0, "HF"), (OUT, "T"): (OUT, 0, "tok")}[(unit, which)]
        return self.by[t].base + part

    def used(self, t, unit, layer):
        """Does tensor t belong to the tape of this unit (else its slots must be empty)?"""
        if t.kind == "ZERO":
            return False
        return t.unit != COL or (unit != OUT and (unit == HF or t.layer <= layer))

    def covers(self, t, unit, layer):
        """Is t the entry that describes its slots for this unit? The covering entries tile the whole tape."""
        if t.unit == COL:
            return True
        return bool(t.unit & unit) and t.layer in (layer if unit & KA else 0, 255)

    def tensors(self, unit, layer):
        return [t for t in self.tens if t.kind != "ZERO" and self.covers(t, unit, layer) and self.used(t, unit, layer)]

    def find(self, slot, unit, layer):
        for t in self.tens:
            if t.base <= slot < t.base + t.leaves and self.covers(t, unit, layer):
                return t
        raise KeyError(slot)
