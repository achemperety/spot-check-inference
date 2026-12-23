"""Two checks behind "an honest provider cannot be slashed": tapes end in exactly what the engine committed, and the
on-chain executor agrees with the reference also on operand values at the ends of their ranges."""
import numpy as np

from . import tree as T
from .program import AO, HF, KV, OUT
from .tape import StepProver, Tape
from .tree import keccak


def tapes_match_engine(P, tr, tokens, n, prompt, rng, count):
    m, bad = P.m, 0
    for i in range(count):
        u = (KV, AO, HF, OUT)[i % 4]
        l, g = int(rng.integers(m.L)), int(rng.integers(m.KV))
        t = int(rng.integers(prompt - 1, n)) if u == OUT else int(rng.integers(n))
        o = Tape(P, u, l if u in (KV, AO) else 0, g if u == KV else 0, t, tr, tokens).output()
        if u == KV:
            ok = np.array_equal(o["K"], tr.K[l, g, t]) and np.array_equal(o["V"], tr.V[l, g, t])
        elif u == AO:
            ok = np.array_equal(o[0], tr.O[l, t]) and o[1:] == (int(tr.SO[l, t]), int(tr.GS[l, t]))
        else:
            ok = np.array_equal(o[0], tr.HF[t]) if u == HF else o == int(tokens[t + 1])
        bad += not ok
    return bad


def wild_tape(tp, rng):
    """The same tape with every tensor refilled: extremes and random values of its format; shifts and mantissas stay plausible."""
    slots, hs = [], []
    for i in sorted(tp.v, key=lambda i: tp.ten[i].base):
        t, k = tp.ten[i], len(tp.v[i])
        lo, hi = -(1 << (min(t.bits, 44) - 1)), (1 << (min(t.bits, 44) - 1)) - 1
        a = np.where(rng.random(k) < .3, rng.choice([lo, hi, 0, 1, -1], k), rng.integers(lo, hi, k, endpoint=True))
        if t.name == "np":
            a = np.array([int(rng.integers(256, 513)), int(rng.integers(0, 26)), int(rng.integers(-30, 6)), 0])
        elif t.name in ("so", "sp", "ms", "sog"):
            a = rng.integers(0, 24, k)
        elif t.name in ("ex", "pp"):
            a = np.where((rng.random(k) < .5) | (np.arange(k) % tp.P.S > tp.t), 0, rng.integers(0, 4097, k))   # keys after t do not exist
        elif t.name == "tt":
            a = rng.integers(1, 1 << 21, k)
        elif t.name in ("ao", "ag", "au", "ad", "aq", "ak", "av", "al"):
            a = rng.integers(-1476395008, 1476395008, k)                # the bound of every dot product
        elif t.name in ("ha", "hc", "mp"):
            a = rng.integers(-(1 << 27), 1 << 27, k)
        elif t.name in ("mix", "avf", "m3"):
            a = rng.integers(-(1 << 23), 1 << 23, k)
        elif t.name in ("sc", "mx"):
            a = rng.integers(-(1 << 28), 1 << 28, k)
        elif t.name == "sq":
            a = np.where(rng.random(k) < .2, 0, rng.integers(0, 1 << 29, k))
        a = a.astype(np.int64)
        tp.v[i] = a
        b = a.astype(">i8").view(np.uint8) if t.bits == 64 else a.astype(">i4").view(np.uint8) if t.bits == 32 else T.pack(a.astype(np.int32), t.bits)
        tp.data[i] = b.reshape(t.leaves, -1)
        slots.append(np.arange(t.base, t.base + t.leaves))
        hs.append(T.many(tp.data[i]))
    tp.tree = T.Tree(1, tp.P.D, np.concatenate(slots), np.concatenate(hs))
    tp.root = tp.tree.root
    return tp


def executor_on_wild_operands(vm, side, rng, per_tensor=2, layers=None):
    P, m, n, count, kinds = side.P, side.P.m, side.n, 0, set()
    for u, l, g, t in ((KV, m.L - 1, m.KV - 1, n // 3), (AO, m.L - 1, 0, n - 2), (HF, 0, 0, n // 2), (OUT, 0, 0, n - 1)):
        tp = wild_tape(Tape(P, u, l, g, t, side.tr, side.tokens), rng)
        sp = StepProver(tp, side.scheme, side.tree, n, side.tok)
        for ten in tp.ten.values():
            if ten.unit == KV | AO | HF and ten.layer not in (layers or range(99)):
                continue
            for _ in range(per_tensor):
                slot, ln = ten.base + int(rng.integers(ten.leaves)), int(rng.integers(tp.lanes(ten)))
                v, blob = sp.prove(slot, ln)
                head = side.tree.root + tp.root + side.tok.root + sp.ctx(slot, ln) + keccak(tp.leaf(slot))
                got = vm.functions.exec(P.root, keccak(head), head + P.dir.root + P.params + blob).call()
                assert got == v, (ten.name, ten.kind, slot - ten.base, ln, v, got)
                count += 1
                kinds.add(ten.kind)
    return count, kinds
