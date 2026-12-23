"""Hashing, bit packing and the sparse uniform-depth Merkle tree with multiproofs.

Empty subtrees are the constants Z_0 = 32 zero bytes, Z_(k+1) = keccak(Z_k repeated `arity` times). Z_0 has no known
preimage, so nobody can open an empty slot. The depth is fixed by the layout, so a leaf can never pass for a node.
"""
import ctypes as C

import numpy as np

from .engine import load_lib, ptr

LIB = load_lib()
_P, _S = C.c_void_p, C.c_size_t


def bind(lib):
    lib.kk_hash.argtypes = [_P, _S, _P]
    lib.kk_many.argtypes = [_P, _S, _S, _S, _P, C.c_int]
    lib.cm_leaves128.argtypes = [_P, C.c_int, _S, _P]
    lib.cm_be_lanes.argtypes = [_P, C.c_int, _S, _P]
    lib.cm_pack16.argtypes = [_P, C.c_long, C.c_int, _P]
    lib.cm_pack32.argtypes = [_P, C.c_long, C.c_int, _P]
    lib.cm_unpack16.argtypes = [_P, C.c_long, C.c_int, _P]
    lib.cm_unpack32.argtypes = [_P, C.c_long, C.c_int, _P]
    lib.cm_packed_leaves.argtypes = [_P, _S, _S, C.c_long, C.c_int, _P, C.c_long, _S, _P]
    lib.cm_v2_leaves.argtypes = [C.c_int] * 4 + [C.c_long] * 2 + [_P] * 7
    lib.cm_rice_enc.argtypes = [_P, C.c_long, C.c_int, _P, C.c_long]
    lib.cm_rice_dec.argtypes = [_P, C.c_long, C.c_long, C.c_int, _P]
    lib.cm_rice_enc.restype = lib.cm_rice_dec.restype = C.c_long
    lib.tp_dot.argtypes = [_P] + [C.c_long] * 4 + [_P, _P]
    lib.cm_tree_level.argtypes = [C.c_int, C.c_long, _P, _P, _P, _P, _P]
    lib.cm_tree_level.restype = C.c_long
    return lib


bind(LIB)


def use_lib(lib):
    global LIB
    LIB = bind(lib)


def keccak(b):
    out = C.create_string_buffer(32)
    b = bytes(b)
    LIB.kk_hash(b, len(b), out)
    return out.raw


def many(a, par=False):
    """a: uint8 [n, len] contiguous -> digests [n, 32]"""
    a = np.ascontiguousarray(a, np.uint8)
    out = np.empty((a.shape[0], 32), np.uint8)
    if len(a):
        LIB.kk_many(ptr(a), a.shape[1], a.shape[1], a.shape[0], ptr(out), int(par))
    return out


def leaves128(a):
    """Digests of consecutive 128-byte leaves holding the lanes of `a` big-endian (int16 or int32)."""
    a = np.ascontiguousarray(a)
    n = a.nbytes // 128
    out = np.empty((n, 32), np.uint8)
    LIB.cm_leaves128(ptr(a), a.dtype.itemsize, n, ptr(out))
    return out


def pack(a, bits):
    a = np.ascontiguousarray(a)
    out = np.zeros((a.size * bits + 7) // 8, np.uint8)
    (LIB.cm_pack16 if a.dtype == np.int16 else LIB.cm_pack32)(ptr(a), a.size, bits, ptr(out))
    return out


def unpack(b, n, bits, dtype=np.int16):
    b = np.concatenate([np.frombuffer(b, np.uint8), np.zeros(8, np.uint8)])
    out = np.empty(n, dtype)
    (LIB.cm_unpack16 if dtype == np.int16 else LIB.cm_unpack32)(ptr(b), n, bits, ptr(out))
    return out


def rice_enc(a, bits):
    a = np.ascontiguousarray(a, np.int32)
    out = np.empty(a.size * bits // 8 + a.size // 64 + 64, np.uint8)
    n = LIB.cm_rice_enc(ptr(a), a.size, bits, ptr(out), out.size)
    assert n <= out.size
    return out[:n].tobytes()


def rice_dec(b, pos, n, bits):
    """Decode n values starting at byte pos of b; returns (values, new pos) or None."""
    buf = np.frombuffer(b, np.uint8)[pos:]
    out = np.empty(n, np.int32)
    used = LIB.cm_rice_dec(ptr(buf), len(buf), n, bits, ptr(out)) if n else 0
    return None if used < 0 else (out, pos + used)


def packed_leaves(rows, bits, nbytes, tails=None):
    """One leaf per row of int16 `rows` [n, cnt]: packed values, then packed tail values, zero padded to nbytes."""
    rows = np.ascontiguousarray(rows)
    out = np.empty((len(rows), 32), np.uint8)
    tn = 0 if tails is None else tails.shape[1]
    t = None if tails is None else np.ascontiguousarray(tails, np.int16)
    LIB.cm_packed_leaves(ptr(rows), rows.shape[1], len(rows), rows.shape[1], bits, ptr(t), tn, nbytes, ptr(out))
    return out


_Z = {}


def zeros(a, depth):
    z = _Z.setdefault(a, [b"\0" * 32])
    while len(z) <= depth:
        z.append(keccak(z[-1] * (1 << a)))
    return z


class Tree:
    """All levels of a sparse 2^a-ary tree; levels[k] = (sorted node indices, hashes)."""

    def __init__(self, a, depth, slots, hashes):
        self.a, self.depth = a, depth
        slots = np.ascontiguousarray(slots, np.uint64)
        hashes = np.ascontiguousarray(hashes, np.uint8)
        z = zeros(a, depth)
        self.levels = [(slots, hashes)]
        for k in range(depth):
            s, h = self.levels[-1]
            ps, ph = np.empty(len(s), np.uint64), np.empty((len(s), 32), np.uint8)
            zb = np.frombuffer(z[k], np.uint8)
            n = LIB.cm_tree_level(a, len(s), ptr(s), ptr(h), ptr(zb), ptr(ps), ptr(ph))
            self.levels.append((ps[:n], ph[:n]))
        self.root = self.levels[-1][1][0].tobytes()

    def node(self, level, idx):
        s, h = self.levels[level]
        i = int(np.searchsorted(s, np.uint64(idx)))
        return h[i].tobytes() if i < len(s) and int(s[i]) == idx else zeros(self.a, self.depth)[level]

    def path(self, slot):
        """Sibling hashes bottom-up, (2^a - 1) per level: the form a contract checks."""
        ar, out = 1 << self.a, []
        for k in range(self.depth):
            p = slot >> self.a
            out += [self.node(k, (p << self.a) + j) for j in range(ar) if (p << self.a) + j != slot]
            slot = p
        return out

    def prove(self, known):
        """Hashes a verifier needs beyond the leaves `known` (sorted unique slots) and the empty subtrees."""
        a, out, S = self.a, [], np.ascontiguousarray(known, np.uint64)
        for k in range(self.depth):
            P = np.unique(S >> np.uint64(a))
            ch = (P[:, None] << np.uint64(a)) + np.arange(1 << a, dtype=np.uint64)
            c = ch.ravel()
            c = c[~np.isin(c, S, assume_unique=True)]
            s, h = self.levels[k]
            i = np.searchsorted(s, c)
            i[i == len(s)] = 0
            hit = s[i] == c
            out.append(h[i[hit]])
            S = P
        return np.concatenate(out) if out else np.empty((0, 32), np.uint8)


def tail_proof(tree, first):
    """Hashes that give the root together with all leaves from `first` to the end: Escrow.revealOutput."""
    out, last, k = [], int(tree.levels[0][0][-1]), 0
    while last:
        out += [tree.node(k, i) for i in range(first & ~3, first)]
        first, last, k = first >> 2, last >> 2, k + 1
    return b"".join(out)


class Ranges:
    """Used slot ranges of a layout: decides which siblings are structurally empty."""

    def __init__(self, starts, ends):
        o = np.argsort(starts, kind="stable")
        self.s, self.e = np.asarray(starts, np.uint64)[o], np.asarray(ends, np.uint64)[o]

    def nonempty(self, nodes, shift):
        lo = nodes << np.uint64(shift)
        hi = (nodes + np.uint64(1)) << np.uint64(shift)
        i = np.searchsorted(self.e, lo, side="right")
        ok = i < len(self.s)
        i[~ok] = 0
        return ok & (self.s[i] < hi)


class Known:
    """What one party has seen of another party's tree. `base` answers for all other nodes: his own tree, which agrees
    with the other one to the left of their first difference. Without a base an unseen node is an error."""
    path = Tree.path

    def __init__(self, a, depth, base=None, nodes=None):
        self.a, self.depth, self.base, self.seen = a, depth, base, dict(nodes or {})

    def node(self, level, idx):
        h = self.seen.get((level, idx))
        return h if h is not None else self.base.node(level, idx)

    def put(self, level, idx, hashes):
        """Consecutive siblings of one level, and all parents they determine."""
        w = 1 << self.a
        while True:
            for j, h in enumerate(hashes):
                self.seen[level, idx + j] = h
            if len(hashes) < w:
                return
            hashes = [keccak(b"".join(hashes[i:i + w])) for i in range(0, len(hashes), w)]
            level, idx = level + 1, idx >> self.a


def multiproof_root(a, depth, ranges, slots, hashes, proof, seen=None):
    """Root implied by known leaves and a canonical multiproof, or None if the proof has the wrong length. `seen`
    collects every node on the way: {(level, index): hash}."""
    ar, S, H, pos = 1 << a, np.ascontiguousarray(slots, np.uint64), hashes, 0
    z = zeros(a, depth)
    for k in range(depth):
        P = np.unique(S >> np.uint64(a))
        ch = ((P[:, None] << np.uint64(a)) + np.arange(ar, dtype=np.uint64)).ravel()
        nodes = np.empty((len(ch), 32), np.uint8)
        nodes[:] = np.frombuffer(z[k], np.uint8)
        i = np.searchsorted(ch, S)
        nodes[i] = H
        un = np.ones(len(ch), bool)
        un[i] = False
        cand = np.flatnonzero(un)
        cand = cand[ranges.nonempty(ch[cand], a * k)]
        if pos + len(cand) > len(proof):
            return None
        nodes[cand] = proof[pos:pos + len(cand)]
        pos += len(cand)
        if seen is not None:
            seen.update(((k, int(c)), h.tobytes()) for c, h in zip(ch, nodes))
        H, S = many(nodes.reshape(len(P), ar * 32)), P
    return H[0].tobytes() if pos == len(proof) and len(H) == 1 else None


def merge_known(slots, hashes):
    """Sort known leaves; duplicates must agree (None if they do not)."""
    slots, hashes = np.concatenate(slots).astype(np.uint64), np.concatenate(hashes)
    o = np.argsort(slots, kind="stable")
    s, h = slots[o], hashes[o]
    dup = np.flatnonzero(s[1:] == s[:-1])
    if len(dup) and not np.array_equal(h[dup], h[dup + 1]):
        return None
    keep = np.concatenate([[True], s[1:] != s[:-1]])
    return s[keep], h[keep]
