import numpy as np
import pytest
from Crypto.Hash import keccak as K
from ivl import tree as T
from ivl.engine import load_lib


def ref(b):
    return K.new(digest_bits=256, data=b).digest()


@pytest.mark.parametrize("build", ("libivl.so", "libivl_sse2.so", "libivl_clang.so"))
def test_keccak_pack_and_trees(build):
    rng = np.random.default_rng(0)
    T.use_lib(load_lib(build))
    try:
        for n in (0, 1, 127, 128, 135, 136, 137, 272, 645, 5000):
            b = rng.bytes(n)
            assert T.keccak(b) == ref(b)
        for ln in (80, 96, 128, 136, 320, 645):
            for n in (1, 3, 8, 13, 70):
                a = rng.integers(0, 256, (n, ln), dtype=np.uint8)
                assert all(x.tobytes() == ref(y.tobytes()) for x, y in zip(T.many(a), a))
        for bits, dt in ((10, np.int16), (12, np.int16), (20, np.int32)):
            lo = 1 << (bits - 1)
            x = rng.integers(-lo, lo, 2048).astype(dt)
            p = T.pack(x, bits)
            assert p.tobytes() == int("".join(format(int(v) & (2 * lo - 1), f"0{bits}b") for v in x), 2).to_bytes(len(p), "big")
            assert np.array_equal(T.unpack(p.tobytes(), 2048, bits, dt), x)
        for a, depth in ((1, 9), (2, 5)):
            used = np.sort(rng.choice(1 << (a * depth), 60, replace=False)).astype(np.uint64)
            h = rng.integers(0, 256, (60, 32), dtype=np.uint8)
            t, R = T.Tree(a, depth, used, h), T.Ranges(used, used + np.uint64(1))
            for m in (1, 3, 20, 60):
                k = np.sort(rng.choice(60, m, replace=False))
                pr = t.prove(used[k])
                assert T.multiproof_root(a, depth, R, used[k], h[k], pr) == t.root
                bad = h[k].copy()
                bad[0, 0] ^= 1
                assert T.multiproof_root(a, depth, R, used[k], bad, pr) != t.root
                assert not len(pr) or T.multiproof_root(a, depth, R, used[k], h[k], pr[:-1]) is None
    finally:
        T.use_lib(load_lib())


def test_rice_code_round_trip_and_range_check():
    rng = np.random.default_rng(1)
    for bits in (10, 12, 20):
        lo = 1 << (bits - 1)
        for sig in (0.3, 40, 3 * lo):
            for n in (1, 64, 65, 2048):
                a = np.clip(np.rint(rng.normal(0, sig, n)), -lo, lo - 1).astype(np.int32)
                a[0] = -lo
                e = T.rice_enc(a, bits)
                out, pos = T.rice_dec(b"xx" + e, 2, n, bits)
                assert np.array_equal(out, a) and pos == len(e) + 2
    a = np.zeros(64, np.int32)
    a[5] = 600          # would alias to -424 in a 10-bit leaf: the decoder must refuse it
    assert T.rice_dec(T.rice_enc(a, 12), 0, 64, 10) is None
