"""F1, F2, D2, D3, D5 on the tiny profile."""
import os
import numpy as np
import pytest
from f1_engine_vs_simulator import compare
from f2_rsqrt import run as rsqrt_run
from ivl.engine import IntModel, Trace, load_lib, ptr
from ivl.v1 import V1
from ivl.v2 import V2
from ivl import tree as T

BUILDS = ("libivl.so", "libivl_sse2.so", "libivl_clang.so")


@pytest.mark.parametrize("build", BUILDS)
def test_simulator_bit_identical(tiny_dir, build):
    m = IntModel(os.path.join(tiny_dir, "tiny.imodel"), load_lib(build))
    bad, n = compare(m, os.path.join(tiny_dir, "tiny_simref.npz"), verbose=False)
    assert n > 900000 and not any(bad.values()), bad


def test_reciprocal_rms_rule():
    r = rsqrt_run(load_lib(), 100_000)
    assert all(v["mismatches"] == 0 for v in r.values()), r


def test_weight_layouts_and_threads_agree():
    lib, rng = load_lib(), np.random.default_rng(0)
    for rows, cols in ((64, 128), (2048, 2048), (512, 5632)):
        W = np.clip(rng.integers(-520, 520, (rows, cols)), -512, 511).astype(np.int16)
        W[0], W[1] = -512, 511
        got = lib.ivl_alt_add(ptr(W), rows, cols, 3)
        for n in (1, 3, 5, 8, 17, 100):
            X = np.clip(rng.integers(-520, 520, (n, cols)), -512, 511).astype(np.int16)
            X[0] = -512
            want = (X.astype(np.int64) @ W.T.astype(np.int64))
            for mask in (0, 1, 2, 3) if got else (0,):
                for th in (1, 2):
                    lib.ivl_alt_use(mask); lib.ivl_threads(th)
                    Y = np.empty((n, rows), np.int32)
                    lib.ivl_gemm(ptr(W), rows, cols, ptr(X), n, ptr(Y), rows)
                    assert np.array_equal(Y, want), (rows, cols, n, mask, th)
        lib.ivl_alt_clear()
    lib.ivl_alt_use(3); lib.ivl_threads(2)


def test_int32_sums_do_not_depend_on_order(m):
    rng = np.random.default_rng(1)
    W = m.t["wd.0"]
    for _ in range(200):
        x = rng.integers(-512, 512, W.shape[1]).astype(np.int32)
        p = (W[rng.integers(W.shape[0])].astype(np.int32) * x)
        q = p[rng.permutation(len(p))]
        assert np.add.reduce(p, dtype=np.int32) == np.add.reduce(q, dtype=np.int32) == int(p.astype(np.int64).sum())


def test_roots_equal_across_builds_and_threads(tiny_dir, tok):
    roots = set()
    for b in BUILDS:
        for th in (1, 2):
            lib = load_lib(b)
            lib.ivl_threads(th)
            T.use_lib(lib)
            m = IntModel(os.path.join(tiny_dir, "tiny.imodel"), lib)
            tr = Trace(m, 96)
            tr.forward(tok[0])
            roots.add((V1(m).commit(tr, 96).root, V2(m).commit(tr, 96).root))
    T.use_lib(load_lib())
    assert len(roots) == 1
