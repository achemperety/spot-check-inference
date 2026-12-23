"""Honest proofs: accepted for every shape, and about the right numbers."""
import numpy as np
import pytest

import spotzk as sz
from conftest import setup
from spotzk import protocol as pt


@pytest.mark.parametrize("T,B,jw", [(64, 1, 0), (128, 1, 0), (128, 2, 0), (128, 3, 0), (128, 8, 0), (256, 1, 0), (256, 5, 0), (64, 1, 1), (128, 2, 2)])
def test_accepts(tiny_path, prompts, T, B, jw):
    s = setup("tiny", tiny_path, T, jw=jw)
    r = pt.serve(s.m, prompts[1][:T // 2], T - T // 2, T)
    ts = np.random.default_rng(T + B).choice(np.arange(1, r.n), B, replace=False)
    cols = [r.column(t) for t in sorted(ts)]
    proof, roots = s.pr.prove([r.rq], cols)
    assert roots[0] == s.pr.commit(r.rq)                       # the commitment made while serving is the one in the proof
    assert s.ver.verify(roots, [r.n], cols, proof, s.pr.uses), s.ver.why


def test_every_column_of_a_request(tiny, prompts):
    r = pt.serve(tiny.m, prompts[2], 32, 128)
    for a in range(1, r.n, 8):
        r.rq.used = 0                                          # test only: a real provider never reuses a random row
        cols = [r.column(t) for t in range(a, min(a + 8, r.n))]
        proof, roots = tiny.pr.prove([r.rq], cols)
        assert tiny.ver.verify(roots, [r.n], cols, proof, tiny.pr.uses), tiny.ver.why


def test_several_requests_in_one_proof(tiny, prompts):
    rs = [pt.serve(tiny.m, prompts[i][:40 + 8 * i], 20, 128) for i in range(4)]
    cols = [r.column(5 + 11 * i, i) for i, r in enumerate(rs)]
    proof, roots = tiny.pr.prove([r.rq for r in rs], cols)
    ns = [r.n for r in rs]
    assert tiny.ver.verify(roots, ns, cols, proof, tiny.pr.uses), tiny.ver.why
    assert not tiny.ver.verify(roots[::-1], ns, cols, proof, tiny.pr.uses)


def test_chain_parameters(tiny_path, prompts):
    s, c = setup("tiny", tiny_path, 128), setup("tiny", tiny_path, 128, preset="tiny-chain")
    assert s.pr.wroot == c.pr.wroot
    r = pt.serve(s.m, prompts[3], 32, 128)
    col = [r.column(100)]
    p1, r1 = s.pr.prove([r.rq], col)
    p2, r2 = c.pr.prove([r.rq], col)                           # second proof about the same commitment
    assert r1 == r2 and len(p2) < len(p1)
    assert s.ver.verify(r1, [r.n], col, p1, [0]) and c.ver.verify(r2, [r.n], col, p2, [1])
    assert not s.ver.verify(r2, [r.n], col, p2, [1])
    with pytest.raises(RuntimeError):
        s.pr.prove([r.rq], col)                                # no random row left


def test_registration(tiny):
    b = tiny.pr.register(0)
    assert tiny.ver.check_registration(b, 0), tiny.ver.why
    assert not tiny.ver.check_registration(b, 1)
    for k in np.random.default_rng(0).integers(0, len(b), 40):
        c = bytearray(b)
        c[k] ^= 1 << (int(k) % 8)
        assert not tiny.ver.check_registration(bytes(c), 0)


def test_keys_values_equal_engine(tiny, prompts):
    """The witness generator recomputes keys and values on its own; the direct check compares them with the engine's rows."""
    r = pt.serve(tiny.m, prompts[4], 32, 128)
    for t in range(1, r.n):
        assert sz.check_column(tiny.pr, r, t) == 0


@pytest.mark.parametrize("name", ["tiny", "tiny-chain", "mid", "mid-chain", "real", "real-chain"])
def test_security_level(name):
    path = sz.PRESETS[name]
    dims = dict(tiny=(6, 2, 256, 704, 4, 2, 1000), mid=(8, 6, 1024, 2816, 16, 4, 8000), real=(9, 22, 2048, 5632, 32, 4, 32000))[name.split("-")[0]]
    v = sz.shape_only(dims, dict(path, T=128))
    bits = sz.security(dict(path, T=128), v)
    assert min(bits.values()) >= 100, bits


def test_contexts_one_after_another(tiny_path, prompts):
    """A freed prover context and a new one of another shape (often at the same address) share nothing: the pad products of one
    context were once cached by address and reused by the next."""
    for T in (64, 128, 256, 128):
        s = setup("tiny", tiny_path, T)
        sv = pt.serve(s.m, prompts[1][:T - 32], 32, T)
        out = s.pr.prove([sv.rq], [sv.column(40)])
        assert out and s.ver.verify(out[1], [sv.n], [sv.column(40)], out[0], [0])
        sz.lib().sz_free(sz.vp(s.pr.h))
        s.pr.h = None
