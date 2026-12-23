"""False statements, altered proofs and cheating provers: none may be accepted. Every test names its kind; C3 counts them."""
import os
import types

import numpy as np
import pytest

import spotzk as sz
from spotzk import protocol as pt

FAM = """XS XT HH HLO PY Py PLO SIL RP RQ OO ORM PQ PRM XSP JJ FI EX PP QH QK DLO DHI E1A E2A E1B E2B E1O E2O E1P E2P MX TOT SH PWSH S PWS EH MANT JX SLO SHI
SUM SGA SXA THA HIA SGB SXB THB HIB DLH DHH SP PWSP ES SGO THO SOUT SREM HIO LU XSH""".split()
NONE, CELL, MULT, MODEL, PRODUCT, SEND, CLEAR, REQUEST, TILE, FOLDED, NEXT, TOKEN, POSITION, WORD, VECTOR, WORD2, BLIND, RXOLD = range(18)
T0 = 101


@pytest.fixture(scope="module")
def case(tiny, served):
    served.rq.used = 0
    col = served.column(T0)
    proof, roots = tiny.pr.prove([served.rq], [col])
    assert tiny.ver.verify(roots, [served.n], [col], proof, [0])
    return proof, roots, served.n, col


# ---------------------------------------------------------------- an honest proof under another statement
@pytest.mark.parametrize("what", ["token", "next token", "position+1", "position-1", "positions n", "random row", "not generated", "request root", "weight root", "two columns"])
def test_other_statement(tiny, served, case, what):
    proof, roots, n, c = case
    rq, t, tok, nxt, out = c
    st = dict(roots=roots, ns=[n], cols=[c], uses=[0])
    ver = tiny.ver
    if what == "token":
        st["cols"] = [(rq, t, (tok + 1) % 1000, nxt, out)]
    elif what == "next token":
        st["cols"] = [(rq, t, tok, (nxt + 1) % 1000, out)]
    elif what.startswith("position+") or what.startswith("position-"):
        st["cols"] = [(rq, t + (1 if "+" in what else -1), tok, nxt, out)]
    elif what == "positions n":
        st["ns"] = [n - 1]
    elif what == "random row":
        st["uses"] = [1]
    elif what == "not generated":
        st["cols"] = [(rq, t, tok, nxt, 0)]
    elif what == "request root":
        st["roots"] = [bytes([roots[0][0] ^ 1]) + roots[0][1:]]
    elif what == "two columns":
        st["cols"] = [c, c]
    else:
        p = tiny.pr.public()
        ver = sz.Verifier(dict(p, wroot=bytes([p["wroot"][0] ^ 1]) + p["wroot"][1:]))
    assert not ver.verify(st["roots"], st["ns"], st["cols"], proof, st["uses"])


def test_other_public_parameters(tiny, case):
    proof, roots, n, c = case
    p = tiny.pr.public()
    fixed = 36                                                            # integers before the per-layer shifts
    for i in range(fixed, len(p["pub"])):
        q = p["pub"].copy()
        q[i] += 1
        try:
            v = sz.Verifier(dict(p, pub=q))
        except ValueError:
            continue
        assert not v.verify(roots, [n], [c], proof, [0]), i
    cs = p["cos"].copy()
    cs[T0, 5] += 1
    assert not sz.Verifier(dict(p, cos=cs)).verify(roots, [n], [c], proof, [0])


def test_proof_of_another_request(tiny, prompts, case):
    proof, roots, n, c = case
    o = pt.serve(tiny.m, prompts[9], 32, 128)
    assert not tiny.ver.verify([tiny.pr.commit(o.rq)], [o.n], [o.column(T0)], proof, [0])


# ---------------------------------------------------------------- altered proofs
def test_flipped_bits(tiny, case):
    """At least one bit in every stretch of 1/400 of the proof, plus every byte of the first kilobyte."""
    proof, roots, n, c = case
    rng = np.random.default_rng(1)
    for k in [*range(1024), *(int(len(proof) * (i + rng.random()) / 400) for i in range(400)), len(proof) - 1]:
        b = bytearray(proof)
        b[k] ^= 1 << int(rng.integers(8))
        assert not tiny.ver.verify(roots, [n], [c], bytes(b), [0]), k


@pytest.mark.parametrize("what", ["empty", "truncated", "extended", "zeros", "not canonical", "swapped halves"])
def test_malformed(tiny, case, what):
    proof, roots, n, c = case
    p = int(2**31 - 2**24 + 1)
    b = {"empty": b"", "truncated": proof[:-1], "extended": proof + b"\0", "zeros": bytes(len(proof)), "swapped halves": proof[len(proof) // 2:] + proof[:len(proof) // 2]}.get(what)
    if what == "not canonical":                                           # the same field element written as v + p, for elements where that fits in 32 bits
        done = 0
        for o in range(40, 4040, 4):
            v = int.from_bytes(proof[o:o + 4], "big")
            if v + p < 1 << 32:
                assert not tiny.ver.verify(roots, [n], [c], proof[:o] + (v + p).to_bytes(4, "big") + proof[o + 4:], [0])
                done += 1
        assert done > 900
        return
    assert not tiny.ver.verify(roots, [n], [c], b, [0])


# ---------------------------------------------------------------- provers that cheat in one place and ignore their own checks
def attempt(s, r, col, kind, a=0, b=0):
    r.rq.used = 0
    sz.lib().sz_cheat(kind, sz.C.c_int64(int(a)), sz.C.c_int64(int(b)))
    try:
        out = s.pr.prove([r.rq], [col])
    finally:
        sz.lib().sz_cheat(0, sz.C.c_int64(0), sz.C.c_int64(0))
    assert out is None or len(out[0]) > 100000
    return out


@pytest.mark.parametrize("fam", range(len(FAM)), ids=FAM)
def test_witness_cell(tiny, served, honest, fam):
    """One cell of one witness family is off by one: every family is constrained."""
    o = np.zeros(200, np.int64)
    assert sz.lib().sz_families(sz.vp(tiny.pr.h), 1, sz.ptr(o)) == len(FAM)
    if o[2 * fam + 1] == 0:
        pytest.skip("this model has no such cells")
    col = served.column(T0)
    proof, roots = attempt(tiny, served, col, CELL, fam, 0)
    assert not tiny.ver.verify(roots, [served.n], [col], proof, [0])


def test_random_cells(tiny, served, honest):
    """300 random cells that lie inside the used part of their family."""
    m, rng, o = tiny.m, np.random.default_rng(5), np.zeros(200, np.int64)
    sz.lib().sz_families(sz.vp(tiny.pr.h), 1, sz.ptr(o))
    LH, M, col = m.L * m.H, 2 * m.L + 1, served.column(T0)
    for _ in range(300):
        f = int(rng.integers(len(FAM)))
        n = FAM[f]
        if o[2 * f + 1] == 0:
            continue
        if n in ("JJ", "FI", "EX", "PP", "QH", "QK"):
            c = int(rng.integers(LH)) * 128 + int(rng.integers(T0 + 1))
        elif n in ("DLO", "DHI"):
            c = int(rng.integers(m.V))
        elif n in ("MX", "TOT"):
            c = int(rng.integers(LH))
        elif n == "LU":
            c = 0
        elif n.startswith("E"):
            if n in ("EH", "ES"):
                c = int(rng.integers(2 * m.L))
            else:
                c = int(rng.integers({"E1A": M * 16, "E1B": M * 16, "E2A": M * 32, "E2B": M * 32, "E1O": m.L * 16, "E2O": m.L * 32, "E1P": m.L * 44, "E2P": m.L * 32}[n]))
        elif FAM.index("SH") <= f <= FAM.index("LU"):
            c = int(rng.integers(2 * m.L))
        else:
            c = int(rng.integers(o[2 * f + 1]))
        proof, roots = attempt(tiny, served, col, CELL, f, c)
        assert not tiny.ver.verify(roots, [served.n], [col], proof, [0]), (n, c)


@pytest.mark.parametrize("kind,args", [("multiplicity", [(MULT, 0), (MULT, 5000), (MULT, 100001)]), ("model vector copy", [(MODEL, 0), (MODEL, 7000), (MODEL, 20000)]),
                                       ("product of pads", [(PRODUCT, 0), (PRODUCT, 40), (PRODUCT, 81)]), ("folded weight tile", [(TILE, 3), (TILE, 9000), (TILE, 21000)]),
                                       ("committed folded weights", [(FOLDED, 3), (FOLDED, 9000), (FOLDED, 46970), (FOLDED, 50000)]), ("request rows other than committed", [(REQUEST, 512 * T0 + 5), (REQUEST, 40), (REQUEST, 512 * 50 + 300)]),
                                       ("vector of the inner levels", [(VECTOR, 0), (VECTOR, 5000), (VECTOR, 8500)])])
def test_cheating_prover(tiny, served, honest, kind, args):
    col = served.column(T0)
    for k, a in args:
        proof, roots = attempt(tiny, served, col, k, a)
        assert not tiny.ver.verify(roots, [served.n], [col], proof, [0]), (kind, a)


def test_wrong_messages(tiny, served, honest):
    """Every hidden message of the script, one at a time, is off by one; and every value sent in the clear."""
    col = served.column(T0)
    n = sz.shape(tiny.pr.h)["pads"]
    sent = [k for k in range(n)][::3]
    bad = [k for k in sent if _accepted(tiny, served, col, SEND, k)]
    # the six pads of the dummy products are not messages; altering them changes nothing
    assert all(k >= n - 6 - 3 * 7 for k in bad), bad
    assert not [k for k in range(40) if _accepted(tiny, served, col, CLEAR, k)]


def _accepted(s, r, col, kind, a):
    proof, roots = attempt(s, r, col, kind, a)
    return s.ver.verify(roots, [r.n], [col], proof, [0])


@pytest.mark.parametrize("kind", [WORD, WORD2], ids=["witness", "folded weights"])
def test_word_that_is_no_codeword(tiny, served, honest, kind):
    """One row altered at 45% of the positions (above the unique decoding radius)."""
    col = served.column(T0)
    for share in (450, 700, 1000):
        assert not _accepted(tiny, served, col, kind, share)


def test_statement_moves_away_from_the_witness(tiny, served, honest):
    col = served.column(T0)
    for kind, a in ((NEXT, 1), (NEXT, 500), (TOKEN, 1), (TOKEN, 77), (POSITION, 1), (POSITION, -1)):
        rq, t, tok, nxt, out = col
        c2 = (rq, t + a, tok, nxt, out) if kind == POSITION else (rq, t, (tok + a) % 1000, nxt, out) if kind == TOKEN else (rq, t, tok, (nxt + a) % 1000, out)
        proof, roots = attempt(tiny, served, col, kind, a)
        assert not tiny.ver.verify(roots, [served.n], [c2], proof, [0]), (kind, a)


# ---------------------------------------------------------------- what a cheating provider would really do
def blind(s, r, col):
    """The prover computes the column honestly and carries on although it does not match what was committed or served."""
    return attempt(s, r, col, BLIND)


def test_committed_row_is_wrong(tiny, prompts, honest):
    """One committed key or value of the drawn column is off by one."""
    for i in range(8):
        r = pt.serve(tiny.m, prompts[10 + i], 32, 128)
        a = r.rq.K if i % 2 else r.rq.V
        t = 60 + 8 * i
        x = (i % 2, (i // 2) % 2, t, 9 * i)
        a[x] += 1 if a[x] < 500 else -1
        assert sz.check_column(tiny.pr, r, t) == 1 and "differs" in tiny.pr.msg()
        col = r.column(t)
        assert tiny.pr.prove([r.rq], [col]) is None                       # the honest prover refuses
        proof, roots = blind(tiny, r, col)
        assert not tiny.ver.verify(roots, [r.n], [col], proof, [0])


def test_other_weights(tiny, prompts, honest):
    """Another model serves and commits. Its prover opens the registered weights, with its own numbers or with the right ones."""
    from ivl.attacks import QKV
    m, made = tiny.m, 0
    for src in ([(m, 0), (m, 0)], [(m, 1), (m, 1)], [(m, 0), (m, 0, QKV)], [(m, 1, QKV), (m, 1)]):
        v = m.variant(src)
        p2 = sz.Prover(v, "tiny", T=128, weights=tiny.wd)
        r = pt.serve(v, prompts[5], 32, 128)
        for t in (20, T0):
            col = r.column(t)
            assert sz.check_column(tiny.pr, r, t) != 0
            for prover in (types.SimpleNamespace(pr=p2), tiny):
                out = blind(prover, r, col)
                if out:                                                   # None: a value of the other model lies outside the provable range
                    made += 1
                    assert not tiny.ver.verify(out[1], [r.n], [col], out[0], [0])
    assert made >= 8


def test_wrong_token(tiny, prompts, honest):
    """A served token that is not the largest logit."""
    for i in range(4):
        r = pt.serve(tiny.m, prompts[20 + i], 32, 128)
        r.tokens[T0 + 1] = (r.tokens[T0 + 1] + 1 + 37 * i) % 1000
        col = r.column(T0)
        assert tiny.pr.prove([r.rq], [col]) is None
        r.rq.used = 0
        proof, roots = blind(tiny, r, col)
        assert not tiny.ver.verify(roots, [r.n], [col], proof, [0])


def test_residual_steps_use_their_own_table(tiny, served, honest):
    """Remainders of residual steps looked up in the general remainder table (which also holds shifts above 11, where a residual
    step has more than one solution modulo p): rejected."""
    col = served.column(T0)
    proof, roots = attempt(tiny, served, col, RXOLD)
    assert not tiny.ver.verify(roots, [served.n], [col], proof, [0])


@pytest.mark.parametrize("over", [dict(xtmax=508), dict(xtmax=0)], ids=["truncated residual too wide", "truncated residual empty"])
def test_parameters_outside_the_unique_range(tiny_path, over):
    """Public parameters under which some rounding step would have two solutions are refused by prover and verifier alike."""
    m = sz.load_model(tiny_path)
    with pytest.raises(ValueError):
        sz.Prover(m, "tiny", T=64, **over)


# ---------------------------------------------------------------- the coordinated alternative witnesses of the independent review (F1-F3)
SOFT, XSP_, NORM9 = 18, 19, 20


def _coordinated(s, served, t, kind, a, b):
    """Record mode: the cheating witness writes its own key and value rows of position t and its argmax into a copy of the request,
    which is then committed; the cheating prover proves that request. Returns (accepted, number of changed rows, served next token)."""
    K2, V2 = served.rq.K.copy(), served.rq.V.copy()
    sz.lib().sz_cheat(kind, sz.C.c_int64(a), sz.C.c_int64(b))
    sz.lib().sz_rec(1)
    try:
        sz.lib().sz_check(sz.vp(s.pr.h), sz.ptr(served.tokens), sz.ptr(K2), sz.ptr(V2), served.n, K2.shape[2], sz.ptr(np.array([t], np.int32)), sz.ptr(np.array([1], np.int32)), 1)
        nxt, moved = sz.lib().sz_rec_next(), sz.lib().sz_rec_cnt()
        sz.lib().sz_rec(0)
        rq2 = sz.Request(served.tokens, K2, V2, served.n)
        col = (0, t, int(served.tokens[t]), int(nxt) if nxt >= 0 else int(served.tokens[t + 1]), 1)
        out = s.pr.prove([rq2], [col])
    finally:
        sz.lib().sz_rec(0)
        sz.lib().sz_cheat(0, sz.C.c_int64(0), sz.C.c_int64(0))
    changed = int((K2[:, :, t] != served.rq.K[:, :, t]).sum() + (V2[:, :, t] != served.rq.V[:, :, t]).sum())
    if out is None:
        return False, changed, moved
    proof, roots = out
    return bool(s.ver.verify(roots, [served.n], [col], proof, [0])), changed, moved


@pytest.mark.parametrize("a,b", [(1, 0), (3, 7)], ids=["one set, layer 0", "random sets, both layers"])
def test_softmax_numerators_moved_by_half(tiny, served, honest, a, b):
    """F1: numerators moved by 1/2 on positions whose value rows sum to an even vector shift the attention output by an integer vector."""
    ok, changed, moved = _coordinated(tiny, served, T0, SOFT, a, b)
    assert moved > 0 and changed > 0 and not ok


def test_rescaled_residual_with_another_remainder(tiny, served, honest):
    """F2: a non-integer rescaled residual moves the following residual sum by one per element. Seeds are tried until the moved
    elements change the committed rows of the column (most +-1 changes vanish in the next truncation); every attempt is refused."""
    steps = [m for m, a in enumerate(tiny.pr.public()["pub"][36:36 + 2 * tiny.m.L]) if a > 0]
    seen = 0
    for b in list(range(1, 25)) + [1100, 1300]:
        ok, changed, moved = _coordinated(tiny, served, 98, XSP_, steps[0], b)
        assert not ok, b
        seen += moved > 0 and changed > 0
    assert seen > 0


def test_normalisation_below_kN_plus_one(tmp_path, prompts):
    """F3: the provider's own model (the tiny model with its embedding divided by 256) puts normalisation 0 at shift kN - 1, where the
    general remainder table offers two outputs per element. The honest prover refuses; the cheating witness is refused by the verifier."""
    from ivl.engine import IntModel
    path = os.path.join(os.path.dirname(__file__), "..", "data", "tiny", "tiny.imodel")
    m0 = sz.load_model(path)
    v = IntModel(path, m0.lib, _share=np.frombuffer(m0.buf, np.uint8).copy())
    v.t["E"][:] = v.t["E"] // 256
    pr = sz.Prover(v, "tiny", T=128)
    pr.make_weights(str(tmp_path))
    pr.load_weights(str(tmp_path))
    s = types.SimpleNamespace(pr=pr, ver=sz.Verifier(pr.public()))
    served = pt.serve(v, prompts[0], 32, 128)
    assert pr.prove([served.rq], [served.column(101)]) is None              # outside what the honest circuit expresses
    served.rq.used = 0
    for seed in (1, 2):
        ok, changed, moved = _coordinated(s, served, 101, NORM9, 0, seed)
        assert moved > 0 and not ok
