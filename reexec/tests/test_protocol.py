"""Openings, plans, re-execution, attacks and the light verifier on the tiny profile."""
import numpy as np
import pytest
from ivl.attacks import *
from ivl.engine import greedy
from ivl.freivalds import LightKey, open_light, verify_light
from ivl.protocol import *
from ivl.v1 import V1
from ivl.v2 import V2

SCH = {"v1": (V1, ("D", "S")), "v2": (V2, ("D2", "S2"))}


@pytest.mark.parametrize("name", SCH)
def test_honest_requests_pass_and_mutations_fail(m, tok, name):
    cls, plans = SCH[name]
    s, rng = cls(m), np.random.default_rng(2)
    for i in range(4):
        pr, c = Provider(m, s), Client(m, s, plans[i % 2])
        req = c.request(tok[i][:20 + 13 * i], 32, b"s%d" % i)
        tokens, rc = pr.serve(req)
        assert c.accept(req, tokens, rc) and c.reexecute(rc, tokens)
        u, _ = c.challenge(rc)
        op = pr.open(u)
        assert c.check(rc, tokens, u, op)
        for _ in range(40):
            b = bytearray(op)
            b[int(rng.integers(len(b)))] ^= 1 << int(rng.integers(8))
            assert not c.check(rc, tokens, u, bytes(b))
        assert not c.check(rc, tokens, u, op[:-1]) and not c.check(rc, tokens, u, op + bytes(32)) and not c.check(rc, tokens, u, b"")
        served = tokens.copy()
        served[-3] ^= 1
        assert not c.accept(req, served, rc) and not c.reexecute(rc, served)


def test_batched_verification_isolates_the_bad_request(m, tok):
    s, items = V2(m), []
    for i in range(4):
        pr, c = Provider(m, s), Client(m, s, "D2")
        req = c.request(tok[i][:40], 32, b"b%d" % i)
        tokens, rc = pr.serve(req)
        u, _ = c.challenge(rc)
        items.append([rc.trace_root, rc.rows, u, tokens, pr.open(u)])
    items[2][4] = items[2][4][:50] + bytes([items[2][4][50] ^ 4]) + items[2][4][51:]
    assert s.verify_many([tuple(x) for x in items]) == [True, True, False, True]


def test_labels_agree_with_the_verifier_on_cheating_traces(m, w4, tok):
    L, p = m.L, tok[3][:60]
    make = {"honest": lambda s: run_model(m, m, p, 32), "A1": lambda s: run_model(m.variant([(m, (l + 1) % L) for l in range(L)]), m, p, 32),
            "A2": lambda s: run_model(w4, m, p, 32), "A3": lambda s: run_model(m.variant([(w4, 0), (m, 1)]), m, p, 32),
            "A3q": lambda s: run_model(m.variant([(w4, 0, QKV), (m, 1)]), m, p, 32), "A4": lambda s: single_token(m, p, 32, 9),
            "A4b": lambda s: flip_row(m, s, p, 32, 9), "A4c": lambda s: flip_attention(m, p, 32, 9)}
    for name, (cls, plans) in SCH.items():
        s = cls(m)
        for a, f in make.items():
            r = f(name)
            tk, tr = r[0], r[1]
            n = len(tk) - 1
            lab = label(m, name, tr, tk, n)
            tree = s.commit(tr, n)
            rc = Receipt(b"\1" * 32, token_tree(tk).root, tree.root, n, 60)
            bad = sum(int((~v).sum()) if k != "O" else int((~v[59:n]).sum()) for k, v in lab.items())
            assert (bad == 0) == (a == "honest")
            outcomes = set()
            for i in range(30):
                u = plan_units(plans[i % 2], m, rc, Draws(b"%d" % i, rc))
                ok = s.verify(tree.root, n, u, tk, s.open(tree, tr, n, u, tk))
                assert ok == (not caught(lab, u)), (name, a, i)
                outcomes.add(ok)
            assert Client(m, s, plans[0]).reexecute(rc, tk) == (a == "honest")
            assert a != "A1" or outcomes == {False}


def test_light_verifier(m, tok):
    s, p = V2(m), tok[1][:60]
    gen, tr = greedy(m, p, 32, x=False, ext=False)
    tk = np.concatenate([p, gen]).astype(np.int32)
    n = len(tk) - 1
    tree, key, rng = s.commit(tr, n), LightKey(m, np.random.default_rng(5)), np.random.default_rng(6)
    base, acc = open_light(m, s, tree, tr, n, 40, tk)
    assert verify_light(m, key, s, tree.root, n, 40, tk, base, acc)
    for _ in range(60):
        b = bytearray(acc)
        b[int(rng.integers(len(b)))] ^= 1 << int(rng.integers(8))
        assert not verify_light(m, key, s, tree.root, n, 40, tk, base, bytes(b))


def test_hostile_fields_are_refused_not_fatal(m, tok):
    """Values a provider controls: token ids, header fields, lengths."""
    from ivl.tree import rice_enc
    s = V2(m)
    pr, c = Provider(m, s), Client(m, s, "D2")
    req = c.request(tok[0][:40], 32, b"h")
    tokens, rc = pr.serve(req)
    for bad in (-1, m.V, 2 ** 31 - 1):
        t = tokens.copy()
        t[-1] = bad
        r2 = Receipt(rc.request, token_tree(t).root, rc.trace_root, rc.rows, rc.prompt)
        assert not c.accept(req, t, r2)
        assert not s.verify(rc.trace_root, rc.rows, [("C", 5, ())], t, pr.open([("C", 5, ())]))
    u = [("C", 20, ((1, 0),))]
    keep = pr.tr.SO[1, 20]
    for so in (32, 45, 63, -3):                      # committed and opened consistently, but impossible
        pr.tr.SO[1, 20] = so
        tree = s.commit(pr.tr, pr.n)
        assert not s.verify(tree.root, pr.n, u, tokens, s.open(tree, pr.tr, pr.n, u, tokens))
    pr.tr.SO[1, 20] = keep
    rng = np.random.default_rng(3)
    for k in range(300):                             # garbage never raises
        assert not s.verify(rc.trace_root, rc.rows, u, tokens, rng.bytes(int(rng.integers(0, 4000))))


def test_shapes_from_one_row_up(m, tok):
    """Every unit of requests with 1, 2, 3, ... rows, around powers of four, and at the position limit."""
    s, pool = V2(m), np.concatenate([tok[i % len(tok)] for i in range(8)])
    pairs = tuple((l, g) for l in range(m.L) for g in range(m.KV))
    for plen, gen in ((1, 1), (1, 2), (2, 1), (2, 2), (1, 4), (3, 3), (4, 1), (1, 16), (1, 17), (64, 1), (64, 2), (m.N, 1)):
        pr = Provider(m, s)
        req = Client(m, s, "D2").request(pool[:plen], gen, b"n")
        tk, rc = pr.serve(req)
        assert rc.rows == plen + gen - 1
        for t in range(rc.rows) if rc.rows < 20 else (0, 1, 15, 16, 63, rc.rows - 1):
            u = [("C", t, pairs)] + [("O", t)] * (t >= plen - 1)
            op = pr.open(u)
            assert s.verify(rc.trace_root, rc.rows, u, tk, op), (plen, gen, t)
            assert not any(s.verify(rc.trace_root, rc.rows, u, tk, x) for x in (op[:-32], op + bytes(32), op[:-1], b""))


def test_every_failed_unit_names_its_cell(m, tok):
    """An authentic opening of a false trace yields the faults that a third party can check: v2's examine()."""
    s = V2(m)
    pr, c = Provider(m, s), Client(m, s, "D2")
    tk, rc = pr.serve(c.request(tok[1][:40], 32, b"f"))
    n, t = rc.rows, 50
    pairs = tuple((l, g) for l in range(m.L) for g in range(m.KV))
    u = [("C", t, pairs), ("O", t)]

    def faults(**change):
        old = {k: getattr(pr.tr, k)[i].copy() for k, (i, _) in change.items()}
        for k, (i, v) in change.items():
            getattr(pr.tr, k)[i] = v
        tree = s.commit(pr.tr, n)
        f = s.examine([(tree.root, n, u, tk, s.open(tree, pr.tr, n, u, tk))])[0]
        for k, (i, _) in change.items():
            getattr(pr.tr, k)[i] = old[k]
        assert f.authentic
        return f.faults
    tr = pr.tr
    assert faults() == []
    assert ("V", 1, 0, t) in faults(V=((1, 0, t), tr.V[1, 0, t] ^ 1))
    assert ("K", 0, 1, t) in faults(K=((0, 1, t), tr.K[0, 1, t] ^ 1))
    assert ("O", 1, 1, t) in faults(O=((1, t), np.concatenate([tr.O[1, t][:m.gd], tr.O[1, t][m.gd:] ^ 1])))
    assert faults(HF=(t, np.concatenate([tr.HF[t][:m.gd], tr.HF[t][m.gd:] ^ 1]))) == [("HF", t, 1)]
    # the value row of the token itself, also when no head reads it
    V = tr.V[0, 0, t].copy()
    zero = np.zeros_like(V)
    assert ("V", 0, 0, t) in faults(V=((0, 0, t), zero))
