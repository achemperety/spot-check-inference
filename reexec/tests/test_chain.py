"""Contracts on a local anvil, tiny profile: step executor against the Python reference, disputes, deadlines, payments."""
import numpy as np
import pytest
from ivl.program import AO, COL, HF, KV, OUT
from ivl.tape import LENGTH, StepProver, Tape
from ivl.tree import keccak

chain = pytest.importorskip("ivl.chain")
try:
    chain.tool("forge"), chain.tool("anvil")
except RuntimeError as e:
    pytest.skip(str(e), allow_module_level=True)


@pytest.fixture(scope="module")
def net(side):
    from ivl.game import Net
    n = Net(side.P)
    yield n
    n.close()


def test_step_executor_equals_reference(net, side, m):
    P, n, rng, vm, ad, kinds = side.P, side.n, np.random.default_rng(3), net.vm, net.adapter, set()
    for unit, layer, g, t in ((KV, m.L - 1, m.KV - 1, n // 2), (AO, m.L - 1, 0, n - 1), (AO, 0, 0, 5), (HF, 0, 0, n - 2), (OUT, 0, 0, n - 1)):
        tp = Tape(P, unit, layer, g, t, side.tr, side.tokens)
        sp = StepProver(tp, side.scheme, side.tree, n, side.tok)
        for ten in tp.ten.values():
            for r in range(3):
                nl = tp.lanes(ten)
                k, ln = (0, 0) if r == 0 else (ten.leaves - 1, nl - 1) if r == 1 else (int(rng.integers(ten.leaves)), int(rng.integers(nl)))
                slot = ten.base + k
                v, blob = sp.prove(slot, ln)
                assert v == tp.value(slot, ln)
                head = side.tree.root + tp.root + side.tok.root + sp.ctx(slot, ln) + keccak(tp.leaf(slot))
                pf = head + P.dir.root + P.params + blob
                a = [vm.address, P.root, 32, [keccak(head)], v.to_bytes(32, "big", signed=True), pf]
                assert vm.functions.exec(P.root, keccak(head), pf).call() == v, (ten.kind, k, ln)
                assert ad.functions.verify(*a).call()
                q = bytearray(pf)
                q[int(rng.integers(224, len(pf)))] ^= 1 << int(rng.integers(8))
                assert not ad.functions.verify(*a[:5], bytes(q)).call()
                assert not ad.functions.verify(*a[:4], (v + 1).to_bytes(32, "big", signed=True), pf).call()
                kinds.add(ten.kind)
        for slot, want in ((0, unit != OUT), (P.tail - 1, unit == HF), (P.tail, True), ((1 << P.D) - 1, False)):
            sp.slot = slot
            v, blob = sp.prove(slot, LENGTH)
            head = side.tree.root + tp.root + side.tok.root + sp.ctx(slot, LENGTH) + bytes(32)
            assert bool(v) == want and v == vm.functions.exec(P.root, keccak(head), head + P.dir.root + P.params + blob).call()
    assert len(kinds) == 26


def test_every_tampered_tensor_is_slashed(net, side):
    from ivl.scenarios import tamper_all
    r = tamper_all(net, side, 60, np.random.default_rng(4))
    v = [x for x in r if x["fate"] != "no visible fault"]
    assert len(v) >= 50 and all(x["fate"] == "slashed" for x in v)
    assert len({x["step"] for x in v}) == 26


def test_false_challenges_and_wrong_steps_fail(net, side):
    from ivl.scenarios import false_challenges, wrong_steps
    net.reset_provider(400)
    assert all(x["fate"] == "kept" and x["provider_won_bond"] for x in false_challenges(net, side, 60, np.random.default_rng(5)))
    w = wrong_steps(net, side, 60, np.random.default_rng(6))
    assert w["reverted"] == w["tries"] and w["fate"] == "kept"


def test_malformed_leaves_cannot_hide_a_fault(net, side):
    from ivl.scenarios import malformed_leaves
    net.reset_provider(403)
    r = malformed_leaves(net, side, 60, np.random.default_rng(7))
    assert [(x["fate"], x["decided_by"]) for x in r] == [("slashed", "LENGTH")] * 4 + [("slashed", "timeout")], r


def test_challenger_cannot_forge_the_context(net, side):
    from ivl.scenarios import forged_context
    net.reset_provider(405)
    r = forged_context(net, side, 60)
    assert r == {"reverted": {k: True for k in ("slot", "rows", "token", "unit", "none")}, "fate": "kept"}


def test_disputes_at_every_depth(net, m, tok):
    """One row, two, around a power of four, and the position limit; the challenger builds all proofs himself."""
    from ivl.engine import greedy
    from ivl.game import Dispute, Side, honest_trace, random_cheat
    P, rng, acct, pool = net.P, np.random.default_rng(9), 420, np.concatenate([tok[i % len(tok)] for i in range(8)])
    for plen, gen in ((1, 1), (1, 2), (4, 1), (4, 2), (m.N - 31, 32)):
        g, _ = greedy(m, pool[:plen], gen, x=False, ext=False)
        tk = np.concatenate([pool[:plen], g]).astype(np.int32)
        n = len(tk) - 1
        H = Side(P, tk, honest_trace(m, tk, n), n)
        for unit, layer, name in ((KV, 1, "ak"), (KV, 1, "K"), (AO, 1, "mix"), (AO, 1, "O"), (HF, 0, "HF"), (OUT, 0, "tok")):
            c = next(filter(None, (random_cheat(P, tk, n, H.tr, unit, layer, 0, plen - 1 + int(rng.integers(gen)) if unit == OUT else int(rng.integers(n)),
                                                P.by[(unit, layer, name)], rng, 30) for _ in range(8))))
            side, slot, t = c
            net.reset_provider(acct)
            acct += 1
            rc, sig = net.receipt(side.tok, side.tree, n, plen)
            D = Dispute(net, side, H if t is None else Side(P, side.tokens, side.tr, n), rc, sig)
            if t is None:
                assert D.open_trace() == slot
                fate = D.play(slot)
            else:
                D.open_token(t)
                fate = D.play(token=t)
            assert fate == "slashed", (plen, gen, name)


def test_directory_describes_every_slot_once(net, side):
    """StepVM accepts exactly one entry for a slot, whatever the unit, and that entry says how long the leaf is."""
    P, rng = net.P, np.random.default_rng(12)
    for k in range(12):
        unit = (KV, AO, HF, OUT)[k % 4]
        layer = int(rng.integers(P.m.L)) if unit in (KV, AO) else 0
        slot = int(rng.integers(P.ends[unit])) if k % 3 else int(rng.integers(P.ends[unit], 1 << P.D))
        tp = Tape(P, unit, layer, 0, 70, side.tr, side.tokens)
        sp = StepProver(tp, side.scheme, side.tree, side.n, side.tok)
        head = side.tree.root + tp.root + side.tok.root + sp.ctx(slot, LENGTH) + bytes(32)
        got = []
        for i, e in enumerate(P.entries):
            pf = head + P.dir.root + P.params + i.to_bytes(2, "big") + e + b"".join(P.dir.path(i))
            if not net.ch.reverts(net.vm.functions.exec(P.root, keccak(head), pf), net.chal.address):
                got.append((i, net.vm.functions.exec(P.root, keccak(head), pf).call()))
        assert len(got) == 1 and got[0][1] == len(tp.leaf(slot)), (unit, layer, slot, got)


def test_requests_end_to_end(net, m, w4, tok):
    """Order, receipt, seed, opening, claim, dispute or payment, with providers who cheat as in section 3.4."""
    from ivl.scenarios import end_to_end, natural_cheaters
    r = end_to_end(net, m, natural_cheaters(m, w4, 0, 9), tok[3][:60], 32, tries=60)
    assert [x["fate"] for x in r[:2]] == ["paid", "paid"]
    assert all(x["fate"] == ("slashed" if x["claim"] else "paid") for x in r[2:]), r
    assert all(x["claim"] for x in r[2:] if x["found_by"] == "audit"), r
    assert {x["claim"] for x in r} == {None, "root", "cell", "token"}


def test_deadlines(net, side):
    from ivl.scenarios import deadlines
    net.reset_provider(409)
    assert all(x["ok"] for x in deadlines(net, side, 60))


def test_payments_output_and_equivocation(net, side):
    from ivl.scenarios import equivocation, payments
    net.reset_provider(401)
    p = payments(net, side, 60)
    assert not p.pop("seed_withheld")["slashed"] and all(p.values()), p
    assert p["reveal_gas"] <= p["reveal_gas_estimate"]
    # the longest output: 16 leaves in one proof, still within the gas the client deposits for
    from ivl.engine import greedy
    from ivl.game import Side, honest_trace
    m = side.P.m
    g, _ = greedy(m, side.tokens[:2], m.N - 1, x=False, ext=False)
    tk = np.concatenate([side.tokens[:2], g]).astype(np.int32)
    net.reset_provider(411)
    p = payments(net, Side(side.P, tk, honest_trace(m, tk, m.N), m.N), 2)
    assert not p.pop("seed_withheld")["slashed"] and all(p.values()) and p["reveal_gas"] <= p["reveal_gas_estimate"], p
    from ivl.scenarios import channel_reuse
    net.reset_provider(404)
    r = channel_reuse(net)
    assert all(r.values()), r
    from ivl.scenarios import hidden_calldata, late_demand, odd_calldata, server_rules
    net.reset_provider(407)
    r = hidden_calldata(net, side, 60)
    assert all(r.values()), r
    net.reset_provider(410)
    r = odd_calldata(net, side, 60, np.random.default_rng(4))
    assert r["fate"] == "slashed" and r["strict_decoder_fails"], r
    net.reset_provider(408)
    r = server_rules(net, side.P.m, side.tokens[:40])
    assert all(r.values()), r
    net.reset_provider(406)
    assert late_demand(net, side, 60) == {"demand_rejected": True, "dispute_rejected": True}
    net.reset_provider(402)
    e = equivocation(net, side, 60, b"\x99" * 32)
    assert all(e.values()), e


def test_honest_provider_is_safe_on_extreme_operands(net, side):
    from ivl.fuzz import executor_on_wild_operands, tapes_match_engine
    rng = np.random.default_rng(8)
    assert tapes_match_engine(side.P, side.tr, side.tokens, side.n, 60, rng, 200) == 0
    n, kinds = executor_on_wild_operands(net.vm, side, rng, 8)
    assert n > 1000 and len(kinds) == 26
