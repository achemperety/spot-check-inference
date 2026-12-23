"""The contracts on a local devnet with today's rules (Osaka: 24,576 bytes of code, 2^24 gas per transaction, calldata floor).
Proofs come from tests/fixtures (tools/chain_fixtures.py), so neither the real model nor its weight commitment is needed."""
import json
import os
import random

import numpy as np
import pytest

import spotzk as sz
from spotzk import protocol as pt

chain = pytest.importorskip("spotzk.chain", reason="web3 is not installed")
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = [f"{m}{i}" for m in ("tiny", "real") for i in range(4)]
P = 2**31 - 2**24 + 1
NAMES = ["Unverifiable", "Valid", "Invalid"]


class Case:
    def __init__(self, name):
        f = os.path.join(HERE, "fixtures", name + ".npz")
        self.pub, roots, ns, uses, cols, self.proof = pt.load_case(f)
        self.root, self.n, self.use, self.col = roots[0], ns[0], uses[0], cols[0]
        z = np.load(f)
        self.tokens, self.plen = z["tokens"], int(z["plen"])
        self.tree = chain.rotary_tree(self.pub)
        self.vk = pt.keccak(chain.key(self.pub, self.tree))
        self.native = sz.Verifier(self.pub)

    def both(self, spot, proof=None, root=None, n=None, use=None, col=None):
        """(native verdict, contract verdict) on a possibly altered statement or proof."""
        a = dict(root=self.root if root is None else root, n=self.n if n is None else n, use=self.use if use is None else use, col=self.col if col is None else col)
        q = self.proof if proof is None else proof
        nat = self.native.verify([a["root"]], [a["n"]], [a["col"]], q, [a["use"]])
        return nat, spot.verify(self.vk, *chain.pack(self.pub, a["root"], a["n"], a["use"], a["col"], q, self.tree))


@pytest.fixture(scope="module")
def ch():
    try:
        chain.tool("forge"), chain.tool("anvil")
    except RuntimeError as e:
        pytest.skip(str(e))
    chain.build()
    with chain.Chain() as c:
        yield c


@pytest.fixture(scope="module")
def spot(ch):
    return chain.Spot(ch)


@pytest.fixture(scope="module")
def cases():
    return {c: Case(c) for c in CASES}


def test_contracts_fit(ch, spot):
    """Deployed above on a node that enforces the limits; the sizes themselves."""
    size = {c: ch.size(c) for c in ("SpotAdapter", "SpotAlgebra", "SpotAlgebra2", "SpotShape", "SpotCheck")}
    assert all(0 < v <= 24576 for v in size.values()), size


@pytest.mark.parametrize("name", CASES)
def test_honest_proof(spot, cases, name):
    assert cases[name].both(spot) == (True, True)


def sections(c):
    """Offsets of the parts of a proof that come first; everything after them is openings."""
    s = sz.shape(c.native.h)
    return {"witness commitment": 0, "first nonce": 32, "messages": 40, "second commitment": 40 + 16 * (s["pads"] - 6 - 3 * int(np.ceil(np.log2(s["pads_all"] - s["pads"]))) + 1)}


@pytest.mark.parametrize("name", ["tiny1", "real1"])
def test_same_verdict_on_tampered_proofs(spot, cases, name):
    """C5: whatever is changed, native verifier and contract agree, and neither accepts."""
    c, rng, bad = cases[name], random.Random(7), []
    q = c.proof
    flip = lambda i, b=None: q[:i] + bytes([q[i] ^ (b or 1 << rng.randrange(8))]) + q[i + 1:]  # noqa: E731
    sec = sections(c)
    for k, i in sec.items():
        bad += [(k, flip(i + rng.randrange(8))), (k, flip(i + 20))]
    bad += [("anywhere", flip(rng.randrange(len(q)))) for _ in range(60 if name == "tiny1" else 40)]
    bad += [("end", flip(len(q) - 1 - rng.randrange(400))) for _ in range(6)]
    bad += [("cut", q[:-1]), ("cut", q[:-26]), ("cut", q[: len(q) // 2]), ("cut", q[:100]), ("cut", b""), ("longer", q + b"\0"), ("longer", q + bytes(26))]
    # a number that is not below p stands for the same field element; both sides must refuse it
    for _ in range(12):
        i = sec["messages"] + 4 * rng.randrange((sec["second commitment"] - sec["messages"]) // 4)
        v = int.from_bytes(q[i:i + 4], "big")
        if v + P < 2**32:
            bad.append(("not reduced", q[:i] + (v + P).to_bytes(4, "big") + q[i + 4:]))
    for other in ("tiny2", "real2"):
        if other[:4] == name[:4]:
            bad.append(("another proof", cases[other].proof))
    # parts swapped between two honest proofs of the same key
    o = cases[name[:-1] + "2"].proof
    m = sec["second commitment"]
    bad += [("spliced", q[:m] + o[m:]), ("spliced", o[:m] + q[m:])]
    for what, x in bad:
        got = c.both(spot, proof=x)
        assert got == (False, False), (what, got)


@pytest.mark.parametrize("name", ["tiny1", "real1"])
def test_same_verdict_on_changed_statements(spot, cases, name):
    c = cases[name]
    _, t, tok, nxt, out = c.col
    V, T = int(c.pub["pub"][6]), int(c.pub["pub"][7])
    st = [dict(root=bytes([c.root[0] ^ 1]) + c.root[1:]), dict(root=c.root[:31] + bytes([c.root[31] ^ 1])), dict(n=c.n - 1), dict(n=T + 1), dict(use=c.use ^ 1), dict(use=2),
          dict(col=(0, t + 1, tok, nxt, out)), dict(col=(0, 0, tok, nxt, out)), dict(col=(0, c.n, tok, nxt, out)), dict(col=(0, t, tok ^ 1, nxt, out)), dict(col=(0, t, tok, nxt ^ 1, out)),
          dict(col=(0, t, tok, nxt, 1 - out)), dict(col=(0, t, V, nxt, out)), dict(col=(0, t, tok, V, out)), dict(col=(0, t, tok, nxt, 2))]
    for a in st:
        assert c.both(spot, **a) == (False, False), a


def test_arguments_of_the_adapter(spot, cases):
    """What does not fit the entry is a definite no; what cannot be decided reverts."""
    c = cases["tiny1"]
    com, out, blob = chain.pack(c.pub, c.root, c.n, c.use, c.col, c.proof, c.tree)
    f = spot.adapter.functions.verify
    g = {"gas": 60_000_000}
    good = (spot.target.address, c.vk, 4, [com], out, blob)
    assert f(*good).call(g) is True
    edit = lambda **k: [k.get(n, v) for n, v in zip(("target", "vk", "size", "coms", "out", "blob"), good)]  # noqa: E731
    assert f(*edit(vk=bytes(32))).call(g) is False
    assert f(*edit(size=8)).call(g) is False
    assert f(*edit(coms=[com, com])).call(g) is False
    assert f(*edit(coms=[])).call(g) is False
    assert f(*edit(coms=[bytes(32)])).call(g) is False
    assert f(*edit(out=out + b"\0")).call(g) is False
    assert f(*edit(out=pt.u32(c.col[3] ^ 1))).call(g) is False
    assert f(*edit(blob=b"")).call(g) is False
    k = len(chain.key(c.pub, c.tree))
    for i in (0, 5, k - 40, k - 1, k + 3, k + 255, k + 300):              # integers, roots, rotary row and path
        assert f(*edit(blob=blob[:i] + bytes([blob[i] ^ 4]) + blob[i + 1:])).call(g) is False
    # another key entirely: the hash fits, the proof does not
    b2 = blob[:k - 40] + bytes([blob[k - 40] ^ 4]) + blob[k - 39:]
    assert f(*edit(blob=b2, vk=pt.keccak(b2[:k]))).call(g) is False
    # a key these contracts do not support, a target that is none, too little gas: no verdict
    b3 = pt.u32(int(c.pub["pub"][0]) + 20) + blob[4:]
    assert spot.verify(pt.keccak(b3[:k]), com, out, b3).startswith("revert")
    assert spot.verify(c.vk, com, out, blob, target=spot.registry.address).startswith("revert")
    r = spot.ch.w3.provider.make_request("eth_call", [{"to": spot.adapter.address, "data": spot.adapter.encode_abi("verify", good), "gas": hex(9_000_000)}, "latest"])
    assert "error" in r


def seed_for(c, req, k):
    """A client seed whose challenge includes the fixture's position."""
    for i in range(100000):
        s = pt.keccak(b"seed" + pt.u32(i))
        p = pt.challenge(s, req, c.root, c.tokens, c.n, k, order="drawn")
        if c.col[1] in p:
            return s, p.index(c.col[1])


@pytest.mark.parametrize("name", CASES)
def test_dispute_in_one_transaction(ch, spot, cases, name):
    """G1, G2: commit, open the seed, prove one drawn column through registry, ProofCheck and adapter, under the gas cap."""
    c, k = cases[name], 4
    e, vid = spot.register(c.pub, c.tree)
    sc = ch.deploy("SpotCheck", spot.registry.address, vid)
    req = pt.keccak(b"request " + name.encode())
    seed, i = seed_for(c, req, k)
    tok = pt.u32(*c.tokens)
    f = sc.functions
    a = ch.acc[1]
    args = (req, pt.keccak(seed), c.root, pt.keccak(tok), c.n, c.plen, k)
    cid = f.commit(*args).call({"from": a})
    ch.send(f.commit(*args), a)
    ch.send(f.open(cid, seed), ch.acc[2])
    assert f.positions(cid).call() == pt.challenge(seed, req, c.root, c.tokens, c.n, k, order="drawn")
    com, out, blob = chain.pack(c.pub, c.root, c.n, c.use, c.col, c.proof, c.tree)
    assert out == tok[4 * c.col[1] + 4: 4 * c.col[1] + 8]
    need = chain.adapter_gas(spot, c.vk, com, out, blob)
    copy = (spot.adapter.address, spot.target.address, need)
    # simulated first (calls change no state): a defect in the openings is found on the way: Invalid. One in the last messages only shows at the
    # end; with no gas to spare ERC-8535 then answers Unverifiable, because such a zero could also come from running out. With a tenth more it is Invalid
    flip = lambda j: blob[:j] + bytes([blob[j] ^ 1]) + blob[j + 1:]  # noqa: E731
    assert f.prove(cid, i, c.use, tok, e, copy, flip(len(blob) * 6 // 10)).call({"from": a, "gas": chain.TX_CAP}) == 2
    assert f.prove(cid, i, c.use, tok, e, copy, flip(len(blob) - 1)).call({"from": a, "gas": chain.TX_CAP}) == 0
    if name.startswith("tiny"):
        assert f.prove(cid, i, c.use, tok, e, (copy[0], copy[1], need * 11 // 10), flip(len(blob) - 1)).call({"from": a, "gas": chain.TX_CAP}) == 2
    assert f.prove(cid, i, c.use, tok, e, (copy[0], copy[1], need // 2), blob).call({"from": a, "gas": chain.TX_CAP}) == 0
    r = ch.send(f.prove(cid, i, c.use, tok, e, copy, blob), a, gas=chain.TX_CAP)
    assert f.status(cid, c.col[1]).call() == 1 and r["gasUsed"] <= chain.TX_CAP
    ev = sc.events.Checked().process_receipt(r)[0]["args"]
    assert NAMES[ev["status"]] == "Valid" and ev["position"] == c.col[1]
    # every proof uses up the random row it opens: a second proof with the same row is refused (zero knowledge, PROTOCOL.md 6.1)
    with pytest.raises(Exception):
        f.prove(cid, i, c.use, tok, e, copy, blob).call({"from": a, "gas": chain.TX_CAP})
    assert f.usedRows(cid).call() == 1 << c.use
    rec = {"case": name, "tx gas": r["gasUsed"], "adapter gas": need, "proof bytes": len(blob), "native proof bytes": len(c.proof), "column": list(map(int, c.col)), "n": int(c.n)}
    print(json.dumps(rec))
    if os.environ.get("SPOT_GAS_LOG"):                              # bench/gas.py collects G1 and G2 this way
        with open(os.environ["SPOT_GAS_LOG"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def test_limits_are_enforced(ch, spot):
    """The node really applies the cap this result is about."""
    with pytest.raises(Exception, match="(?i)gas"):
        ch.w3.eth.send_transaction({"from": ch.acc[0], "to": ch.acc[1], "gas": chain.TX_CAP + 1})
