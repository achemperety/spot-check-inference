"""Regression tests for the defects found after publication (README.md, "Defects found after publication"). Each one fails on the
published commit 9b9f7ac."""
import os

import pytest

ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141          # of secp256k1
HALF = ORDER // 2


@pytest.fixture(scope="module")
def devnet():
    chain = pytest.importorskip("ivl.chain")
    try:
        chain.tool("forge"), chain.tool("anvil")
    except RuntimeError as e:
        pytest.skip(str(e))
    chain.build()
    with chain.Chain() as c:
        yield c


# ---------------------------------------------------------------- defect 2: signatures that only the off-chain side took
def test_signer_takes_what_the_contract_takes(devnet):
    """Every form of a signature gets the same answer from `signer` and from `Receipts.recover`: an address, or none. Before the fix `signer`
    also took v = 0 or 1, the larger of the two s, and v = 35 to 38, none of which the contract takes."""
    from ivl import game
    rc = devnet.deploy("RecoverCheck")
    acct = game.key(1)
    dom, h = game.k256(b"some domain"), game.k256(b"some receipt or voucher")
    good = game.sign(acct, dom, h)
    r, s, v = good[:32], int.from_bytes(good[32:64], "big"), good[64]
    assert v in (27, 28) and 0 < s <= HALF
    b32 = lambda x: x.to_bytes(32, "big")  # noqa: E731
    forms = {
        "as signed": good,
        "v = 0 or 1": good[:64] + bytes([v - 27]),
        "the larger s": r + b32(ORDER - s) + bytes([55 - v]),
        "v = 35 or 36": good[:64] + bytes([v + 8]),
        "v = 37 or 38": good[:64] + bytes([v + 10]),
        "v = 29": good[:64] + bytes([29]),
        "the other v": good[:64] + bytes([55 - v]),
        "64 bytes": good[:64],
        "66 bytes": good + b"\0",
        "empty": b"",
        "s = 0": r + bytes(32) + bytes([v]),
        "r = 0": bytes(32) + good[32:],
        "r = order": b32(ORDER) + good[32:],
        "s just above half the order": r + b32(HALF + 1) + bytes([v]),
        "s = half the order": r + b32(HALF) + bytes([v]),
        "random bytes": os.urandom(64) + bytes([27]),
    }
    differ = []
    for name, sig in forms.items():
        on_chain = rc.functions.recover(dom, h, sig).call()
        on_chain = None if int(on_chain, 16) == 0 else on_chain
        assert on_chain == (acct.address if name == "as signed" else on_chain)
        if name in ("v = 0 or 1", "the larger s", "v = 35 or 36", "v = 37 or 38"):
            assert on_chain is None, name
        if game.signer(dom, h, sig) != on_chain:
            differ.append(name)
    assert not differ, "signer and Receipts.recover disagree on: " + "; ".join(differ)
