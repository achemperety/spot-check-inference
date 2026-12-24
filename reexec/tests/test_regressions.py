"""Regression tests for the defects found after publication (README.md, "Defects found after publication"). Each one fails on the
published commit 9b9f7ac."""
import ctypes
import gc
import os

import numpy as np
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


# ---------------------------------------------------------------- defect 3: packed copies of the weights that outlived their model
def keeps_packed_copies(lib):
    """Does this build of the engine keep packed copies of weight matrices on this CPU? It needs AMX-INT8, AVX512-VBMI and AVX512-VNNI."""
    w = np.zeros((16, 128), np.int16)
    got = lib.ivl_alt_add(w.ctypes.data_as(ctypes.c_void_p), 16, 128, 1)
    lib.ivl_alt_clear()
    return bool(got)


def test_a_second_model_is_computed_with_its_own_weights(tiny_dir):
    """The engine finds the packed copies of a matrix by the matrix's address, and nothing ever dropped them: a model loaded where a freed one had
    lain was computed with the freed one's weights. Here: the tiny model, freed, then the same shape with 4-bit weights."""
    from ivl.engine import IntModel, Trace, load_lib
    lib = load_lib()
    if not keeps_packed_copies(lib):
        pytest.skip("SKIPPED, NOT PASSED: this build of the engine keeps no packed copies of the weights on this CPU (they need AMX-INT8, AVX512-VBMI "
                    "and AVX512-VNNI), so the defect cannot show here")
    first, second = (os.path.join(tiny_dir, n) for n in ("tiny.imodel", "tiny_w4.imodel"))
    tok = np.arange(1, 40, dtype=np.int32)

    def rows(path, fast):
        m = IntModel(path, lib)
        if fast:
            m.accelerate()
        tr = Trace(m, len(tok))
        tr.forward(tok)
        return tr.HF.copy()
    lib.ivl_alt_use(0)                                                   # without any packed copy: the reference
    want = rows(second, False)
    lib.ivl_alt_use(3)
    assert not np.array_equal(rows(first, False), want)
    for fast in (False, True, False):
        rows(first, True)
        gc.collect()
        assert np.array_equal(rows(second, fast), want), "the second model was computed with packed copies of the first"
        gc.collect()
    # the copies live as long as the weights they belong to: built once, kept while another model object uses the same memory, gone with it
    assert lib.ivl_alt_live() == 0
    m = IntModel(first, lib)
    m.accelerate()
    n = lib.ivl_alt_live()
    m.accelerate()
    other = m.with_lib(lib)
    assert n > 0 and lib.ivl_alt_live() == n
    del m
    gc.collect()
    assert lib.ivl_alt_live() == n
    del other
    gc.collect()
    assert lib.ivl_alt_live() == 0
