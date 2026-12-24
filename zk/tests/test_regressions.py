"""Regression tests for the defects found after publication (README.md, "Defects found after publication"). Each one fails on the
published commit 9b9f7ac."""
import ctypes
import gc
import os

import numpy as np
import pytest

import spotzk as sz
from spotzk import protocol as pt

HERE = os.path.dirname(os.path.abspath(__file__))
IX = {k: i for i, k in enumerate("ub L d f H KV V T kP kN xtmax bos lc ln padU maxD mD exD qD qs qw qi gs gi ga m1 kf li mf Tw lnw padw jw qr padD al".split())}


def key_of(name, **over):
    """The public integers of a shipped key (tests/fixtures), some of them replaced."""
    p = [int(x) for x in np.load(os.path.join(HERE, "fixtures", name + ".npz"))["pub"]]
    for k, v in over.items():
        p[IX[k]] = v
    return p


def native_takes(ints):
    """Does the native verifier accept these integers as a key?"""
    z = np.zeros((ints[IX["T"]], 64), np.int16)
    try:
        v = sz.Verifier(dict(pub=np.array(ints, np.int32), cos=z, sin=z, wroot=bytes(32)))
    except ValueError:
        return False
    sz.lib().sz_vfree(sz.vp(v.h))
    return True


@pytest.fixture(scope="module")
def shape_contract():
    chain = pytest.importorskip("spotzk.chain", reason="web3 is not installed")
    try:
        chain.tool("forge"), chain.tool("anvil")
    except RuntimeError as e:
        pytest.skip(str(e))
    chain.build()
    with chain.Chain() as c:
        yield c, c.deploy("SpotShape")


def shape_image(shape_contract, ints):
    """What SpotShape returns for a key: the sizes that the other contracts work with. None: it reverts with Unsupported. Any other answer fails the test."""
    c, shape = shape_contract
    data = pt.u32(*(v & 0xffffffff for v in ints))
    r = c.w3.provider.make_request("eth_call", [{"to": shape.address, "data": "0x" + data.hex(), "gas": hex(30_000_000)}, "latest"])
    if r.get("error"):
        assert str(r["error"].get("data", "")).removeprefix("0x") == pt.keccak(b"Unsupported()")[:4].hex(), r["error"]
        return None
    return bytes.fromhex(r["result"][2:])


# The keys that were shipped or measured: the tiny model at T = 64, the 1.1B model at T = 64, 128, 256 and 512. No fix may refuse one of them or
# change what SpotShape returns for it; the hashes are those of its answers at 9b9f7ac.
SHIPPED = {"tiny, T = 64": (key_of("tiny0"), "aa6ad1a621dadc8514f005bd983129033e06e5b6b1ba96c3223159421c232a8b"),
           "real, T = 64": (key_of("real0", T=64), "8276668e5b4929c304ed44ee24afa08315fa469df400ee2eca9409d0819c7486"),
           "real, T = 128": (key_of("real0"), "eaf3a57b49157420c70dff4e78c2a4c87d7a148593255b1c98b9507eeda42b65"),
           "real, T = 256": (key_of("real0", T=256), "6e864f4d77862cb264259e539160153ab7c60e263c436fd9df1e56de2a7e1e68"),
           "real, T = 512": (key_of("real0", T=512), "68a122464ff6f2747dae50c302727e3cea25fcd96e71d1664cefdd6330219313")}


def shipped_keys_as_before(shape_contract):
    for name, (k, image) in SHIPPED.items():
        assert native_takes(k), name
        got = shape_image(shape_contract, k)
        assert got is not None and pt.keccak(got).hex() == image, name


# ---------------------------------------------------------------- defect 1: keys whose normalisation check says nothing
# SR = max(14, 6 + log2 T). Two limbs of SR bits cover 2^32 > p from T = 1024 on; and the sum of d squares below 2^18 must stay below
# p - 2^(2 SR), which fails for d = 4096 at T = 512 and for every d >= 8192 (PROTOCOL.md 7.3). Besides T, the keys below change d, H, f, KV
# and ub together, so that the contract's other rules hold (d = 4 u, f = 11 u, 128 KV = u).
WIDE = dict(ub=10, d=4096, H=64, f=11264, KV=8)
TAKEN = [key_of("real0", T=256, **WIDE)]
REFUSED = [key_of("real0", T=1024, ub=10, f=11264, KV=8), key_of("real0", T=2048, ub=11, f=22528, KV=16), key_of("real0", T=1024, **WIDE),
           key_of("real0", T=512, **WIDE), key_of("real0", T=512, d=4096, H=64, f=4096),
           key_of("real0", T=64, ub=11, d=8192, H=128, f=22528, KV=16), key_of("real0", T=128, ub=10, d=8192, H=128, f=8192, KV=8)]


def test_keys_beyond_the_normalisation_check_are_refused_natively(tmp_path):
    for k in [k for k, _ in SHIPPED.values()] + TAKEN:
        assert native_takes(k), k[:8]
    for k in REFUSED:
        assert not native_takes(k), k[:8]
    # the prover: a model exported with 1,024 positions. T = 512 with tables stored for 1,024 stays a key (the capacity Tw is not the context)
    import random_model
    m = sz.load_model(random_model.make("t1024", 1000, 256, 704, 2, 4, 2, str(tmp_path), npos=1024))
    pr = sz.Prover(m, "tiny", T=512, Tw=1024)
    sz.lib().sz_free(sz.vp(pr.h))
    with pytest.raises(ValueError):
        sz.Prover(m, "tiny", T=1024, Tw=1024)
    # sizes without a key remain available to the extrapolation (tools/extrapolate.py), and only on request
    big = (9, 44, 8192, 22528, 128, 8, 128256)
    assert sz.shape_only(big, dict(sz.PRESETS["real"], T=128, lnw=40), key=False)["unit"] == 512
    with pytest.raises(ValueError):
        sz.shape_only(big, dict(sz.PRESETS["real"], T=128, lnw=40))


def test_keys_beyond_the_normalisation_check_are_refused_by_the_contract(shape_contract):
    shipped_keys_as_before(shape_contract)
    for k in TAKEN:
        assert shape_image(shape_contract, k) is not None, k[:8]
    for k in REFUSED:
        assert shape_image(shape_contract, k) is None, k[:8]


# ---------------------------------------------------------------- defect 2: signatures that only the off-chain side took (the copy of the prototype)
def test_signer_of_the_prototype_copy_takes_what_the_contract_takes():
    """`signer` in third_party/intllm-verify/py/ivl/game.py is the same code as in reexec/, where a test compares it with `Receipts.recover` on a
    devnet (reexec/tests/test_regressions.py). Here: the four forms that the contract refuses and this function took. The function is taken out
    of its file, because the module needs the prototype's own engine library, which zk/ does not build."""
    import ast
    import types
    Account = pytest.importorskip("eth_account").Account
    path = os.path.join(HERE, "..", "third_party", "intllm-verify", "py", "ivl", "game.py")
    with open(path) as fh:
        body = ast.parse(fh.read()).body
    keep = [n for n in body if (isinstance(n, ast.FunctionDef) and n.name in ("k256", "sign", "signer")) or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "HALF")]
    game = {"Account": Account, "T": types.SimpleNamespace(keccak=pt.keccak)}
    exec(compile(ast.Module(keep, []), path, "exec"), game)
    order = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    acct = Account.from_key(pt.keccak(b"a key for this test only"))
    dom, h = pt.keccak(b"some domain"), pt.keccak(b"some receipt or voucher")
    good = game["sign"](acct, dom, h)
    r, s, v = good[:32], int.from_bytes(good[32:64], "big"), good[64]
    assert game["signer"](dom, h, good) == acct.address
    taken = [name for name, sig in {"v = 0 or 1": good[:64] + bytes([v - 27]), "the larger s": r + (order - s).to_bytes(32, "big") + bytes([55 - v]),
                                    "v = 35 or 36": good[:64] + bytes([v + 8]), "v = 37 or 38": good[:64] + bytes([v + 10])}.items()
             if game["signer"](dom, h, sig) is not None]
    assert not taken, "signer takes: " + "; ".join(taken)


# ---------------------------------------------------------------- defect 3: packed copies of the weights that outlived their model
def test_a_second_model_is_computed_with_its_own_weights(tiny_path):
    """The engine inside libspot.so (third_party/intllm-verify/engine/engine.c) finds the packed copies of a matrix by the matrix's address, and
    nothing ever dropped them: a model loaded where a freed one had lain was computed with the freed one's weights. Here: the tiny model, freed,
    then the same shape with 4-bit weights. Once with the library object that load_model uses, once with the one of spotzk.lib(), which has not been
    told the types of the engine's functions. The same test for the engine's own library is in reexec/tests/test_regressions.py."""
    from ivl.engine import IntModel, Trace, load_lib
    lib = load_lib(sz.core.LIB)
    w = np.zeros((16, 128), np.int16)
    built = lib.ivl_alt_add(w.ctypes.data_as(ctypes.c_void_p), 16, 128, 1)
    lib.ivl_alt_clear()
    if not built:
        pytest.skip("SKIPPED, NOT PASSED: this build of the engine keeps no packed copies of the weights on this CPU (they need AMX-INT8, AVX512-VBMI "
                    "and AVX512-VNNI), so the defect cannot show here")
    first, second = tiny_path, tiny_path.replace("tiny.imodel", "tiny_w4.imodel")
    tok = np.arange(1, 40, dtype=np.int32)

    def rows(path, fast, lib=lib):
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
    for obj in (lib, sz.lib()):
        for fast in (False, True, False):
            rows(first, True, obj)
            gc.collect()
            assert np.array_equal(rows(second, fast, obj), want), "the second model was computed with packed copies of the first"
            gc.collect()
        assert lib.ivl_alt_live() == 0                                   # the copies went with their weights
