"""Regression tests for the defects found after publication (README.md, "Defects found after publication"). Each one fails on the
published commit 9b9f7ac."""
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
