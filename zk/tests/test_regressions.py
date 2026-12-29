"""Regression tests for the defects found after publication (README.md, "Defects found after publication"). Each one fails on the
published commit 9b9f7ac."""
import ctypes
import gc
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import types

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


# ---------------------------------------------------------------- defect 4: libspot.so and the engine's own library took over each other's calls
CAPTURED = "ivl_attn_group ivl_embed ivl_gemm ivl_lm ivl_minshift ivl_norm ivl_norm_rows ivl_o_row ivl_pm ivl_qkv ivl_rsqrt kk_hash kk_many kk_rows8".split()
ZK = os.path.dirname(HERE)
LIBIVL = os.path.join(os.path.dirname(ZK), "reexec", "engine", "libivl.so")


def python(code, *args, **env):
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, cwd=ZK, env=dict(os.environ, **env))


def test_libspot_keeps_its_engine_to_itself(tiny, prompts, tmp_path):
    """libspot.so holds a copy of the integer engine under the engine's own names. It was loaded with RTLD_GLOBAL, so every library loaded later
    found those names first; and its own calls from one engine function to another went through the global names too. Now its names stay out of
    the global scope, and a decoy that offers them to everybody is never called: served rows and a request commitment are what they are without it."""
    r = python("import ctypes, sys; sys.path.insert(0, 'py'); import spotzk; spotzk.lib(); g = ctypes.CDLL(None); print([n for n in sys.argv[1:] if hasattr(g, n)])",
               "sz_new", "ivl_forward", *CAPTURED)
    assert r.returncode == 0 and r.stdout.strip() == "[]", r.stdout + r.stderr[-300:]
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    src, lib = str(tmp_path / "decoy.c"), str(tmp_path / "decoy.so")
    with open(src, "w") as fh:
        fh.write("#include <stdio.h>\n#include <stdlib.h>\n" + "".join(f'void {n}(void) {{ fputs("the decoy was called instead of the engine: {n}\\n", stderr); abort(); }}\n' for n in CAPTURED))
    subprocess.run([cc, "-shared", "-fPIC", "-o", lib, src], check=True)
    code = """
import ctypes, sys
ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
sys.path.insert(0, "py")
import numpy as np
import spotzk as sz
from spotzk import protocol as pt
m = sz.load_model(sys.argv[2])
s = pt.serve(m, np.array(eval(sys.argv[3]), np.int32), 32, 128)
pr = sz.Prover(m, "tiny", T=128)
print(pt.keccak(s.tokens.tobytes() + s.rq.K.tobytes() + s.rq.V.tobytes()).hex(), pr.commit(sz.Request(s.tokens, s.rq.K, s.rq.V, s.n, seed=bytes(32))).hex())
"""
    s = pt.serve(tiny.m, prompts[2], 32, 128)
    want = [pt.keccak(s.tokens.tobytes() + s.rq.K.tobytes() + s.rq.V.tobytes()).hex(), tiny.pr.commit(sz.Request(s.tokens, s.rq.K, s.rq.V, s.n, seed=bytes(32))).hex()]
    r = python(code, lib, tiny.m.path, repr(prompts[2].tolist()))
    assert r.returncode == 0 and r.stdout.split() == want, r.stderr[-300:]


@pytest.mark.skipif(not os.path.exists(LIBIVL), reason="SKIPPED, NOT PASSED: reexec/engine/libivl.so is not built (make -C reexec engine)")
def test_an_engine_loaded_after_libspot_calls_its_own_functions(tiny_path):
    """The symptom as it was found: with LD_DEBUG=bindings the dynamic loader names every call it resolves. An engine library loaded after
    libspot.so had fourteen of its calls bound to libspot.so. Neither library may be bound to the other."""
    code = """
import os, sys
sys.path.insert(0, "py")
import spotzk as sz
sz.lib()
import numpy as np
from ivl.engine import IntModel, Trace, load_lib
m = IntModel(sys.argv[1], load_lib(sys.argv[2]))
tr = Trace(m, 39)
tr.forward(np.arange(1, 40, dtype=np.int32))
print("rows", int(np.abs(tr.HF).sum()))
"""
    r = python(code, tiny_path, LIBIVL, LD_DEBUG="bindings")
    assert r.returncode == 0 and r.stdout.startswith("rows"), r.stderr[-300:]
    names = [ln.split("`")[1].rstrip("'") for ln in r.stderr.splitlines()
             if "binding file" in ln and (("libivl.so [0] to" in ln and "libspot.so [0]:" in ln) or ("libspot.so [0] to" in ln and "libivl.so [0]:" in ln))]
    assert not names, "bound across the two libraries: " + " ".join(sorted(set(names)))
    assert "libivl.so [0] to" in r.stderr and "libspot.so [0] to" in r.stderr           # the loader did report bindings of both


# ---------------------------------------------------------------- defect 6: keys for which the contracts called honest proofs Invalid
# What the contracts take for granted (Shape.read; PROTOCOL.md 10), and for each condition a model or a key that breaks it. At 9b9f7ac the native
# verifier accepts an honest proof under every one of these keys, and ERC-8535 reports it as Invalid.
TINY = dict(D=256, u=64, fu=11, L=2, KV=2, T=64)
BREAKS = {"fu >= 9": dict(TINY, fu=7), "du = 4, here 2": dict(TINY, u=128, T=128), "du = 4, here 8": dict(TINY, D=512, fu=9), "L >= 2": dict(TINY, D=512, u=128, L=1, T=128),
          "L au a multiple of 8": dict(TINY, L=3), "lc - ub >= 5": dict(TINY, lc=10, m1=9), "lc - ub <= 8": dict(TINY, lc=15, m1=11), "m1 >= ub + 3": dict(TINY, D=512, u=128, KV=1, m1=9, padD=2),
          "kf <= mf + 1": dict(TINY, m1=11, mf=4, kf=6)}
STATUS = ["Unverifiable", "Valid", "Invalid"]


@pytest.fixture(scope="module")
def spot(shape_contract):
    from spotzk import chain
    return chain.Spot(shape_contract[0])


def draw(rng):
    """A key that Shape.read lets through: the shape of the model and the integers of the protocol at random."""
    pick = lambda *a: a[rng.integers(len(a))]  # noqa: E731
    u = pick(64, 128)
    ub, T = u.bit_length() - 1, pick(*[t for t in (64, 128) if t <= u])
    L, kvu = pick(2, 4, 6) if T == 64 else pick(2, 3, 5), pick(1, 2, 4) if u == 128 else pick(2, 4, 8)
    row = (4 * L * kvu + 3).bit_length()                                  # rows of the request, 2^row units, hold at least 4 positions and 4 random units
    hb, mf = pick(*range(max(5, row), 9)), pick(4, 5, 6, 7)               # main rows: 2^hb units
    return dict(D=4 * u, u=u, fu=pick(9, 11, 13, 15), L=L, KV=kvu * u // 128, T=T, V=pick(100, 1000, 3000), lc=ub + hb, m1=ub + pick(*range(max(3, row), hb + 1)),
                mf=mf, kf=pick(*range(1, mf + 2)), li=pick(2, 3, 4), exD=pick(1, 2, 3), kN=pick(9, 10, 11))


def one_request(spot, k, seed, tmp, tiny_path):
    """A request from beginning to end under key k: served, committed, one position drawn by SpotCheck, proven, checked through registry, ProofCheck and
    adapter. Returns the native verdict and the ERC-8535 status, then native and adapter's verdict on the same proof with another next token."""
    import random_model
    from spotzk import chain
    ub, V = k["u"].bit_length() - 1, k.get("V", 1000)
    path = tiny_path
    if [k[i] for i in TINY if i != "T"] + [V] != [TINY[i] for i in TINY if i != "T"] + [1000]:
        path = random_model.make("m", V, k["D"], k["u"] * k["fu"], k["L"], k["D"] // 64, k["KV"], str(tmp))
    m = sz.load_model(path)
    assert m.hdr["cfg"]["had_block"] == k["u"]
    over = dict(lc=ub + 6, m1=ub + 4, padD=4, lnw=18, qs=60, qD=60, qw=10, qi=30, gs=4, gi=4, ga=4)
    over.update({i: v for i, v in k.items() if i in ("lc", "m1", "mf", "kf", "li", "exD", "kN", "padD")})
    pr = sz.Prover(m, "tiny", T=k["T"], al=8, ln=over["lc"] + 2, **over)
    pr.make_weights(str(tmp / "w"))
    pr.load_weights(str(tmp / "w"))
    prompt = np.random.default_rng(seed).integers(3, V, size=24).astype(np.int32)
    prompt[0] = 1
    s = pt.serve(m, prompt, 32, k["T"])
    pub, root, tok, secret, ch = pr.public(), pr.commit(s.rq), pt.u32(*s.tokens), pt.keccak(b"client" + pt.u32(seed)), spot.ch
    tree = chain.rotary_tree(pub)
    e, vid = spot.register(pub, tree)
    f = ch.deploy("SpotCheck", spot.registry.address, vid).functions
    commit = f.commit(bytes(32), pt.keccak(secret), root, pt.keccak(tok), s.n, s.plen, 1)
    cid = commit.call({"from": ch.acc[1]})
    ch.send(commit, ch.acc[1])
    ch.send(f.open(cid, secret), ch.acc[2])
    col = s.column(f.positions(cid).call()[0])
    other = (*col[:3], (col[3] + 1) % V, col[4])
    proof, roots = pr.prove([s.rq], [col])
    assert roots == [root]
    ver, pack = sz.Verifier(pub), lambda c: chain.pack(pub, root, s.n, 0, c, proof, tree)
    status = f.prove(cid, 0, 0, tok, e, (spot.adapter.address, spot.target.address, 100_000_000), pack(col)[2]).call({"from": ch.acc[1], "gas": 150_000_000})
    got = ver.verify(roots, [s.n], [col], proof, [0]), STATUS[status], ver.verify(roots, [s.n], [other], proof, [0]), spot.verify(pt.keccak(chain.key(pub, tree)), *pack(other))
    sz.lib().sz_vfree(sz.vp(ver.h))
    sz.lib().sz_free(sz.vp(pr.h))
    shutil.rmtree(tmp / "w")                                              # 70 to 140 MB
    return got


def test_no_honest_proof_is_called_invalid(shape_contract, spot, tmp_path, tiny_path):
    """The search behind the rule of Shape.read, in small, with fixed seeds: one key for every condition, broken, then keys that meet them all. For the
    first the contracts have to say that they cannot decide, for the others exactly what the native verifier says."""
    shipped_keys_as_before(shape_contract)
    got = {name: one_request(spot, k, i, tmp_path / f"b{i}", tiny_path) for i, (name, k) in enumerate(BREAKS.items())}
    assert all(r[0] and not r[2] for r in got.values()), got              # the native verifier takes the honest proof and not the other one
    wrong = [f"{name}: {r[1]}" for name, r in got.items() if r[1] != "Unverifiable"]
    assert not wrong, "ERC-8535 status of an honest proof under a key that breaks a condition: " + "; ".join(wrong)
    assert all(r[3] == "revert Unsupported" for r in got.values()), got
    assert shape_image(shape_contract, key_of("tiny0", mf=3)) is None     # mf >= 4: without a proof, because prover and native verifier refuse the key as well (defect 9)
    rng = np.random.default_rng(394)                                      # five keys with fu = 9, 11, 13, 15, widths 256 and 512, both contexts, lc - ub = 5, 6, 7, 8, kvu = 1, 2, 4, 8
    for i in range(5):
        k = draw(rng)
        assert one_request(spot, k, i, tmp_path / f"a{i}", tiny_path) == (True, "Valid", False, False), k


# ---------------------------------------------------------------- defect 7: numbers of key-value heads for which the engine had no room
ROOM = """
import ctypes as C, sys
sys.path.insert(0, "py")
import numpy as np
from spotzk.protocol import keccak
from ivl.engine import CModel, ptr
lib = C.CDLL(sys.argv[1])
lib.ivl_o_row.argtypes = [C.c_void_p] * 5
rng = np.random.default_rng(7)

def packed(row, bits):
    n = 0
    for v in row:
        n = n << bits | int(v) & (1 << bits) - 1
    return n.to_bytes(len(row) * bits // 8, "big")

for H in (1, 4, 16, 17, 24, 32, 64, 100, 128):               # one attention row, for every way to share H heads among key-value heads
    for KV in [k for k in range(1, H + 1) if H % k == 0]:
        m, av = CModel(H=H, KV=KV, hd=64, act=10), rng.integers(-1 << 20, 1 << 20, H * 64).astype(np.int32)
        o, ext, gs, rows = np.zeros(H * 64, np.int16), np.zeros((KV, 2), np.int32), C.c_int32(), av.reshape(KV, -1)
        s = lib.ivl_o_row(C.byref(m), ptr(av), ptr(o), ptr(ext), C.byref(gs))
        cut = lambda k: (rows + (1 << k - 1)) >> k                             # rounded; the shift is the smallest that brings every value into 10 bits
        assert (cut(s) == o.reshape(KV, -1)).all() and o.max() < 512 and o.min() >= -512, (H, KV)
        assert gs.value == ((cut(s - 1) > 511) | (cut(s - 1) < -512)).any(1).tolist().index(True), (H, KV)
        assert (ext == np.stack([rows.max(1), rows.min(1)], 1)).all(), (H, KV)
n = 9
for H, KV in ((4, 2), (13, 1), (14, 1), (32, 2), (128, 1)):    # the leaves of nine tokens and one layer, against rows packed and hashed here
    K, V = (rng.integers(-512, 512, (KV, n, 64)).astype(np.int16) for _ in "KV")
    O, F = (rng.integers(-512, 512, (n, KV, H // KV * 64)).astype(np.int16) for _ in "OF")
    S = np.arange(n, dtype=np.int32)
    G, out = S % KV, np.zeros((4 * KV * n, 32), np.uint8)
    lib.cm_v2_leaves(1, KV, 64, H // KV * 64, C.c_long(n), C.c_long(n), *map(ptr, (K, V, O, S, G, F, out)))
    want = [packed(r, 12) for g in K for r in g] + [packed(r, 10) for g in V for r in g]
    want += [packed([*r, S[t], G[t], 0, 0], 10) for t in range(n) for r in O[t]] + [packed([*r, 0, 0, 0, 0], 10) for t in range(n) for r in F[t]]
    assert out.tobytes() == b"".join(map(keccak, want)), (H, KV)
print("ok")
"""


def test_the_engine_has_room_for_every_number_of_key_value_heads(tmp_path):
    """`ivl_o_row` kept two values for each key-value head in an array of 32: with more than 16 of them it wrote past the end. `cm_v2_leaves` had 1,088
    bytes for a packed row, too few once more than 13 heads share a key-value head. The engine is built here with a guard value behind the local arrays
    of every function (-fstack-protector-all), which ends the process when it was overwritten."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    lib, engine = str(tmp_path / "guarded.so"), os.path.join(ZK, "third_party", "intllm-verify", "engine")
    subprocess.run([cc, "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-w", "-fstack-protector-all", "-o", lib,
                    *(os.path.join(engine, f) for f in ("engine.c", "keccak.c", "commit.c"))], check=True)
    r = python(ROOM, lib)
    assert r.returncode == 0 and r.stdout == "ok\n", (r.returncode, r.stderr[-300:])


def write_model(path, hdr, **cfg):
    """A model file with other sizes: the header `hdr` with some of them changed, and tensors of zeros that fit them, where tools/export_model.py would put them.
    The list of shapes is written down here a second time on purpose: the loader has its own."""
    c, bits = dict(hdr["cfg"], **cfg), hdr["bits"]
    d, f, V, N, hd, od, kv = c["d"], c["f"], c["V"], c["N"], c["hd"], c["H"] * c["hd"], max(0, c["KV"] * c["hd"])
    names = [("E", "int32", V, d), ("lm", "int16", V, d), ("c_lm", "int32", V), ("cos", "int16", N, hd), ("sin", "int16", N, hd), ("exp_tab", "int16", 1 << bits["exp_index"])]
    for l in range(c["L"]):
        names += [(f"{k}.{l}", "int16", *s) for k, *s in (("wq", od, d), ("wk", kv, d), ("wv", kv, d), ("wo", d, od), ("wg", f, d), ("wu", f, d), ("wd", d, f))]
        names += [(f"{k}.{l}", "int32", n) for k, n in (("c_q", od), ("c_k", kv), ("c_v", kv), ("c_g", f), ("c_u", f), ("c_o", d), ("c_d", d))] + [(f"silu.{l}", "int16", 1 << bits["act"])]
    table, end = {}, 0
    for name, dt, *shape in names:
        table[name] = dict(dtype=dt, shape=shape, offset=end)
        end += (math.prod(shape) * (4 if dt == "int32" else 2) + 127) // 128 * 128
    write_file(path, dict(hdr, cfg=c, tensors=table), end)


def write_file(path, hdr, data):
    """data: the bytes behind the header, or their number (then zeros, which take no room on the disk)."""
    h = json.dumps(hdr).encode()
    with open(path, "wb") as fh:
        fh.write(b"IMODEL1\0" + len(h).to_bytes(8, "little") + h)
        fh.truncate(16 + len(h) + data) if isinstance(data, int) else fh.write(data)


def read_file(path):
    """(header, bytes behind it) of a model file."""
    with open(path, "rb") as fh:
        raw = fh.read()
    at = 16 + int.from_bytes(raw[8:16], "little")
    return json.loads(raw[16:at]), raw[at:]


def test_the_loader_refuses_heads_for_which_the_engine_has_no_room(tiny_path, tmp_path):
    """The engine holds heads of 64 values and rows of 8,192: at most 128 key-value heads, each of them serving the same number of heads. Nothing else is wrong
    with these files: their tensors have the sizes that the header says."""
    from ivl.engine import IntModel
    hdr, path = read_file(tiny_path)[0], str(tmp_path / "changed.imodel")

    def load(**cfg):
        write_model(path, hdr, **cfg)
        return IntModel(path, sz.lib())
    for cfg in (dict(), dict(KV=1), dict(KV=4), dict(H=32, KV=32), dict(H=128, KV=128)):
        load(**cfg)
    for cfg in (dict(KV=0), dict(KV=-1), dict(H=0)):
        with pytest.raises(ValueError):
            load(**cfg)
    for cfg in (dict(KV=3), dict(KV=8), dict(H=129, KV=129), dict(H=8, hd=32), dict(H=256, KV=256, hd=32), dict(H=2, hd=128)):
        with pytest.raises(ValueError, match="heads of 64 values|hold 8,192 values"):
            load(**cfg)


# ---------------------------------------------------------------- defect 8: keys that stopped the verifier
KEYS = """
import os, resource, signal, sys
sys.path.insert(0, "py")
import numpy as np
import spotzk as sz
from spotzk import protocol as pt
pub, roots, ns, uses, cols, proof = pt.load_case("tests/fixtures/tiny0.npz")
names = "ub L d f H KV V T kP kN xtmax bos lc ln padU maxD mD exD qD qs qw qi gs gi ga m1 kf li mf Tw lnw padw jw qr padD al".split()
with open("/proc/self/statm") as fh:
    room = int(fh.read().split()[0]) * resource.getpagesize() + (2 << 30)

def child(case, w):
    p = [int(x) for x in pub["pub"]]
    for part in case.split():
        k, v = part.split("=")
        p[names.index(k)] = int(v)
    L, T = p[1], p[7]
    if 0 < L <= 128:                                                # a key of another number of layers, or another context, is as long as it says
        p = p[:36] + [0] * (2 * L) + [9] * (2 * L) + [8] * L
    q = dict(pub, pub=np.array(p, np.int32), **{k: np.resize(pub[k], (T, 64)) for k in ("cos", "sin") if 0 < T <= 1 << 13})
    resource.setrlimit(resource.RLIMIT_AS, (room, room))
    signal.alarm(10)
    try:
        ver = sz.Verifier(q)
    except ValueError:
        os.write(w, b"refused")
        os._exit(0)
    signal.alarm(10)
    os.write(w, b"taken" if ver.verify(roots, ns, cols, proof, uses) in (True, False) else b"")
    os._exit("alloc" in ver.why or "vector" in ver.why)

for case in sys.argv[1:]:
    r, w = os.pipe()
    pid = os.fork()
    if not pid:
        try:
            child(case, w)
        finally:
            os._exit(9)
    os.close(w)
    said, status = os.read(r, 100).decode(), os.waitpid(pid, 0)[1]
    os.close(r)
    end = signal.Signals(os.WTERMSIG(status)).name if os.WIFSIGNALED(status) else "exit " * bool(status) + str(os.WEXITSTATUS(status) or said)
    print(end, flush=True)
"""
LOW, HIGH = -(1 << 31), (1 << 31) - 1
# as they were found: SIGFPE, no answer, more than 12 GB, and keys that make no sense but were taken
FOUND = ["KV=0", "H=-1", f"H={LOW}", "T=-1", f"T={LOW}", f"f={LOW}", "f=1073741824", "ub=32", "KV=3", "KV=5", "KV=8", "KV=17"]
# from a run over every integer set to 0, 1, -1, 32, 2^30, 2^31 - 1, -2^31, and 300 pairs of changes: the others that stopped the verifier, and some that never did
SWEPT = ["ub=0", "ub=1", "ub=1073741824", "L=0", "L=-1", f"L={HIGH}", "KV=-1", "KV=1073741824", f"V={HIGH}", "lc=1", "padU=1073741824", "maxD=0", "maxD=-1", f"maxD={LOW}", "Tw=1073741824", "jw=-1", "jw=32", f"jw={HIGH}",
         "ub=0 ln=0", "ub=35 exD=8", "KV=-1 li=5", "jw=-1 al=4", "jw=-1 lc=26", "jw=47 exD=4", "KV=1073741824 padD=12", "lc=3 kf=32", f"m1=0 V={HIGH}", f"qr=1999 jw={HIGH}",
         "kf=0", "li=-1", "mf=32", "lnw=1", "al=0", "padD=0", "qi=1073741824", "gs=32", "KV=1", "L=1", "T=32", "bos=0", "mD=1", "jw=1", "al=1 padw=0"]


def test_no_key_stops_the_verifier():
    """A client gets the key from the provider. Each key here, made from a shipped one, goes to `Verifier` and, if it is taken, to `verify` with the
    shipped proof, in a process of its own with 10 seconds for each and 2 GB of memory. It must be refused, or taken and answered."""
    r = python(KEYS, *FOUND, *SWEPT, OMP_NUM_THREADS="2")                 # every thread reserves memory, and the limit counts what is reserved
    got = dict(zip(FOUND + SWEPT, r.stdout.splitlines()))
    assert len(got) == len(FOUND + SWEPT), r.stderr[-300:]
    stopped = {k: v for k, v in got.items() if v not in ("refused", "taken")}
    assert not stopped and not {k: got[k] for k in FOUND if got[k] != "refused"}, (stopped, got)
    assert "alloc" not in r.stderr and "vector" not in r.stderr, r.stderr[-300:]          # no refusal only because the memory was used up
    assert {got[k] for k in ("KV=1", "L=1", "T=32", "bos=0", "mD=1", "jw=1", "gs=32")} == {"taken"}, got


def test_key_value_heads_that_do_not_divide_the_heads_are_refused_by_the_contract(shape_contract):
    """Each key-value head serves H / KV heads. With KV = 8 and H = 4 that is 0, and a later step divides by it."""
    shipped_keys_as_before(shape_contract)
    for name, H, good, bad in (("tiny0", 4, (1, 2, 4), (3, 5, 8, 17)), ("real0", 32, (4, 8, 16, 32), (12, 20, 64))):
        assert key_of(name)[IX["H"]] == H
        for kv in good:
            assert native_takes(key_of(name, KV=kv)) and shape_image(shape_contract, key_of(name, KV=kv)) is not None, (name, kv)
        for kv in bad:
            assert shape_image(shape_contract, key_of(name, KV=kv)) is None, (name, kv)


def test_lengths_that_the_library_cannot_see():
    """The library gets pointers. With one row of cosines instead of T, or a short root, it read past the end; a number cut to 32 bits became another."""
    pub, roots, ns, uses, cols, proof = pt.load_case(os.path.join(HERE, "fixtures", "tiny0.npz"))
    ver = sz.Verifier(pub)
    assert ver.verify(roots, ns, cols, proof, uses), ver.why
    p = pub["pub"].astype(np.int64)
    wide = p.copy()
    wide[IX["ub"]] += 1 << 32
    for bad in (dict(cos=pub["cos"][:1], sin=pub["sin"][:1]), dict(cos=pub["cos"][:-1]), dict(sin=np.zeros((0, 64), np.int16)), dict(cos=pub["cos"].astype(np.int64) + (1 << 16)), dict(cos=pub["cos"] / 2),
                dict(pub=p[:-1]), dict(pub=p[:36]), dict(pub=p[:1]), dict(pub=np.append(p, 8)), dict(pub=wide), dict(wroot=pub["wroot"][:31]), dict(wroot=b"")):
        with pytest.raises(ValueError):
            sz.Verifier(dict(pub, **bad))
    (rq, t, tok, nxt, out), n = cols[0], ns[0]
    for st in (([roots[0][:31]], ns, cols, proof, uses), ([roots[0] + b"\0"], ns, cols, proof, uses), ([b""], ns, cols, proof, uses), ([], [], cols, proof, []), (roots, [], cols, proof, uses), (roots, ns, cols, proof, []),
               (roots * 2, ns, cols, proof, uses), (roots, [n + (1 << 32)], cols, proof, uses), (roots, ns, [(rq, t, tok + (1 << 32), nxt, out)], proof, uses), (roots, ns, [(rq, t, tok, nxt)], proof, uses), (roots, ns, [], proof, uses),
               (roots, ns, cols, b"", uses), (roots, ns, cols, proof[:-1], uses)):
        assert ver.verify(*st) is False, st[:3]


# ---------------------------------------------------------------- defect 9: a last vector too short for the prover
def test_a_last_vector_of_fewer_than_16_elements_is_refused(tiny_path):
    """The inner levels end with a vector of 2^mf elements, and the prover encodes and folds 16 at a time. With mf < 4 it wrote past the end of its arrays
    and crashed. The contract refused such keys; prover and native verifier took them."""
    for name in ("tiny0", "real0"):
        assert [mf for mf in range(-1, 7) if native_takes(key_of(name, mf=mf))] == [4, 5, 6], name
    m = sz.load_model(tiny_path)
    for mf in range(4):
        with pytest.raises(ValueError):
            sz.Prover(m, "tiny", T=64, mf=mf)
    sz.lib().sz_free(sz.vp(sz.Prover(m, "tiny", T=64, mf=4).h))


# ---------------------------------------------------------------- defect 10: a key that held weights of the model
UNREADABLE = """
import ctypes as C, mmap, sys
sys.path.insert(0, "py")
import numpy as np
import spotzk as sz
libc, m = C.CDLL(None), sz.load_model(sys.argv[1])
libc.mmap.restype, libc.mmap.argtypes = C.c_void_p, [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
m.c.cos_ = m.c.sin_ = libc.mmap(None, 1 << 20, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
z = np.zeros((m.L, m.KV, 64), np.int16)
try:
    sz.Prover(m, "tiny", T=256)
except ValueError:
    print("refused")
if not sz.lib().sz_new(m.ref, C.byref(sz.CParams(**dict(sz.PRESETS["tiny"], T=256))), sz.ptr(z), sz.ptr(z)):
    print("refused")
"""


def rotary_tables(path):
    """Both tables as the model file holds them, from their first byte to their last."""
    from ivl.engine import read_header
    hdr, base = read_header(path)
    return [np.fromfile(path, i["dtype"], int(np.prod(i["shape"])), offset=base + i["offset"]).reshape(i["shape"]) for i in (hdr["tensors"][k] for k in ("cos", "sin"))]


def test_a_key_holds_rows_of_the_rotary_tables_and_nothing_else(tiny_path, tmp_path):
    """A key holds the first T rows of the model's rotary tables. The prover also took a T above the model's number of positions and copied what follows the
    tables in the model file: with 64 positions and T = 256, 24,576 bytes of the first weight matrix. Now it refuses, before it reads the tables: in the
    second step they lie in memory that nobody may read."""
    import random_model
    short = random_model.make("short", 1000, 256, 704, 2, 4, 2, str(tmp_path), npos=64)
    m = sz.load_model(short)
    for T in (128, 256):
        with pytest.raises(ValueError):
            sz.Prover(m, "tiny", T=T)
    r = python(UNREADABLE, short)
    assert r.stdout.split() == ["refused"] * 2, (r.returncode, r.stdout, r.stderr[-300:])
    for path, T in ((short, 32), (short, 64), (tiny_path, 64), (tiny_path, 256)):
        pr = sz.Prover(sz.load_model(path), "tiny", T=T)
        pub = pr.public()
        for k, own in zip(("cos", "sin"), rotary_tables(path)):
            assert pub[k].dtype == np.int16 and pub[k].shape == (T, 64) and np.array_equal(pub[k], own[:T]), (path, T, k)
        sz.lib().sz_free(sz.vp(pr.h))
    # with heads of 64 values and the usual base of 10,000 the tables are the same for every model: every key in this repository must hold rows of these
    keys = glob.glob(os.path.join(HERE, "fixtures", "*.npz")) + glob.glob(os.path.join(ZK, "bench", "results", "proofs", "*.npz"))
    assert len(keys) >= 35
    for path in keys:
        z = np.load(path)
        for k, own in zip(("cos", "sin"), rotary_tables(tiny_path)):
            assert z[k].shape == (z["pub"][IX["T"]], 64) and np.array_equal(z[k], own[:len(z[k])]), (path, k)


# ---------------------------------------------------------------- defect 11: scheme v1 lost leaves of wide models (the copy of the prototype)
SCHEME_V1 = """
import sys, types
sys.path.insert(0, "third_party/intllm-verify/py")
import numpy as np
from ivl import engine
lib = engine.load_lib(sys.argv[1])
engine.load_lib = lambda *a: lib                             # zk/ does not build the prototype's own library
from ivl.v1 import V1

for d in (4096, 4160, 8192):                                 # the scheme looks at nothing but the dimensions
    try:
        V1(types.SimpleNamespace(L=1, d=d, od=d, H=d // 64, KV=1, hd=64))
        print(d, "taken")
    except ValueError:
        print(d, "refused")
m = engine.IntModel(sys.argv[2], lib)
tr = engine.Trace(m, 96)
tr.forward((np.arange(96) * 37 + 1) % 1000)
print(V1(m).commit(tr, 96).root.hex())
"""


@pytest.fixture(scope="module")
def engine_of_the_copy(tmp_path_factory):
    """The engine library that the prototype's own modules need and zk/ does not build."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    lib, engine = str(tmp_path_factory.mktemp("engine") / "libivl.so"), os.path.join(ZK, "third_party", "intllm-verify", "engine")
    subprocess.run([cc, "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-w", "-o", lib, *(os.path.join(engine, f) for f in ("engine.c", "keccak.c", "commit.c"))], check=True)
    return lib


def test_the_copy_of_scheme_v1_takes_only_rows_that_have_slots_of_their_own(engine_of_the_copy):
    """third_party/intllm-verify/py/ivl/v1.py is the same code as in reexec/, where a test says more (reexec/tests/test_regressions.py). The last line is the
    root of the shipped tiny model, as at 9b9f7ac."""
    r = python(SCHEME_V1, engine_of_the_copy, os.path.join(ZK, "data", "tiny", "tiny.imodel"))
    assert r.stdout.splitlines() == ["4096 taken", "4160 refused", "8192 refused", "93d754761a23ede94b2feeac16a50e83c14c282445b66086ae0d2301f769ccfa"], (r.stdout, r.stderr[-300:])


# ---------------------------------------------------------------- defect 12: token numbers that the model does not have
WRONG = (1000, -1, 2**31 - 1, -2**31, 2**32 + 5, 1.5)                # the tiny model knows tokens 0 .. 999
TOKENS = """
import ctypes as C, mmap, sys
sys.path.insert(0, "py")
import numpy as np
import spotzk as sz
from spotzk import protocol as pt
from ivl.engine import WK, Trace, greedy, ptr
m = sz.load_model(sys.argv[1])
pr = sz.Prover(m, "tiny", T=128, weights=sys.argv[2])
s, ver = pt.serve(m, [1, 5, 9], 100, 128), sz.Verifier(pr.public())
libc = C.CDLL(None)
libc.mmap.restype, libc.mmap.argtypes = C.c_void_p, [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
wall = libc.mmap(None, 1 << 24, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)      # from here on nobody may read the model
for k in ("E", "lm", "c_lm", "cos_", "sin_", "exp_tab"):
    setattr(m.c, k, wall + (1 << 23))
for lay in m.lay:
    for k in WK:
        setattr(lay, k, wall + (1 << 23))

def refused(f, *a):
    try:
        f(*a)
    except ValueError:
        return
    print("not refused:", f.__qualname__, str(a[-2:])[:60])

for prompt, new, room in [*(([1, x, 7], 4, None) for x in eval(sys.argv[3])), ([], 4, None), ([[1, 5]], 4, None), ([1, 5, 7], 0, None), ([1, 5, 7], -1, None), ([1] * 513, 1, None), ([1] * 512, 2, None), ([1] * 100, 30, 128)]:
    refused(pt.serve, m, prompt, new, room)
    if new > 0:
        refused(lambda p, n: greedy(m, p, n, Trace(m, room or len(p) + n)), prompt, new)
    if new == 4:
        refused(Trace(m, 9).forward, prompt)
        refused(m.embed, prompt)
refused(Trace(m, 9).forward, [1] * 10)
refused(Trace(m, 600).forward, [1] * 513)

# the native functions, called directly
i32 = lambda *v: ptr(np.array(v, np.int32))
x, tr = np.zeros((600, m.d), np.int32), Trace(m, 600)
got = {}
for t in (1000, -1, 2**31 - 1, -2**31):
    got["ivl_embed", t] = m.lib.ivl_embed(m.ref, 3, i32(1, t, 7), ptr(x)), int(x.any())
    got["ivl_forward", t] = m.lib.ivl_forward(m.ref, C.byref(tr.c), i32(1, t, 7), 3, 0, None, None), tr.pos
    for at in (50, 51):                                               # as the token of position 50, and as the one that follows
        tok = s.tokens.copy()
        tok[at] = t
        got["sz_check", t, at] = sz.lib().sz_check(sz.vp(pr.h), ptr(tok), ptr(s.rq.K), ptr(s.rq.V), s.n, 128, i32(50), i32(1), 1), pr.msg()
        got["sz_coverage", t, at] = sz.lib().sz_coverage(sz.vp(pr.h), ptr(tok if at == 50 else s.tokens), ptr(tok[1:].copy() if at == 51 else s.tokens[1:].copy()), ptr(s.rq.K), ptr(s.rq.V), s.n, 128, 50, 51, i32(*[0] * 128)), pr.msg()
        c, root = (sz.core.CCol * 1)(sz.core.CCol(0, 50, int(tok[50]), int(tok[51]), 1)), np.zeros(32, np.uint8)
        got["sz_prove", t, at] = sz.lib().sz_prove(sz.vp(pr.h), C.byref(s.rq.c()), 1, c, 1, ptr(root)), pr.msg()
        got["sz_verify", t, at] = sz.lib().sz_verify(sz.vp(ver.h), ptr(ver.wroot), ptr(root), i32(s.n), i32(0), 1, c, 1, ptr(root), C.c_size_t(32)), sz.lib().sz_msg(sz.vp(ver.h)).decode()
want = {"ivl_embed": (-1, 0), "ivl_forward": (-2, 0), "sz_check": (3, "bad column"), "sz_coverage": (-1, "bad request"), "sz_prove": (-2, "bad statement"), "sz_verify": (0, "bad statement")}
for n, r, tr in ((0, -2, tr), (-1, -2, tr), (513, -1, tr), (10, -1, Trace(m, 9))):     # no token, more than the model has positions, more than the trace has rows
    got["ivl_forward", n], want["ivl_forward", n] = (m.lib.ivl_forward(m.ref, C.byref(tr.c), i32(*[1] * 601), n, 0, None, None), tr.pos), (r, 0)
for n in (0, 129, 200):                                               # a request of no position, or of more than the key or the trace has
    q = sz.core.CReq(ptr(s.rq.K).value, ptr(s.rq.V).value, ptr(s.rq.seed).value, n, 128, 0)
    got["sz_commit", n] = sz.lib().sz_commit(sz.vp(pr.h), C.byref(q), ptr(np.zeros(32, np.uint8)), ptr(np.zeros(3))), pr.msg()
    got["sz_prove", n] = sz.lib().sz_prove(sz.vp(pr.h), C.byref(q), 1, (sz.core.CCol * 1)(sz.core.CCol(0, 1, 1, 1, 1)), 1, ptr(root)), pr.msg()
    want["sz_commit", n], want["sz_prove", n] = (-1, "bad request"), (-2, "bad request")
for k, v in got.items():
    if v != want.get(k, want.get(k[0])):
        print("native", *k, "->", v)
print("done")
"""


def test_a_prompt_that_the_model_cannot_read_is_refused_before_it_is_read(tiny, tiny_path):
    """`serve` gave the prompt of a client to the engine as it was, and the engine used each number as a row of the embedding. A number outside 0 .. V - 1 made
    it read outside that table; an empty prompt made it read in front of a buffer. Here the model lies in memory that nobody may read: every function that
    takes tokens, in Python and in the library, must refuse such numbers and lengths before it looks at the model."""
    r = python(TOKENS, tiny_path, tiny.wd, repr(WRONG))
    assert r.returncode == 0 and r.stdout == "done\n", (r.returncode, r.stdout[-1500:], r.stderr[-300:])
    m = tiny.m
    assert (m.V, m.N) == (1000, 512)
    for prompt, new, room in (([0, 999, 7], 4, None), (np.array([1, 5], np.uint8), 1, None), ([1] * 512, 1, None), ([1] * 100, 29, 128)):      # the largest that fit
        assert len(pt.serve(m, prompt, new, room).tokens) == len(prompt) + new


def test_an_answer_does_not_depend_on_what_lies_behind_the_embedding(tiny_path):
    """The same defect, seen from the client: he sent token V and got an answer that depended on other memory of the provider. In the model file the output
    matrix, a part of the hidden weights, follows the embedding."""
    def answer(behind):
        m = sz.load_model(tiny_path)
        e = np.concatenate([m.t["E"].ravel(), behind])                       # the table, and right behind it something else
        m.c.E = e.ctypes.data
        try:
            return pt.serve(m, [1, 5, 9, m.V, 7, 8], 8).tokens[6:].tolist()
        except ValueError:
            return "refused"
    a, b = (np.random.default_rng(k).integers(-1 << 20, 1 << 20, 256).astype(np.int32) for k in (0, 1))
    assert answer(a) == answer(b)


def test_statements_about_tokens_that_do_not_exist_are_refused(tiny, served, monkeypatch):
    """Client and provider hash tokens and put them into statements. ctypes and numpy cut a number that does not fit: 2^32 + 5 became 5, and 1.5 became 1. The library
    refuses such statements too, see above; here it is not even called."""
    q, t = served.rq, 101
    col, h = served.column(t), bytes(32)
    q.used = 0
    proof, roots = tiny.pr.prove([q], [col])
    q.used = 0
    assert tiny.ver.verify(roots, [served.n], [col], proof, [0])
    monkeypatch.setattr(sz.core, "lib", lambda: pytest.fail("the library was called"))
    for x in WRONG:
        for c in ((*col[:2], x, *col[3:]), (*col[:3], x, col[4])):
            with pytest.raises(ValueError):
                tiny.pr.prove([q], [c])
            assert tiny.ver.verify(roots, [served.n], [c], proof, [0]) is False and tiny.ver.why == "bad statement"
        other = types.SimpleNamespace(tokens=[*served.tokens[:t].tolist(), x, *served.tokens[t + 1:].tolist()], plen=served.plen, n=served.n, rq=q)
        with pytest.raises(ValueError):
            sz.check_column(tiny.pr, other, t)
    monkeypatch.undo()
    for tokens in ([1, x, 7] for x in (-1, -2**31, 2**31, 2**32 + 5, 1.5)):       # these functions do not know the model: any number that a model could have
        for f in (lambda: pt.request_hash(tokens, h, 4), lambda: pt.challenge(h, h, h, tokens, 100, 2), lambda: pt.Served(tokens, 2, q.K, q.V), lambda: sz.Request(tokens, q.K, q.V, 2)):
            with pytest.raises(ValueError):
                f()
    for f in (lambda: pt.request_hash([], h, 4), lambda: pt.challenge(h, h, h, [], 100, 2), lambda: pt.Served([], 0, q.K, q.V), lambda: pt.Served([1], 1, q.K, q.V),
              lambda: sz.Request(served.tokens, q.K, q.V, 0), lambda: sz.Request(served.tokens, q.K, q.V, q.Tmax + 1)):
        with pytest.raises(ValueError):
            f()
    assert pt.request_hash([1, 5, 7], h, 4) == pt.request_hash(np.array([1, 5, 7], np.int64), h, 4) == pt.keccak(b"spot request" + pt.u32(3, 4, 1, 5, 7) + h)


def test_a_statement_for_the_contract_holds_whole_token_numbers():
    """The contract says no to a number that the model does not have (tests/test_chain.py). What it cannot see is a number that was cut on the way to it."""
    chain = pytest.importorskip("spotzk.chain", reason="web3 is not installed")
    h = bytes(32)
    assert chain.statement(h, 100, 0, (0, 5, 1000, 7, 1)) == h + pt.u32(100, 0, 5, 1000, 1)
    for x in (-1, -2**31, 2**31, 2**32 + 5, 1.5):
        for col in ((0, 5, x, 7, 1), (0, 5, 7, x, 1)):
            with pytest.raises(ValueError):
                chain.statement(h, 100, 0, col)


# ---------------------------------------------------------------- defect 13: scheme v1 forgot every layer after the 64th (the copy of the prototype)
LAYERS = """
import sys, types
sys.path.insert(0, "third_party/intllm-verify/py")
import numpy as np
from ivl import engine
lib = engine.load_lib(sys.argv[1])
engine.load_lib = lambda *a: lib
from ivl.v1 import V1

for L in (64, 65, 80):
    try:
        s = V1(types.SimpleNamespace(L=L, d=128, od=128, H=2, KV=1, hd=64))
    except ValueError:
        print(L, "refused")
        continue
    z = lambda *shape: np.zeros(shape, np.int16)
    tr = types.SimpleNamespace(K=z(L, 1, 2, 64), V=z(L, 1, 2, 64), O=z(L, 2, 128), X=z(L, 2, 128).astype(np.int32), SO=z(L, 2), EXT=z(L, 2, 1, 2))
    root, lost = s.commit(tr, 2).root, []
    for l in range(L):
        tr.O[l, 0, 0] = 1
        lost += [l] * (s.commit(tr, 2).root == root)
        tr.O[l, 0, 0] = 0
    print(L, "layers outside the root:", len(lost))
"""


def test_the_root_of_scheme_v1_covers_every_layer(engine_of_the_copy):
    """The tree of scheme v1 has room for 64 layers. The leaves of further layers lay outside it, and the root did not change with them. A test in reexec/ says
    more, with the root of a model of 64 layers (reexec/tests/test_regressions.py)."""
    r = python(LAYERS, engine_of_the_copy)
    assert r.stdout.splitlines() == ["64 layers outside the root: 0", "65 refused", "80 refused"], (r.stdout, r.stderr[-300:])


# ---------------------------------------------------------------- defect 14: a model file whose tensors are not the ones that its header describes
def test_the_loader_compares_the_tensors_with_the_header(tiny_path, tmp_path):
    """The loader is the same code as in reexec/, where a test goes through every tensor (reexec/tests/test_regressions.py). It gave the engine pointers to the
    tensors and the sizes in the header without comparing the two. With a header that names 1,040 tokens and tables of 1,000 the engine read on into the next
    tensors; with rotary tables that lie on a weight matrix the public key would hold weights."""
    hdr, data = read_file(tiny_path)
    path, table = str(tmp_path / "changed.imodel"), hdr["tensors"]
    weights = table["wq.0"]["offset"]
    changed = [dict(hdr, cfg=dict(hdr["cfg"], **cfg)) for cfg in (dict(V=1040), dict(N=700), dict(f=768))]
    changed += [dict(hdr, tensors=dict(table, **{k: dict(table[k], offset=weights)})) for k in ("cos", "sin")]
    changed += [dict(hdr, tensors=dict(table, cos=dict(table["cos"], shape=[256, 64])))]
    for h, size in [(h, len(data)) for h in changed] + [(hdr, len(data) - 128)]:
        write_file(path, h, data[:size])
        for load in (sz.load_model, lambda p: sz.Prover(p, "tiny", T=128)):
            with pytest.raises(ValueError, match="tensor"):
                load(path)
    write_file(path, hdr, data)
    assert sz.load_model(path).V == 1000


# ---------------------------------------------------------------- defect 15: checks of outside input that were asserts
GUARDS = """
import sys, types
sys.path.insert(0, "py")
import numpy as np
import spotzk as sz
from spotzk import protocol as pt

def refused(what, f, *a):
    try:
        f(*a)
        print(what, "taken")
    except ValueError:
        pass
    except Exception as e:
        print(what, type(e).__name__, e)

# a position that the client asks for
z = np.zeros((2, 2, 128, 64), np.int16)
s = pt.Served(np.arange(1, 101), 90, z, z)
assert s.column(1) == (0, 1, 2, 3, 0) and s.column(98) == (0, 98, 99, 100, 1)
for t in (0, 99, 100, 1000, -1, -99):
    refused(("position", t), s.column, t)
# a proof that the verifier refuses
pub, roots, ns, uses, cols, proof = pt.load_case("tests/fixtures/tiny0.npz")
ver = sz.Verifier(pub)
assert len(sz.revealed(ver, roots, ns, cols, proof, uses)) == 7
refused("what a refused proof reveals", sz.revealed, ver, roots, ns, cols, proof[:-1], uses)
# the copy of the prototype
from ivl import engine
lib = engine.load_lib(sys.argv[1])
engine.load_lib = lambda *a: lib
from ivl.v2 import V2
shape = lambda **k: types.SimpleNamespace(**dict(dict(L=2, d=256, od=256, H=4, KV=2, hd=64, gd=128), **k))
V2(shape()), V2(shape(KV=4, gd=64))
refused("scheme v2: 8 key-value heads", V2, shape(d=512, od=512, H=8, KV=8, gd=64))
print("done", sys.flags.optimize)
"""


@pytest.mark.parametrize("flags", [["-O"], []], ids=["python -O", "python"])
def test_outside_input_is_checked_by_more_than_an_assert(engine_of_the_copy, flags):
    """`python -O` leaves asserts out. A test in reexec/ goes through the prototype's (reexec/tests/test_regressions.py); here are those of zk/ and one of the copy."""
    r = subprocess.run([sys.executable, *flags, "-c", GUARDS, engine_of_the_copy], capture_output=True, text=True, cwd=ZK)
    assert r.stdout == f"done {len(flags)}\n", (r.returncode, r.stdout[-1500:], r.stderr[-600:])


# ---------------------------------------------------------------- defect 17: a challenge for more positions than there are
CHALLENGE = """
import sys
sys.path.insert(0, "py")
from spotzk.protocol import challenge, keccak
h = [keccak(bytes([i])) for i in range(3)]                               # seed, request, root
right = [challenge(*h, range(1, 9), n, k, order) for n in (2, 3, 5, 64, 129, 513) for k in sorted({0, 1, n // 2, n - 1}) for order in ("sorted", "drawn")]
print(keccak(repr(right).encode()).hex())
for n, k in ((1, 1), (1, 0), (0, 1), (-3, 2), (2, 2), (3, 3), (129, 129), (129, 1 << 40)):
    for order in ("sorted", "drawn"):
        try:
            print(n, k, order, challenge(*h, range(1, 9), n, k, order), flush=True)
        except ValueError:
            pass
        except ZeroDivisionError as e:
            print(n, k, order, e, flush=True)
print("done")
"""


def test_a_challenge_asks_only_for_positions_that_exist():
    """`challenge` draws until it has k different positions of 1 .. n - 1. Asked for more than there are it never came back, and where there are none it divided by
    zero. Up to all positions that there are, it returns what it returned at 9b9f7ac (the hash below)."""
    try:
        r = subprocess.run([sys.executable, "-c", CHALLENGE], capture_output=True, text=True, cwd=ZK, timeout=30)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"challenge did not come back; before that: {e.stdout}")
    assert r.stdout == "795698eca3a8ab951554cbe6bb2b2018d4b1559d960098c6305e74af96d0c461\ndone\n", (r.stdout[-1500:], r.stderr[-600:])


# ---------------------------------------------------------------- defect 18: numbers in the header that the engine cannot work with
def test_the_prover_takes_only_numbers_that_the_engine_can_work_with(tiny_path, tmp_path):
    """The loader is the one of reexec/, whose test goes through every number (reexec/tests/test_regressions.py). Here the prover gets some of these files: a block of the
    Hadamard transform that does not divide a row, other widths of the number formats, a shift by more than 63."""
    hdr, data = read_file(tiny_path)
    path, one = str(tmp_path / "changed.imodel"), hdr["layers"][0]
    for h in (dict(hdr, cfg=dict(hdr["cfg"], had_block=128)), dict(hdr, bits=dict(hdr["bits"], qk=13)), dict(hdr, bits=dict(hdr["bits"], norm_trunc=12)), dict(hdr, layers=[one, dict(one, sh_a2=64)])):
        write_file(path, h, data)
        for load in (sz.load_model, lambda p: sz.Prover(p, "tiny", T=128)):
            with pytest.raises(ValueError, match="the engine"):
                load(path)
    write_file(path, hdr, data)
    assert sz.load_model(path).V == 1000
