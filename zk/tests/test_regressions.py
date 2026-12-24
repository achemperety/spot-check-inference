"""Regression tests for the defects found after publication (README.md, "Defects found after publication"). Each one fails on the
published commit 9b9f7ac."""
import ctypes
import gc
import json
import os
import shutil
import subprocess
import sys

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
    k = key_of("tiny0", mf=3)                                             # mf >= 4: the native verifier takes the key, but this prover cannot make the proof
    assert native_takes(k) and shape_image(shape_contract, k) is None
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


def test_the_loader_refuses_heads_for_which_the_engine_has_no_room(tiny_path, tmp_path):
    """The engine holds heads of 64 values and rows of 8,192: at most 128 key-value heads, each of them serving the same number of heads."""
    from ivl.engine import IntModel
    with open(tiny_path, "rb") as fh:
        raw = fh.read()
    at = 16 + int.from_bytes(raw[8:16], "little")
    hdr, path = json.loads(raw[16:at]), str(tmp_path / "changed.imodel")

    def load(**cfg):
        h = json.dumps(dict(hdr, cfg=dict(hdr["cfg"], **cfg))).encode()
        with open(path, "wb") as fh:
            fh.write(raw[:8] + len(h).to_bytes(8, "little") + h + raw[at:])
        return IntModel(path, sz.lib())
    for cfg in (dict(), dict(KV=1), dict(KV=4), dict(H=32, KV=32), dict(H=128, KV=128)):
        load(**cfg)
    for cfg in (dict(KV=0), dict(KV=-1), dict(KV=3), dict(KV=8), dict(H=0), dict(H=129, KV=129), dict(H=8, hd=32), dict(H=256, KV=256, hd=32), dict(H=2, hd=128)):
        with pytest.raises(ValueError):
            load(**cfg)
