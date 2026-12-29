"""Regression tests for the defects found after publication (README.md, "Defects found after publication"). Each one fails on the
published commit 9b9f7ac."""
import ctypes
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141          # of secp256k1
HALF = ORDER // 2
PROTOTYPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


# ---------------------------------------------------------------- defect 4: the engine's calls could be taken over by another library
CAPTURED = "ivl_attn_group ivl_embed ivl_gemm ivl_lm ivl_minshift ivl_norm ivl_norm_rows ivl_o_row ivl_pm ivl_qkv ivl_rsqrt kk_hash kk_many kk_rows8".split()


def decoy(folder):
    """A library that offers the engine's names to everybody and ends the process when one of them is called."""
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        pytest.skip("no C compiler")
    src, lib = os.path.join(folder, "decoy.c"), os.path.join(folder, "decoy.so")
    with open(src, "w") as fh:
        fh.write("#include <stdio.h>\n#include <stdlib.h>\n" + "".join(f'void {n}(void) {{ fputs("the decoy was called instead of the engine: {n}\\n", stderr); abort(); }}\n' for n in CAPTURED))
    subprocess.run([cc, "-shared", "-fPIC", "-o", lib, src], check=True)
    return lib


def test_the_engine_calls_its_own_functions(tiny_dir, m, tmp_path):
    """Another library in the process may export functions under the engine's names (zk/prover/libspot.so holds a copy of the engine and was loaded
    with RTLD_GLOBAL). Calls from one engine function to another went through the global names and ended in that library. Here a decoy offers the
    fourteen names that were taken over; all three builds of the engine must compute the same trace commitment as without it."""
    from ivl.engine import F_LM_ALL, Trace
    from ivl.v2 import V2
    tok = np.arange(1, 40, dtype=np.int32)
    tr = Trace(m, len(tok), x=False, ext=False)
    tr.forward(tok, F_LM_ALL)
    want = V2(m).commit(tr, len(tok)).root.hex()
    code = """
import ctypes, sys
ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
import numpy as np
from ivl.engine import F_LM_ALL, IntModel, Trace, load_lib
from ivl.v2 import V2
tok = np.arange(1, 40, dtype=np.int32)
for build in ("libivl.so", "libivl_sse2.so", "libivl_clang.so"):
    m = IntModel(sys.argv[2], load_lib(build))
    tr = Trace(m, len(tok), x=False, ext=False)
    tr.forward(tok, F_LM_ALL)
    print(V2(m).commit(tr, len(tok)).root.hex())
"""
    py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "py")
    r = subprocess.run([sys.executable, "-c", code, decoy(str(tmp_path)), os.path.join(tiny_dir, "tiny.imodel")], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=py))
    assert r.returncode == 0 and r.stdout.split() == [want] * 3, r.stderr[-300:]


# ---------------------------------------------------------------- defect 5: a client could make the forced reveal as expensive as he liked
@pytest.fixture(scope="module")
def net(side):
    chain = pytest.importorskip("ivl.chain")
    try:
        chain.tool("forge"), chain.tool("anvil")
    except RuntimeError as e:
        pytest.skip(str(e))
    from ivl.game import Net
    n = Net(side.P)
    yield n
    n.close()


def test_a_client_cannot_make_the_forced_reveal_expensive(net, side):
    """`revealOutput` pays the rest of the client's deposit to the client, in the provider's transaction, and passed all its gas on. A client that is
    a contract could spend it: the provider, who must reveal or lose his bond, paid for whatever gas limit he had set. Now the client's account gets
    10,000 gas (Escrow.REST_GAS). Two such clients: one spends what it gets and takes the money, one never returns, so that its money is burned."""
    from ivl import tree as T
    e, c, w3 = net.escrow.functions, net.ch, net.ch.w3
    prompt, n = 60, side.n
    first = prompt >> 5
    leaves = b"".join(side.tok.data[i].tobytes() for i in range(first, (n >> 5) + 1))
    left = T.tail_proof(side.tok, first)
    burn = "0x000000000000000000000000000000000000dEaD"
    c.send(e.openChannel(net.prov.address), net.client.address)                     # nothing; only so that the next blocks have a base fee to read
    for k, takes in enumerate((True, False)):
        rc, sig = net.receipt(side.tok, side.tree, n, prompt, request=bytes([0x51 + k]) * 32)
        fee = net.deposit_for(rc)
        client = c.deploy("WastefulClient", takes)
        c.send(client.functions.demand(net.escrow.address, net.escrow.encode_abi("demandOutput", (net.P.root, rc, sig))), net.client.address, value=fee)
        b0, b1 = w3.eth.get_balance(client.address), w3.eth.get_balance(burn)
        r = c.send(e.revealOutput(net.P.root, rc, net.prov.address, leaves, left), net.prov.address)
        est, base = e.revealGas(rc).call()[0], w3.eth.get_block(r["blockNumber"]).baseFeePerGas
        rest = fee - est * base
        assert rest > 0 and (w3.eth.get_balance(client.address) - b0, w3.eth.get_balance(burn) - b1) == ((rest, 0) if takes else (0, rest))
        # what the provider is paid back for (est) has room for a plain client; a hostile one adds its 10,000, and the burning of its money if it
        # refuses it: a payment (9,000) to an account that is touched for the first time (2,600) and, on a new chain, does not exist yet (25,000)
        assert r["gasUsed"] <= est + 10_000 + (0 if takes else 36_600), (takes, r["gasUsed"], est)


# ---------------------------------------------------------------- defect 7: numbers of key-value heads for which the engine had no room
ROOM = """
import ctypes as C, sys
import numpy as np
from ivl.tree import keccak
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
    lib, engine = str(tmp_path / "guarded.so"), os.path.join(PROTOTYPE, "engine")
    subprocess.run([cc, "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-w", "-fstack-protector-all", "-o", lib,
                    *(os.path.join(engine, f) for f in ("engine.c", "keccak.c", "commit.c"))], check=True)
    r = subprocess.run([sys.executable, "-c", ROOM, lib], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.join(PROTOTYPE, "py")))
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


def test_the_loader_refuses_heads_for_which_the_engine_has_no_room(tiny_dir, tmp_path):
    """The engine holds heads of 64 values and rows of 8,192: at most 128 key-value heads, each of them serving the same number of heads. Nothing else is wrong
    with these files: their tensors have the sizes that the header says."""
    from ivl.engine import IntModel
    hdr, path = read_file(os.path.join(tiny_dir, "tiny.imodel"))[0], str(tmp_path / "changed.imodel")

    def load(**cfg):
        write_model(path, hdr, **cfg)
        return IntModel(path)
    for cfg in (dict(), dict(KV=1), dict(KV=4), dict(H=32, KV=32), dict(H=128, KV=128)):
        load(**cfg)
    for cfg in (dict(KV=0), dict(KV=-1), dict(H=0)):
        with pytest.raises(ValueError):
            load(**cfg)
    for cfg in (dict(KV=3), dict(KV=8), dict(H=129, KV=129), dict(H=8, hd=32), dict(H=256, KV=256, hd=32), dict(H=2, hd=128)):
        with pytest.raises(ValueError, match="heads of 64 values|hold 8,192 values"):
            load(**cfg)


# ---------------------------------------------------------------- defect 11: scheme v1 lost leaves of wide models
def test_scheme_v1_takes_only_rows_that_have_slots_of_their_own():
    """Scheme v1 gives a token 256 slots of the tree. The output row starts at slot 64 and the residual row at slot 128: above a width of 4,096 they
    ran into each other and into the next token. Of two leaves in one slot the root covers only one, so at width 8,192 half of both rows could
    change without changing it."""
    from ivl.engine import IntModel, Trace
    from ivl.v1 import V1

    def model(d):                                            # the scheme looks at nothing but the dimensions
        return types.SimpleNamespace(L=1, d=d, od=d, H=d // 64, KV=1, hd=64)
    for d in (4160, 8192):
        with pytest.raises(ValueError):
            V1(model(d))
    s, z = V1(model(4096)), lambda *shape: np.zeros(shape, np.int16)
    tr = types.SimpleNamespace(K=z(1, 1, 2, 64), V=z(1, 1, 2, 64), O=z(1, 2, 4096), X=z(1, 2, 4096).astype(np.int32), SO=z(1, 2), EXT=z(1, 2, 1, 2))
    roots = {s.commit(tr, 2).root}
    for row, leaf in ((tr.O[0, 0], 64), (tr.X[0, 0], 32)):   # at the largest width every leaf of both rows changes the root
        for i in range(0, 4096, leaf):
            row[i] = 1
            roots.add(s.commit(tr, 2).root)
            row[i] = 0
    assert len(roots) == 1 + 64 + 128
    m = IntModel(os.path.join(os.path.dirname(PROTOTYPE), "zk", "data", "tiny", "tiny.imodel"))      # the shipped tiny model; its root at 9b9f7ac
    tr = Trace(m, 96)
    tr.forward((np.arange(96) * 37 + 1) % 1000)
    assert V1(m).commit(tr, 96).root.hex() == "93d754761a23ede94b2feeac16a50e83c14c282445b66086ae0d2301f769ccfa"


# ---------------------------------------------------------------- defect 12: token numbers that the model does not have
TOKENS = """
import ctypes as C, mmap, sys
import numpy as np
from ivl.engine import WK, IntModel, Trace, greedy, load_lib, ptr
libc = C.CDLL(None)
libc.mmap.restype, libc.mmap.argtypes = C.c_void_p, [C.c_void_p, C.c_size_t, C.c_int, C.c_int, C.c_int, C.c_long]
wall = libc.mmap(None, 1 << 24, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)      # nobody may read here

def refused(f, *a):
    try:
        f(*a)
    except ValueError:
        return
    print("not refused:", f.__qualname__, str(a)[-60:])

for build in ("libivl.so", "libivl_sse2.so", "libivl_clang.so"):
    m = IntModel(sys.argv[1], load_lib(build))
    for k in ("E", "lm", "c_lm", "cos_", "sin_", "exp_tab"):
        setattr(m.c, k, wall + (1 << 23))
    for lay in m.lay:
        for k in WK:
            setattr(lay, k, wall + (1 << 23))
    for prompt in (*([1, x, 7] for x in (m.V, -1, 2**31 - 1, -2**31, 2**32 + 5, 1.5)), [], [[1, 5]]):
        refused(Trace(m, 9).forward, prompt)
        refused(m.embed, prompt)
        refused(greedy, m, prompt, 4)
    refused(Trace(m, 9).forward, [1] * 10)
    refused(Trace(m, m.N + 9).forward, [1] * (m.N + 1))
    refused(greedy, m, [1] * m.N, 2)                                 # the second new token would need a position of its own
    refused(lambda: greedy(m, [1] * 8, 3, Trace(m, 9)))
    i32 = lambda *v: ptr(np.array(v, np.int32))                      # the native functions, called directly
    x, tr = np.zeros((3, m.d), np.int32), Trace(m, m.N + 9)
    for t in (m.V, -1, 2**31 - 1, -2**31):
        got = m.lib.ivl_embed(m.ref, 3, i32(1, t, 7), ptr(x)), int(x.any()), m.lib.ivl_forward(m.ref, C.byref(tr.c), i32(1, t, 7), 3, 0, None, None), tr.pos
        if got != (-1, 0, -2, 0):
            print("native", build, t, got)
    for n, r in ((0, -2), (-1, -2), (m.N + 1, -1), (m.N + 10, -1)):
        got = m.lib.ivl_forward(m.ref, C.byref(tr.c), i32(*[1] * (m.N + 10)), n, 0, None, None), tr.pos
        if got != (r, 0):
            print("native", build, n, got)
    tr = Trace(m, 9)                                                 # the trace may be shorter than the context
    got = m.lib.ivl_forward(m.ref, C.byref(tr.c), i32(*[1] * 10), 10, 0, None, None), tr.pos
    if got != (-1, 0):
        print("native", build, "10 tokens for 9 rows", got)
print("done")
"""


def test_the_engine_refuses_tokens_that_the_model_does_not_have(tiny_dir, m):
    """The engine uses a token number as a row of the embedding, and it did not check it: outside 0 .. V - 1 it read outside that table, and with no token at all
    it read in front of a buffer. The provider here (`Server.handle` in parties.py) refuses such a prompt himself; zk/ did not, and uses the same engine. In this
    test the model lies in memory that nobody may read: the refusal must come first."""
    from ivl.engine import greedy
    r = subprocess.run([sys.executable, "-c", TOKENS, os.path.join(tiny_dir, "tiny.imodel")], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=os.path.join(PROTOTYPE, "py")))
    assert r.returncode == 0 and r.stdout == "done\n", (r.returncode, r.stdout[-1500:], r.stderr[-300:])
    for prompt, new in (([0, m.V - 1, 7], 4), ([1] * m.N, 1), ([1, 2], m.N - 1)):        # the largest that fit
        assert len(greedy(m, prompt, new, x=False, ext=False)[0]) == new


# ---------------------------------------------------------------- defect 13: scheme v1 forgot every layer after the 64th
def layers_of_numbers(L, n=2, KV=1, d=128):
    """A model of L layers and a trace of n tokens, as far as scheme v1 looks at them. The numbers mean nothing."""
    def z(bits, dt, *shape):
        return ((np.arange(np.prod(shape), dtype=np.int64) * 40503 + bits) % (1 << bits) - (1 << bits - 1)).reshape(shape).astype(dt)
    return (types.SimpleNamespace(L=L, d=d, od=d, H=d // 64, KV=KV, hd=64),
            types.SimpleNamespace(K=z(12, np.int16, L, KV, n, 64), V=z(10, np.int16, L, KV, n, 64), O=z(10, np.int16, L, n, d), X=z(20, np.int32, L, n, d),
                                  SO=z(5, np.int32, L, n), EXT=z(20, np.int32, L, n, KV, 2)))


def test_scheme_v1_takes_only_layers_that_are_in_its_tree():
    """Each layer takes a 64th of the tree of scheme v1. The leaves of further layers lay outside it: with 80 layers, whatever the provider had computed in the
    last 16 could be changed without changing the root that he had signed."""
    from ivl.v1 import V1
    for L in (65, 80, 126):
        with pytest.raises(ValueError):
            V1(layers_of_numbers(L)[0])
    m, tr = layers_of_numbers(64)
    s = V1(m)
    root = s.commit(tr, 2).root
    assert root.hex() == "15b23bc29fe3505ec437edf0607ea107a948c73cb0a86db03734382a5e94bdaf"      # as at 9b9f7ac
    for l in range(64):                                      # at the largest number of layers each one changes the root, whatever changes in it
        for a in (tr.K, tr.V, tr.O, tr.X, tr.SO, tr.EXT):
            was = a[l].flat[0]
            a[l].flat[0] = was ^ 1
            assert s.commit(tr, 2).root != root, l
            a[l].flat[0] = was
    assert s.commit(tr, 2).root == root


# ---------------------------------------------------------------- defect 14: a model file whose tensors are not the ones that its header describes
def test_the_loader_compares_every_tensor_with_the_header(tiny_dir, tmp_path, monkeypatch):
    """The engine gets pointers to the tensors and the sizes in the header, and nobody compared the two: with a header that names 1,040 tokens and tables of 1,000
    the engine read on into the next tensors. Files from the exporter are consistent; a damaged or hand-made one need not be. Such a file must be refused before
    anything but its header is read."""
    from ivl import engine
    hdr, data = read_file(os.path.join(tiny_dir, "tiny.imodel"))
    path, lib, alloc, read, taken = str(tmp_path / "changed.imodel"), engine.load_lib(), engine.alloc, [], []
    monkeypatch.setattr(engine, "alloc", lambda n: read.append(n) or alloc(n))

    def must_refuse(what, h, size=len(data)):
        write_file(path, h, size)                            # or the bytes themselves
        read.clear()
        try:
            engine.IntModel(path, lib)
            taken.append(what)
        except ValueError:
            taken.extend([what] * len(read))
        except (TypeError, KeyError, IndexError) as e:
            taken.append((what, type(e).__name__))
    good = engine.IntModel(os.path.join(tiny_dir, "tiny.imodel"), lib)
    # sizes that the tensors do not have, and sizes that are none
    for k, values in dict(V=(1040, 999), N=(700, 64), f=(768, 640), d=(320, 192), H=(6, 2), KV=(4, 1), L=(3, 1), hd=(32,)).items():
        for v in (*values, 0, -1, hdr["cfg"][k] + 0.5, str(hdr["cfg"][k]), None, True):
            must_refuse((k, v), dict(hdr, cfg=dict(hdr["cfg"], **{k: v})))
    for k in ("act", "exp_index"):
        for v in (hdr["bits"][k] - 1, hdr["bits"][k] + 1, 0, -1, 31, 10**13, None):
            must_refuse((k, v), dict(hdr, bits=dict(hdr["bits"], **{k: v})))
    # one tensor at a time: another type, shape or position
    names, end = list(hdr["tensors"]), len(data)
    for j, name in enumerate(names):
        i = hdr["tensors"][name]
        dt, shape, at = i["dtype"], i["shape"], i["offset"]
        other = [dict(dtype="int32" if dt == "int16" else "int16"), dict(dtype="u" + dt), dict(dtype=None), dict(shape=[shape[0] + 1, *shape[1:]]), dict(shape=[shape[0] - 1, *shape[1:]]), dict(shape=[*shape, 1]),
                 dict(shape=[math.prod(shape) // 2, 2]), dict(shape=[]), dict(shape=None), dict(offset=at - 128), dict(offset=at + 2), dict(offset=at + 64), dict(offset=-128), dict(offset=end), dict(offset=1 << 62),
                 dict(offset=at + 0.5), dict(offset=str(at)), dict(offset=None), dict(offset=hdr["tensors"][names[j - 1]]["offset"])]
        for c in other + [dict(shape=shape[::-1])] * (len(shape) == 2 and shape[0] != shape[1]):
            must_refuse((name, c), dict(hdr, tensors=dict(hdr["tensors"], **{name: dict(i, **c)})))
        rest = {k: v for k, v in hdr["tensors"].items() if k != name}
        must_refuse((name, "missing"), dict(hdr, tensors=rest))
        must_refuse((name, "renamed"), dict(hdr, tensors=dict(rest, other=i)))
    must_refuse("one too many", dict(hdr, tensors=dict(hdr["tensors"], other=dict(dtype="int16", shape=[1], offset=end))), end + 128)
    # a file that ends too early
    for size in (end - 1, end - 128, end // 2, 0):
        must_refuse(("size", size), hdr, size)
    # tensors that fit the header, which says that there are no tokens, no positions, ...
    for k in ("V", "N", "f", "d", "L"):
        write_model(path, hdr, **{k: 0})
        must_refuse((k, "0 throughout"), *read_file(path))
    assert not taken, f"{len(taken)} files were taken, or read first: {taken[:6]}"
    with open(path, "wb") as fh:
        fh.write(b"IMODEL1\0" + (1 << 40).to_bytes(8, "little") + json.dumps(hdr).encode())
    with pytest.raises(ValueError, match="ends before its header"):
        engine.IntModel(path, lib)
    # what is no defect: bytes behind the last tensor, and gaps between tensors
    moved = {k: dict(i, offset=i["offset"] + 4096) for k, i in hdr["tensors"].items()}
    for h, d in ((hdr, data), (hdr, data + bytes(1000)), (dict(hdr, tensors=moved), bytes(4096) + data)):
        write_file(path, h, d)
        m = engine.IntModel(path, lib)
        assert list(m.t) == names and all(np.array_equal(m.t[k], good.t[k]) and m.t[k].dtype == good.t[k].dtype for k in names)
    # another model object on the same memory reads the header again: by then the file may be a larger model
    write_model(path, hdr, V=2000)
    with pytest.raises(ValueError, match="ends outside the file"):
        m.with_lib(lib)


# ---------------------------------------------------------------- defect 15: checks of outside input that were asserts
GUARDS = """
import json, os, sys, types
import numpy as np
root, tiny, tmp = sys.argv[1:4]
sys.path[:0] = [os.path.join(root, d) for d in ("py", "tools", "gpu")]
from types import SimpleNamespace as NS
from ivl.engine import IntModel, Trace
from ivl.program import KV, Program
from ivl.tape import Tape
from ivl.v1 import V1
from ivl.v2 import V2

def refused(what, says, f, *a, kind=ValueError):
    try:
        f(*a)
        print(what, "taken")
    except BaseException as e:
        if not isinstance(e, kind) or says not in str(e):
            print(what, type(e).__name__, e)

def put(name, data):
    with open(os.path.join(tmp, name), "wb") as fh:
        fh.write(data)
    return os.path.join(tmp, name)

with open(tiny, "rb") as fh:
    raw = fh.read()
at, stub, out = 16 + int.from_bytes(raw[8:16], "little"), lambda *a, **k: 0, os.path.join(tmp, "out")
# the shape of the model, which its header says
shape = lambda **k: NS(**dict(dict(L=2, d=256, od=256, H=4, KV=2, hd=64, gd=128), **k))
refused("scheme v2: 8 key-value heads", "scheme v2 takes", V2, shape(d=512, od=512, H=8, KV=8, gd=64))
refused("scheme v2: rows of another width than the heads", "scheme v2 takes", V2, shape(od=128, H=2, gd=64))
refused("scheme v2: heads of 32 values", "scheme v2 takes", V2, shape(H=8, hd=32, gd=128))
refused("scheme v1: heads of 32 values", "scheme v1 takes", V1, shape(H=8, hd=32, gd=128))
refused("scheme v1: a width of 100", "scheme v1 takes", V1, shape(d=100))
refused("dispute program: 500 positions", "a power of two", lambda: Program(IntModel(sys.argv[4]), encode=False))
refused("loader: another kind of file", "not a model file", IntModel, put("x.imodel", b"IMODEL2" + raw[7:]))
refused("loader: a file of three bytes", "not a model file", IntModel, put("x.imodel", b"IMO"))
# rows that the other side opened
m = IntModel(tiny)
tr, tokens = Trace(m, 40, x=False, ext=False), np.arange(1, 42)
tr.forward(tokens[:40], 1)
P = Program(m, encode=False)
Tape(P, KV, 1, 0, 20, tr, tokens)
tr.O[0, 20, 3] = 512                                                     # the format of these rows ends at 511
refused("dispute tape: a value of 11 bits in a row of 10", "outside its number format", Tape, P, KV, 1, 0, 20, tr, tokens)
# the node
try:
    from ivl import chain
except ImportError:
    pass
else:
    chain.artifact = lambda name: ([], "0x")
    receipt = NS(status=0, gasUsed=0, contractAddress="0x" + "0" * 40)
    eth = NS(contract=lambda **k: NS(constructor=lambda *a: NS(transact=stub)), wait_for_transaction_receipt=lambda *a, **k: receipt)
    refused("a contract that was not deployed", "Escrow was not deployed", chain.Chain.deploy, NS(acc=[0], log=[], w3=NS(eth=eth)), "Escrow", kind=RuntimeError)
# the exporter: a downloaded checkpoint, its config and tokenizer
import export_model as X
recipe = X.recipe("C_pt_rms")
model = lambda **k: NS(c=dict(dict(layers=0, hidden=256, inter=704, heads=4, kv_heads=2, head_dim=64, vocab=1000), **k), r=recipe, E=np.array([1 << 31]), e_emb=0, L=[])
refused("exporter: heads of 128 values", "heads of 128 values", X.export, model(heads=2, head_dim=128), out, {})
refused("exporter: a value that does not fit", "tensor E: a value does not fit", X.export, model(), out, {})
import qfid.prompts
sys.modules["tokenizers"] = NS(Tokenizer=NS(from_file=stub))
qfid.prompts.tokenise, X.load_config = lambda *a: (np.zeros((1, 4), np.int64), ["x"], np.zeros((1, 4), np.int64)), lambda path: {"bos": 1}
put("model.safetensors", b"")
sys.argv = ["export_model.py", "--profile", "real", "--model-dir", tmp, "--out-dir", tmp]
refused("exporter: another tokenizer", "other token ids", X.main)
# the GPU side, without a GPU
import ivg, pack_model, vllm_setup
job = types.ModuleType("job")                                             # this one starts its work in the last line of the file
job.__file__ = os.path.join(root, "gpu", "kaggle", "job.py")
with open(job.__file__) as fh:
    exec(compile(fh.read().rsplit("main()", 1)[0], "job.py", "exec"), job.__dict__)
refused("a table that the kernels refuse", "table exp_tab", ivg.Gpu._table, NS(c=0, lib=NS(ivg_table=lambda *a: -1)), "exp_tab", 0, np.ones(4, np.int16))
hdr = json.loads(raw[16:at])
refused("packing another kind of file", "not a model file", pack_model.pack, put("x.imodel", b"IMODEL2" + raw[7:]), out)
i = at + hdr["tensors"]["wq.0"]["offset"]
refused("packing a weight of 11 bits", "does not fit into 10 bits", pack_model.pack, put("x.imodel", raw[:i] + (512).to_bytes(2, "little") + raw[i + 2:]), out)
gap = at + hdr["tensors"]["c_lm"]["offset"] + 4000                        # 1,000 numbers of 4 bytes, then zeros up to the next multiple of 128
refused("packing a file with something between its tensors", "between the tensors", pack_model.pack, put("x.imodel", raw[:gap] + b"x" + raw[gap + 1:]), out)
refused("unpacking another kind of file", "not a packed model", pack_model.unpack, put("x.pack", b"IPACK002" + bytes(100)), out)
vllm_setup.HF, vllm_setup.fetch = os.path.join(tmp, "hf"), lambda url, path: put(os.path.join("hf", os.path.basename(path)), b"x")
refused("a checkpoint with another checksum", "checkpoint differs", vllm_setup.checkpoint, kind=RuntimeError)
names = ("cuda_nvcc", "cuda_cudart", "cuda_cccl")
job.TMP, job.sh, files = tmp, stub, [put(n + ".txz", b"x") for n in names]
job.subprocess = NS(run=lambda *a, **k: NS(stdout=json.dumps({n: {"linux-x86_64": {"relative_path": "x", "sha256": "0"}} for n in names})))
refused("a compiler with another checksum", "cuda_nvcc is not the file", job.step_toolkit, None, kind=SystemExit)
print("done", __debug__)
"""


@pytest.mark.parametrize("flags", [["-O"], []], ids=["python -O", "python"])
def test_outside_input_is_checked_by_more_than_an_assert(tiny_dir, tmp_path, flags):
    """`python -O` leaves asserts out. Scheme v2 has room for four key-value heads and said so in an assert: without it a model with eight got a root that covers
    only one of two leaves in the same slot. The other asserts that guarded a file, the shape of a model, a download, or an answer of the chain are exceptions now
    as well. Asserts that check the code's own work are still asserts."""
    path, odd = os.path.join(tiny_dir, "tiny.imodel"), str(tmp_path / "odd.imodel")
    write_model(odd, read_file(path)[0], N=500)
    r = subprocess.run([sys.executable, *flags, "-c", GUARDS, PROTOTYPE, path, str(tmp_path), odd], capture_output=True, text=True, cwd=str(tmp_path))
    assert r.stdout == f"done {not flags}\n", (r.returncode, r.stdout[-3000:], r.stderr[-600:])


# ---------------------------------------------------------------- defect 16: on the GPU a request could be computed from another request's last token
LAST = """
import os, sys
import numpy as np
root, tiny, so = sys.argv[1:4]
sys.path[:0] = [os.path.join(root, d) for d in ("py", "gpu")]
import ivg
from ivl.engine import IntModel, greedy
from ivl.v2 import V2
m, lib = IntModel(tiny), ivg.load(so)

def wrong(*a):
    print(*a, flush=True)                                                # at 9b9f7ac the process ends further down

def engine(**k):
    g = ivg.Gpu(m, lib, **dict(dict(B=2, Tmax=64, maxrows=32, maxlm=32), **k))
    g.capture(True)
    return g

def right(prompt, new):                                                  # tokens and root from the CPU engine
    out, tr = greedy(m, prompt, new, x=False, ext=False)
    return out.tolist(), V2(m).commit(tr, len(prompt) + new - 1).root.hex()

def serve(g, batch, *asked):
    reqs = [ivg.Request("", *a) for a in asked]
    ivg.serve(g, reqs, batch)
    return [(r.out, r.root) for r in reqs]

g = engine()
for i in range(3):
    [(out, _), _] = serve(g, 2, ([5 + i, 8, 7], 4), ([3], 1))            # after these two both slots have a last token
    try:
        got = serve(g, 1, ([-1], 4))[0][0]
        wrong("the request before ended with", out[-1], "and the answer to [-1] is", got, "- the answer to the request [that token] is", right([out[-1]], 4)[0])
    except ValueError:
        pass
# numbers that the model does not have, in every function that takes a prompt: nothing may be computed, not even a good request that comes first
ways = {"serve": lambda p: serve(g, 1, (p, 4)), "serve, after a good request": lambda p: serve(g, 1, ([1, 2], 4), (p, 4)), "job": lambda p: g.job([p], 4)[0].tolist(),
        "forward": lambda p: g.forward([0] * len(p), range(len(p)), p).tolist()}
changed = ivg.Request("", [1, 2], 4)
changed.tokens = np.array([-1])
bad = [(w, f, p) for p in ([-1], [5, -1], [-1, 5], [5, -1, 7], [m.V], [5, -2], np.array([5, 2**32 - 1]), np.array([5, 2**32 + 5]), [5, 1.5], [True], [], [[5, 6]]) for w, f in ways.items()]
for way, f, p in bad + [("a request changed after it was made", lambda p: ivg.serve(g, [changed], 1), None), ("forward, a row without a token", lambda p: g.forward([0, 0], [0, 1], p).tolist(), [5])]:
    n = lib.ivg_launches(g.c)
    try:
        got = f(p)
    except ValueError:
        got = "refused"
    if got != "refused" or lib.ivg_launches(g.c) != n:
        wrong(way, p, got)

# the engine itself, called directly. A row is (slot, position, token). The rows of lm get logits, None: all. 0 = accepted
def call(g, rows, lm=None):
    s, p, t = (np.array(x, np.int32) for x in zip(*rows))
    q, n = None if lm is None else np.array(lm, np.int32), lib.ivg_launches(g.c)
    r = lib.ivg_forward(g.c, len(rows), *map(ivg.ptr, (s, p, t)), -1 if q is None else len(q), ivg.ptr(q))
    return r if (r == 0) == (lib.ivg_launches(g.c) > n) else f"{r}, and something was started"

def token():
    out = np.zeros(1, np.int32)
    lib.ivg_tokens(g.c, 1, ivg.ptr(out))
    return int(out[0])

serve(g, 2, ([5, 8, 7], 4), ([3], 1))                                    # the last token of slot 1 is good for position 1, but not in a new request
for rows, lm, want in (([(0, 0, -1)], None, -3), ([(1, 0, -1)], None, -3), ([(1, 0, 5), (1, 1, -1)], None, -3), ([(1, 0, 5), (1, 1, -1)], [1], -3),
                       ([(1, 0, 5)], [], 0), ([(1, 1, -1)], None, -3),                                  # the prompt 5, -1 in two calls
                       ([(0, 0, 5), (0, 1, 6)], None, 0), ([(0, 2, -1)], None, -3),                      # two greedy tokens, written in any order
                       ([(0, 0, 5), (0, 1, 6)], [0], 0), ([(0, 1, -1)], None, -3), ([(0, 2, -1)], None, -3),      # the greedy token of an earlier row
                       ([(0, 0, 5), (0, 1, 6)], [1], 0), ([(0, 1, -1)], None, -3), ([(0, 3, -1)], None, -3), ([(1, 2, -1)], None, -3),
                       ([(0, 2, -1), (0, 3, -1)], None, -3), ([(0, 2, -1), (1, 0, -1)], None, -3), ([(0, 2, -2)], None, -2), ([(0, 2, m.V)], None, -2)):
    got = call(g, rows, lm)
    if got != want:
        wrong("ivg_forward", rows, lm, got, "instead of", want)
a, zero = right([5, 6], 5)[0], np.zeros(1, np.int32)                       # the refused calls have changed nothing: the request 5, 6 goes on
got = [call(g, [(0, 2 + i, -1)]) or token() for i in range(3)] + g.forward([0], [5], zero, last=[0]).tolist()
if got != a[1:] or zero[0]:
    wrong("the request goes on with", got, "instead of", a[1:])
X, out = np.zeros((1, m.d), np.int16), np.zeros(1, np.int32)
if lib.ivg_test_gemm(g.c, 4, 0, 1, ivg.ptr(X), ivg.ptr(zero), 2, 0, None, ivg.ptr(out)) or call(g, [(0, 6, -1)]) != -3:
    wrong("the token that a test of the kernels left behind was accepted")
for lm in ([1], [-1]):
    if call(g, [(0, 0, 5)], lm) != -2:
        wrong("logits for a row that is not there:", lm)
# what is no defect gives what it gave before: some of these prompts do not fit into one step, and the slots are used several times
asked = [([m.V - 1], 6), (np.arange(20), 5), (np.arange(40) * 7, 3), ([3, 0], 9), ([9], 1)]
for a, got in zip(asked, serve(engine(maxrows=16, maxlm=8), 2, *asked)):
    if got != right(*a):
        wrong("serve", a, got)
two = [[1, 2, 3], [m.V - 1, 0, 7]]
if list(zip(*(x if type(x) is list else x.tolist() for x in g.job(two, 5, roots=True)[:2]))) != [right(p, 5) for p in two]:
    wrong("job", two)
g = engine()
if call(g, [(0, 0, -1)]) != -3:
    wrong("a new engine has a last token")
try:
    wrong("forward took the last token of an unused slot", g.forward([0], [0], [0], last=[0]))
except ValueError:
    print("done")
"""


def test_no_prompt_gets_the_last_token_of_another_request(tiny_dir, tmp_path):
    """To the GPU kernels the token number -1 means "the last greedy token of this slot"; the decode steps use it. `gpu/ivg.py` passed the numbers of a prompt on
    unchecked. A request [-1] in a slot that had been used was therefore computed from the last token of the request before it, perhaps another client's, and so
    was the second token of [5, -1]. This runs on the emulator (gpu/emu.h), built here as gpu/README.md says: no GPU is needed."""
    cxx = shutil.which("g++")
    if not cxx:
        pytest.skip("no C++ compiler")
    so = str(tmp_path / "libivg_emu.so")
    subprocess.run([cxx, "-std=c++17", "-O2", "-march=native", "-fopenmp", "-fPIC", "-shared", "-DEMU", "-w", "-x", "c++", os.path.join(PROTOTYPE, "gpu", "ivg.cu"), "-o", so],
                   check=True)
    r = subprocess.run([sys.executable, "-c", LAST, PROTOTYPE, os.path.join(tiny_dir, "tiny.imodel"), so], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout == "done\n", (r.returncode, r.stdout[:3000], r.stderr[-300:])


# ---------------------------------------------------------------- defect 18: numbers in the header that the engine cannot work with
def test_the_loader_takes_only_numbers_that_the_engine_can_work_with(tiny_dir, tmp_path, monkeypatch):
    """Fix 14 compared the sizes in the header with the tensors. The other numbers went to the engine as they were: the block of the Hadamard transform, the widths of the
    number formats, the static shifts. With a block of 128 the tiny model gave another answer at every run, one of 2^20 ended the process. `check_numbers` in
    py/ivl/engine.py names the line of the engine behind each limit. Here every number is put on both of its limits, and one step outside of them."""
    from ivl import engine
    hdr, data = read_file(os.path.join(tiny_dir, "tiny.imodel"))
    path, lib, alloc, read, wrong = str(tmp_path / "changed.imodel"), engine.load_lib(), engine.alloc, [], []
    monkeypatch.setattr(engine, "alloc", lambda n: read.append(n) or alloc(n))

    def expect(good, what, h):
        read.clear()
        try:
            engine.IntModel(path, lib)
            got = "taken"
        except ValueError:
            got = "refused after more than the header was read" if read else "refused"
        except (TypeError, KeyError, IndexError, AttributeError) as e:
            got = repr(e)
        if got != ("taken" if good else "refused"):
            wrong.append((what, got))

    def file(good, what, h):
        write_file(path, h, data)
        expect(good, what, h)
    bits, cfg = (lambda k: lambda v: dict(hdr, bits=dict(hdr["bits"], **{k: v}))), lambda v: dict(hdr, cfg=dict(hdr["cfg"], had_block=v))
    weight = lambda k: lambda v: dict(hdr, bits=dict(hdr["bits"], w=dict(hdr["bits"]["w"], **{k: v})))
    shift = lambda l, k: lambda v: dict(hdr, layers=[dict(x, **{k: v}) if i == l else x for i, x in enumerate(hdr["layers"])])
    numbers = [(k, bits(k), hdr["bits"][k], *r) for k, r in dict(resid=(1, 22), qk=(1, 12), prob=(0, 14), norm_trunc=(10, 10), rsqrt=(9, 9)).items()]
    numbers += [(f"w of {k}", weight(k), v, 1, 10) for k, v in hdr["bits"]["w"].items()]
    numbers += [((l, k), shift(l, k), x[k], -32, 63) for l, x in enumerate(hdr["layers"]) for k in ("sh_a1", "sh_a2", "sh_rq", "sh_rk", "sh_idx")]
    for what, change, now, lo, hi in numbers + [("had_block", cfg, 64, 1, 64)]:
        for v in (lo, hi):
            file(True, (what, v), change(v))
        for v in (lo - 1, hi + 1, 2**32 + now, float(now), str(now), None, True, [now]):      # ctypes would cut the third one to a number that fits
            file(False, (what, v), change(v))
    for v in (2, 4, 8, 16, 32):
        file(True, ("had_block", v), cfg(v))
    for v in (-64, 3, 44, 128, 704, 1 << 20):                              # a row of 704 values has 11 blocks of 64
        file(False, ("had_block", v), cfg(v))
    for v, good in ((4096, True), (8192, False)):
        write_model(path, cfg(v), f=8192)
        expect(good, ("had_block", v), None)
    for v, good in ((1, True), (10, True), (11, False), (12, False)):      # the tables of the activation have 2^act entries
        write_model(path, bits("act")(v))
        expect(good, ("act", v), None)
    one = hdr["layers"][0]
    for what, h in {"a layer too few": dict(hdr, layers=[one]), "a layer too many": dict(hdr, layers=[one] * 3), "no layers": dict(hdr, layers=None), "layers without a shift": dict(hdr, layers=[one, {}]),
                    "a layer that is none": dict(hdr, layers=[one, 7]), "no widths of the weights": dict(hdr, bits=dict(hdr["bits"], w=None)),
                    "no width of one matrix": dict(hdr, bits=dict(hdr["bits"], w={k: 10 for k in list(hdr["bits"]["w"])[1:]}))}.items():
        file(False, what, h)
    assert not wrong, f"{len(wrong)} files: {wrong[:8]}"


WIDTHS = """
import os, sys
import numpy as np
root, path = sys.argv[1:3]
sys.path[:0] = [os.path.join(root, d) for d in ("py", "tools")]
import export_model as X
from ivl.engine import F_LM_ALL, IntModel, Trace
X.log, rng = lambda *a: None, np.random.default_rng(3)
good = [{}, dict(act_bits=3), dict(resid_bits=22), dict(resid_bits=12), dict(qk_bits=8), dict(prob_bits=14), dict(prob_bits=5), dict(exp_index_bits=9), dict(had_block=2)]
for kw in good + [dict(norm_trunc_bits=12), dict(rsqrt_bits=11), dict(resid_bits=24), dict(act_bits=11), dict(qk_bits=13)]:
    w = X.RotatedWeights(X.TinyWeights(V=60, D=128, I=192, NH=2, KV=1), had_block=kw.get("had_block", 512), seed=0, fold=True, res_rot=True, block_had=True)
    tok = rng.integers(3, 60, (5, 24))
    sim = X.StaticIntModel(w, X.StaticRecipe("other widths", rotate=True, act_scale="per_token", rms_shift="per_token", **kw), X.calibrate(w, tok[1:]), 64)
    X.export(sim, path, {})
    try:
        m = IntModel(path)
    except ValueError as e:
        if kw in good:
            print(kw, e)
        continue
    want, tr = X.sim_trace(sim, tok[:1]), Trace(m, 24)
    tr.forward(tok[0], F_LM_ALL)
    same = all(np.array_equal(getattr(tr, k), want[k][0]) for k in ("K", "V", "O", "SO", "EXT", "X")) and np.array_equal(tr.ARG, want["logits"][0].argmax(-1))
    if kw not in good or not same:
        print(kw, "was taken" + ("" if same else ", and the engine computes something else than the simulator"))
print("done")
"""


def test_the_engine_computes_what_the_header_says(tmp_path):
    """The recipes of the harness (third_party/integer-llm-fidelity) can have other widths, and tools/export_model.py writes them into the header. Models whose widths the
    loader takes must come out as in the harness's own simulator. Before the fix it also took a truncation to 12 bits and a mantissa of 11, for which the engine
    always uses 10 and 9: it computed another model than the exported one."""
    r = subprocess.run([sys.executable, "-c", WIDTHS, PROTOTYPE, str(tmp_path / "other.imodel")], capture_output=True, text=True)
    assert r.stdout == "done\n", (r.returncode, r.stdout[:3000], r.stderr[-600:])
