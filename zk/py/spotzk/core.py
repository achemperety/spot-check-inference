"""Python side of the prover and verifier: parameters, model loading, commitments, prove and verify."""
import ctypes as C
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "third_party", "intllm-verify", "py"))
from ivl.engine import F_NO_LM, IntModel, Trace, load_lib as _engine, ptr, token_numbers  # noqa: E402

LIB = os.environ.get("SPOT_LIB", os.path.join(ROOT, "prover", "libspot.so"))
NAMES = "T kP kN xtmax bos lc ln padU maxD mD exD qD qs qw qi gs gi ga m1 kf li mf Tw lnw padw jw qr padD al".split()


class CParams(C.Structure):
    _fields_ = [(k, C.c_int32) for k in NAMES]


class CReq(C.Structure):
    _fields_ = [("K", C.c_void_p), ("V", C.c_void_p), ("seed", C.c_void_p), ("n", C.c_int32), ("Tmax", C.c_int32), ("use", C.c_int32)]


class CCol(C.Structure):
    _fields_ = [(k, C.c_int32) for k in ("rq", "t", "tok", "next", "out")]


# T: context capacity, at most the number of positions of the model. Queries give 84 bits, grinding 16 more (see `security`).
PRESETS = {
    "tiny": dict(kP=9, kN=10, xtmax=507, bos=1, lc=13, ln=15, padU=8, padD=4, al=0, maxD=63, mD=2, exD=2, qD=124, qs=124, qw=31, qi=93, gs=16, gi=16, ga=10, m1=9, kf=4, li=4, mf=5, Tw=256, lnw=19, padw=64 * 128, jw=0, qr=2000),
    "mid": dict(kP=10, kN=10, xtmax=507, bos=1, lc=15, ln=17, padU=8, padD=1, al=0, maxD=63, mD=2, exD=2, qD=124, qs=124, qw=40, qi=93, gs=16, gi=16, ga=10, m1=11, kf=4, li=4, mf=8, Tw=1024, lnw=21, padw=256 * 128, jw=0, qr=2000),
    "real": dict(kP=10, kN=10, xtmax=475, bos=1, lc=17, ln=19, padU=8, padD=1, al=0, maxD=63, mD=2, exD=2, qD=124, qs=124, qw=33, qi=93, gs=16, gi=16, ga=10, m1=13, kf=4, li=4, mf=9, Tw=2048, lnw=24, padw=512 * 128, jw=0, qr=2000),
}

# The chain's parameter set, for disputes: same weight and request commitments, smaller proofs that take half a minute. Lower rate for the
# prover's own matrices, 28 bits of grinding.
for _n, _ln in (("tiny", 16), ("mid", 19), ("real", 21)):
    PRESETS[_n + "-chain"] = dict(PRESETS[_n], ln=_ln, qs={"tiny": 87}.get(_n, 79), qD=107, qw={"tiny": 26, "mid": 33}.get(_n, 28), qi=79, gs=28, gi=28)


SHAPE = "rows_witness rows_weights row_cells weight_coeffs weight_bound fold_rounds tiles leaves pads pads_all column_cells column_lookups table_cells model_cells unit".split()


def shape(h, B=1):
    o = np.zeros(32, np.int64)
    n = lib().sz_shape(vp(h), B, ptr(o))
    if n < 0:
        raise ValueError("shape")
    return dict(zip(SHAPE, map(int, o[:n])))


def security(p, sh):
    """Bits of security of every step (round-by-round soundness error, grinding included). p: parameters, sh: shape(...).
    Unique-decoding radius throughout: proximity error per folding challenge <= domain / |F|. Query positions are q independent uniform
    draws (repeated positions are opened once): all q fall into an agreement set of relative size <= 1 - delta with probability <= (1 - delta)^q."""
    F = 4 * math.log2(2**31 - 2**24 + 1)
    ud = lambda r: -math.log2(1 - (1 - 2.0**-r) / 2)                        # bits per query at rate 2^-r
    far = 1 - 2 ** (-(84) / p["qr"])                                        # distance the registration proof allows
    r = {}
    r["lookup challenge"] = F - math.log2(sh["leaves"]) + p["ga"]
    r["sumcheck round"] = F - math.log2(4)
    r["batching"] = F - math.log2(400)
    r["folding, main code"] = F - p["ln"]
    r["folding, inner levels"] = F - p["m1"] - p["li"]
    r["queries, main"] = p["qs"] * ud(p["ln"] - p["lc"]) + p["gs"]
    r["queries, request"] = p["qD"] * ud(p["exD"]) + p["gs"]
    r["queries, weights"] = -p["qw"] * math.log2(sh["weight_bound"] / 2 ** p["lnw"] + far) + p["gs"]
    r["queries, inner"] = p["qi"] * ud(p["li"]) + p["gi"]
    r["hash collisions"] = 26 * 8 / 2
    r["registration, folding"] = F - p["lnw"] - math.log2(p["jw"] + math.log2(sh["unit"])) + p["gs"]     # tensor over the rows, after the first proof of work
    r["registration, line"] = F - p["lnw"] + p["gs"]                                                      # beta, after the second proof of work (it follows a clear value)
    r["registration, queries"] = 84 + p["gs"]
    r["registration, short"] = F - math.log2(2 ** math.ceil(math.log2(sh["weight_coeffs"])))
    return r


def load_lib(path=LIB):
    lib = C.CDLL(path)                                      # not RTLD_GLOBAL: the library holds a copy of the engine, and its names must not reach other libraries
    lib.sz_new.restype = lib.sz_vnew.restype = C.c_void_p
    lib.sz_msg.restype = lib.sz_times.restype = C.c_char_p
    lib.sz_prove.restype = lib.sz_pack.restype = lib.sz_register.restype = lib.sz_log.restype = C.c_int64
    lib.sz_time.restype = C.c_double
    for f in ("sz_free", "sz_msg", "sz_times", "sz_vfree", "sz_time", "sz_proof", "sz_pub", "sz_commit", "sz_weights_make", "sz_weights_load"):
        getattr(lib, f).argtypes = None
    return lib


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = load_lib()
    return _lib


def load_model(path):
    """The integer model, driven by the engine inside the same library."""
    return IntModel(path, _engine(LIB))


def vp(h):
    return C.c_void_p(h)


class Request:
    """What the provider keeps of one request: tokens, keys, values and the secret seed of the padding."""

    def __init__(self, tokens, K, V, n, seed=None):
        self.tok = token_numbers(tokens)
        self.K, self.V, self.n = K, V, int(n)
        self.Tmax = K.shape[2]
        if not 1 <= self.n <= self.Tmax:
            raise ValueError("a request has at least one position, and keys and values for all of them")
        self.seed = np.frombuffer(seed or os.urandom(32), np.uint8).copy()
        self.used = 0                                       # proofs made so far: each consumes one random row of the commitment

    def c(self):
        return CReq(ptr(self.K).value, ptr(self.V).value, ptr(self.seed).value, self.n, self.Tmax, self.used)


class Prover:
    def __init__(self, model, preset="real", T=128, weights=None, **over):
        self.m = model if isinstance(model, IntModel) else load_model(model)
        rows = min(self.m.N, *(self.m.t[k].nbytes // 128 for k in ("cos", "sin")))      # 64 numbers of 2 bytes for every position
        if T > rows:                                            # the key would hold what follows the tables in memory, weights among it
            raise ValueError(f"T = {T}, but the model has only {rows} positions")
        self.params = dict(PRESETS[preset], T=T, **{k: v for k, v in over.items()})
        self.T = T
        b = Trace(self.m, 1, x=False, ext=False)
        b.forward([self.params["bos"]], F_NO_LM)
        self.K0, self.V0 = np.ascontiguousarray(b.K[:, :, 0]), np.ascontiguousarray(b.V[:, :, 0])
        self.h = lib().sz_new(self.m.ref, C.byref(CParams(**self.params)), ptr(self.K0), ptr(self.V0))
        if not self.h:
            raise ValueError("unsupported parameters")
        self.packed = lib().sz_pack(vp(self.h))
        self.wroot = None
        if weights:
            self.load_weights(weights)

    def msg(self):
        return lib().sz_msg(vp(self.h)).decode()

    def make_weights(self, d):
        os.makedirs(d, exist_ok=True)
        t = np.zeros(3)
        if lib().sz_weights_make(vp(self.h), d.encode(), ptr(t)):
            raise RuntimeError(self.msg())
        return dict(zip(("encode", "hash and write", "tree"), t))

    def load_weights(self, d):
        r = np.zeros(32, np.uint8)
        if lib().sz_weights_load(vp(self.h), d.encode(), ptr(r)):
            raise RuntimeError(self.msg())
        self.wroot = r.tobytes()

    def register(self, use=0):
        """One-time proof that the weight commitment is a commitment to a codeword; anyone can check it."""
        n = lib().sz_register(vp(self.h), use)
        if n < 0:
            raise RuntimeError(self.msg())
        out = np.zeros(n, np.uint8)
        lib().sz_proof(vp(self.h), ptr(out))
        self.sec = lib().sz_time(vp(self.h), None)
        return out.tobytes()

    def commit(self, rq):
        r, info = np.zeros(32, np.uint8), np.zeros(3)
        if lib().sz_commit(vp(self.h), C.byref(rq.c()), ptr(r), ptr(info)):
            raise RuntimeError(self.msg())
        self.commit_info = dict(rows=int(info[0]), lc=int(info[1]), sec=float(info[2]))
        return r.tobytes()

    def prove(self, reqs, cols):
        """cols: (request, t, token, next token, 1 if token t+1 was generated). Returns proof, roots; None if a column is outside the provable range."""
        if any(r.used >= self.params["mD"] for r in reqs):
            raise RuntimeError("this request commitment has no unused random row left")
        token_numbers(integers(cols, 5 * len(cols)).reshape(-1, 5)[:, 2:4].ravel(), self.m.V)
        rs = (CReq * len(reqs))(*[r.c() for r in reqs])
        self.uses = [r.used for r in reqs]
        cs = (CCol * len(cols))(*[CCol(*map(int, c)) for c in cols])
        roots = np.zeros(32 * len(reqs), np.uint8)
        n = lib().sz_prove(vp(self.h), rs, len(reqs), cs, len(cols), ptr(roots))
        if n == -1:
            return None
        if n < 0:
            raise RuntimeError(self.msg())
        for r in reqs:
            r.used += 1
        out = np.zeros(n, np.uint8)
        lib().sz_proof(vp(self.h), ptr(out))
        self.sec = lib().sz_time(vp(self.h), None)
        self.times = {k: float(v) for k, v in (x.split("=") for x in lib().sz_times(vp(self.h)).decode().split(";") if x)}
        return out.tobytes(), [roots[32 * i:32 * i + 32].tobytes() for i in range(len(reqs))]

    def public(self):
        o = np.zeros(4096, np.int32)
        n = lib().sz_pub(vp(self.h), ptr(o))
        cs, sn = (np.array(self.m.t[k][:self.T], np.int16) for k in ("cos", "sin"))             # slices: they end where the tables end
        return dict(pub=o[:n].copy(), cos=cs, sin=sn, wroot=self.wroot)


def integers(x, n, kind=np.int32):
    """x as an array of n integers of the given type. The library gets a pointer only: it cannot see that an array is too short or that a number was cut
    to fit."""
    a = np.asarray(x)
    if a.size != n or (n and (a.dtype.kind not in "iu" or not np.array_equal(a, a.astype(kind)))):
        raise ValueError("wrong length, or not integers of the right size")
    return np.ascontiguousarray(a, kind)


class Verifier:
    """Holds public parameters, the public rotary table and the 32-byte weight root. Never sees the model. The provider hands out the key, so any
    key may arrive here: ValueError if this verifier does not support it."""

    def __init__(self, public):
        self.pub = integers(public["pub"], np.size(public["pub"]))
        if self.pub.ndim != 1 or len(self.pub) < 36 or len(self.pub) != 36 + 5 * int(self.pub[1]):
            raise ValueError("a key has 36 integers and five static shifts for every layer")
        self.cs, self.sn = (integers(public[k], 64 * int(self.pub[7]), np.int16) for k in ("cos", "sin"))
        self.wroot = np.frombuffer(public["wroot"], np.uint8).copy()
        if len(self.wroot) != 32:
            raise ValueError("a weight root has 32 bytes")
        self.h = lib().sz_vnew(ptr(self.pub), ptr(self.cs), ptr(self.sn))
        if not self.h:
            raise ValueError("unsupported parameters")

    def check_registration(self, proof, use=0):
        b = np.frombuffer(proof, np.uint8).copy()
        ok = lib().sz_check_register(vp(self.h), ptr(self.wroot), use, ptr(b), C.c_size_t(len(b)))
        self.why = lib().sz_msg(vp(self.h)).decode()
        return bool(ok)

    def verify(self, roots, ns, cols, proof, uses=None):
        """uses: number of the random row each request commitment gives to this proof (0 for its first proof)."""
        try:
            us, n = (integers(v, len(roots)) for v in ([0] * len(roots) if uses is None else uses, ns))
            cs = integers(cols, 5 * len(cols))
            token_numbers(cs.reshape(-1, 5)[:, 2:4].ravel(), int(self.pub[6]))
            r = integers([np.frombuffer(x, np.uint8) for x in roots], 32 * len(roots), np.uint8)
        except ValueError:
            self.why = "bad statement"
            return False
        b = np.frombuffer(proof, np.uint8).copy()
        ok = lib().sz_verify(vp(self.h), ptr(self.wroot), ptr(r), ptr(n), ptr(us), len(roots), ptr(cs), len(cols), ptr(b), C.c_size_t(len(b)))
        self.why = lib().sz_msg(vp(self.h)).decode()
        return bool(ok)


def check_column(pr, served, t):
    """0: every lookup of this column holds and its keys and values are the committed ones; 1: outside the provable range or not greedy; 2: wrong."""
    tt, oo = np.array([t], np.int32), np.array([int(t + 1 >= served.plen)], np.int32)
    q, tok = served.rq, token_numbers(served.tokens, pr.m.V)
    return lib().sz_check(vp(pr.h), ptr(tok), ptr(q.K), ptr(q.V), served.n, q.Tmax, ptr(tt), ptr(oo), 1)


def shape_only(dims, params, B=1, key=True):
    """Derived sizes for (ub, L, d, f, H, KV, V) without a model. key=False: sizes of a shape that the prover and the verifier refuse as a
    key because of its context or width (PROTOCOL.md 7.3); only the extrapolation to larger models asks for those."""
    L = dims[1]
    order = "kP kN xtmax bos lc ln padU maxD mD exD qD qs qw qi gs gi ga m1 kf li mf Tw lnw padw jw qr padD al".split()
    pub = np.array([*dims, params["T"], *(params[k] or (8 if k == "al" else 0) for k in order), *([0] * (2 * L)), *([9] * L), *([9] * L), *([8] * L)], np.int32)
    if not key:
        o = np.zeros(32, np.int64)
        n = lib().sz_sizes(ptr(pub), B, ptr(o))
        if n < 0:
            raise ValueError("unsupported parameters")
        return dict(zip(SHAPE, map(int, o[:n])))
    z = np.zeros((params["T"], 64), np.int16)
    h = lib().sz_vnew(ptr(pub), ptr(z), ptr(z))
    if not h:
        raise ValueError("unsupported parameters")
    s = shape(h, B)
    lib().sz_vfree(vp(h))
    return s


def sent(pr):
    """Numbers of the pads that hid the messages of the last proof, in order."""
    n = lib().sz_sent(vp(pr.h), None)
    o = np.zeros(n, np.int32)
    lib().sz_sent(vp(pr.h), ptr(o))
    return dict(masked=o.tolist())


KINDS = ("masked messages", "clear values", "witness columns", "folded weight columns", "request columns", "weight columns", "inner levels")


def revealed(ver, roots, ns, cols, proof, uses):
    """All field elements a verifier reads, by kind (columns: the first positions only)."""
    lib().sz_log(vp(ver.h), None, 1, None)
    ok = ver.verify(roots, ns, cols, proof, uses)
    lib().sz_log(vp(ver.h), None, 0, None)
    if not ok:
        raise ValueError(ver.why)
    r = {}
    for k in KINDS:
        n = lib().sz_log(vp(ver.h), k.encode(), 0, None)
        r[k] = np.zeros(n, np.uint32)
        lib().sz_log(vp(ver.h), k.encode(), 0, ptr(r[k]))
    return r
