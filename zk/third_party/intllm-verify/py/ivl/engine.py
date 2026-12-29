"""ctypes binding of the C engine and the `.imodel` loader."""
import ctypes as C
import json
import math
import mmap
import os
import threading
import weakref

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = C.c_void_p
I = C.c_int32
WK = ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "silu", "c_q", "c_k", "c_v", "c_o", "c_g", "c_u", "c_d")


class CLayer(C.Structure):
    _fields_ = [(k, P) for k in WK] + [(k, I) for k in ("sh_a1", "sh_a2", "sh_rq", "sh_rk", "sh_idx", "pad")]


class CModel(C.Structure):
    _fields_ = [(k, I) for k in ("L", "d", "f", "H", "KV", "hd", "V", "N", "hb", "act", "resid", "qk", "prob", "idxb")] + \
               [(k, P) for k in ("E", "lm", "c_lm", "cos_", "sin_", "exp_tab")] + [("lay", C.POINTER(CLayer))]


class CState(C.Structure):
    _fields_ = [("Tmax", I), ("pos", I)] + [(k, P) for k in ("K", "V", "O", "SO", "GS", "EXT", "X", "HF", "ARG", "LOGITS")]


HOOK = C.CFUNCTYPE(None, P, C.c_int, C.c_long, C.c_long)
F_LM_ALL, F_NO_LM = 1, 2


def ptr(a):
    return a.ctypes.data_as(P) if a is not None else None


def token_numbers(x, V=1 << 31):
    """x as the int32 array that the engine reads. Token numbers come from outside, and the engine uses them as rows of the embedding: ValueError unless
    x is a list of whole numbers in 0 .. V - 1, at least one. The conversion alone would turn 2^32 + 5 into 5 and 1.5 into 1."""
    a = np.asarray(x)
    if a.ndim != 1 or not a.size or a.dtype.kind not in "iu" or int(a.min()) < 0 or int(a.max()) >= V:
        raise ValueError(f"tokens must be whole numbers from 0 to {V - 1}, at least one")
    return np.ascontiguousarray(a, np.int32)


def load_lib(build="libivl.so"):
    lib = C.CDLL(os.path.join(ROOT, "engine", build))
    lib.ivl_build.restype = C.c_char_p
    lib.ivl_forward.restype = C.c_double
    lib.ivl_forward.argtypes = [P, P, P, C.c_long, C.c_int, P, P]
    lib.ivl_pm.argtypes = [P, C.c_int, C.c_long, P, P, P, P]
    lib.ivl_qkv.argtypes = [P, C.c_int, C.c_long, P, P, P, C.c_int, C.c_int, C.c_int, P, P, P, C.c_long]
    lib.ivl_attn_group.argtypes = [P, C.c_int, C.c_long, P, P, P, P, P]
    lib.ivl_attn_rows.argtypes = [P, C.c_int, C.c_long, P, P, P, P, C.c_long, P]
    lib.ivl_attn_mix.argtypes = [P, C.c_long, P, P, P]
    lib.ivl_o_row.argtypes = [P, P, P, P, P]
    lib.ivl_lm.argtypes = [P, C.c_long, P, P, P]
    lib.ivl_embed.argtypes = [P, C.c_long, P, P]
    lib.ivl_norm_rows.argtypes = [P, C.c_long, P, P, P]
    lib.ivl_norm.argtypes = [P, P, P]
    lib.ivl_gemm.argtypes = [P, C.c_long, C.c_long, P, C.c_long, P, C.c_long]
    lib.ivl_rsqrt.argtypes = [C.c_int64, C.c_int64, P, P]
    lib.ivl_minshift.argtypes = [C.c_int64, C.c_int64, C.c_int]
    lib.ivl_alt_add.argtypes = [P, C.c_long, C.c_long, C.c_int]
    if hasattr(lib, "ivl_alt_drop"):                     # a library built from an older engine keeps packed copies for good
        lib.ivl_alt_drop.argtypes = [P]
    lib.ivl_threads(2)
    return lib


def read_header(path):
    with open(path, "rb") as fh:
        if fh.read(8) != b"IMODEL1\0":
            raise ValueError("this is not a model file")
        n = int.from_bytes(fh.read(8), "little")
        if n > os.path.getsize(path) - 16:
            raise ValueError("this file ends before its header does")
        return json.loads(fh.read(n)), 16 + n


def tensor_places(hdr, size):
    """(position, type, shape) of every tensor of a model file, by name. engine.c gets bare pointers and the sizes in the header, and reads as much as these
    say: ValueError unless each tensor has the type and shape that follow from them, starts at a multiple of 128 bytes as tools/export_model.py writes it, and
    ends before the next one starts and within the `size` bytes that follow the header."""
    c, b, have = hdr["cfg"], hdr["bits"], hdr["tensors"]
    L, d, f, H, KV, hd, V, N, act, idx = sizes = [c[k] for k in ("L", "d", "f", "H", "KV", "hd", "V", "N")] + [b["act"], b["exp_index"]]
    if any(type(x) is not int or x < 1 for x in sizes) or max(act, idx) > 30 or len(have) != 6 + len(WK) * L:
        raise ValueError("the header has sizes that are no whole numbers above 0, or not as many tensors as its layers need")
    od, kv = H * hd, KV * hd
    shape = {"E": (V, d), "lm": (V, d), "c_lm": (V,), "cos": (N, hd), "sin": (N, hd), "exp_tab": (1 << idx,)}
    layer = {"wq": (od, d), "wk": (kv, d), "wv": (kv, d), "wo": (d, od), "wg": (f, d), "wu": (f, d), "wd": (d, f), "silu": (1 << act,),
             "c_q": (od,), "c_k": (kv,), "c_v": (kv,), "c_o": (d,), "c_g": (f,), "c_u": (f,), "c_d": (d,)}
    shape.update((f"{k}.{l}", n) for l in range(L) for k, n in layer.items())
    out, end = {}, 0
    for name, i in have.items():
        dt = "int32" if name == "E" or name.startswith("c_") else "int16"
        if name not in shape or i["dtype"] != dt or i["shape"] != list(shape[name]) or type(i["offset"]) is not int:
            raise ValueError(f"tensor {name}: not the type and shape that the sizes in the header ask for")
        out[name] = i["offset"], np.dtype(dt), shape[name]
    for name, (at, dt, n) in sorted(out.items(), key=lambda t: t[1][0]):
        if at % 128 or at < end:
            raise ValueError(f"tensor {name}: does not start where a tensor can start, or lies on another one")
        end = at + math.prod(n) * dt.itemsize
    if end > size:
        raise ValueError(f"tensor {name}: ends outside the file")
    return out


def check_numbers(hdr):
    """The numbers of a header that are not the size of a tensor. The engine takes them as they are. Most wrong ones would not stop it: it would compute something
    else than the header describes. ValueError unless each lies between its two limits, which follow from the lines named here."""
    c, b, w, layers = hdr["cfg"], hdr["bits"], hdr["bits"].get("w"), hdr.get("layers")
    if not isinstance(w, dict) or not isinstance(layers, list) or len(layers) != c["L"] or not all(isinstance(x, dict) for x in layers):
        raise ValueError("the header does not give the widths of the weights and the shifts of each layer")
    bits = {"act": (1, 10),                              # commit.c:155 and 171 (cm_v2_leaves) pack values and output rows at 10 bits: a higher bit would be lost
            "resid": (1, 22),                            # engine.c:423 (ivl_norm) multiplies a residual by a mantissa of up to 2^9, in 32 bits
            "qk": (1, 12),                               # commit.c:155 (cm_v2_leaves) packs keys at 12 bits
            "prob": (0, 14),                             # engine.c:483 (att_soft) keeps a probability, which can be 2^prob, in 16 bits
            "exp_index": (1, 30),                        # engine.c:468 (att_soft) computes 1 << exp_index in 32 bits
            "norm_trunc": (10, 10),                      # engine.c:416 (ivl_norm) does not ask the header: always 10
            "rsqrt": (9, 9)}                             # engine.c:66 (ivl_rsqrt) neither: always a mantissa from 2^8 to 2^9
    numbers = [(k, b.get(k), *v) for k, v in bits.items()]
    numbers += [(f"w of {k}", w.get(k), 1, 10) for k in (*WK[:7], "lm")]         # engine.c:210 (ivl_alt_add) packs the weights at 10 bits for `accelerate`
    for l, x in enumerate(layers):                       # engine.c:46 (rs64), in 64 bits: a 32-bit number has room to move left by 32, and 1 << (k - 1) up to k = 63
        numbers += [(f"{k} of layer {l}", x.get(k), -32, 63) for k in ("sh_a1", "sh_a2", "sh_rq", "sh_rk", "sh_idx")]
    numbers += [("had_block", c.get("had_block"), 1, 4096)]                      # engine.c:429 (fwht) adds up as many products of two 10-bit numbers, in 32 bits
    for what, x, lo, hi in numbers:
        if type(x) is not int or not lo <= x <= hi:
            raise ValueError(f"{what}: the engine can work with {lo} to {hi}, the header says {x!r}")
    if c["had_block"] & c["had_block"] - 1 or c["f"] % c["had_block"]:           # engine.c:427, 606, 746: blocks of a power of two, up to the end of a row
        raise ValueError(f"had_block: the engine needs a power of two that divides a row of {c['f']} values, the header says {c['had_block']}")


def alloc(nbytes):
    """Anonymous memory on transparent huge pages (fewer TLB misses on the 2.2 GB of weights)."""
    m = mmap.mmap(-1, max(nbytes, 1), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if hasattr(mmap, "MADV_HUGEPAGE"):
        try:
            m.madvise(mmap.MADV_HUGEPAGE)
        except OSError:
            pass
    return np.frombuffer(m, dtype=np.uint8)


_alts, _forever = threading.RLock(), []                  # the engine's table of packed copies has no lock of its own


def _drop(lib, at):
    with _alts:
        for p in at:
            lib.ivl_alt_drop(C.c_void_p(p))                  # as a pointer: a library object that has not been told the types would cut a number to 32 bits


class IntModel:
    """An exported integer model held in memory, with its C descriptor."""

    def __init__(self, path, lib=None, _share=None):
        self.path, self.lib = path, lib or load_lib()
        self.hdr, base = read_header(path)
        size = os.path.getsize(path) - base if _share is None else _share.nbytes
        places = tensor_places(self.hdr, size)               # before anything else is read, and long before the engine gets a pointer
        check_numbers(self.hdr)
        c = self.hdr["cfg"]
        self.L, self.d, self.f, self.H, self.KV, self.hd, self.V, self.N = (c[k] for k in ("L", "d", "f", "H", "KV", "hd", "V", "N"))
        if self.hd != 64 or self.H < 1 or self.KV < 1 or self.H % self.KV:
            raise ValueError("engine.c computes heads of 64 values, in equal groups that share a key-value head; this model has others")
        self.od, self.gd = self.H * self.hd, self.H // self.KV * self.hd
        if max(self.d, self.od, self.f) > 8192:              # so at most 128 heads, and KV_MAX = 128 in engine.c
            raise ValueError("the row buffers in engine.c hold 8,192 values; this model has wider rows")
        if _share is None:
            self.buf = alloc(size)
            with open(path, "rb") as fh:
                fh.seek(base)
                mv, off = memoryview(self.buf), 0
                while off < size:
                    off += fh.readinto(mv[off:off + (1 << 26)])
        else:
            self.buf = _share
        self.t = {}
        for name, (at, dt, shape) in places.items():
            self.t[name] = self.buf[at:at + math.prod(shape) * dt.itemsize].view(dt).reshape(shape)
        self.lay = (CLayer * self.L)()
        for l in range(self.L):
            for k in WK:
                setattr(self.lay[l], k, ptr(self.t[f"{k}.{l}"]))
            for k in ("sh_a1", "sh_a2", "sh_rq", "sh_rk", "sh_idx"):
                setattr(self.lay[l], k, self.hdr["layers"][l][k])
        b = self.hdr["bits"]
        self.c = CModel(self.L, self.d, self.f, self.H, self.KV, self.hd, self.V, self.N, c["had_block"], b["act"], b["resid"],
                        b["qk"], b["prob"], b["exp_index"], ptr(self.t["E"]), ptr(self.t["lm"]), ptr(self.t["c_lm"]),
                        ptr(self.t["cos"]), ptr(self.t["sin"]), ptr(self.t["exp_tab"]), self.lay)
        self.ref = C.byref(self.c)

    def with_lib(self, lib):
        m = IntModel(self.path, lib, _share=self.buf)
        return m

    def accelerate(self, what=3):
        """Build the packed (1) and int8-digit (2) copies of the weights; returns what the CPU supports."""
        got, at = what, []
        with _alts:
            for k, a in self.t.items():
                if k.split(".")[0] in WK[:7] or k == "lm":
                    at.append(a.ctypes.data)
                    got &= self.lib.ivl_alt_add(ptr(a), a.shape[0], a.shape[1], what)
        if hasattr(self.lib, "ivl_alt_drop"):
            weakref.finalize(self.buf, _drop, self.lib, at).atexit = False    # the engine finds copies by address: they must not outlive the weights
        else:
            _forever.append(self.buf)                                    # an older engine never forgets them: then the weights must stay
        return got

    def variant(self, src):
        """A model whose layer l is layer src[l][1] of model src[l][0]; `src[l][2]` optionally names the tensors to take
        (the rest stays this model's own). Static shifts across layer borders follow the exponents of the parts used."""
        v = IntModel(self.path, self.lib, _share=self.buf)
        v._keep = [s[0] for s in src]
        prev = self.hdr["e_emb"]
        for l, s in enumerate(src):
            o, k, names = s[0], s[1], (s[2] if len(s) > 2 else None)
            lay = o.lay[k]
            for nm in WK if names is None else names:
                setattr(v.lay[l], nm, getattr(lay, nm))
                v.t[f"{nm}.{l}"] = o.t[f"{nm}.{k}"]
            e = o.hdr["layers"][k]["E"]
            if names is None:
                for nm in ("sh_a2", "sh_rq", "sh_rk", "sh_idx"):
                    setattr(v.lay[l], nm, getattr(lay, nm))
                v.lay[l].sh_a1 = e["add1"] - prev
                v.hdr["layers"][l].update({nm: getattr(v.lay[l], nm) for nm in ("sh_a1", "sh_a2", "sh_rq", "sh_rk", "sh_idx")})
            prev = e["add2"]
        return v

    # ---- single-unit helpers used by the verifier (n rows at a time)
    def embed(self, tok):
        tok = token_numbers(tok, self.V)
        x = np.empty((len(tok), self.d), np.int32)
        self.lib.ivl_embed(self.ref, len(tok), ptr(tok), ptr(x))     # checks them again; a library built from an older engine returns nothing
        return x

    def norm(self, x):
        h, e = np.empty(x.shape, np.int16), np.empty(len(x), np.int32)
        self.lib.ivl_norm_rows(self.ref, len(x), ptr(x), ptr(h), ptr(e))
        return h, e

    def kv(self, l, h, eh, tpos, g0=0, g1=None):
        g1 = self.KV if g1 is None else g1
        n = len(h)
        tpos = np.ascontiguousarray(tpos, np.int32)
        k, v = np.empty((self.KV, n, self.hd), np.int16), np.empty((self.KV, n, self.hd), np.int16)
        self.lib.ivl_qkv(self.ref, l, n, ptr(h), ptr(eh), ptr(tpos), 2, g0, g1, None, ptr(k), ptr(v), n * self.hd)
        return k[g0:g1], v[g0:g1]

    def q(self, l, h, eh, tpos, g0=0, g1=None):
        g1 = self.KV if g1 is None else g1
        tpos = np.ascontiguousarray(tpos, np.int32)
        rq = np.empty((len(h), (g1 - g0) * self.gd), np.int16)
        self.lib.ivl_qkv(self.ref, l, len(h), ptr(h), ptr(eh), ptr(tpos), 1, g0, g1, ptr(rq), None, None, 0)
        return rq

    def attn(self, l, t, rq, K, V):
        """Unshifted mix of one head group for the query token t; K, V: contiguous [t+1, hd]."""
        av = np.empty(self.gd, np.int32)
        self.lib.ivl_attn_group(self.ref, l, t, ptr(rq), ptr(K), ptr(V), ptr(av), None)
        return av

    def attn_rows(self, l, tpos, rq, K, V):
        """Unshifted mixes [n, od] of the query tokens tpos over the committed rows K, V [KV, T, hd]."""
        tpos = np.ascontiguousarray(tpos, np.int32)
        av = np.empty((len(tpos), self.od), np.int32)
        self.lib.ivl_attn_rows(self.ref, l, len(tpos), ptr(tpos), ptr(rq), ptr(K), ptr(V), K.shape[1], ptr(av))
        return av

    def attn_p(self, l, t, rq, K):
        """Probabilities [heads of the group, t+1] only."""
        p = np.empty((self.H // self.KV, t + 1), np.int16)
        self.lib.ivl_attn_group(self.ref, l, t, ptr(rq), ptr(K), None, None, ptr(p))
        return p

    def attn_mix(self, t, p, V):
        av = np.empty(self.gd, np.int32)
        self.lib.ivl_attn_mix(self.ref, t, ptr(p), ptr(V), ptr(av))
        return av

    def pm(self, l, x, o, so):
        so = np.ascontiguousarray(so, np.int32)
        out = np.empty_like(x)
        self.lib.ivl_pm(self.ref, l, len(x), ptr(x), ptr(o), ptr(so), ptr(out))
        return out

    def lm_argmax(self, hf, logits=False):
        a = np.empty(len(hf), np.int32)
        lg = np.empty((len(hf), self.V), np.int64) if logits else None
        self.lib.ivl_lm(self.ref, len(hf), ptr(hf), ptr(a), ptr(lg))
        return (a, lg) if logits else a


class Trace:
    """Buffers of one request: K/V cache plus every tensor a commitment scheme may need."""

    def __init__(self, m, Tmax, x=True, ext=True, logits=False):
        self.m, self.Tmax = m, Tmax
        L, KV, hd, d, od = m.L, m.KV, m.hd, m.d, m.od
        z = lambda s, dt: alloc(int(np.prod(s)) * np.dtype(dt).itemsize).view(dt).reshape(s)  # noqa: E731
        self.K, self.V = z((L, KV, Tmax, hd), np.int16), z((L, KV, Tmax, hd), np.int16)
        self.O, self.SO = z((L, Tmax, od), np.int16), z((L, Tmax), np.int32)
        self.GS = z((L, Tmax), np.int32)
        self.EXT = z((L, Tmax, KV, 2), np.int32) if ext else None
        self.X = z((L, Tmax, d), np.int32) if x else None
        self.HF, self.ARG = z((Tmax, d), np.int16), z((Tmax,), np.int32)
        self.LOGITS = np.empty((Tmax, m.V), np.int64) if logits else None
        self.c = CState(Tmax, 0, *(ptr(getattr(self, k)) for k in ("K", "V", "O", "SO", "GS", "EXT", "X", "HF", "ARG", "LOGITS")))

    @property
    def pos(self):
        return self.c.pos

    def forward(self, tokens, flags=0, hook=None, ctx=None, model=None):
        m = model or self.m
        tok = token_numbers(tokens, m.V)
        if self.pos + len(tok) > min(self.Tmax, m.N):
            raise ValueError("sequence too long")
        r = m.lib.ivl_forward(m.ref, C.byref(self.c), ptr(tok), len(tok), flags, hook, ctx)
        if r < 0:                                            # its own check of the same
            raise ValueError("the engine refuses these tokens")
        return r


def greedy(m, prompt, n_new, tr=None, **kw):
    """Prefill, then one-token decode steps. Returns (generated tokens, trace). ValueError, before anything is computed, if the prompt holds a token that the
    model does not have, or is empty, or does not fit together with the answer (whose last token is not read again)."""
    prompt = token_numbers(prompt, m.V)
    rows = len(prompt) + max(n_new, 1) - 1
    if rows > m.N or tr and tr.pos + rows > min(tr.Tmax, m.N):
        raise ValueError("sequence too long")
    tr = tr or Trace(m, len(prompt) + n_new, **kw)
    tr.forward(prompt)
    out = [int(tr.ARG[tr.pos - 1])]
    while len(out) < n_new:
        tr.forward([out[-1]])
        out.append(int(tr.ARG[tr.pos - 1]))
    return np.array(out, np.int32), tr
