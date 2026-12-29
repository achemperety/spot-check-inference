"""Python side of the CUDA port: loads a model onto one GPU (or into the emulator) and runs batches of requests.

Token numbers come from outside. `Request`, `serve`, `Gpu.job` and `Gpu.forward` raise ValueError unless each is a whole number from 0 to V - 1. In
particular -1 never gets through: to the kernels it means "the last greedy token of this slot", which may be the last one of another client's answer."""
import ctypes as C
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
from ivl.engine import token_numbers  # noqa: E402

KINDS = [("wq", "wk", "wv"), ("wo",), ("wg", "wu"), ("wd",)]
CK = {"wq": "c_q", "wk": "c_k", "wv": "c_v", "wo": "c_o", "wg": "c_g", "wu": "c_u", "wd": "c_d", "lm": "c_lm"}


def ptr(a):
    return None if a is None else a.ctypes.data_as(C.c_void_p)


def load(path):
    lib = C.CDLL(path)
    P, I = C.c_void_p, C.c_int
    for name, res, args in [
        ("ivg_build", C.c_char_p, []), ("ivg_devices", I, []), ("ivg_open", P, [I, P, I, I, I, I, I]), ("ivg_close", None, [P]), ("ivg_bytes", C.c_size_t, [P]),
        ("ivg_launches", C.c_long, [P]), ("ivg_table", I, [P, C.c_char_p, I, P, C.c_size_t]), ("ivg_shifts", I, [P, I, P]),
        ("ivg_matrix", None, [P, I, I, I, P, P, P, I]), ("ivg_variant", None, [P, I, I, P]), ("ivg_interval", I, [P, I, I, P]), ("ivg_tune", None, [P, I, I, I, P]), ("ivg_capture", None, [P, I]),
        ("ivg_profile", None, [P, I]), ("ivg_profile_read", I, [P, C.c_char_p, I]), ("ivg_forward", I, [P, I, P, P, P, I, P]), ("ivg_tokens", None, [P, I, P]),
        ("ivg_sync", None, [P]), ("ivg_roots", I, [P, I, P, I, P]), ("ivg_job", C.c_double, [P, I, I, I, P, P, P, P]),
        ("ivg_test_gemm", I, [P, I, I, I, P, P, I, I, P, P]), ("ivg_test_rows", I, [P, I, I, I, I, P, P, P]), ("ivg_test_attn", I, [P, I, I, P, I, I] + [P] * 6),
        ("ivg_test_capture", I, [P, I, I, P, P]), ("ivg_test_load", I, [P, I, I, P, P, P, P]), ("ivg_h_minshift", I, [I, I, I]), ("ivg_h_rsqrt", None, [C.c_uint32, I, P, P]), ("ivg_h_rs", I, [I, I, I, I]), ("ivg_h_div", I, [C.c_uint32, C.c_uint32]),
    ]:
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


def settings():
    """The kernels in use (gpu/settings.json), chosen by gpu/tune.py. All tests and measurements start from them.
    A matrix kernel is [arithmetic, mt, nt, wm, wn, ws, pf], see k_mm in ivg.cu; arithmetic 0 = int8, 1 = FP16, both exact, 2 = plain
    FP16 products that round, only for comparing speeds."""
    return json.load(open(os.path.join(HERE, "settings.json")))


class Gpu:
    """m: object with cfg fields, `t` (tensors by name), `hdr` (as ivl.engine.IntModel has them).
    formats: 1 = weights packed for arithmetic 0, 2 = for arithmetic 1, 4 = for arithmetic 2, or a sum of these"""

    def __init__(self, m, lib, dev=0, B=32, Tmax=512, maxrows=8192, maxlm=4096, formats=None):
        self.m, self.lib, self.B, self.Tmax, self.maxrows, self.maxlm, self.dev = m, lib, B, Tmax, maxrows, maxlm, dev
        self.set = settings()
        formats = formats or self.set["formats"]
        b = m.hdr["bits"]
        dims = np.array([m.L, m.d, m.f, m.H, m.KV, m.hd, m.V, m.N, m.hdr["cfg"]["had_block"], b["act"], b["resid"], b["qk"], b["prob"], b["exp_index"]], np.int32)
        self.c = lib.ivg_open(dev, ptr(dims), B, Tmax, maxrows, maxlm, formats)
        if not self.c:
            raise ValueError("model shape not supported")
        for k in ("E", "cos", "sin", "exp_tab"):
            self._table(k, 0, m.t[k])
        for l in range(m.L):
            self._table("silu", l, m.t[f"silu.{l}"])
            lay = m.hdr["layers"][l]
            if lib.ivg_shifts(self.c, l, ptr(np.array([lay[k] for k in ("sh_a1", "sh_a2", "sh_rq", "sh_rk", "sh_idx")], np.int32))):
                raise ValueError("shifts of the residual path outside the range the kernels are made for")
            for kind, names in enumerate(KINDS):
                self._matrix(kind, l, [m.t[f"{n}.{l}"] for n in names], [m.t[f"{CK[n]}.{l}"] for n in names])
        self._matrix(4, 0, [m.t["lm"]], [m.t["c_lm"]])
        self.tune()

    def _table(self, name, l, a):
        a = np.ascontiguousarray(a)
        if self.lib.ivg_table(self.c, name.encode(), l, ptr(a), a.nbytes):
            raise ValueError(f"the kernels cannot work with this model's table {name}")

    def _matrix(self, kind, l, ws, cs):
        ws, cs = [np.ascontiguousarray(w, np.int16) for w in ws], [np.ascontiguousarray(c, np.int32) for c in cs]
        wp, cp = (C.c_void_p * len(ws))(*[w.ctypes.data for w in ws]), (C.c_void_p * len(cs))(*[c.ctypes.data for c in cs])
        self.lib.ivg_matrix(self.c, kind, l, len(ws), wp, cp, ptr(np.array([len(w) for w in ws], np.int32)), ws[0].shape[1])

    def close(self):
        self.lib.ivg_close(self.c)
        self.c = None

    def forward(self, slot, pos, tok, lm=None, last=()):
        """lm: None = greedy token after every row; else indices of rows. last: indices of rows that take the last greedy token of their slot in place of
        tok; ivg_forward refuses them unless the same request has computed that token. Returns the greedy tokens."""
        s, p, t = np.ascontiguousarray(slot, np.int32), np.ascontiguousarray(pos, np.int32), token_numbers(tok, self.m.V).copy()
        if not len(s) == len(p) == len(t):
            raise ValueError("each row has one slot, one position and one token")
        t[np.asarray(last, np.int64)] = -1
        q = None if lm is None else np.ascontiguousarray(lm, np.int32)
        r = self.lib.ivg_forward(self.c, len(s), ptr(s), ptr(p), ptr(t), -1 if q is None else len(q), ptr(q))
        if r:
            raise ValueError(f"ivg_forward: {r}")
        out = np.empty(len(s) if q is None else len(q), np.int32)
        self.lib.ivg_tokens(self.c, len(out), ptr(out))
        return out

    def roots(self, slots, n):
        s, out = np.ascontiguousarray(slots, np.int32), np.empty((len(slots), 32), np.uint8)
        if self.lib.ivg_roots(self.c, len(s), ptr(s), n, ptr(out)):
            raise ValueError("ivg_roots")
        return [bytes(r).hex() for r in out]

    def job(self, prompts, G, roots=False):
        """B equal-length prompts, G greedy tokens each. Returns (tokens, roots or None, seconds, seconds to the first token)."""
        p = np.stack([token_numbers(q, self.m.V) for q in prompts])
        gen, r, t = np.empty((len(p), G), np.int32), np.empty((len(p), 32), np.uint8) if roots else None, C.c_double()
        s = self.lib.ivg_job(self.c, len(p), p.shape[1], G, ptr(p), ptr(gen), ptr(r), C.byref(t))
        if s < 0:
            raise ValueError("ivg_job")
        return gen, None if r is None else [bytes(x).hex() for x in r], s, t.value

    def tune(self, **change):
        """settings() with some entries replaced. small, large: the kernel for up to / above `smallmax` rows, or {matrix kind: kernel}
        with "*" for the rest; chunk: KB of operands per chunk of rows; attn: warps per head group in decode steps; pre: {matrix kind: KB
        read ahead by the row kernel in front of it in decode steps}"""
        s, kinds = self.set | change, ("qkv", "o", "gu", "d", "lm")
        for w, v in ((0, s["small"]), (1, s["large"])):
            for k, x in sorted((v if isinstance(v, dict) else {"*": v}).items(), key=lambda t: t[0] != "*"):
                self.lib.ivg_variant(self.c, w, -1 if k == "*" else kinds.index(k), ptr(np.array(x, np.int32)))
        self.lib.ivg_tune(self.c, s["smallmax"], s["chunk"], s["attn"], ptr(np.array([s["pre"].get(k, 0) for k in kinds], np.int32)))

    def capture(self, on):
        self.lib.ivg_capture(self.c, int(on))

    def profile(self, on):
        self.lib.ivg_profile(self.c, int(on))

    def profile_read(self):
        b = C.create_string_buffer(1 << 16)
        self.lib.ivg_profile_read(self.c, b, len(b))
        return {k: (float(s), int(n)) for k, s, n in (x.split() for x in b.value.decode().splitlines())}


class Request:
    """tokens: prompt; gen: number of greedy tokens (0 = one teacher-forced pass whose argmaxes are all kept). Whether the model has the tokens is
    for `serve` to say."""

    def __init__(self, name, tokens, gen):
        self.name, self.tokens, self.gen = name, token_numbers(tokens), gen
        self.out, self.root, self.slot, self.pos = [], None, None, 0

    @property
    def rows(self):
        return len(self.tokens) + max(self.gen, 1) - 1


def serve(g, reqs, batch, slots=None):
    """Continuous batching: at most `batch` requests at a time, a waiting one enters as soon as a slot is free, so prompts and
    single decode rows of different requests share a step. A prompt that does not fit into the step is split. ValueError, before anything is
    computed, if one of the requests has a token that the model does not have."""
    reqs = list(reqs)
    for r in reqs:
        r.tokens = token_numbers(r.tokens, g.m.V)
    free, wait, run, steps = list(range(batch))[::-1] if slots is None else list(slots)[::-1], reqs[::-1], [], 0
    while wait or run:
        while wait and free:
            r = wait.pop()
            r.slot, r.pos, r.out = free.pop(), 0, []
            run.append(r)
        sl, ps, tk, lm, last, back, nlm = [], [], [], [], [], [], 0
        for r in run:
            room = g.maxrows - len(sl)
            if r.pos < len(r.tokens):
                k = min(len(r.tokens) - r.pos, room, 10**9 if r.gen else g.maxlm - nlm)
                if k <= 0:
                    continue
                want = range(k) if r.gen == 0 else [k - 1] if r.pos + k == len(r.tokens) else []
                if nlm + len(want) > g.maxlm:
                    continue
                for j in want:
                    lm.append(len(sl) + j); back.append(r)
                nlm += len(want)
                tk += r.tokens[r.pos:r.pos + k].tolist()
            else:
                k = 1
                if room < 1 or nlm >= g.maxlm:
                    continue
                lm.append(len(sl)); last.append(len(sl)); back.append(r); nlm += 1
                tk.append(0)
            sl += [r.slot] * k
            ps += range(r.pos, r.pos + k)
            r.pos += k
        for r, a in zip(back, g.forward(sl, ps, tk, lm, last)):
            r.out.append(int(a))
        steps += 1
        done = [r for r in run if r.pos == r.rows]
        for n in sorted({r.rows for r in done}):
            same = [r for r in done if r.rows == n]
            for r, h in zip(same, g.roots([r.slot for r in same], n)):
                r.root = h
        for r in done:
            run.remove(r)
            free.append(r.slot)
    return steps
