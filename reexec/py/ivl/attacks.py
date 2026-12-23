"""Cheating providers, and the labelling of every unit of a trace by the verifier's own unit checks."""
from math import comb

import numpy as np

from .engine import F_LM_ALL, Trace, greedy

QKV = ("wq", "wk", "wv", "c_q", "c_k", "c_v")


def full_trace(m, tokens, n):
    tr = Trace(m, n)
    tr.forward(tokens[:n], F_LM_ALL)
    return tr


# ---- traces of cheating providers: (tokens, trace) as committed and served
def run_model(mx, m, prompt, gen):
    """Serve another model mx honestly (A1, A2, A3, A3q)."""
    out, tr = greedy(mx, prompt, gen, x=True, ext=True)
    return np.concatenate([prompt, out]).astype(np.int32), tr


def runner_up(m, hf):
    _, lg = m.lm_argmax(hf[None], logits=True)
    a = np.argsort(-lg[0], kind="stable")
    return int(a[1]) if a[0] == lg[0].argmax() else int(a[0]), lg[0]


def continue_from(m, tokens, total):
    """Greedy continuation of a token prefix to `total` tokens; returns tokens and the full trace of all rows."""
    tr = Trace(m, total - 1)
    tr.forward(tokens)
    tk = list(tokens)
    while len(tk) < total:
        tk.append(int(tr.ARG[tr.pos - 1]))
        if len(tk) < total:
            tr.forward([tk[-1]])
    return np.array(tk, np.int32), tr


def single_token(m, prompt, gen, at):
    """A4: generated token number `at` replaced by the runner-up, everything after it honest."""
    out, tr = greedy(m, prompt, gen)
    tk = np.concatenate([prompt, out]).astype(np.int32)
    t = len(prompt) - 1 + at
    tk[t + 1], _ = runner_up(m, tr.HF[t])
    return continue_from(m, tk[:t + 2], len(tk)) + (t,)


def flip_row(m, scheme, prompt, gen, at):
    """A4b: change the last committed token-local row of one token so that the next token flips; rest honest.
    v1: residual row after the last layer. v2: final normalised row."""
    out, tr = greedy(m, prompt, gen)
    tk = np.concatenate([prompt, out]).astype(np.int32)
    t = len(prompt) - 1 + at
    v2, _ = runner_up(m, tr.HF[t])
    v1 = int(tk[t + 1])
    c = m.t["c_lm"].astype(np.int64)
    diff = (m.t["lm"][v2].astype(np.int64) << c[v2]) - (m.t["lm"][v1].astype(np.int64) << c[v1])
    u = diff / np.abs(diff).max()
    for a in np.geomspace(0.5, 4096, 60):
        if scheme == "v2":
            hf = np.clip(np.rint(tr.HF[t] + a * u), -512, 511).astype(np.int16)
        else:
            x = np.clip(np.rint(tr.X[m.L - 1, t] + a * u * np.abs(tr.X[m.L - 1, t]).max() / 64), -(1 << 19), (1 << 19) - 1).astype(np.int32)
            hf = m.norm(x[None])[0][0]
        new = int(m.lm_argmax(hf[None])[0])
        if new != v1:
            break
    tk[t + 1] = new
    tk, tr2 = continue_from(m, tk[:t + 2], len(tk))
    if scheme == "v2":
        tr2.HF[t] = hf
    else:
        tr2.X[m.L - 1, t] = x
    return tk, tr2, t


def flip_attention(m, prompt, gen, at, g=0):
    """A4c: change the attention output of one group at the last layer so that the next token flips; rest honest."""
    out, tr = greedy(m, prompt, gen)
    tk = np.concatenate([prompt, out]).astype(np.int32)
    t, l = len(prompt) - 1 + at, m.L - 1
    v2, _ = runner_up(m, tr.HF[t])
    v1 = int(tk[t + 1])
    c = m.t["c_lm"].astype(np.int64)
    diff = (m.t["lm"][v2].astype(np.float64) * 2.0 ** c[v2]) - (m.t["lm"][v1].astype(np.float64) * 2.0 ** c[v1])
    scale = 2.0 ** (-m.t[f"c_o.{l}"].astype(np.float64))
    grad = (diff * scale) @ m.t[f"wo.{l}"][:, g * m.gd:(g + 1) * m.gd].astype(np.float64)
    grad /= np.abs(grad).max()
    xin = (tr.X[l - 1, t] if l else m.embed([tk[t]])[0])[None].copy()
    new = v1
    for a in np.geomspace(2, 3e5, 80):
        o = tr.O[l, t].copy()
        o[g * m.gd:(g + 1) * m.gd] = np.clip(np.rint(o[g * m.gd:(g + 1) * m.gd] + a * grad), -512, 511)
        x = m.pm(l, xin, o[None], [tr.SO[l, t]])
        hf = m.norm(x)[0][0]
        new = int(m.lm_argmax(hf[None])[0])
        if new != v1:
            break
    if new == v1:
        return None
    tk[t + 1] = new
    tk, tr2 = continue_from(m, tk[:t + 2], len(tk))
    tr2.O[l, t], tr2.X[l, t], tr2.HF[t] = o, x[0], hf
    return tk, tr2, t


# ---- labels: ok[...] is what the verifier's unit check would say about every unit
def _shift_ok(ext, so, gs, g):
    """Rule of scheme v2 for one group: so fits, and gs is the lowest group that needs it."""
    need = ext
    return (need <= so) & ((g != gs) | (so == 0) | (need == so)) & ((g >= gs) | (need < so)) & ((so > 0) | (gs == 0))


def minshift_arr(mx, mn, bits=10):
    hi = (1 << (bits - 1)) - 1
    s = np.zeros(mx.shape, np.int64)
    for _ in range(40):
        half = np.where(s > 0, np.int64(1) << np.maximum(s - 1, 0), 0)
        bad = ((mx + half) >> s > hi) | ((mn + half) >> s < -hi - 1)
        if not bad.any():
            return s
        s += bad
    return s


def label(m, scheme, tr, tokens, n):
    """v1: {'PM': [n, L], 'A': [n, L, KV], 'O': [n]}; v2: {'C': [n], 'A': [n, L, KV], 'O': [n]} (True = consistent)."""
    L, KV, gd = m.L, m.KV, m.gd
    tpos = np.arange(n, dtype=np.int32)
    x = m.embed(tokens[:n])
    pm, A = np.ones((n, L), bool), np.ones((n, L, KV), bool)
    for l in range(L):
        h, eh = m.norm(x)
        K, V = m.kv(l, h, eh, tpos)
        kv = (K == tr.K[l, :, :n]).all(-1) & (V == tr.V[l, :, :n]).all(-1)        # [KV, n]
        av = m.attn_rows(l, tpos, m.q(l, h, eh, tpos), tr.K[l], tr.V[l]).reshape(n, KV, gd)
        so, o = tr.SO[l, :n].astype(np.int64), tr.O[l, :n].reshape(n, KV, gd)
        half = np.where(so > 0, np.int64(1) << np.maximum(so - 1, 0), 0)
        same = (((av + half[:, None, None]) >> so[:, None, None]) == o).all(-1)
        mx, mn = av.max(-1).astype(np.int64), av.min(-1).astype(np.int64)
        if scheme == "v1":
            e = tr.EXT[l, :n].astype(np.int64)
            srow = minshift_arr(e[:, :, 0].max(1), e[:, :, 1].min(1)) == so
            A[:, l] = same & (e[:, :, 0] == mx) & (e[:, :, 1] == mn) & srow[:, None] & kv.T
        else:
            A[:, l] = same & kv.T & _shift_ok(minshift_arr(mx, mn), so[:, None], tr.GS[l, :n][:, None], np.arange(KV)[None])
        xo = m.pm(l, x, np.ascontiguousarray(tr.O[l, :n]), tr.SO[l, :n])
        if scheme == "v1":
            pm[:, l] = kv.all(0) & (xo == tr.X[l, :n]).all(1)
            x = np.ascontiguousarray(tr.X[l, :n])                                 # the next unit starts from the committed row
        else:
            x = xo
    hf = m.norm(x)[0]
    out = {"A": A}
    if scheme == "v1":
        out["PM"] = pm
        out["O"] = m.lm_argmax(hf) == tokens[1:n + 1]
    else:
        out["C"] = (hf == tr.HF[:n]).all(1)
        out["O"] = m.lm_argmax(np.ascontiguousarray(tr.HF[:n])) == tokens[1:n + 1]
    return out


def _miss(N, b, k):
    return comb(N - b, k) / comb(N, k) if N - b >= k else 0.0


def exact_ps(lab, plan, P, n):
    """Exact detection probability of the sampled checks, from the labels."""
    bad = {k: ~v for k, v in lab.items()}
    o = bad["O"][P - 1:n]
    if plan in ("D", "S"):
        nA = bad["A"].size
        if plan == "D":
            miss = _miss(bad["PM"].size, int(bad["PM"].sum()), 4) * _miss(nA, int(bad["A"].sum()), 2) * _miss(len(o), int(o.sum()), 4)
        else:
            miss = float(np.prod(1 - bad["PM"].mean(0))) * _miss(nA, int(bad["A"].sum()), 4) * (0.0 if o.any() else 1.0)
        return 1 - miss
    k = 2 if plan == "D2" else 4
    ba = bad["A"].reshape(n, -1).sum(1)
    miss = np.mean([0.0 if bad["C"][t] else _miss(bad["A"][t].size, int(ba[t]), k) for t in range(n)])
    return 1 - miss * (_miss(len(o), int(o.sum()), 4) if plan == "D2" else (0.0 if o.any() else 1.0))


def caught(lab, units):
    """Does this set of sampled units contain an inconsistent one?"""
    for u in units:
        if u[0] == "PM" and not lab["PM"][u[1], u[2]]:
            return True
        if u[0] == "A" and not lab["A"][u[1], u[2], u[3]]:
            return True
        if u[0] == "O" and not lab["O"][u[1]]:
            return True
        if u[0] == "C" and (not lab["C"][u[1]] or any(not lab["A"][u[1], l, g] for l, g in u[2])):
            return True
    return False
