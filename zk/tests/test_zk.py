"""What a proof reveals. The argument is in PROTOCOL.md section 6; here: every counted budget, the rank that hides the row sumcheck, uniform values."""
import numpy as np
import pytest

import spotzk as sz
from spotzk import protocol as pt

P = 2**31 - 2**24 + 1


# ---------------------------------------------------------------- extension field F_p[X]/(X^4 - 3), plain integers
def mul(a, b):
    r = [0] * 7
    for i in range(4):
        for j in range(4):
            r[i + j] += a[i] * b[j]
    return tuple((r[k] + 3 * (r[k + 4] if k < 3 else 0)) % P for k in range(4))


def add(a, b):
    return tuple((x + y) % P for x, y in zip(a, b))


def sub(a, b):
    return tuple((x - y) % P for x, y in zip(a, b))


ZERO, ONE = (0, 0, 0, 0), (1, 0, 0, 0)


def rank(rows):
    """Rank over the base field of the 4x4 blocks that multiplication by each entry gives, divided by 4: the rank over the extension."""
    basis = [tuple(int(i == j) for i in range(4)) for j in range(4)]
    A = np.array([[c for e in row for c in mul(e, b)] for row in rows for b in basis], dtype=object)
    r = 0
    for c in range(A.shape[1]):
        p = next((i for i in range(r, A.shape[0]) if A[i, c] % P), None)
        if p is None:
            continue
        A[[r, p]] = A[[p, r]]
        A[r] = A[r] * pow(int(A[r, c]), -1, P) % P
        for i in range(r + 1, A.shape[0]):
            if A[i, c]:
                A[i] = (A[i] - A[i, c] * A[r]) % P
        r += 1
        if r == A.shape[0]:
            break
    assert r % 4 == 0
    return r // 4


@pytest.mark.parametrize("dims,B", [((6, 2, 256, 704, 4, 2, 1000), 1), ((9, 22, 2048, 5632, 32, 4, 32000), 1), ((9, 22, 2048, 5632, 32, 4, 32000), 8)], ids=["tiny", "real", "real, 8 columns"])
def test_row_sumcheck_is_hidden(dims, B):
    """The random cells of the rows enter the sum and all 2 K messages through 2 K + 1 independent linear forms, so these are jointly uniform."""
    pre = "tiny" if dims[0] == 6 else "real"
    par = dict(sz.PRESETS[pre], T=128)
    s = sz.shape_only(dims, par, B)
    K, nA, n2, rcol = s["fold_rounds"], s["rows_witness"], s["rows_weights"] + 1, s["column_cells"] // s["row_cells"]
    JS = int(np.ceil(np.log2(B + 2)))
    idx = [((i - min(i // rcol, B) * rcol) << JS) + min(i // rcol, B) for i in range(nA)] + [(i << JS) + B + 1 for i in range(n2)]
    assert len(set(idx)) == len(idx) and max(idx) < 1 << K
    rng = np.random.default_rng(7)
    ch = lambda: tuple(int(x) for x in rng.integers(0, P, 4))
    ze, rho = ch(), [ch() for _ in range(K)]
    gens = [ze]
    for _ in range(3):
        gens.append(mul(gens[-1], ze))
    rows = [[] for _ in range(2 * K + 1)]
    for m in range(4):
        L, a = {}, ONE
        for i in idx:
            a = mul(a, gens[m])
            L[i] = a
        tab = [L.get(x, ZERO) for x in range(1 << K)]
        rows[0] += [L[i] for i in idx]
        top = [ONE]
        for r in range(K):
            h = 1 << (K - r - 1)
            c0, c2 = [], []
            for i in idx:
                t, x = i >> (K - r), i & (2 * h - 1)
                d = sub(tab[(x % h) + h], tab[x % h])
                c0.append(mul(top[t], tab[x]) if x < h else ZERO)
                c2.append(mul(top[t], d if x >= h else sub(ZERO, d)))
            rows[1 + 2 * r] += c0
            rows[2 + 2 * r] += c2
            tab = [add(tab[x], mul(rho[r], sub(tab[x + h], tab[x]))) for x in range(h)]
            top = [v for e in top for v in (sub(e, mul(e, rho[r])), mul(e, rho[r]))]
    assert rank(rows) == 2 * K + 1


@pytest.mark.parametrize("name", list(sz.PRESETS))
def test_random_cells_suffice(name):
    """Opened positions never outnumber the random cells that hide them."""
    p = sz.PRESETS[name]
    u = {"tiny": 64, "mid": 256, "real": 512}[name.split("-")[0]]
    assert p["padU"] * u >= p["qs"] + 16                                  # witness and folded weights: queries, and 16 cells that mask the row sumcheck
    assert p["padD"] * u >= p["mD"] * p["qD"]                             # request rows: all proofs that may be made about them
    assert p["padw"] // p["qw"] >= 200                                    # proofs per weight commitment


def test_every_message_has_its_own_mask(tiny, served):
    """(i) of C4: the script draws a fresh pad for every message, none is used twice, none is left over."""
    s = sz.shape(tiny.pr.h)
    served.rq.used = 0
    proof, _ = tiny.pr.prove([served.rq], [served.column(101)])
    log = sz.sent(tiny.pr)
    used = log["masked"]
    left = sorted(set(range(s["pads"])) - set(used))
    assert len(set(used)) == len(used) and len(left) == 6 and left[-1] - left[0] == 5       # the six pads of the three dummy products are never sent


def test_values_are_uniform(tiny, served):
    """(ii) of C4: 600 proofs of one statement; chi-square with 16 bins for every value at a fixed place, level 0.001 after Bonferroni."""
    from scipy.stats import chi2
    N, col = 600, [served.column(101)]
    A = None
    for i in range(N):
        served.rq.used = 0
        served.rq.seed = np.frombuffer(np.random.default_rng(10_000 + i).bytes(32), np.uint8).copy()      # a fresh commitment each time, as for a fresh request
        proof, roots = tiny.pr.prove([served.rq], col)
        v = sz.revealed(tiny.ver, roots, [served.n], col, proof, [0])
        if A is None:
            A = {k: np.zeros((N, len(x)), np.uint32) for k, x in v.items()}
        for k, x in v.items():
            A[k][i] = x
    tests = sum(a.shape[1] for a in A.values())
    lim = chi2.isf(0.001 / tests, 15)
    worst = {}
    for k, a in A.items():
        b = (a.astype(np.float64) * 16 / P).astype(np.int64)
        c = np.stack([(b == j).sum(0) for j in range(16)])
        x = ((c - N / 16) ** 2 / (N / 16)).sum(0)
        worst[k] = float(x.max())
        if k != "weight columns":                                         # one commitment serves all proofs: the same position gives the same value
            assert len(np.unique(a[:, 0])) >= N - 1
    print("values tested", tests, "limit %.1f" % lim, {k: round(v, 1) for k, v in worst.items()})
    assert max(worst.values()) < lim, worst
