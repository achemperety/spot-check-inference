"""Single checks: Eb1, Eb2, Eb3, Eb6 and opening sizes Ec1 to Ec4, Ec6."""
from common import *
from ivl.wire import Reader


def fit(x, y):
    a, b = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1] ** 2
    return {"slope": a, "intercept": b, "r2": r}


def main():
    m, tok = load_real()
    out, rng = {}, np.random.default_rng(20261221)
    for nm, (cls, plans, mask) in SCH.items():
        m.lib.ivl_alt_use(mask)
        s, L = cls(m), m.L
        R = {}
        tr = {}
        for T in (128, 512):
            p = prompt_for(tok, T, 1)
            gen, t = greedy(m, p, GEN, x=nm == "v1", ext=nm == "v1")
            tk = np.concatenate([p, gen]).astype(np.int32); n = T - 1
            tr[T] = (t, tk, n, s.commit(t, n))
        def one(T, units, k=5):
            t, tk, n, tree = tr[T]
            op = s.open(tree, t, n, units, tk)
            assert s.verify(tree.root, n, units, tk, op)
            return timed(lambda: s.verify(tree.root, n, units, tk, op), k), len(op)
        t, tk, n, tree = tr[512]
        ts = np.unique(np.concatenate([[510], rng.integers(0, 511, 39)]))
        if nm == "v1":
            pm = [one(128, [("PM", int(rng.integers(127)), int(rng.integers(1, L)))]) for _ in range(24)]
            R["Eb1_ms"], R["Ec1_bytes"] = 1e3 * med([x[0] for x in pm]), med([x[1] for x in pm])
            a = [one(512, [("A", int(q), int(rng.integers(1, L)), int(rng.integers(4)))], 3) for q in ts]
            last = [one(512, [("A", 510, int(rng.integers(1, L)), int(rng.integers(4)))], 5) for _ in range(16)]
            ks, ys = (1, 2, 4, 8, 16, 22), []
            for k in ks:
                ys.append(1e3 * one(128, [("PM", int(rng.integers(127)), l) for l in range(k)], 9)[0])
        else:
            col = [one(128, [("C", int(q), ())]) for q in rng.integers(0, 127, 16)]
            R["Eb1_ms"], R["Ec1_bytes"] = 1e3 * med([x[0] for x in col]), med([x[1] for x in col])
            R["Eb1_ms_per_cell"], R["Ec1_bytes_per_cell"] = R["Eb1_ms"] / L, R["Ec1_bytes"] / L
            def pair(q, k):
                l, g = int(rng.integers(0, L)), int(rng.integers(4))
                u0, u1 = ("C", int(q), ()), ("C", int(q), ((l, g),))
                op = s.open(tree, t, n, [u1], tk)
                size = len(op) - len(s.open(tree, t, n, [u0], tk))
                x = m.embed([tk[q]])
                for j in range(l):
                    x = m.pm(j, x, np.ascontiguousarray(t.O[j, q][None]), [t.SO[j, q]])
                def f():
                    src = Reader(op, s.rice); s.tau_ = s.tau(n); s._read(src, [u1]); h, eh = m.norm(x)
                    assert not s._pairs(src, 0, u1, l, h, eh)[0]
                def g0():
                    src = Reader(op, s.rice); s._read(src, [u1])
                return timed(f, k) - timed(g0, k), size
            a = [pair(q, 3) for q in ts]
            last = [pair(510, 5) for _ in range(16)]
            B = {}
            for k in (1, 2, 4, 8, 16, 32):
                its = [(tree.root, n, [("C", int(q), ())], tk, s.open(tree, t, n, [("C", int(q), ())], tk)) for q in rng.choice(511, k, replace=False)]
                B[k] = 1e3 * timed(lambda: s.verify_many(its), 5) / k
            R["column_ms_by_batch"] = B
            ks, ys = (1, 2, 4, 8, 16), []
            for k in ks:
                its = [(tree.root, n, [("C", int(q), ())], tk, s.open(tree, t, n, [("C", int(q), ())], tk)) for q in rng.choice(511, k, replace=False)]
                ys.append(1e3 * timed(lambda: [s.verify(*i) for i in its], 5))
        R["Eb2_ms"], R["Ec2_bytes_at_510"], R["Ec2_max_at_510"] = 1e3 * med([x[0] for x in last]), med([x[1] for x in last]), max(x[1] for x in last)
        R["Ec2_fit"] = fit(ts + 1, [x[1] for x in a])
        o = [one(128, [("O", int(q))]) for q in rng.integers(95, 127, 12)]
        R["Eb3_ms"], R["Ec4_bytes"] = 1e3 * med([x[0] for x in o]), med([x[1] for x in o])
        R["Eb6"] = dict(fit(ks, ys), k=ks, ms=ys)
        R["Ec3_ratio_1p5KB"] = 1536 * 511 / R["Ec2_bytes_at_510"]
        full = 8192 + 511 * 8 * (128 + 96 * V1(m).depth(511))
        R["Ec3_ratio_path_per_leaf"] = full / R["Ec2_bytes_at_510"]
        # Ec6: keys whose value row has to be opened
        z = []
        for _ in range(200):
            q, l, g = int(rng.integers(256, 511)), int(rng.integers(L)), int(rng.integers(4))
            x = m.embed([tk[q]])
            if nm == "v1":
                x = np.ascontiguousarray(t.X[l - 1, q][None]) if l else x
                h, eh = m.norm(x)
                p = m.attn_p(l, q, m.q(l, h, eh, [q], g, g + 1), np.ascontiguousarray(t.K[l, g, :q + 1]))
                z.append(float(p.any(axis=0).mean()))
        if z:
            R["Ec6"] = {"mean": float(np.mean(z)), "median": med(z)}
        out[nm] = R
        print(nm, json.dumps(R, default=float), flush=True)
    save("units", out)


main()
