"""S1 and the per-request metrics: Ea1, Ea2, Ea3, Eb4, Eb5, Eb7, Ec5 on 24 honest requests per scheme."""
from common import *


def main():
    m, tok = load_real()
    out = {}
    for nm, (cls, plans, mask) in SCH.items():
        m.lib.ivl_alt_use(mask)
        s, rows = cls(m), []
        for T, cnt in SHAPES.items():
            for i in range(cnt):
                pr = Provider(m, s)
                c = Client(m, s, plans[0])
                req = c.request(prompt_for(tok, T, i), GEN, b"seed-%d-%d" % (T, i))
                tokens, rc = pr.serve(req)
                r = {"T": T, "i": i, "accept": c.accept(req, tokens, rc), "t_infer": pr.t_infer, "t_commit": pr.t_commit}
                for plan in plans:
                    c.plan = plan
                    units, _ = c.challenge(rc)
                    t0 = time.perf_counter(); op = pr.open(units); t1 = time.perf_counter()
                    ok = c.check(rc, tokens, units, op)
                    r[plan] = {"ok": ok, "bytes": len(op), "t_open": t1 - t0, "t_verify": timed(lambda: c.check(rc, tokens, units, op), 5)}
                t0 = time.perf_counter(); r["reexec_ok"] = c.reexecute(rc, tokens); r["t_reexec"] = time.perf_counter() - t0
                rows.append(r)
            g = [r for r in rows if r["T"] == T]
            print(nm, T, "infer %.2f s, commit %.2f%%, verify %s ms, open %s KB, kappa %.2f, ok %s" % (
                med([r["t_infer"] for r in g]), 100 * med([r["t_commit"] / r["t_infer"] for r in g]), ["%.0f" % (1e3 * med([r[p]["t_verify"] for r in g])) for p in plans],
                ["%.0f" % (med([r[p]["bytes"] for r in g]) / 1024) for p in plans], med([r["t_reexec"] / r["t_infer"] for r in g]),
                all(r["accept"] and r["reexec_ok"] and all(r[p]["ok"] for p in plans) for r in g)), flush=True)
        # Ea1 (b): separate runs with and without commitment, interleaved
        sep = {}
        for T in SHAPES:
            a, b, share = [], [], []
            for i in range(3):
                pr = Provider(m, s); c = Client(m, s, plans[0]); req = c.request(prompt_for(tok, T, i), GEN, b"x")
                t0 = time.perf_counter(); pr.serve(req, commit=False); t1 = time.perf_counter(); pr.serve(req); t2 = time.perf_counter()
                a.append(t1 - t0); b.append(t2 - t1); share.append(pr.t_commit / pr.t_infer)
            sep[T] = {"without": a, "with": b, "overhead_separate": med(b) / med(a) - 1, "overhead_within": med(share)}
        # Ea2, Ea3
        pr = Provider(m, s); req = Client(m, s, plans[0]).request(prompt_for(tok, 512, 0), GEN, b"x"); pr.serve(req)
        n = pr.n
        leaf = (m.L * n * (m.d * 4 + m.od * 2 + 128 + 4 * m.KV * 64)) if nm == "v1" else n * m.KV * (m.L * (s.bK + s.bV + s.bO) + s.bO)
        tc = timed(lambda: s.commit(pr.tr, n), 9)
        tr = Trace(m, 128, x=nm == "v1", ext=nm == "v1"); p96 = prompt_for(tok, 128, 0)
        def pre(): tr.c.pos = 0; tr.forward(p96)
        tp = timed(pre, 5)
        def dec():
            tr.c.pos = 96
            for _ in range(31): tr.forward([5])
        td = timed(dec, 3)
        out[nm] = {"requests": rows, "separate": sep, "leaf_bytes": leaf, "leaf_bytes_per_cell": leaf / (n * m.L), "commit_s": tc, "commit_GBps": leaf / tc / 1e9,
                   "prefill_tok_s": 96 / tp, "decode_tok_s": 31 / td}
        print(nm, "Ea1 separate", {T: "%.2f%%" % (100 * v["overhead_separate"]) for T, v in sep.items()}, "within", {T: "%.2f%%" % (100 * v["overhead_within"]) for T, v in sep.items()},
              "Ea2 %.2f GB/s" % out[nm]["commit_GBps"], "Ea3 %.0f / %.1f tok/s" % (96 / tp, 31 / td), flush=True)
    save("system", out)


main()
