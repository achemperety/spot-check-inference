"""Before and after numbers of every Phase 3 iteration that the final code can still switch on or off."""
from common import *
from ivl import tree as T
from ivl.freivalds import LightKey, open_light, verify_light
from ivl.program import AO, COL, HF, KV, Program
from ivl.game import Dispute, Net, Side, honest_trace, random_cheat


def main():
    m, tok = load_real()
    out, v1, v2 = {}, V1(m), V2(m)
    traces = {}
    for TT in (128, 512):
        p = prompt_for(tok, TT, 2)
        gen, tr = greedy(m, p, GEN)
        traces[TT] = (tr, np.concatenate([p, gen]).astype(np.int32), TT - 1)
    # 1 commitment: v1, v2; 2 scalar against 8-way keccak
    c = {}
    for TT, (tr, tk, n) in traces.items():
        c[TT] = {"v1_ms": 1e3 * timed(lambda: v1.commit(tr, n), 9), "v2_ms": 1e3 * timed(lambda: v2.commit(tr, n), 9),
                 "v1_bytes_per_cell": m.d * 4 + m.od * 2 + 128 + 4 * m.KV * 64, "v2_bytes_per_cell": m.KV * (v2.bK + v2.bV + v2.bO)}
    T.use_lib(load_lib("libivl_sse2.so"))
    c[128]["v2_ms_scalar_keccak"] = 1e3 * timed(lambda: v2.commit(traces[128][0], 127), 3)
    T.use_lib(m.lib)
    out["commit"] = c
    # 3 wire coding, 4 plans
    raw, w = V2(m, rice=False), {}
    for TT, (tr, tk, n) in traces.items():
        t2, t1 = v2.commit(tr, n), v1.commit(tr, n)
        rc = Receipt(b"\1" * 32, b"\2" * 32, t2.root, n, TT - GEN)
        g = lambda s, tree, plan: med([len(s.open(tree, tr, n, plan_units(plan, m, rc, Draws(b"%d" % i, rc)), tk)) for i in range(12)])  # noqa: E731
        w[TT] = {"v1_D": g(v1, t1, "D"), "v1_S": g(v1, t1, "S"), "v2_D2_packed": g(raw, t2, "D2"), "v2_D2_rice": g(v2, t2, "D2"), "v2_S2_packed": g(raw, t2, "S2"), "v2_S2_rice": g(v2, t2, "S2"),
                 "column_packed": len(raw.open(t2, tr, n, [("C", n // 2, ())], tk)), "column_rice": len(v2.open(t2, tr, n, [("C", n // 2, ())], tk))}
    out["wire_bytes"] = w
    # 5 weight layouts
    lay, (tr, tk, n) = {}, traces[128]
    t2 = v2.commit(tr, n)
    u = [("C", 64, ())]
    op, cl, rc = v2.open(t2, tr, n, u, tk), Client(m, v2, "D2"), Receipt(b"", b"", t2.root, n, 96)
    tr5, tk5, n5 = traces[512]
    rc5 = Receipt(b"", b"", v2.commit(tr5, n5).root, n5, 480)
    for mask, nm in ((0, "int16"), (1, "packed"), (3, "packed+digits")):
        m.lib.ivl_alt_use(mask)
        x = Trace(m, 512, x=False, ext=False)
        def pre(k): x.c.pos = 0; x.forward(tk5[:k])
        def dec():
            x.c.pos = 96
            for _ in range(16): x.forward([5])
        lay[nm] = {"prefill96_ms": 1e3 * timed(lambda: pre(96), 5), "prefill480_ms": 1e3 * timed(lambda: pre(480), 3), "decode_ms": 1e3 * timed(dec, 3) / 16,
                   "column_ms": 1e3 * timed(lambda: v2.verify(t2.root, n, u, tk, op), 7), "reexec128_ms": 1e3 * timed(lambda: cl.reexecute(rc, tk), 5), "reexec512_ms": 1e3 * timed(lambda: cl.reexecute(rc5, tk5), 3)}
    m.lib.ivl_alt_use(3)
    out["layouts"] = lay
    # 6 light mode
    t0 = time.perf_counter(); key = LightKey(m, np.random.default_rng(1)); ks = time.perf_counter() - t0
    b, a = open_light(m, v2, t2, tr, n, 64, tk)
    assert verify_light(m, key, v2, t2.root, n, 64, tk, b, a)
    out["light"] = {"state_bytes": key.bytes, "setup_s": ks, "opening_bytes": len(b) + len(a), "check_ms": 1e3 * timed(lambda: verify_light(m, key, v2, t2.root, n, 64, tk, b, a), 9),
                    "full_state_bytes": int(sum(x.nbytes for x in m.t.values())), "full_opening_bytes": len(op), "full_check_ms": lay["packed+digits"]["column_ms"]}
    print(json.dumps(out, default=float), flush=True)
    # 7 fan-out, 8 dot chunk
    chain = {}
    for name, q, fans in [("fan %d/%d" % (1 << f[0], 1 << f[1]), None, f) for f in ((2, 2), (4, 4), (6, 4), (6, 6), (8, 8))] + [("dot %d" % (1 << q), q, (4, 4)) for q in (7, 9)]:
        P = Program(m, q)
        H, rng = Side(P, tk, honest_trace(m, tk, n), n), np.random.default_rng(1)
        net, r = Net(P, fans=fans), []
        try:
            for i, (un, l, g, t, nm) in enumerate([(KV, 2, 1, 60, (KV, 2, "ak")), (AO, 2, 0, 120, (AO, 2, "mix")), (KV, 2, 1, 60, (COL, 1, "bd")), (HF, 0, 0, 125, (COL, 3, "h2"))]):
                side, slot, _ = random_cheat(P, tk, n, H.tr, un, l, g, t, P.by[nm], rng)
                rcp, sig = net.receipt(side.tok, side.tree, n, 96)
                D = Dispute(net, side, H, rcp, sig)
                assert D.play(D.open_trace()) == "slashed"
                r.append((sum(D.gas.values()), len(D.txs), D.txs[-1][2], D.gas["provider"]))
                net.reset_provider(20 + i)
        finally:
            net.close()
        chain[name] = {"gas": float(np.mean([x[0] for x in r])), "txs": max(x[1] for x in r), "dot_step_gas": r[0][2], "provider_gas": float(np.mean([x[3] for x in r])), "tape_depth": P.D, "tape_leaves": max(P.ends.values())}
        print(name, chain[name], flush=True)
    out["chain"] = chain
    save("iterations", out)


main()
