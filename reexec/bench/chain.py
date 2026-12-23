"""S2 to S4, Ed1 to Ed5, A6 (iii), A7, A9, A10 on a local anvil with the 1.1B model, T = 128. Also whole requests with the
registered attacks (E2E, DEVIATIONS.md no. 15). `chain.py e2e` or `chain.py malformed` repeats one part only."""
from common import *
from ivl.scenarios import *
from ivl.program import Program


def main():
    m, tok = load_real()
    P, rng, prompt = Program(m), np.random.default_rng(7), 96
    p = prompt_for(tok, 128, 20)
    gen, _ = greedy(m, p, GEN, x=False, ext=False)
    tokens = np.concatenate([p, gen]).astype(np.int32)
    n = 127
    H = Side(P, tokens, honest_trace(m, tokens, n), n)
    net = Net(P)
    def e2e():
        w4 = IntModel(os.path.join(DATA, "tinyllama_w4.imodel"), m.lib)
        return end_to_end(net, m, natural_cheaters(m, w4, 11, 9), p, GEN, log=lambda r: print("E2E", r, flush=True))
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:                                       # repeat one part, keep the other results
        with open(os.path.join(OUTDIR, "chain.json")) as fh:
            out = json.load(fh)
        try:
            out[only] = {"malformed": lambda: malformed_leaves(net, H, prompt, rng), "e2e": e2e}[only](); print(out[only], flush=True)
        finally:
            net.close()
        return save("chain", out)
    out = {"tape": {"leaves": max(P.ends.values()), "depth": P.D, "directory_entries": len(P.tens)}, "bytecode": {}}
    try:
        net.ch.rpc("anvil_setBalance", "0x000000000000000000000000000000000000dEaD", "0x1")      # exists on mainnet
        out["S3"] = false_challenges(net, H, prompt, rng); print(json.dumps(out["S3"], indent=0), flush=True)
        out["S3_wrong_steps"] = wrong_steps(net, H, prompt, rng); print(out["S3_wrong_steps"], flush=True)
        out["forged_context"] = forged_context(net, H, prompt); print(out["forged_context"], flush=True)
        out["malformed"] = malformed_leaves(net, H, prompt, rng); print(out["malformed"], flush=True)
        net.reset_provider(299)
        out["S4"] = deadlines(net, H, prompt); print([(x["waiting_for"], x["loser"], x["ok"]) for x in out["S4"]], flush=True)
        net.reset_provider(300)
        out["S2"] = tamper_all(net, H, prompt, rng, modes=("trace", "trace", "cell"))
        net.reset_provider(301)
        out["pay"] = payments(net, H, prompt); print(out["pay"], flush=True)
        net.reset_provider(302)
        out["A6iii"] = equivocation(net, H, prompt, b"\x99" * 32); print(out["A6iii"], flush=True)
        net.reset_provider(303)
        out["channel_reuse"] = channel_reuse(net); print(out["channel_reuse"], flush=True)
        net.reset_provider(304)
        out["late_demand"] = late_demand(net, H, prompt); print(out["late_demand"], flush=True)
        net.reset_provider(305)
        out["hidden_calldata"] = hidden_calldata(net, H, prompt); print(out["hidden_calldata"], flush=True)
        net.reset_provider(306)
        out["odd_calldata"] = odd_calldata(net, H, prompt, rng); print(out["odd_calldata"], flush=True)
        net.reset_provider(307)
        out["server_rules"] = server_rules(net, m, p[:40]); print(out["server_rules"], flush=True)
        out["e2e"] = e2e()
        # Ed3
        lc = net.ch.deploy("LeafCheck")
        leaves = rng.integers(0, 256, (64, 128), dtype=np.uint8)
        from ivl import tree as TT
        slots = np.sort(rng.choice(4 ** 12, 64, replace=False))
        t = TT.Tree(2, 12, slots, TT.many(leaves))
        r = [lc.functions.check(t.root, int(s), leaves[i].tobytes(), b"".join(t.path(int(s)))).call() for i, s in enumerate(slots[:20])]
        assert all(x[0] for x in r)
        out["Ed3_exec_gas"] = max(x[1] for x in r)
        out["deploy_gas"] = {a: g for a, who, g in net.ch.log if who == "deployer"}
        by = {}
        for a, who, g in net.ch.log:
            by.setdefault(a, []).append(g)
        out["tx_gas_median"] = {a: med(by[a]) for a in ("openTrace", "openCell", "openToken", "reveal", "descend", "postTape", "revealLeaves", "step", "timeout")}
    finally:
        net.close()
    v = [x for x in out["S2"] if x["fate"] != "no visible fault"]
    kinds = {}
    for x in v:
        kinds.setdefault(x["step"], []).append(x["step_gas"])
    tr = [x for x in v if x["mode"] == "trace"]
    out["summary"] = {"S2_disputes": len(v), "S2_slashed": sum(x["fate"] == "slashed" for x in v), "S2_tensors": len({(x["unit"], x["tensor"]) for x in v}),
                      "S2_step_kinds": len(kinds), "no_visible_fault": [x["tensor"] for x in out["S2"] if x["fate"] == "no visible fault"],
                      "Ed1_worst": max((max(g), k) for k, g in kinds.items()), "Ed2_median": med([med(g) for g in kinds.values()]),
                      "Ed4_total": {"median": med([x["gas"] for x in tr]), "max": max(x["gas"] for x in tr), "txs": max(x["txs"] for x in tr), "provider": med([x["provider"] for x in tr])},
                      "Ed4_named_cell": {"median": med([x["gas"] for x in v if x["mode"] == "cell"]), "txs": max(x["txs"] for x in v if x["mode"] == "cell")},
                      "Ed4_token": {"median": med([x["gas"] for x in v if x["mode"] == "token"]), "txs": max(x["txs"] for x in v if x["mode"] == "token")},
                      "A9_provider_gas_max": max(x["provider_gas"] for x in out["S3"]), "step_gas_by_kind": {k: med(g) for k, g in kinds.items()}}
    print(json.dumps(out["summary"], default=float), "Ed3", out["Ed3_exec_gas"], flush=True)
    save("chain", out)


main()
