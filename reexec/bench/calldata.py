"""Where the gas of a dispute goes: used gas against the floor of EIP-7623 (21,000 plus 10 per zero and 40 per other calldata byte)."""
from common import *
from ivl.game import AO, HF, KV, Dispute, Net, Side, honest_trace, random_cheat
from ivl.program import COL, Program


def main():
    m, tok = load_real()
    P, rng, rows, n = Program(m), np.random.default_rng(1), {}, 127
    p = prompt_for(tok, 128, 20)
    gen, _ = greedy(m, p, GEN, x=False, ext=False)
    tk = np.concatenate([p, gen]).astype(np.int32)
    H, net = Side(P, tk, honest_trace(m, tk, n), n), Net(P)
    try:
        for i, (un, l, g, t, ten) in enumerate([(KV, 2, 1, 60, (KV, 2, "ak")), (AO, 2, 0, 120, (AO, 2, "mix")), (HF, 0, 0, 125, (COL, 3, "h2")), (KV, 2, 1, 60, (COL, 1, "sq"))]):
            side, _, _ = random_cheat(P, tk, n, H.tr, un, l, g, t, P.by[ten], rng)
            rc, sig = net.receipt(side.tok, side.tree, n, 96)
            D = Dispute(net, side, H, rc, sig)
            plain = D.tx

            def tx(who, fn, value=0, label=None):
                r = plain(who, fn, value, label)
                d = bytes(net.ch.w3.eth.get_transaction(r["transactionHash"])["input"])
                rows.setdefault(label or fn.fn_name, []).append((r["gasUsed"], 21000 + 10 * d.count(0) + 40 * (len(d) - d.count(0)), len(d)))
                return r
            D.tx = tx
            assert D.play(D.open_trace()) == "slashed"
            net.reset_provider(20 + i)
    finally:
        net.close()
    every = np.array([x for v in rows.values() for x in v])
    out = {"by_transaction": {k: dict(zip(("gas", "floor", "bytes"), np.median(np.array(v), axis=0).tolist())) for k, v in rows.items()}, "floor_share": float(every[:, 1].sum() / every[:, 0].sum()), "disputes": 4}
    print(json.dumps(out, indent=1))
    save("calldata", out)


main()
