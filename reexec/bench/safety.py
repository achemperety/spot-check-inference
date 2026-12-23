"""Beyond the registered metrics: could an honest provider be slashed? Tapes against the engine, executor on extreme operands."""
from common import *
from ivl.fuzz import *
from ivl.game import Net, Side, honest_trace
from ivl.program import Program


def main():
    m, tok = load_real()
    P, rng, out = Program(m), np.random.default_rng(13), {"tapes": 0, "tape_mismatches": 0, "hostile_units": 0, "hostile_rejected": 0}
    s, pairs = V2(m), [(l, g) for l in range(m.L) for g in range(m.KV)]
    # text, then prompts nobody would write: random ids, one id repeated, control tokens only, the largest ids
    hostile = {"random": rng.integers(0, m.V, 96), "repeated": np.full(96, 13), "control": np.arange(96) % 3, "last ids": m.V - 1 - np.arange(96) % 7}
    for T, i in ((128, 5), (128, 60), (128, 100), (256, 3), (512, 2), *((128, k) for k in hostile)):
        p = hostile[i].astype(np.int32) if i in hostile else prompt_for(tok, T, i)
        gen, _ = greedy(m, p, GEN, x=False, ext=False)
        tk = np.concatenate([p, gen]).astype(np.int32)
        tr = honest_trace(m, tk, T - 1)
        out["tape_mismatches"] += tapes_match_engine(P, tr, tk, T - 1, T - GEN, rng, 100)
        out["tapes"] += 100
        if i in hostile:                              # and the client must accept every unit of such a request
            tree = s.commit(tr, T - 1)
            for t in range(0, T - 1, 9):
                u = [("C", t, tuple(pairs[int(j)] for j in rng.choice(len(pairs), 8, replace=False)))] + [("O", t)] * (t >= T - GEN - 1)
                out["hostile_units"] += len(u) + 8
                out["hostile_rejected"] += not s.verify(tree.root, T - 1, u, tk, s.open(tree, tr, T - 1, u, tk))
        if T == 128 and i == 5:
            H = Side(P, tk, tr, 127)
        print(T, i, out, flush=True)
    net = Net(P)
    try:
        n, kinds = executor_on_wild_operands(net.vm, H, rng, 24, layers=(0, 1, 11, 22))
    finally:
        net.close()
    out.update(extreme_steps=n, extreme_kinds=len(kinds), extreme_mismatches=0)
    print(out, flush=True)
    save("safety", out)


main()
