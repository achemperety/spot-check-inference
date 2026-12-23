"""Ec6: share of prefix keys with a non-zero 12-bit probability, per head and per group of 8 heads (any head), t >= 256."""
from common import *


def main():
    m, tok = load_real()
    rng, head, group = np.random.default_rng(3), [], []
    for i in range(4):
        p = prompt_for(tok, 512, i)
        gen, tr = greedy(m, p, GEN)
        tk = np.concatenate([p, gen])
        for _ in range(100):
            q, l, g = int(rng.integers(256, 511)), int(rng.integers(m.L)), int(rng.integers(4))
            x = np.ascontiguousarray(tr.X[l - 1, q][None]) if l else m.embed([tk[q]])
            h, eh = m.norm(x)
            pr = m.attn_p(l, q, m.q(l, h, eh, [q], g, g + 1), np.ascontiguousarray(tr.K[l, g, :q + 1])) > 0
            head.append(pr.mean()); group.append(pr.any(axis=0).mean())
    save("sparsity", {"per_head_mean": float(np.mean(head)), "per_head_median": med(head), "per_group_mean": float(np.mean(group)), "per_group_median": med(group), "samples": len(head)})
    print(np.mean(head), np.mean(group))


main()
