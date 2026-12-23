"""Proofs for the contracts, made once and kept in tests/fixtures, so that the chain tests need neither the model nor its weight commitment.

    python tools/chain_fixtures.py tiny 64          python tools/chain_fixtures.py real 128 [--tokens-only]

Four requests per model; columns at the start of the prompt, in the answer, at the very end, and the first one with an output. The files hold
public data only: parameters, commitments, statement, proof, and the request's tokens."""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "py")]
import spotzk as sz  # noqa: E402
from spotzk import protocol as pt  # noqa: E402

OUT = os.path.join(ROOT, "tests", "fixtures")
DATA = os.environ.get("SPOT_DATA", os.path.join(ROOT, "data"))
NEW = 32


def main(base, T, tokens_only=False):
    path = os.path.join(DATA, base, "tinyllama.imodel" if base == "real" else f"{base}.imodel")
    m = sz.load_model(path)
    P = T - NEW
    if base == "real":
        m.accelerate(1)
        prompts = np.load(os.path.join(DATA, "real", "tokens.npz"))["prompts"].astype(np.int32)[:, :P]
    else:
        prompts = np.random.default_rng(3).integers(3, m.V, size=(8, P)).astype(np.int32)
        prompts[:, 0] = 1
    if not tokens_only:
        pr = sz.Prover(m, base + "-chain", T=T, weights=os.path.join(DATA, base, "w"))
        ver = sz.Verifier(pr.public())
    os.makedirs(OUT, exist_ok=True)
    for i, t in enumerate([5, P + 5, T - 2, P - 1]):
        f = os.path.join(OUT, f"{base}{i}.npz")
        s = pt.serve(m, prompts[i], NEW, T)
        col = s.column(t)
        if tokens_only:
            z = dict(np.load(f))
            assert tuple(z["cols"][0]) == col
            np.savez_compressed(f, **{**z, "tokens": s.tokens, "plen": s.plen})
            continue
        proof, roots = pr.prove([s.rq], [col])
        ok = ver.verify(roots, [s.n], [col], proof, pr.uses)
        pt.save_case(f, pr.public(), roots, [s.n], pr.uses, [col], proof, tokens=s.tokens, plen=s.plen)
        print(base, i, "column", col, "proof", len(proof), "bytes,", "%.1f s" % pr.sec, ver.why, flush=True)
        assert ok


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--tokens-only" in sys.argv)
