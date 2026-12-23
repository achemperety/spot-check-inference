"""C5: the Solidity verifier (adapter + arithmetic, on anvil) and the native verifier give the same verdict: the eight chain fixtures
honest, then with random bit flips anywhere in the proof, and under changed statements. A revert counts as a rejection (ERC-8535
reports it as Unverifiable, never as Valid)."""
import glob
import os
import random

from common import ROOT, save, sz
from spotzk import chain as sc
from spotzk import protocol as pt

os.environ["PATH"] = os.path.expanduser("~/tools/bin") + ":" + os.environ["PATH"]
random.seed(8535)
FLIPS = int(os.environ.get("FLIPS", "16"))
res = dict(cases=[], tried=0, agree=0, accepted_tampered_native=0, accepted_tampered_chain=0)
with sc.Chain("osaka") as ch:
    S = sc.Spot(ch)
    for path in sorted(glob.glob(os.path.join(ROOT, "tests", "fixtures", "*.npz"))):
        pub, roots, ns, uses, cols, proof = pt.load_case(path)
        tree = sc.rotary_tree(pub)
        vk = sc.keccak(sc.key(pub, tree))
        v = sz.Verifier(pub)

        def both(root, n, use, col, q):
            a = bool(v.verify([root], [n], [col], q, [use]))
            c, o, b = sc.pack(pub, root, n, use, col, q, tree)
            r = S.verify(vk, c, o, b) is True
            return a, r
        trials = [("honest", roots[0], ns[0], uses[0], cols[0], proof)]
        for _ in range(FLIPS):
            q = bytearray(proof)
            i = random.randrange(len(q))
            q[i] ^= 1 << random.randrange(8)
            trials.append((f"bit flip at byte {i}", roots[0], ns[0], uses[0], cols[0], bytes(q)))
        rq, t, tok, nxt, out = cols[0]
        other = bytes(32 - len(b"x")) + b"x"
        for lab, r_, n_, u_, c_ in (("other root", other, ns[0], uses[0], cols[0]), ("other n", roots[0], ns[0] - 1, uses[0], cols[0]),
                                    ("other use", roots[0], ns[0], 1 - uses[0], cols[0]), ("other position", roots[0], ns[0], uses[0], (rq, t - 1, tok, nxt, out)),
                                    ("other token", roots[0], ns[0], uses[0], (rq, t, (tok + 1) % 1000, nxt, out)),
                                    ("other next token", roots[0], ns[0], uses[0], (rq, t, tok, (nxt + 1) % 1000, out)),
                                    ("other out flag", roots[0], ns[0], uses[0], (rq, t, tok, nxt, 1 - out))):
            trials.append((lab, r_, n_, u_, c_, proof))
        for lab, r_, n_, u_, c_, q in trials:
            a, r = both(r_, n_, u_, c_, q)
            res["tried"] += 1
            res["agree"] += a == r
            if lab != "honest":
                res["accepted_tampered_native"] += a
                res["accepted_tampered_chain"] += r
            res["cases"].append(dict(fixture=os.path.basename(path), trial=lab, native=a, chain=r))
            if a != r or (lab == "honest") != a:
                print("  ", os.path.basename(path), lab, "native", a, "chain", r, flush=True)
        print(os.path.basename(path), "done", res["tried"], res["agree"], flush=True)
save("agree", res)
