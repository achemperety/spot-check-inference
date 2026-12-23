"""CPU reference values for the GPU checks (pre-registration 2, C2 to C4), computed with the engine of stage 1.
speed:  the 32 requests of the speed measurement, 256 + 128 tokens. root1 = root of the job that generates one token.
other:  requests of odd lengths that share batches with the golden ones.
Needs IVL_DATA; about 15 minutes on two cores."""
import json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "bench"))
from common import *  # noqa

OTHER = [(1, 40), (2, 9), (3, 60), (5, 1), (7, 33), (16, 17), (17, 48), (31, 2), (32, 25), (33, 70), (48, 5), (63, 21), (64, 64), (65, 12),
         (80, 90), (96, 3), (97, 31), (111, 50), (127, 8), (129, 29), (150, 14), (191, 45), (200, 7), (255, 19), (256, 1), (257, 11), (300, 36),
         (333, 4), (400, 23), (479, 33), (511, 1), (10, 100)]  # (prompt tokens, generated tokens)


def other_prompt(tok, i, n):
    """n tokens of the harness text, starting at an offset no golden prompt starts at."""
    return tok.reshape(-1)[1000 + 391 * i:][:n]


def main():
    m, tok = load_real()
    s, out = V2(m), {"scheme": "v2", "model_sha256": m.hdr["meta"]["model_sha256"], "speed": [], "other": []}
    dst = os.path.join(ROOT, "results", "gpu", "refs.json")
    for i in range(32):
        gen, tr = greedy(m, prompt_for(tok, 288, i), 128, x=False, ext=False)
        out["speed"].append({"i": i, "generated": gen.tolist(), "root": s.commit(tr, 383).root.hex(), "root1": s.commit(tr, 256).root.hex()})
        print("speed", i, out["speed"][-1]["root"][:16], flush=True)
    for i, (n, g) in enumerate(OTHER):
        gen, tr = greedy(m, other_prompt(tok, i, n), g, x=False, ext=False)
        out["other"].append({"i": i, "tokens": n, "generated": gen.tolist(), "root": s.commit(tr, n + g - 1).root.hex()})
        print("other", i, n, g, out["other"][-1]["root"][:16], flush=True)
    with open(dst, "w") as fh:
        json.dump(out, fh, indent=0)


if __name__ == "__main__":
    main()
