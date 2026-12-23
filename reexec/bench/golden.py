"""Golden values for a GPU port: v2 trace roots of all 128 harness prompts (one teacher-forced pass each, no decoding
needed) and of 8 greedy requests. A port is bit-exact if and only if it reproduces them."""
from common import *


def main():
    m, tok = load_real()
    s, out = V2(m), {"scheme": "v2", "model_sha256": m.hdr["meta"]["model_sha256"], "layout": "SPEC.md section 3", "prompts": [], "greedy": []}
    for i in range(128):
        tr = Trace(m, 128, x=False, ext=False)
        tr.forward(tok[i], F_LM_ALL)
        out["prompts"].append({"prompt": i, "root": s.commit(tr, 128).root.hex(), "argmax_keccak": k256(tr.ARG.astype(">i4").tobytes()).hex()})
    for i in range(8):
        gen, tr = greedy(m, tok[i][:96], GEN, x=False, ext=False)
        out["greedy"].append({"prompt": i, "tokens": 96, "generated": gen.tolist(), "root": s.commit(tr, 127).root.hex()})
    with open(os.path.join(ROOT, "results", "golden_roots.json"), "w") as fh:
        json.dump(out, fh, indent=0)
    print(len(out["prompts"]), out["prompts"][0], out["greedy"][0]["root"])


main()
