"""Metric F1/D4: C engine against the harness simulator, every committed tensor and every logit."""
import hashlib, sys, time, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))
from ivl.engine import IntModel, Trace, F_LM_ALL, greedy, load_lib


def compare(model, ref_path, verbose=True, nseq=None):
    z = np.load(ref_path)
    tok = z["tokens"][:nseq]
    T = tok.shape[1]
    bad, cmp_ints = {}, 0
    for i in range(len(tok)):
        tr = Trace(model, T, logits=True)
        t0 = time.time()
        tr.forward(tok[i], F_LM_ALL)
        dt = time.time() - t0
        for k in ("X", "O", "SO", "EXT", "K", "V"):
            r = z[k][i]
            n = int(np.count_nonzero(getattr(tr, k) != r))
            cmp_ints += r.size
            bad[k] = bad.get(k, 0) + n
        bad["argmax"] = bad.get("argmax", 0) + int(np.count_nonzero(tr.ARG != z["argmax"][i]))
        h = hashlib.sha256(tr.LOGITS.astype("<i8").tobytes()).hexdigest()
        bad["logits"] = bad.get("logits", 0) + int(h != str(z["logits_sha256"][i]))
        cmp_ints += tr.LOGITS.size
        if verbose:
            print(f"seq {i}: {T} tokens in {dt:.2f} s, mismatches so far {sum(bad.values())}", flush=True)
    g = z["greedy"]
    for i in range(len(g)):
        out, _ = greedy(model, z["greedy_prompts"][i], g.shape[1])
        bad["greedy"] = bad.get("greedy", 0) + int(np.count_nonzero(out != g[i]))
        cmp_ints += g.shape[1]
    return bad, cmp_ints


if __name__ == "__main__":
    lib = load_lib(sys.argv[3] if len(sys.argv) > 3 else "libivl.so")
    print(lib.ivl_build().decode())
    t0 = time.time()
    m = IntModel(sys.argv[1], lib)
    print(f"loaded in {time.time() - t0:.1f} s")
    bad, n = compare(m, sys.argv[2])
    print(bad, "integers compared:", n, "PASS" if not sum(bad.values()) else "FAIL")
