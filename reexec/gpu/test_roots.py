"""Checks C2 and C3: trace roots, argmax digests and generated tokens of the golden requests, at batch sizes 1, 8 and 32,
(a) in batches of golden requests only, (b) mixed with other requests under continuous batching.

  python gpu/test_roots.py --lib gpu/libivg_emu.so --tiny                                   (emulator, references from the CPU engine)
  python gpu/test_roots.py --lib libivg_cuda.so --model tinyllama.imodel --dev 0 --out F    (GPU, results/golden_roots.json)

The kernels are those of gpu/settings.json; --kernels int8_only takes that set instead: matrix products on the int8 tensor cores only.

Results are written after every part, and parts already in the output file are skipped, so a session can be resumed."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
sys.path.insert(0, HERE)
import ivg  # noqa: E402
from ivl.engine import F_LM_ALL, IntModel, Trace, greedy  # noqa: E402
from ivl.protocol import k256  # noqa: E402


def other_prompt(tok, i, n):
    return tok.reshape(-1)[1000 + 391 * i:][:n]


def references(a, m, tok):
    """[(kind, name, prompt tokens, generated, root, argmax digest or tokens)]"""
    gold, oth = [], []
    if a.tiny:
        from ivl.v2 import V2
        s = V2(m)
        for i in range(a.nprompts):
            tr = Trace(m, 128, x=False, ext=False)
            tr.forward(tok[i], F_LM_ALL)
            gold.append(("prompt", i, tok[i], 0, s.commit(tr, 128).root.hex(), k256(tr.ARG.astype(">i4").tobytes()).hex()))
        for i in range(8):
            gen, tr = greedy(m, tok[i][:96], 32, x=False, ext=False)
            gold.append(("greedy", i, tok[i][:96], 32, s.commit(tr, 127).root.hex(), gen.tolist()))
        for i, (n, g) in enumerate([(1, 40), (2, 9), (3, 60), (33, 7), (64, 64), (65, 12), (257, 11), (400, 23), (511, 1), (10, 100)]):
            p = other_prompt(tok, i, n)
            gen, tr = greedy(m, p, g, x=False, ext=False)
            oth.append(("other", i, p, g, s.commit(tr, n + g - 1).root.hex(), gen.tolist()))
        return gold, oth
    G = json.load(open(os.path.join(HERE, "..", "results", "golden_roots.json")))
    R = json.load(open(os.path.join(HERE, "..", "results", "gpu", "refs.json")))
    assert G["model_sha256"] == R["model_sha256"] == m.hdr["meta"]["model_sha256"]
    for q in G["prompts"][:a.nprompts]:
        gold.append(("prompt", q["prompt"], tok[q["prompt"]], 0, q["root"], q["argmax_keccak"]))
    for q in G["greedy"]:
        gold.append(("greedy", q["prompt"], tok[q["prompt"]][:q["tokens"]], len(q["generated"]), q["root"], q["generated"]))
    for q in R["other"]:
        oth.append(("other", q["i"], other_prompt(tok, q["i"], q["tokens"]), len(q["generated"]), q["root"], q["generated"]))
    return gold, oth


def run(g, refs, batch):
    reqs = [ivg.Request(r, r[2], r[3]) for r in refs]
    t = time.time()
    steps = ivg.serve(g, reqs, batch)
    res = {"requests": len(reqs), "steps": steps, "seconds": time.time() - t}
    for kind in ("prompt", "greedy", "other"):
        q = [r for r in reqs if r.name[0] == kind]
        if not q:
            continue
        ok_root = sum(r.root == r.name[4] for r in q)
        ok_out = sum((k256(np.array(r.out, ">i4").tobytes()).hex() if kind == "prompt" else r.out) == r.name[5] for r in q)
        res[kind] = {"count": len(q), "roots_equal": ok_root, "tokens_equal": ok_out, "wrong": [r.name[1] for r in q if r.root != r.name[4]][:20]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model")
    ap.add_argument("--tokens")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--nprompts", type=int, default=128)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--kernels", choices=["int8_only"], help="a set of gpu/settings.json to use in place of the default one")
    ap.add_argument("--out")
    a = ap.parse_args()
    lib = ivg.load(a.lib)
    if a.tiny:
        m = IntModel(os.path.join(HERE, "..", "data", "tiny", "tiny.imodel"))
        rng = np.random.default_rng(5)
        tok = rng.integers(0, m.V, (128, 128)).astype(np.int32)
    else:
        m = IntModel(a.model)
        tok = np.load(a.tokens)["prompts"].astype(np.int32)
    gold, oth = references(a, m, tok)
    g = ivg.Gpu(m, lib, a.dev, B=32, Tmax=512, maxrows=2048 if a.tiny else 8192, maxlm=4096, formats=1 if a.kernels else None)
    if a.kernels:
        g.tune(**g.set[a.kernels])
    g.capture(True)
    res = json.load(open(a.out)) if a.out and os.path.exists(a.out) else {}
    bad = 0
    for batch in a.batches:
        for mode in ("golden only", "mixed"):
            key = f"batch {batch}, {mode}"
            if key in res:
                continue
            rng = np.random.default_rng(1000 + batch)
            if mode == "golden only":           # same kind together; the eight greedy ones are repeated to fill a batch of 32
                p, q = [r for r in gold if r[0] == "prompt"], [r for r in gold if r[0] == "greedy"]
                rs = [run(g, p, batch), run(g, q * (4 if batch == 32 else 1), batch)]
                r = {**rs[0], "greedy": rs[1]["greedy"], "steps": rs[0]["steps"] + rs[1]["steps"], "seconds": rs[0]["seconds"] + rs[1]["seconds"]}
            else:                               # shuffled together, so neighbours in a batch differ in kind, length and progress
                k = max(1, round(len(gold) / max(1, len(oth)) / 3))
                mix = gold + (oth * (3 if k > 1 else 1))
                r = run(g, [mix[i] for i in rng.permutation(len(mix))], batch)
            res[key] = r
            bad += sum(r[k]["count"] - r[k]["roots_equal"] + r[k]["count"] - r[k]["tokens_equal"] for k in ("prompt", "greedy", "other") if k in r)
            print(key, json.dumps(r), flush=True)
            if a.out:
                json.dump(res, open(a.out, "w"), indent=1)
    print("bytes on the device", lib.ivg_bytes(g.c), "launches", lib.ivg_launches(g.c))
    g.close()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
