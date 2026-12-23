"""Tables of the GPU report that go beyond the registered verdicts (evaluate.py), from results/gpu/final_gpu*.json: all times on both
cards, where the time goes, what exactness costs, and an estimate for FP8 that does not use vLLM's times. `python gpu/tables.py [DIR]`"""
import json
import os
import sys

import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "gpu")
GROUPS = [("Matrix products", ("gemm_qkv", "gemm_o", "gemm_gu", "gemm_d", "gemm_lm")), ("Attention, K and V cache", ("attn", "kv", "orow")), ("Norms", ("norm",)),
          ("Activation, block transform", ("act",)), ("Capture of the last row", ("hfcap",)), ("Hashing: leaves and trees", ("leaf_kv", "leaf_o", "nodes")), ("Embedding, argmax", ("embed", "argmax"))]
STEPS = 127


def med(bs):
    P, J = (np.concatenate([b[k] for b in bs]) for k in "PJ")
    p, j = float(np.median(P)), float(np.median(J))
    return {"P": p, "D": j - p, "J": j, "rP": (P.min(), P.max()), "rJ": (J.min(), J.max())}


def row(*c):
    print("| " + " | ".join(str(x) for x in c) + " |")


def main():
    F = [json.load(open(f"{D}/final_gpu{d}.json")) for d in (0, 1) if os.path.exists(f"{D}/final_gpu{d}.json")]
    print("Registered comparison, seconds (median; minimum to maximum)\n")
    row("System", *[f"GPU {f['gpu']}: {k}" for f in F for k in ("P", "D", "J")]); row(*["---"] * (1 + 3 * len(F)))
    M = []
    for f in F:
        M.append({k: med([b[k] for b in f["exact"]]) for k in ("E0", "E1", "E2")} | {"vLLM FP16": med(f["vllm"])})
    for k in ("E0", "E1", "E2", "vLLM FP16"):
        row(k, *[x for m in M for x in (f"{m[k]['P']:.3f} ({m[k]['rP'][0]:.3f} to {m[k]['rP'][1]:.3f})", f"{m[k]['D']:.3f}", f"{m[k]['J']:.3f} ({m[k]['rJ'][0]:.3f} to {m[k]['rJ'][1]:.3f})")])
    print("\nClock (MHz), power (W), temperature (C) while running, medians per block")
    for f in F:
        print(f"  GPU {f['gpu']}: exact", [[b["smi"][q][1] for q in ("clock_mhz", "power_w", "temp_c")] for b in f["exact"]], "vLLM", [[b["smi"][q][1] for q in ("clock_mhz", "power_w", "temp_c")] for b in f["vllm"]])
    print("\nOutside the registered comparison: the same engine with other matrix products, in turns, seconds\n")
    row("Configuration", *[f"GPU {f['gpu']}: {k}" for f in F for k in ("P", "D", "J")]); row(*["---"] * (1 + 3 * len(F)))
    X = [{k: med([v]) for k, v in f["extras"].items() if k != "smi"} for f in F if "extras" in f]
    for k in X[0]:
        row(k, *[f"{x[k][q]:.3f}" for x in X for q in "PDJ"])
    pl = min((k for k in X[0] if k.startswith("E0plain")), key=lambda k: X[0][k]["J"])
    row(f"E0 / {pl}: price of exactness", *[f"{x['E0'][q] / x[pl][q]:.2f}" for x in X for q in "PDJ"])
    row("E2int8 / E2", *[f"{x['E2int8'][q] / x['E2'][q]:.2f}" for x in X for q in "PDJ"])
    s = F[0]["split"]
    print("\nWhere the time goes, E2 on GPU 0; every kernel followed by a wait, which adds about 4 us per kernel\n")
    one, job = s["E2"]["P"], s["E2"]["J"]
    p = {k: v[0] * 1e3 for k, v in one.items()}
    d = {k: (v[0] - one.get(k, [0])[0]) * 1e3 / STEPS for k, v in job.items()}
    tp, td = sum(p.values()), sum(d.values())
    row("Part", "Prefill, ms", "share", "Decode, ms per step", "share"); row(*["---"] * 5)
    for name, ks in GROUPS:
        a, b = sum(p.get(k, 0) for k in ks), sum(d.get(k, 0) for k in ks)
        row(name, f"{a:.1f}", f"{a / tp:.1%}", f"{b:.2f}", f"{b / td:.1%}")
    row("Sum", f"{tp:.1f}", "", f"{td:.2f}", "")
    print("  by kernel, prefill:", {k: round(v, 1) for k, v in sorted(p.items(), key=lambda t: -t[1])}, "\n  decode:", {k: round(v, 2) for k, v in sorted(d.items(), key=lambda t: -t[1])})
    print("  clock and power by phase:", s["phases"])
    # FP8 without vLLM: the plain FP16 engine with every matrix product twice as fast and nothing else changed
    q = s[pl]
    g = {w: sum(v[0] for k, v in q[w].items() if k.startswith("gemm")) for w in "PJ"}
    x = X[0]
    f8 = {"P": x[pl]["P"] - g["P"] / 2, "J": x[pl]["J"] - g["J"] / 2}
    f8["D"] = f8["J"] - f8["P"]
    print("\nHYPOTHESIS: an FP8 engine of the same quality, if FP8 halves the time of every matrix product and nothing else:", {k: round(f8[k], 3) for k in "PDJ"}, "s; E2 against it:", {k: round(x["E2"][k] / f8[k], 2) for k in "PDJ"})


main()
