"""Question 4 of REPORT.md: how many proven columns per request for a target detection probability, what that costs relative to serving,
and where it breaks even with proving every column. Inputs: bench/results/detection.json (inconsistent columns per request, measured),
proving.json (P2: cost of a proof with 1, 2, 4, 8 columns), serving.json. Prints Markdown; writes bench/results/sampling.json.

p(k) for one request with b inconsistent columns among c challengeable ones, k drawn without replacement: 1 - C(c - b, k) / C(c, k).
The cost of k columns of one request at T = 128: ceil(k / 64) proofs of F plus k per-column costs M (M: slope of the least-squares line
through P2; F = P1 - M, so that one column costs P1).
"""
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(ROOT, "bench", "results")
TARGETS = (0.5, 0.9, 0.99)


def p_hit(c, b, k):
    if b <= 0:
        return 0.0
    if k > c - b:
        return 1.0
    return 1.0 - math.comb(c - b, k) / math.comb(c, k)


def main():
    det = json.load(open(os.path.join(R, "detection.json")))
    pv = json.load(open(os.path.join(R, "proving.json")))
    sv = json.load(open(os.path.join(R, "serving.json")))
    serve = min(sv[f"{k} T=128"]["request_s"] for k in ("packed", "plain"))
    xs = np.array([1, 2, 4, 8], float)
    ys = np.array([pv["P2"][str(int(b))]["median_native_s"] for b in xs])
    M = float(np.polyfit(xs, ys, 1)[0])                                   # slope: each further column in the same proof
    F = float(pv["P1"]["128"]["median_native_s"]) - M                       # so that one column costs P1
    cost = lambda k: -(-k // 64) * F + k * M
    out = dict(F_s=F, M_s=M, serving_s=serve, attacks={})
    print(f"F = {F:.3f} s per proof, M = {M:.3f} s per column (T = 128); serving of the request {serve:.2f} s; all 126 columns "
          f"{cost(126):.1f} s = {cost(126) / serve:.1f}x serving\n")
    print("| Attack | requests | inconsistent columns per request (min-max, mean) | p(1) | k for 50% | k for 90% | k for 99% | cost at 99% / serving | "
          "cost at 99% / all columns | requests until 99% at k = 1 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, runs in det["attacks"].items():
        c = runs[0]["columns"]
        bs = [r["caught"] for r in runs]
        pk = lambda k: float(np.mean([p_hit(c, b, k) for b in bs]))
        ks = {}
        for t in TARGETS:
            ks[t] = next((k for k in range(1, c + 1) if pk(k) >= t - 1e-12), None)
        p1 = pk(1)
        n99 = math.ceil(math.log(0.01) / math.log(1 - p1)) if 0 < p1 < 1 else (1 if p1 >= 1 else None)
        k99 = ks[0.99]
        o = dict(columns=c, inconsistent=bs, p1=p1, k=ks, requests_until_99_at_k1=n99,
                 cost99_over_serving=cost(k99) / serve if k99 else None, cost99_over_all=cost(k99) / cost(c) if k99 else None)
        out["attacks"][name] = o
        fmt = lambda k: "—" if k is None else str(k)
        r99 = "—" if k99 is None else f"{cost(k99) / serve:.2f}"
        a99 = "—" if k99 is None else f"{cost(k99) / cost(c):.2f}"
        print(f"| {name} | {len(bs)} | {min(bs)}–{max(bs)}, {np.mean(bs):.1f} | {p1:.4f} | {fmt(ks[0.5])} | {fmt(ks[0.9])} | {fmt(k99)} | {r99} | {a99} | {fmt(n99)} |")
    # an attack that makes a share s of the columns inconsistent: k for 99% and the break-even share
    print("\n| Share of inconsistent columns | k for 99% (c = 126) | cost / serving | cost / all columns |\n| --- | --- | --- | --- |")
    out["shares"] = {}
    for s in (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 1 / 126):
        b = max(1, round(s * 126))
        k = next(k for k in range(1, 127) if p_hit(126, b, k) >= 0.99)
        out["shares"][f"{b}/126"] = dict(k=k, cost_over_serving=cost(k) / serve, cost_over_all=cost(k) / cost(126))
        print(f"| {b}/126 | {k} | {cost(k) / serve:.2f} | {cost(k) / cost(126):.2f} |")
    json.dump(out, open(os.path.join(R, "sampling.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
