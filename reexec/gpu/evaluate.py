"""Verdicts of pre-registration 2 from the result files in results/gpu. Written and committed before any speed was measured.
Prints a markdown table and writes results/gpu/verdicts.json. `python gpu/evaluate.py [DIR]`"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "gpu")


def read(n):
    p = os.path.join(D, n)
    return json.load(open(p)) if os.path.exists(p) else None


def med(bs):
    """medians over the pairs of all blocks: P, J, and D = J - P of the medians"""
    P, J = (float(np.median(np.concatenate([b[k] for b in bs]))) for k in "PJ")
    lo = {k: float(np.min(np.concatenate([b[k] for b in bs]))) for k in "PJ"}
    hi = {k: float(np.max(np.concatenate([b[k] for b in bs]))) for k in "PJ"}
    return {"P": P, "D": J - P, "J": J, "min": lo, "max": hi, "n": int(sum(len(b["P"]) for b in bs))}


def zone(r):
    return ("continue, for any s" if r <= 0.75 else "continue" if r <= 1.5 / 1.6 else "decode-heavy only" if r <= 1.9 / 1.6 else "stop" if r <= 1.9 else "stop, for any s")


def main():
    rows, out = [], {}

    def add(i, metric, pred, crit, value, ok):
        rows.append((i, metric, pred, crit, value, "PASS" if ok else "FAIL"))
    # correctness
    ks = [read(f"kernels_gpu{d}.json") for d in (0, 1)]
    if all(ks):
        n = sum(g["integers"] for k in ks for g in k["groups"].values())
        bad = sum(k["differing"] for k in ks)
        add("C1", "Kernels against the CPU reference, both cards", "0 differing", "0", f"{bad} of {n:,} integers in {sum(g['cases'] for k in ks for g in k['groups'].values()):,} cases differ", bad == 0)
    rs = [read(f"roots_gpu{d}.json") for d in (0, 1)]
    if all(rs) and all(len(r) == 6 for r in rs):
        eq = cnt = teq = tcnt = extra = 0
        for r in rs:
            for key, v in r.items():
                b = int(key.split()[1].strip(","))
                rep = 4 if (b == 32 and "golden only" in key) else 1        # the eight greedy requests ran four times there
                for k in ("prompt", "greedy"):
                    cnt += v[k]["count"] // (rep if k == "greedy" else 1)
                    miss = v[k]["count"] - v[k]["roots_equal"]
                    eq += v[k]["count"] // (rep if k == "greedy" else 1) - min(miss, v[k]["count"] // (rep if k == "greedy" else 1))
                    teq += v[k]["tokens_equal"]; tcnt += v[k]["count"]
                if "other" in v:
                    extra += v["other"]["count"] - v["other"]["roots_equal"]
        add("C2", "Golden roots at batch 1, 8, 32, alone and mixed, both cards", "all", "1,632 of 1,632", f"{eq:,} of {cnt:,} equal; {extra} of the other requests' roots differ", eq == cnt == 1632 and extra == 0)
        add("C3", "Argmax digests and generated tokens in the same runs", "all", "all", f"{teq:,} of {tcnt:,} equal", teq == tcnt)
    f = [read(f"final_gpu{d}.json") for d in (0, 1)]
    if f[0]:
        add("C4", "Tokens and roots of every timed run", "all", "all", "all equal (a timed run aborts otherwise)", True)
        M = []
        for q in f:
            if not q:
                continue
            m = {k: med([b[k] for b in q["exact"]]) for k in ("E0", "E1", "E2")}
            m["vllm"] = med(q["vllm"])
            if "vllm_busy" in q:
                p, j = (q["vllm_busy"][k]["busy"]["sum"] for k in "PJ")         # sum of kernel durations, as registered
                m["busy"] = {"P": p, "D": j - p, "J": j}
            M.append(m)
        m = M[0]
        R = {k: m["E2"][k] / m["vllm"][k] for k in "PDJ"}
        N = {k: m["E1"][k] / m["vllm"][k] for k in "PDJ"}
        rng = lambda v, a, b: a <= v <= b  # noqa: E731
        add("G1", "R16, prefill", "2.2", "1.6 to 3.2", f"{R['P']:.2f}", rng(R["P"], 1.6, 3.2))
        add("G2", "R16, decode", "0.55", "0.35 to 0.95", f"{R['D']:.2f}", rng(R["D"], 0.35, 0.95))
        add("G3", "R16, whole job", "0.92", "0.65 to 1.4", f"{R['J']:.2f}", rng(R["J"], 0.65, 1.4))
        add("G4", "Without hashing: prefill, decode", "2.17, 0.54", "1.57 to 3.15, 0.34 to 0.94", f"{N['P']:.2f}, {N['D']:.2f}", rng(N["P"], 1.57, 3.15) and rng(N["D"], 0.34, 0.94))
        h = {k: (m["E2"][k] - m["E1"][k]) / m["E2"][k] for k in "PDJ"}
        c = {k: (m["E1"][k] - m["E0"][k]) / m["E1"][k] for k in "PDJ"}
        add("G5", "Share of time spent on hashing: prefill, decode", "1.5%, 1.2%", "each at most 4%", f"{h['P']:.1%}, {h['D']:.1%}", h["P"] <= 0.04 and h["D"] <= 0.04)
        add("G6", "Share of time spent on capture: prefill, decode", "0.8%, 0.3%", "each at most 2%", f"{c['P']:.1%}, {c['D']:.1%}", c["P"] <= 0.02 and c["D"] <= 0.02)
        G = None
        if "busy" in m:
            G = {k: m["E2"][k] / m["busy"][k] for k in "PDJ"}
            add("G7", "R16g (against vLLM's GPU-busy time): prefill, decode", "2.25, 0.75", "1.6 to 3.3, 0.5 to 1.2", f"{G['P']:.2f}, {G['D']:.2f}", rng(G["P"], 1.6, 3.3) and rng(G["D"], 0.5, 1.2))
        add("G8", "Exact, E2: P, D in seconds", "1.4, 1.2", "1.0 to 2.0, 0.9 to 1.7", f"{m['E2']['P']:.3f}, {m['E2']['D']:.3f}", rng(m["E2"]["P"], 1.0, 2.0) and rng(m["E2"]["D"], 0.9, 1.7))
        add("G9", "vLLM FP16: P, D in seconds", "0.63, 2.2", "0.5 to 0.95, 1.6 to 3.4", f"{m['vllm']['P']:.3f}, {m['vllm']['D']:.3f}", rng(m["vllm"]["P"], 0.5, 0.95) and rng(m["vllm"]["D"], 1.6, 3.4))
        if len(M) == 2:
            R1 = {k: M[1]["E2"][k] / M[1]["vllm"][k] for k in "PDJ"}
            dev = {k: R1[k] / R[k] - 1 for k in "PDJ"}
            add("G10", "R16 on GPU 1 against GPU 0: P, D, J", "equal", "within 10%", ", ".join(f"{dev[k]:+.1%}" for k in "PDJ"), all(abs(v) <= 0.1 for v in dev.values()))
            out["R16_gpu1"] = R1
        out |= {"medians": M, "R16": R, "R16_no_hash": N, "R16g": G, "hash_share": h, "capture_share": c}
        z = {}
        for k, name in (("P", "prefill"), ("D", "decode"), ("J", "whole job")):
            w = max(R[k], G[k]) if G else R[k]
            z[name] = {"R16": R[k], "R16g": G[k] if G else None, "larger": w, "zone": zone(w), "R8 at s = 1.6 (HYPOTHESIS)": 1.6 * w}
        out["zones"] = z
    print("| ID | Metric | Predicted | PASS if | Measured | Verdict |\n| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    if "zones" in out:
        print("\n| Phase | R16 | R16g | Larger | Zone | R8 at s = 1.6 (HYPOTHESIS) |\n| --- | --- | --- | --- | --- | --- |")
        for k, v in out["zones"].items():
            print(f"| {k} | {v['R16']:.2f} | {v['R16g']:.2f} | {v['larger']:.2f} | {v['zone']} | {v['R8 at s = 1.6 (HYPOTHESIS)']:.2f} |" if v["R16g"] else f"| {k} | {v['R16']:.2f} | not measured | {v['larger']:.2f} | {v['zone']} | {1.6 * v['larger']:.2f} |")
    out["rows"] = rows
    json.dump(out, open(os.path.join(D, "verdicts.json"), "w"), indent=1)


main()
