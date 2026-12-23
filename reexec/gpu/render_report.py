"""Fills docs/REPORT_GPU.tmpl.md from the result files. Every measured number in REPORT_GPU.md comes from here.
  python gpu/evaluate.py && python gpu/render_report.py [--dir results/gpu]"""
import argparse
import glob
import json
import os
import re
import subprocess

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join(ROOT, "results", "gpu"))
ap.add_argument("--out", default=os.path.join(ROOT, "REPORT_GPU.md"))
a = ap.parse_args()
R = lambda *p: json.load(open(os.path.join(a.dir, *p)))  # noqa: E731
S = lambda n, f: json.load(open(os.path.join(ROOT, "results", "gpu", f"session{n}", f)))  # noqa: E731
V, FIN = R("verdicts.json"), [R(f"final_gpu{d}.json") for d in (0, 1)]
STEPS = 127


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def med(bs):
    P, J = (np.concatenate([b[k] for b in bs]) for k in "PJ")
    p, j = float(np.median(P)), float(np.median(J))
    return {"P": p, "D": j - p, "J": j, "rP": (P.min(), P.max()), "rJ": (J.min(), J.max())}


M = [{k: med([b[k] for b in f["exact"]]) for k in ("E0", "E1", "E2")} | {"vLLM FP16": med(f["vllm"])} for f in FIN]
X = [{k: med([v]) for k, v in f["extras"].items() if k != "smi"} for f in FIN]
m, x, Z = M[0], X[0], V["zones"]
PL = min((k for k in x if k.startswith("E0plain")), key=lambda k: x[k]["J"])          # the yardstick without exactness: the faster layout
R16, R16g = V["R16"], V["R16g"]
pct = lambda v, n=1: f"{100 * v:.{n}f}%".replace("-", "−")  # noqa: E731
sgn = lambda v, n=1: f"{100 * v:+.{n}f}%".replace("-", "−")  # noqa: E731
rows = {r[0]: r for r in V["rows"]}
npass, nfail = sum(r[5] == "PASS" for r in V["rows"]), [r[0] for r in V["rows"] if r[5] == "FAIL"]
F = {"DATE": "2026-12-22", "C1": rows["C1"][4].replace(" differ", ", differ") if False else rows["C1"][4], "C2": rows["C2"][4].split(";")[0]}
F |= {"RP": f"{R16['P']:.2f}", "RD": f"{R16['D']:.2f}", "RJ": f"{R16['J']:.2f}", "GP": f"{R16g['P']:.2f}", "GD": f"{R16g['D']:.2f}", "GJ": f"{R16g['J']:.2f}"}
F |= {"CAPJ": pct((m["E1"]["J"] - m["E0"]["J"]) / m["E2"]["J"]), "HASHJ": pct((m["E2"]["J"] - m["E1"]["J"]) / m["E2"]["J"])}
F |= {"NPASS": str(npass), "NTOT": str(len(V["rows"])), "NFAIL": str(len(nfail)), "FAILS": ", ".join(nfail)}
F |= {"ZP": f"\"{Z['prefill']['zone']}\"", "ZD": f"\"{Z['decode']['zone']}\"", "ZJ": f"\"{Z['whole job']['zone']}\""}
pr = {q: x["E0"][q] / x[PL][q] for q in "PDJ"}
F["EXACT"] = (f"Against the same engine with ordinary FP16 products, which round: {sgn(pr['P'] - 1, 0)} time in prefill, {sgn(pr['D'] - 1, 0)} in decode, because it reads 10 bits per weight and not 16")

F["TABLE"] = table(["ID", "Metric", "Predicted", "PASS if", "Measured", "Verdict"], [r[:5] + [f"**{r[5]}**" if r[5] == "FAIL" else r[5]] for r in V["rows"]])
r_ = lambda q, k: f"{q[k]:.3f} ({q['r' + k][0]:.3f} to {q['r' + k][1]:.3f})"  # noqa: E731
F["TIMES"] = table(["System", "GPU 0: P", "D", "J", "GPU 1: P", "D", "J"], [[k] + [c for q in M for c in (r_(q[k], "P"), f"{q[k]['D']:.3f}", r_(q[k], "J"))] for k in ("E0", "E1", "E2", "vLLM FP16")]
                   + [["**R16**"] + [f"**{q['E2'][k] / q['vLLM FP16'][k]:.2f}**" for q in M for k in "PDJ"]])
name = {"E2": "E2, as above", "E0": "E0, as above", "E2int8": "E2, matrix products as three int8 digit products", PL: "E0 with ordinary FP16 products, which round (yardstick)"}
F["EXTRAS"] = table(["Configuration", "GPU 0: P", "D", "J", "GPU 1: P", "D", "J"], [[name[k]] + [f"{q[k][c]:.3f}" for q in X for c in "PDJ"] for k in name]
                    + [["R16 with int8 products only (that E2 over vLLM of the registered run)"] + [f"{q['E2int8'][c] / p['vLLM FP16'][c]:.2f}" for q, p in zip(X, M) for c in "PDJ"]])

s = FIN[0]["split"]
one, job = s["E2"]["P"], s["E2"]["J"]
p = {k: v[0] * 1e3 for k, v in one.items()}
d = {k: (v[0] - one.get(k, [0])[0]) * 1e3 / STEPS for k, v in job.items()}
GROUPS = [("Matrix products", ("gemm_qkv", "gemm_o", "gemm_gu", "gemm_d", "gemm_lm")), ("Attention with the K and V cache", ("attn", "kv", "orow")), ("Norms", ("norm",)), ("Activation and block transform", ("act",)),
          ("Capture: last row (the rest is inside the attention)", ("hfcap",)), ("Hashing: leaves and trees", ("leaf_kv", "leaf_o", "nodes")), ("Embedding, argmax", ("embed", "argmax"))]
tp, td = sum(p.values()), sum(d.values())
F["SPLIT"] = table(["Part of E2, GPU 0", "Prefill, ms", "Share", "Decode, ms per step", "Share"], [[n, f"{sum(p.get(k, 0) for k in ks):.1f}", pct(sum(p.get(k, 0) for k in ks) / tp), f"{sum(d.get(k, 0) for k in ks):.2f}", pct(sum(d.get(k, 0) for k in ks) / td)] for n, ks in GROUPS]
                   + [["Sum", f"{tp:.0f}", "", f"{td:.2f}", ""]])

q = s[PL]
g = {w: sum(v[0] for k, v in q[w].items() if k.startswith("gemm")) for w in "PJ"}
f8 = {"P": x[PL]["P"] - g["P"] / 2, "J": x[PL]["J"] - g["J"] / 2}
f8["D"] = f8["J"] - f8["P"]
F8 = {k: x["E2"][k] / f8[k] for k in "PDJ"}
exec(open(os.path.join(ROOT, "gpu", "report_text.py")).read())          # the sentences; they use the names above

t = open(os.path.join(ROOT, "docs", "REPORT_GPU.tmpl.md")).read()
for k, v in F.items():
    t = t.replace("{{" + k + "}}", v)
left = re.findall(r"\{\{.*?\}\}", t)
if left:
    raise SystemExit(f"nothing to fill in for {left}")
open(a.out, "w").write(t)
print(a.out, len(t.split()), "words")
