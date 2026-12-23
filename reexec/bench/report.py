"""Fills docs/REPORT.tmpl.md and docs/SPEC.tmpl.md from the result files. Every measured number in both comes from here."""
import json, math, os, re, subprocess, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
at = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
R = lambda n, d="final": json.load(open(at("results", d, n + ".json")))  # noqa: E731
S, U, C, A, T, E, I, Q, D = (R(n) for n in ("system", "units", "chain", "attacks", "table", "extrapolation", "iterations", "sparsity", "safety"))
BURNED, KQ = .9, .05                                    # burned share of a bond (Escrow.REWARD_BPS), audit rate
res = open(at("results", "RESULTS.md")).read()
table = res[res.index("| ID | Metric"):res.index("\n## Detection")].strip()
att = res[res.index("| Attack | What the provider"):res.index("\nA5 on 16 prompts")].strip()
sm, pay, mi, tx = C["summary"], C["pay"], E["measured_inputs"], E["tx_gas"]
k_ = lambda g: f"{g / 1000:.0f}"  # noqa: E731
M_ = lambda g: f"{g / 1e6:.2f}"  # noqa: E731

# ---- requests
req = {s: S[s]["requests"] for s in ("v1", "v2")}
plans = {"v1": ("D", "S"), "v2": ("D2", "S2")}
good = {s: sum(bool(r["accept"] and r["reexec_ok"] and all(r[p]["ok"] for p in plans[s])) for r in req[s]) for s in req}
med = lambda T_, f: float(np.median([f(r) for r in req["v2"] if r["T"] == T_]))  # noqa: E731
share = lambda T_: med(T_, lambda r: (r["D2"]["t_verify"] + KQ * r["t_reexec"]) / r["t_infer"])  # noqa: E731
total = lambda T_: med(T_, lambda r: (r["t_commit"] + r["D2"]["t_verify"] + KQ * r["t_reexec"]) / r["t_infer"])  # noqa: E731
ea1 = [S["v2"]["separate"][str(t)]["overhead_within"] for t in (64, 128, 256, 512)]
sep = [100 * S[s]["separate"][str(t)]["overhead_separate"] for s in req for t in (64, 128, 256, 512)]

# ---- verdicts, and how they compare with the first run
verdicts = lambda t: {(r[0], v): r[c].strip("*") for r in t["rows"] for v, c in (("v1", 5), ("v2", 7)) if r[c]}  # noqa: E731
now, before = verdicts(T), verdicts(R("table", "first_run"))
diff = [f"{i} ({v}): {before.get((i, v))} before, {x} now" for (i, v), x in now.items() if before.get((i, v)) != x]
changed = "No verdict differs between the two." if not diff else "Verdicts that differ: " + "; ".join(diff) + "."
first = {"attacks": R("attacks", "first_run")["summary"], "gas": R("chain", "first_run")["summary"]["Ed4_total"]["median"]}
moved = max(abs(first["attacks"][x]["p_s"] - A["summary"][x]["p_s"]) for x in A["summary"])
changed += (" Detection probabilities are the same" if moved < 5e-5 else f" Detection probabilities moved by at most {moved:.4f}") + f"; a whole dispute costs {M_(sm['Ed4_total']['median'])} M gas, before {M_(first['gas'])} M."
timings = lambda d: {**{(s, k): R("units", d)[s][k] for s in req for k in ("Eb1_ms", "Eb2_ms", "Eb3_ms")}, **{(s, k): 1 / R("system", d)[s][k] for s in req for k in ("commit_GBps", "prefill_tok_s", "decode_tok_s")}}  # noqa: E731
t1, t2 = timings("first_run"), timings("final")
noise = max(max(t1[k] / t2[k], t2[k] / t1[k]) - 1 for k in t1)
old = [r for r in R("system", "first_run")["v2"]["requests"]]
total1 = lambda T_: float(np.median([(r["t_commit"] + r["D2"]["t_verify"] + KQ * r["t_reexec"]) / r["t_infer"] for r in old if r["T"] == T_]))  # noqa: E731

# ---- bond
mult = lambda p, n=1: n / (1 - (1 - p) ** n)  # noqa: E731
pd = lambda a, plan="D2", q=KQ: 1 - (1 - A["summary"][f"{a}/{plan}"]["p_s"]) * (1 - q)  # noqa: E731
p16 = 1 - (1 - A["A5_16_prompts"]["p_s_D"]) * (1 - KQ)
one = lambda q: mult(q) / BURNED  # noqa: E731  a single value: only the audit rate counts
num = lambda x: f"{x:.0f}" if x >= 19.95 else f"{x:.1f}"  # noqa: E731
bs = [("Another model, coarser weights, a swapped layer", "≤ serving cost S", "1.00", pd("A1")), ("Q, K, V of one layer from coarser weights", "≤ 0.54% of S", f"{pd('A3q'):.2f}", pd("A3q")),
      ("Float draft, then replay", "≤ (1 − κ)·S − draft", f"{pd('A5'):.2f} ({p16:.2f} on 16 prompts)", p16), ("One token or one value changed for outside gain V", "V", f"{KQ:.2f}", KQ)]
bondspec = "\n".join(f"| {a} | {g} | {ps} | {num(mult(p) / BURNED)} | {num(mult(p, 100) / BURNED)} |" for a, g, ps, p in bs)
bond = ["| Attack | q = 1% | q = 5% | q = 20% | q = 100% |", "| --- | --- | --- | --- | --- |"]
for a in ("A1", "A3", "A3q", "A4", "A4b", "A4c", "A5"):
    bond.append(f"| {a}{', A2' if a == 'A1' else ''} | " + " | ".join("; ".join(f"{mult(pd(a, pl, r)):.1f}" for pl in ("D2", "S2")) for r in (.01, .05, .2, 1)) + " |")

# ---- whole requests
what = {"A1": "another model", "A2": "4-bit weights", "A3": "one layer swapped", "A3q": "Q, K, V of one layer", "A4": "one token", "A4b": "final row altered", "A4c": "attention output altered", "A5": "4-bit draft, replay"}
runs = {(r["provider"], r["found_by"]): r for r in C["e2e"]}
assert all(runs["honest", b]["fate"] == "paid" for b in ("sample", "audit")) and all(r["fate"] == ("slashed" if r["claim"] else "paid") for r in C["e2e"])
e2e = ["| Attack | Request in which a sample found it | Claim; first wrong step; gas | Found by an audit: claim; gas |", "| --- | --- | --- | --- |"]
for a, w in what.items():
    x, y = runs[a, "sample"], runs[a, "audit"]
    e2e.append(f"| {a} {w} | " + (f"{x['requests']} | {x['claim']}; {x['step']}; {M_(x['gas'])} M" if x["claim"] else f"none of {x['requests']} | none") + f" | {y['claim']}; {M_(y['gas'])} M |")

# ---- step rules that decided a tampering dispute
rules = lambda c: {r["step"] for r in c["S2"] if r["fate"] == "slashed"}  # noqa: E731
r1, r2 = rules(R("chain", "first_run")), rules(C)
assert len(r1 | r2) == 26
ruletext = "decided by all 26 rules" if len(r2) == 26 else f"decided by {len(r2)} of the 26 rules (the first run covered {', '.join(sorted(r1 - r2))} too)"

# ---- extrapolation
x = E["T=4096"]
names = {"7B": "7B", "32B": "32B", "70B class (72B)": "70B class (72B)"}
q = [("Committed bytes per cell; per token", lambda v: f"{v['bytes_per_cell']:,.0f}; {v['MB_per_token']:.2f} MB"), ("Column opening", lambda v: f"{v['column_KB']:.0f} KB"),
     ("One attention unit at mean t = 2,048", lambda v: f"{v['pair_KB_mean_t']:.0f} KB"), ("Default plan, whole request", lambda v: f"{v['request_KB'] / 1000:.1f} MB"),
     ("Column work; CPU time alone; in a batch of 32", lambda v: f"{v['column_GMAC']:.0f} G products; {v['column_s_single']:.2f} s; {v['column_s_batched']:.2f} s"),
     ("Weights a verifier holds, 10-bit packed", lambda v: f"{v['weights_GB_10bit']:.0f} GB"),
     ("Dispute from a root mismatch; transactions", lambda v: f"{v['gas_M']:.2f} M gas; {v['txs']}")]
extra = ["| Quantity | " + " | ".join(names.values()) + " |", "| --- |" + " --- |" * 3] + [f"| {n} | " + " | ".join(f(x[k]) for k in names) + " |" for n, f in q]
it = open(at("results", "ITERATIONS.md")).read()
it = it[it.index("| No. | Change"):it.index("\n## Smaller steps")].strip()
ntests = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"], cwd=ROOT, capture_output=True, text=True).stdout
ntests = re.search(r"(\d+) tests? collected", ntests).group(1)
g6, lt, a5 = A["A6"], I["light"], A["summary"]["A5/D"]
fl = R("calldata")
F = {"DATE": "2026-12-22", "FLOOR": f"{100 * fl['floor_share']:.0f}", "STEPFLOOR": f"{100 * (fl['by_transaction']['step']['gas'] / fl['by_transaction']['step']['floor'] - 1):.0f}", "NOISE": f"{100 * noise:.0f}",
     "NOISET": f"{100 * max(abs(total(T_) - total1(T_)) for T_ in (128, 512)):.1f}", "TOTAL128": f"{100 * total(128):.1f}%", "TOTAL512": f"{100 * total(512):.1f}%", "CQ128": f"{100 * share(128):.1f}%", "CQ512": f"{100 * share(512):.1f}%",
     "F1N": f"{R('fidelity')['F1 int16']['integers']:,}", "EA1": f"{100 * min(ea1):.2f}% to {100 * max(ea1):.2f}%", "SEPMIN": f"{min(sep):.0f}".replace("-", "−"), "SEPMAX": f"+{max(sep):.0f}",
     "S1OK": str(sum(good.values())), "S1N": str(sum(len(v) for v in req.values())), "S1H": str(len(req["v2"])), "VT": f"{1e3 * med(128, lambda r: r['D2']['t_verify']):.0f}",
     "B32": f"{U['v2']['column_ms_by_batch']['32']:.1f}", "EB1V2": f"{U['v2']['Eb1_ms']:.0f}", "OP128": f"{med(128, lambda r: r['D2']['bytes']) / 1000:.0f}", "OP512": f"{med(512, lambda r: r['D2']['bytes']) / 1000:.0f}",
     "GAS": M_(sm["Ed4_total"]["median"]), "TXS": str(sm["Ed4_total"]["txs"]), "GASC": M_(sm["Ed4_named_cell"]["median"]), "STEP": k_(sm["Ed1_worst"][0]), "STEPK": sm["Ed1_worst"][1], "STEPM": k_(sm["Ed2_median"]),
     "S2OK": str(sm["S2_slashed"]), "S2N": str(sm["S2_disputes"]), "S2T": str(sm["S2_tensors"]), "S2K": ruletext, "S3BAD": str(sum(r["fate"] != "kept" for r in C["S3"])), "MALN": str(len(C["malformed"])),
     "NPASS": str(sum(v == "PASS" for v in now.values())), "NTOT": str(len(now)), "NFAIL": str(sum(v == "FAIL" for v in now.values())), "CHANGED": changed, "NTESTS": ntests,
     "TABLE": table, "ATTACKS": att, "BOND": "\n".join(bond), "BONDSPEC": bondspec, "E2E": "\n".join(e2e), "ITER": it, "EXTRA": "\n".join(extra),
     **{f"BQ{int(100 * r)}": num(one(r)) for r in (.01, .05, .2, 1)}, "BN100": num(mult(KQ, 100) / BURNED), "A5B": num(mult(p16) / BURNED), "A5PS": f"{a5['p_s']:.2f}", "A5FOUR": f"{100 * float(np.mean([r['bad_units']['O'] for r in A['per_prompt']['v2']['A5']])) / 32:.1f}",
     "A5RATE": f"{100 * A['A5_16_prompts']['rate']:.1f}", "A8N": f"{sum(A['A8'][s]['total'] for s in req):,}", "A9": M_(sm["A9_provider_gas_max"]), "GRIND1": f"{abs(g6['v1']['difference']):.3f}", "GRIND2": f"{abs(g6['v2']['difference']):.3f}",
     "PRE1": f"{S['v1']['prefill_tok_s'] / 30:.1f}", "PRE2": f"{S['v2']['prefill_tok_s'] / 30:.1f}", "DEC1": f"{S['v1']['decode_tok_s'] / 4:.1f}", "DEC2": f"{S['v2']['decode_tok_s'] / 4:.1f}", "GRP": f"{100 * Q['per_group_mean']:.0f}",
     "SETTLE": k_(pay["settle_next_gas"]), "EQ": k_(C["A6iii"]["gas"]), "REV": k_(pay["reveal_gas"]), "REVGAS": f"{pay['reveal_gas']:,}", "REVTOK": "32",
     "GOPEN": k_(tx["open"]), "GREV": k_(tx["reveal"]), "GDESC": k_(tx["descend"]), "GTAPE": k_(tx["tape"]), "GROUND": k_(tx["reveal"] + tx["descend"]), "GTAPED": k_(tx["tape"] + tx["descend"]), "GLEAF": k_(tx["leaves"]), "GSTEP": k_(tx["step"]),
     "GCHECK": f"{E['T=128 check']['gas_M']:.2f}", "MB32": f"{x['32B']['MB_per_token']:.1f}",
     "OBITS": f"{mi['o_bits_on_wire']:.1f}", "KEYB": f"{mi['bytes_per_key_and_head_dim']:.2f}", "BW": f"{mi['column_bandwidth_GBps']:.0f}", "MACS": f"{mi['column_batched_GMACps']:.0f}",
     "LSTATE": f"{lt['state_bytes'] / 1e6:.2f}", "LOPEN": f"{lt['opening_bytes'] / 1e6:.2f}", "LFULL": f"{lt['full_opening_bytes'] / 1e6:.3f}", "LCHECK": f"{lt['check_ms']:.0f}", "LFCHECK": f"{lt['full_check_ms']:.0f}",
     "TAPES": str(D["tapes"]), "XSTEPS": f"{D['extreme_steps']:,}"}
for src, dst in (("REPORT.tmpl.md", "REPORT.md"), ("SPEC.tmpl.md", "SPEC.md")):
    t = open(at("docs", src)).read()
    for k, v in F.items():
        t = t.replace("{{" + k + "}}", v)
    assert "{{" not in t, re.findall(r"\{\{.*?\}\}", t)
    open(at(dst), "w").write(t)
    print(dst, len(t.split()), "words")
print({k: v for k, v in F.items() if len(v) < 60})
