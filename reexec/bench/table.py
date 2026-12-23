"""Builds results/RESULTS.md: every pre-registered metric against its prediction, for v1 as registered and for v2 final."""
import json, os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
J = {k: json.load(open(os.path.join(ROOT, "results", "final", k + ".json"))) for k in ("system", "units", "chain", "attacks", "fidelity", "determinism", "sparsity", "iterations", "safety")}
med = lambda x: float(np.median(x))  # noqa: E731
rows = []


def add(i, metric, pred, rule, a, b, pa=None, pb=None, note=""):
    v = lambda p: "" if p is None else ("PASS" if p else "**FAIL**")  # noqa: E731
    rows.append((i, metric, pred, rule, a, v(pa), b, v(pb), note))


def req(s, T, f):
    return med([f(r) for r in J["system"][s]["requests"] if r["T"] == T])


S, U, C, A = J["system"], J["units"], J["chain"], J["attacks"]
sm = C["summary"]
f1 = {k: sum(v["mismatches"].values()) for k, v in J["fidelity"].items() if k.startswith("F1")}
n1 = J["fidelity"]["F1 int16"]["integers"]
add("F1", "Engine against the harness simulator, 1.1B", "identical", "every integer equal", f"{f1['F1 int16']} of {n1:,} differ", f"{f1['F1 packed + digits']} of {n1:,} differ", f1["F1 int16"] == 0, f1["F1 packed + digits"] == 0)
f2 = J["fidelity"]["F2"]["2048"]
add("F2", "Reciprocal-RMS rule against the float formula", "0 mismatches", "0", f"{f2['mismatches']} of {f2['boundary'] + f2['random']:,}", "same rule", f2["mismatches"] == 0, f2["mismatches"] == 0)
P = {"v1": ("D", "S"), "v2": ("D2", "S2")}
rej = {s: sum(not (r["accept"] and r["reexec_ok"] and all(r[p]["ok"] for p in P[s])) for r in S[s]["requests"]) for s in P}
add("S1", "Honest requests rejected (both plans and full re-execution)", "0", "0", f"{rej['v1']} of {len(S['v1']['requests'])}", f"{rej['v2']} of {len(S['v2']['requests'])}", rej["v1"] == 0, rej["v2"] == 0)
add("S2", "Cheating provider slashed, one dispute per tampered tensor", "all", "all, at least 10 kinds", "no contracts", f"{sm['S2_slashed']} of {sm['S2_disputes']}, {sm['S2_tensors']} tensors, {sm['S2_step_kinds']} step kinds", None, sm["S2_slashed"] == sm["S2_disputes"] and sm["S2_tensors"] >= 10)
s3 = sum(x["fate"] != "kept" for x in C["S3"])
add("S3", "Honest provider slashed in 5 false challenges", "0", "0", "no contracts", f"{s3} of {len(C['S3'])}", None, s3 == 0)
add("S4", "Deadlines: the party that misses its move loses", "pass", "pass", "no contracts", f"{sum(x['ok'] for x in C['S4'])} of {len(C['S4'])} waiting states", None, all(x["ok"] for x in C["S4"]) and C["pay"]["silent_provider_slashed"])
ov = {s: {T: S[s]["separate"][str(T)] for T in (64, 128, 256, 512)} for s in P}
fm = lambda s, k: " / ".join(f"{100 * ov[s][T][k]:.2f}" for T in ov[s]) + " %"  # noqa: E731
ok = {s: max(ov[s][T]["overhead_within"] for T in ov[s]) <= .03 for s in P}
add("Ea1", "Commitment overhead at T = 64 / 128 / 256 / 512, within a run", "1.0% (0.4 to 3)", "≤ 3% everywhere", fm("v1", "overhead_within"), fm("v2", "overhead_within"), ok["v1"], ok["v2"], "separate runs: v1 " + fm("v1", "overhead_separate") + "; v2 " + fm("v2", "overhead_separate"))
add("Ea2", "Commitment throughput, 2 threads", "1.5 GB/s (0.8 to 2.5)", "≥ 0.6", f"{S['v1']['commit_GBps']:.2f}", f"{S['v2']['commit_GBps']:.2f}", S["v1"]["commit_GBps"] >= .6, S["v2"]["commit_GBps"] >= .6, "bytes hashed per cell: 13,440 against 3,284")
add("Ea3", "Speed without commitment, T = 128: prefill; decode, tokens/s", "30 (12 to 60); 4 (2 to 8)", "reported", f"{S['v1']['prefill_tok_s']:.0f}; {S['v1']['decode_tok_s']:.1f}", f"{S['v2']['prefill_tok_s']:.0f}; {S['v2']['decode_tok_s']:.1f}")
u1, u2 = U["v1"], U["v2"]
add("Eb1", "PM check, warm; v2: whole column of 22 cells", "12 ms (5 to 25)", "≤ 40 ms", f"{u1['Eb1_ms']:.1f} ms", f"{u2['Eb1_ms']:.1f} ms; {u2['Eb1_ms_per_cell']:.1f} ms per cell", u1["Eb1_ms"] <= 40, u2["Eb1_ms"] <= 40, "v2 literal reading, see DEVIATIONS no. 8")
add("Eb2", "A check at t = 510", "2.5 ms (1 to 6)", "≤ 10 ms", f"{u1['Eb2_ms']:.1f} ms", f"{u2['Eb2_ms']:.1f} ms", u1["Eb2_ms"] <= 10, u2["Eb2_ms"] <= 10)
add("Eb3", "O check", "18 ms (8 to 35)", "≤ 60 ms", f"{u1['Eb3_ms']:.1f} ms", f"{u2['Eb3_ms']:.1f} ms", u1["Eb3_ms"] <= 60, u2["Eb3_ms"] <= 60)
vt = {s: req(s, 128, lambda r: r[P[s][0]]["t_verify"]) for s in P}
sh = {s: req(s, 128, lambda r: r[P[s][0]]["t_verify"] / (r["t_infer"] + r["t_commit"])) for s in P}
add("Eb4", "Verifier time per request, default plan, T = 128", "0.13 s", "≤ 0.4 s and ≤ 5% of the provider's time", f"{vt['v1']:.3f} s, {100 * sh['v1']:.1f}%", f"{vt['v2']:.3f} s, {100 * sh['v2']:.1f}%", vt["v1"] <= .4 and sh["v1"] <= .05, vt["v2"] <= .4 and sh["v2"] <= .05)
r5 = {s: req(s, 512, lambda r: r[P[s][0]]["t_verify"]) / req(s, 64, lambda r: r[P[s][0]]["t_verify"]) for s in P}
add("Eb5", "Same, T = 512 divided by T = 64", "1.05", "≤ 1.5", f"{r5['v1']:.2f}", f"{r5['v2']:.2f}", r5["v1"] <= 1.5, r5["v2"] <= 1.5)
add("Eb6", "Linear fit of verifier time against PM units; v2: columns", "R² ≥ 0.98", "R² ≥ 0.95", f"{u1['Eb6']['r2']:.4f}", f"{u2['Eb6']['r2']:.4f}", u1["Eb6"]["r2"] >= .95, u2["Eb6"]["r2"] >= .95)
k = {s: (req(s, 128, lambda r: r["t_reexec"] / r["t_infer"]), req(s, 512, lambda r: r["t_reexec"] / r["t_infer"])) for s in P}
add("Eb7", "κ, re-execution / provider time, at 96+32; 480+32", "0.40 (0.25 to 0.7); 0.75 (0.5 to 1.0)", "≤ 1.0; ≤ 1.1", *(f"{k[s][0]:.2f}; {k[s][1]:.2f}" for s in P), *(k[s][0] <= 1 and k[s][1] <= 1.1 for s in P))
KB = 1000
add("Ec1", "PM opening, T = 128; v2: whole column", "11 KB", "≤ 16 KB", f"{u1['Ec1_bytes'] / KB:.1f} KB", f"{u2['Ec1_bytes'] / KB:.1f} KB; {u2['Ec1_bytes_per_cell'] / KB:.1f} KB per cell", u1["Ec1_bytes"] <= 16384, u2["Ec1_bytes"] <= 16384, "v2 literal reading, see DEVIATIONS no. 8")
add("Ec2", "A opening as a function of t", "7.5 KB + 0.17 KB per token", "≤ 0.25 KB per token, ≤ 140 KB at the end", *(f"{u['Ec2_fit']['intercept'] / KB:.1f} KB + {u['Ec2_fit']['slope'] / KB:.3f} KB per token; {u['Ec2_max_at_510'] / KB:.0f} KB max at t = 510" for u in (u1, u2)), *(u["Ec2_fit"]["slope"] <= 250 and u["Ec2_max_at_510"] <= 140000 for u in (u1, u2)))
add("Ec3", "Reduction of the A opening against the naive form, t = 510", "8×", "≥ 4×", f"{u1['Ec3_ratio_1p5KB']:.1f}×", f"{u2['Ec3_ratio_1p5KB']:.1f}×", u1["Ec3_ratio_1p5KB"] >= 4, u2["Ec3_ratio_1p5KB"] >= 4, f"with one path per leaf: {u1['Ec3_ratio_path_per_leaf']:.0f}× and {u2['Ec3_ratio_path_per_leaf']:.0f}×")
add("Ec4", "O opening", "6.5 KB", "≤ 8 KB", f"{u1['Ec4_bytes'] / KB:.1f} KB", f"{u2['Ec4_bytes'] / KB:.1f} KB", u1["Ec4_bytes"] <= 8192, u2["Ec4_bytes"] <= 8192)
o5 = {s: req(s, 512, lambda r: r[P[s][0]]["bytes"]) for s in P}
add("Ec5", "All openings of one request, default plan, T = 512", "190 KB", "≤ 250 KB", f"{o5['v1'] / KB:.0f} KB", f"{o5['v2'] / KB:.0f} KB", o5["v1"] <= 256000, o5["v2"] <= 256000)
q = J["sparsity"]
add("Ec6", "Share of prefix keys with a non-zero probability, t ≥ 256", "0.35 (0.15 to 0.6)", "reported", f"{q['per_head_mean']:.2f} per head; {q['per_group_mean']:.2f} for any of the group's 8 heads", "same function")
add("Ed1", "Gas of the step transaction, worst kind", "190k (130k to 320k)", "≤ 400k", "no contracts", f"{sm['Ed1_worst'][0] / 1000:.0f}k ({sm['Ed1_worst'][1]})", None, sm["Ed1_worst"][0] <= 400000)
add("Ed2", "Same, median over step kinds", "120k", "≤ 200k", "no contracts", f"{sm['Ed2_median'] / 1000:.0f}k", None, sm["Ed2_median"] <= 200000)
add("Ed3", "Execution gas, one 128-byte leaf 12 levels up", "9k (5k to 15k)", "≤ 20k", "same check", f"{C['Ed3_exec_gas'] / 1000:.1f}k", None, C["Ed3_exec_gas"] <= 20000)
e4 = sm["Ed4_total"]
add("Ed4", "Whole dispute, both parties, T = 128; transactions", "1.6 M (1.0 to 2.6 M); 24", "≤ 3.0 M; ≤ 30", "no contracts", f"{e4['median'] / 1e6:.2f} M (max {e4['max'] / 1e6:.2f} M); {e4['txs']}", None, e4["max"] <= 3e6 and e4["txs"] <= 30, f"with the cell already named by a sample: {sm['Ed4_named_cell']['median'] / 1e6:.2f} M, {sm['Ed4_named_cell']['txs']} transactions")
g = C["pay"]["settle_next_gas"]
add("Ed5", "Gas per request without a dispute; one channel settlement", "0; 70k (45k to 110k)", "0; ≤ 150k", "no contracts", f"0; {g / 1000:.0f}k", None, g <= 150000)
pred = {"A1": (1, 1), "A2": (1, 1), "A3": (.244, 1), "A4": (.125, 1), "A4b": (.0014, .0078), "A5": (.15, .73), "A3q": (.244, 1), "A4c": (.0002, .0004)}
pred2 = {"A1": (1, 1), "A2": (1, 1), "A3": (1, 1), "A3q": (.089, .173), "A4": (.125, 1), "A4b": (.0079, .0079), "A4c": (.0002, .0004), "A5": (.15, .73)}
names = {"A1": "model substitution", "A2": "4-bit weights everywhere", "A3": "one layer swapped for 4-bit", "A3q": "extra: Q, K, V of one layer swapped", "A4": "one token changed", "A4b": "last local row altered to flip a token",
         "A4c": "extra: one attention output altered to flip a token", "A5": "float draft, then replay"}
att = []
for a in ("A1", "A2", "A3", "A3q", "A4", "A4b", "A4c", "A5"):
    line = [a, names[a]]
    for s, pr in (("v1", pred), ("v2", pred2)):
        for j, pl in enumerate(P[s]):
            x = A["summary"][f"{a}/{pl}"]
            good = x["ci95"][0] <= pr[a][j] <= x["ci95"][1] or abs(x["p_s"] - pr[a][j]) <= .03
            line += [f"{pr[a][j]:g}", f"{x['p_s']:.4g}", good]
    att.append(line)
bad = lambda i: [l[0] for l in att if not (l[2 + i] and l[5 + i])]  # noqa: E731
v1bad = [l[0] for l in att if not (l[4] and l[7])]
v2bad = [l[0] for l in att if not (l[10] and l[13])]
add("Ee1", "Detection per attack against its prediction, 8 attacks × 2 plans", "tables below", "inside the 95% interval or within 0.03", f"{sum(l[4] + l[7] for l in att)} of 16; off: {', '.join(v1bad) or 'none'}", f"{sum(l[10] + l[13] for l in att)} of 16; off: {', '.join(v2bad) or 'none'}", not v1bad, not v2bad, "A5 under the default plans is caught more often than predicted")
add("Ee2", "Bond multiple", "table", "reported", "below", "below")
g6 = A["A6"]
eq = C["A6iii"]["slashed"]
add("A6", "Grinding: (i) evasion with a provider-chosen salt; (ii) best of 64 roots against no grinding; (iii) two receipts", "≥ 0.99; ≤ 0.02; slashed", "as predicted", *(f"{g6[s]['strawman_evasion']:.2f}; {abs(g6[s]['difference']):.3f}; {'slashed' if eq else 'kept'}" for s in P), *(g6[s]["strawman_evasion"] >= .99 and abs(g6[s]["difference"]) <= .02 and eq for s in P))
p7 = C["pay"]
add("A7", "Client withholds the seed or disputes late", "provider paid, never slashed", "as predicted", "no contracts", "paid in full, not slashed, client's bond lost", None, p7["paid_exact"] and not p7["seed_withheld"]["slashed"] and p7["seed_withheld"]["client_dispute"] == "kept")
add("A8", "Malformed openings rejected, 8 classes × 100", "800 of 800", "800 of 800", *(f"{A['A8'][s]['total']} of 800" for s in P), *(A["A8"][s]["total"] == 800 for s in P))
add("A9", "False challenge: provider wins; its gas; challenger loses the bond", "≤ 0.9 M", "as predicted", "no contracts", f"5 of 5; {sm['A9_provider_gas_max'] / 1e6:.2f} M max; bond lost", None, all(x["fate"] == "kept" and x["provider_won_bond"] for x in C["S3"]) and sm["A9_provider_gas_max"] <= 9e5)
add("A10", "Other output served than committed", "detected every time; forced reveal", "as predicted", f"{A['A10_offchain']['rejected']} of {A['A10_offchain']['tries']} off-chain", f"{A['A10_offchain']['rejected']} of {A['A10_offchain']['tries']} off-chain; reveal recovers the output, silence is slashed", A["A10_offchain"]["rejected"] == A["A10_offchain"]["tries"], p7["revealed_tokens_match"] and p7["silent_provider_slashed"])
D = J["determinism"]
for i, t, kk in (("D1", "Five repeated runs", "D1"), ("D2", "1 thread against 2", "D2"), ("D3", "gcc AVX-512, gcc SSE2 only, clang", "D3")):
    add(i, t + ": tokens and roots", "identical", "identical", "identical" if D[kk]["identical"] else "differ", "identical" if D[kk]["identical"] else "differ", D[kk]["identical"], D[kk]["identical"])
add("D4", "Independent implementation (numpy simulator)", "identical", "identical", "same as F1", "same as F1", f1["F1 int16"] == 0, f1["F1 packed + digits"] == 0)
add("D5", "Dot products in random term order, 10,000 rows", "identical", "identical", f"{D['D5']['different']} differ", f"{D['D5']['different']} differ", D["D5"]["different"] == 0, D["D5"]["different"] == 0)
out = ["# Results against the pre-registration", "", "Generated by `bench/table.py` from `results/final/*.json`. v1 is the design as registered, v2 the final design. KB = 1,000 bytes; thresholds in KB are read as 1,024.", "",
       "| ID | Metric | Prediction | PASS if | v1 measured | v1 | v2 measured | v2 | Note |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
out += ["", "## Detection by sampling alone (p_s), T = 128, mean of four prompts", "", "Predictions for v1: pre-registration section 3.4 and, for the two extra attacks, the second registration in DEVIATIONS.md. Predictions for v2: second registration.", "",
        "| Attack | What the provider does | v1 D: predicted | measured | v1 S: predicted | measured | v2 D2: predicted | measured | v2 S2: predicted | measured |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for l in att:
    c = lambda i: f"{l[i]}{'' if l[i + 1] else ' **FAIL**'}"  # noqa: E731
    out.append(f"| {l[0]} | {l[1]} | {l[2]} | {c(3)} | {l[5]} | {c(6)} | {l[8]} | {c(9)} | {l[11]} | {c(12)} |")
a5 = A["A5_16_prompts"]
out += ["", f"A5 on 16 prompts: the integer model rejects {100 * a5['rate']:.1f}% of the float model's tokens; p_s = {a5['p_s_D']:.2f} (4 output checks) and {a5['p_s_S']:.2f} (all 32).", "",
        "## Bond multiple B / G = n / (1 − (1 − p)^n), p = 1 − (1 − p_s)(1 − q), n = 1 and n = 100", "", "| Attack | Plan | q = 0.01 | q = 0.05 | q = 0.2 | q = 1 |", "| --- | --- | --- | --- | --- | --- |"]
bm = lambda p, n: n / (1 - (1 - p) ** n)  # noqa: E731
for a in ("A1", "A3", "A3q", "A4", "A4b", "A4c", "A5"):
    for pl in ("D", "S", "D2", "S2"):
        ps = A["summary"][f"{a}/{pl}"]["p_s"]
        out.append(f"| {a} | {pl} | " + " | ".join(f"{bm(1 - (1 - ps) * (1 - qq), 1):.1f}; {bm(1 - (1 - ps) * (1 - qq), 100):.0f}" for qq in (.01, .05, .2, 1)) + " |")
open(os.path.join(ROOT, "results", "RESULTS.md"), "w").write("\n".join(out) + "\n")
fails = [(r[0], "v1" if "FAIL" in r[5] else "", "v2" if "FAIL" in r[7] else "") for r in rows if "FAIL" in r[5] + r[7]]
json.dump({"rows": rows, "fails": fails, "attacks": att}, open(os.path.join(ROOT, "results", "final", "table.json"), "w"), indent=1, default=str)
print("\n".join(out[5:7 + len(rows)])); print("FAIL:", fails)
