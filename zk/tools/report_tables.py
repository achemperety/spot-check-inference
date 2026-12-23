"""The results table of REPORT.md, computed from bench/results/*.json against the thresholds of PREREGISTRATION.md (copied here as
numbers; the text of each threshold is in the pre-registration). Prints Markdown."""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = os.path.join(ROOT, "bench", "results")


def J(name):
    p = os.path.join(R, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


sv, pv, v1, gas, cov, det, hs, x3, p5, wa, tests = (J(n) for n in ("serving", "proving", "verify1", "gas", "coverage", "detection", "hashes",
                                                                   "x3_random", "p5_weights", "weight_audit", "tests"))
rows = []


def row(i, metric, pred, rule, value, ok):
    rows.append((i, metric, pred, rule, value, "reported" if ok is None else ("PASS" if ok else "FAIL")))


def serve(T):
    """Serving time of a request: the faster of the packed and the plain engine (the stricter denominator)."""
    return min(sv[f"{k} T={T}"]["request_s"] for k in ("packed", "plain"))


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    a, b = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (a * x + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return a, b, r2


# ---------------------------------------------------------------- 4.1 correctness and security
if pv:
    n_ok, n_bad = pv["columns_accepted"], pv["columns_rejected"]
    row("C1", "Honest columns of the 1.1B model rejected (T = 64, 128, 256, 512)", "0", "0", f"{n_bad} of {n_ok + n_bad}", n_bad == 0 and n_ok >= 24)
if cov:
    differ = sum(v for k, v in cov["reasons"].items() if "differs" in k)
    row("C2", "Keys and values recomputed by the prover against the engine's", "0 differ", "0", f"{differ} of {cov['rows_compared']:,} rows differ (all honest columns of C6 and C1)", differ == 0)
if tests:
    c3 = tests["c3"]
    row("C3", "False statements, tampered witnesses and proofs accepted, ≥ 40 kinds", "0", "0", f"{c3['accepted']} accepted, {c3['kinds']} kinds, {c3['cases']} cases", c3["accepted"] == 0 and c3["kinds"] >= 40)
    c4 = tests["c4"]
    row("C4", "Zero knowledge: (i) fresh mask per message; (ii) uniform values over ≥ 500 proofs", "holds", "holds", f"(i) {c4['masks']}; (ii) {c4['uniform']}", c4["masks"] == "holds" and c4["uniform"] == "holds")
    c5 = tests["c5"]
    row("C5", "Solidity and native verifier agree on every proof tried", "same", "same", f"{c5['agree']} of {c5['tried']} agree", c5["agree"] == c5["tried"])
if cov:
    share = len(cov["bad"]) / cov["columns"]
    row("C6", "Columns t ≥ 1 of 128 prompts × 256 tokens the circuit cannot express", "≤ 0.01%", "≤ 0.1%", f"{len(cov['bad'])} of {cov['columns']:,} = {100 * share:.4f}%", share <= 0.001)

# ---------------------------------------------------------------- 4.2 proving time
if pv and sv:
    p1, s128 = pv["P1"]["128"]["median_native_s"], serve(128)
    row("P1", "One column alone in a proof, T = 128, client profile", "1.2 s; 0.5× its request", "≤ 1.0× request", f"{p1:.3f} s = {p1 / s128:.3f}× the request ({s128:.2f} s)", p1 <= s128)
    B = sorted(int(b) for b in pv["P2"])
    a, b, r2 = fit(B, [pv["P2"][str(k)]["median_native_s"] for k in B])
    row("P2", "Each further column in the same proof (slope over 1, 2, 4, 8)", "0.35 s; 0.14× a request", "≤ 0.30× request", f"{a:.3f} s = {a / s128:.3f}× the request", a <= 0.30 * s128)
    dec, pre = min(sv[f"{k} T=128"]["decode_step_s"] for k in ("packed", "plain")), min(sv[f"{k} T=128"]["prefill_per_token_s"] for k in ("packed", "plain"))
    row("P3", "P1 against a decoded token; against a prefilled one", "19×; 285×", "reported", f"{p1 / dec:.0f}×; {p1 / pre:.0f}×", None)
    row("P4", "Peak memory of P1", "8 GB", "reported", f"{pv['peak_rss_gb_after_first_proof']:.1f} GB (whole process: model, packed weights, prover)", None)
if p5:
    row("P5", "One-time weight commitment", "5 min", "reported", f"{p5['seconds']:.0f} s, {p5['bytes_on_disk'] / 1e9:.1f} GB on disk; registration proof {p5['registration'][0]['bytes'] / 1e6:.2f} MB in {p5['registration'][0]['prove_s']:.1f} s, checked in {1e3 * p5['registration'][0]['check_s']:.0f} ms", None)

# ---------------------------------------------------------------- 4.3 size, verification, gas
if pv:
    s1 = pv["P1"]["128"]["median_bytes"]
    row("S1", "Proof size, client profile, one column, T = 128", "0.7 MB", "≤ 1.5 MB", f"{s1 / 1e3:.0f} KB", s1 <= 1.5e6)
    s2 = pv["chain"]["median_bytes"]
    row("S2", "Proof size, chain profile", "330 KB", "≤ 419 KB", f"{s2 / 1e3:.1f} KB (native); with key, rotary path and statement see G1", s2 <= 419e3)
if v1:
    cl = [v["median_s"] for k, v in v1.items() if k.startswith("client_T128")]
    row("V1", "Client's verification, one thread", "40 ms", "≤ 500 ms", f"{1e3 * np.median(cl):.1f} ms (T = 128; all T: {1e3 * min(v['median_s'] for v in v1.values() if isinstance(v, dict) and 'median_s' in v):.1f}–{1e3 * max(v['median_s'] for v in v1.values() if isinstance(v, dict) and 'median_s' in v):.1f} ms)", np.median(cl) <= 0.5)
if gas:
    real = [c["tx gas"] for c in gas["cases"] if c["case"].startswith("real")]
    tiny = [c["tx gas"] for c in gas["cases"] if c["case"].startswith("tiny")]
    row("G1", "One transaction checking one column proof of the 1.1B model through ERC-8535", "13.5 M", "≤ 16,777,216", f"{min(real) / 1e6:.2f}–{max(real) / 1e6:.2f} M ({len(real)} proofs)", max(real) <= 16_777_216)
    row("G2", "Same for the tiny test model (T = 64)", "6 M", "reported", f"{min(tiny) / 1e6:.2f}–{max(tiny) / 1e6:.2f} M", None)

# ---------------------------------------------------------------- 4.4 binding
if pv and sv:
    sh = {int(T): pv["B1"][T]["median_s"] / serve(int(T)) for T in pv["B1"]}
    row("B1", "Commitment while serving, native form, share of the request's serving time", "1.5%", "≤ 5% at every T",
        ", ".join(f"T={T}: {100 * v:.2f}%" for T, v in sorted(sh.items())), max(sh.values()) <= 0.05)
if hs and sv:
    row("B2", "Same under a plain Keccak tree; under a Poseidon2 tree", "0.08%; 0.6%", "reported",
        ", ".join(f"T={T}: {100 * hs[str(T)]['keccak_tree_s'] / serve(T):.3f}%; {100 * hs[str(T)]['poseidon2_tree_s'] / serve(T):.2f}%" for T in (64, 128, 256, 512)), None)
if hs and pv:
    nat = pv["B1"]["128"]["median_s"] + pv["P1"]["128"]["median_native_s"]
    pos = hs["128"]["poseidon2_tree_s"] + pv["P1"]["128"]["median_native_s"] + hs["128"]["poseidon2_proof_s"]
    kec = hs["128"]["keccak_tree_s"] + pv["P1"]["128"]["median_native_s"] + hs["128"]["keccak_proof_s"]
    row("B3", "Extra proving per column if the root is a Poseidon2 tree; a Keccak tree (lower bounds)", "0.5 s; 10 s", "commitment + 1 proof cheapest natively",
        f"+{hs['128']['poseidon2_proof_s']:.2f} s; +{hs['128']['keccak_proof_s']:.1f} s. Commitment + proof: native {nat:.3f} s, Poseidon2 ≥ {pos:.3f} s, Keccak ≥ {kec:.2f} s", nat <= min(pos, kec))

# ---------------------------------------------------------------- 4.5 scaling
if pv and sv:
    Ts = [64, 128, 256, 512]
    y = [pv["P1"][str(T)]["median_native_s"] for T in Ts]
    a, b, r2 = fit(Ts, y)
    row("X1", "Growth of P1 with the context: slope; P1(512) / P1(128)", "2 ms per token; 1.6", "ratio ≤ 3, R² ≥ 0.95", f"{1e3 * a:.2f} ms per token; ratio {y[3] / y[1]:.2f}; R² {r2:.3f}", y[3] / y[1] <= 3 and r2 >= 0.95)
    B = sorted(int(k) for k in pv["P2"])
    a2, b2, r22 = fit(B, [pv["P2"][str(k)]["median_native_s"] for k in B])
    row("X2", "Linearity in the number of proven columns", "R² ≥ 0.98", "R² ≥ 0.95", f"R² {r22:.4f} (intercept {b2:.3f} s, slope {a2:.3f} s)", r22 >= 0.95)
    rat = {T: pv["P1"][str(T)]["median_native_s"] / serve(T) for T in Ts}
    row("X4", "C(1) / serving time of the request, b = 1", "0.5 at every T", "≤ 1.0 at every T", ", ".join(f"T={T}: {v:.3f}" for T, v in rat.items()), max(rat.values()) <= 1.0)
    x5 = pv["X5"]["per_request_s"] / serve(128)
    row("X5", "The same with 8 requests per proof, T = 128", "0.16", "≤ 0.35", f"{x5:.3f} ({pv['X5']['median_native_s']:.2f} s per proof of 8)", x5 <= 0.35)
if x3 and pv:
    pred = x3.get("prediction_s")
    if pred:
        meas = pv["P1"]["128"]["median_native_s"]
        q = max(pred / meas, meas / pred)
        row("X3", "P1 of the 1.1B model from a formula fitted on models ≤ 0.1 G weights", "within 1.5×", "within 2×", f"predicted {pred:.3f} s, measured {meas:.3f} s: factor {q:.2f}", q <= 2)

# ---------------------------------------------------------------- 4.6 detection
if det:
    def p1(name):
        rs = [r for r in det["attacks"][name] if not r.get("skipped")]
        return sum(r["caught"] for r in rs) / sum(r["columns"] for r in rs), len(rs)
    names = list(det["attacks"])
    d1 = [p1(n) for n in names if n.split()[0] in ("A1", "A2", "A3", "A3q")]
    row("D1", "Another model; 4-bit weights; one layer swapped; Q, K, V of one layer swapped: p(1)", "1.00", "≥ 0.99", ", ".join(f"{v:.3f}" for v, _ in d1), min(v for v, _ in d1) >= 0.99)
    for i, key, lab in (("D2", "A4", "One generated token changed"), ("D3", "A4c", "One attention output altered")):
        n = next(n for n in names if n.split()[0] == key)
        v, k = p1(n)
        row(i, f"{lab}: p(1)", "0.0079", "within 0.01", f"{v:.4f} over {k} requests", abs(v - 0.0079) <= 0.01)
    for key, lab in (("A5", "4-bit draft, honest pass"), ("A5f", "float draft, honest pass")):
        n = next(n for n in names if n.split()[0] == key)
        v, k = p1(n)
        row("D4", f"{lab}: p(1)", "0.008–0.023", "inside", f"{v:.4f} over {k} requests", 0.008 <= v <= 0.023)

print("| ID | Metric | Prediction | PASS if | Measured | Verdict |\n| --- | --- | --- | --- | --- | --- |")
for r in rows:
    print("| " + " | ".join(str(x) for x in r) + " |")
