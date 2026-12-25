"""X3 and the extrapolation of REPORT.md section 7.

X3 (pre-registered): every part of the prover's time is fitted as a linear function of the size it scales with, on the random-weight
models of bench/x3_random.py (at most 0.1 G weights); the sum predicts the real model's P1.

Extrapolation (HYPOTHESIS by definition): the same per-part formulas, refitted with the real model included, applied to larger dense
models of the same family (64-wide heads, u = 512, the real model's parameters except where a model needs another weight code length),
together with formulas for proof size, gas, disk, memory and the weight commitment. Prints Markdown; writes bench/results/x3_fit.json.
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "py"))
R = os.path.join(ROOT, "bench", "results")

# part of the prover -> the size it scales with
PARTS = {"pass": "weights", "witness": "weights", "commit A2": "K", "gkr": "leaves", "stage1": "cells", "stage2 w/o pass": "cells",
         "commit A": "rowsA", "row fold": "rows", "functional": "rows", "requests": "request_cells", "rest": "one"}
PER_COLUMN = ("witness", "gkr", "stage1", "stage2 w/o pass", "commit A")      # parts that a further column in the same proof repeats

REAL = (9, 22, 2048, 5632, 32, 4, 32000)
BIG = {"7B": (9, 32, 4096, 14336, 64, 8, 32000), "32B": (9, 44, 8192, 22528, 128, 8, 128256), "70B": (9, 80, 8192, 28672, 128, 8, 128256),
       "500B": (9, 128, 16384, 65536, 256, 16, 128256)}
FIELD_BITS = 4 * math.log2(2**31 - 2**24 + 1)
CAP = 16_777_216


def nweights(dims):
    ub, L, d, f, H, KV, V = dims
    return L * (2 * d * d + 2 * KV * 64 * d + 3 * f * d) + 2 * V * d


def features(sh, weights, n, L, kvu, u):
    return dict(weights=weights, K=sh["weight_coeffs"], leaves=sh["leaves"], cells=sh["column_cells"] + sh["column_lookups"],
                rowsA=sh["rows_witness"], rows=sh["rows_witness"] + sh["rows_weights"], request_cells=n * L * kvu * u, one=1.0)


def parts(times, total):
    t = dict(times)
    p = {"pass": t.get("pass", 0), "witness": t.get("witness", 0), "commit A2": t.get("commit A2", 0), "gkr": t.get("gkr", 0), "stage1": t.get("stage1", 0),
         "stage2 w/o pass": t.get("stage2", 0) - t.get("pass", 0), "commit A": t.get("commit A", 0), "row fold": t.get("row fold", 0),
         "functional": t.get("functional", 0), "requests": t.get("requests", 0)}
    p["rest"] = total - sum(p.values())
    return p


def fit(rows):
    """per part: time = a * size (the constant part: its median)"""
    co = {}
    for k, f in PARTS.items():
        x = np.array([r["f"][f] for r in rows], float)
        y = np.array([r["p"][k] for r in rows], float)
        co[k] = float((x * y).sum() / (x * x).sum()) if f != "one" else float(np.median(y))
    return co


def predict(co, f, only=None):
    return sum(co[k] * f[PARTS[k]] for k in PARTS if only is None or k in only)


def request_rows(T, L, KV, p):
    """rows of the request matrix D (section 2.4): T - 1 positions with keys and values, whole positions per row, padD units of random
    cells per row, the smallest row length 2^lc with at most maxD rows"""
    per = L * 2 * KV * 64
    for lc in range(10, 30):
        ppr = ((1 << lc) - p["padD"] * 512) // per
        if ppr and -(-(T - 1) // ppr) <= p["maxD"]:
            return -(-(T - 1) // ppr)
    raise ValueError


def weight_queries(p, sh, lnw):
    """smallest qw that keeps the weight-code queries at 100 bits (same bound as core.security)"""
    far = 1 - 2 ** (-84 / p["qr"])
    per = -math.log2(sh["weight_bound"] / 2**lnw + far)
    return max(p["qw"], math.ceil((100 - p["gs"]) / per))


def proof_bytes(base, p, sh, q, rD, lnw, base_rows):
    """size formula: the measured proof of the real model plus the opened rows that grow (4 bytes per base row, 16 per extension row of A2),
    plus 26-byte nodes for the longer weight code and extra weight queries"""
    rA0, rW0, rD0, qw0 = base_rows
    grow = q["qs"] * (4 * (sh["rows_witness"] - rA0) + 16 * (sh["rows_weights"] - rW0)) + q["qD"] * 4 * (rD - rD0)
    wq = (q["qw_new"] - qw0) * (528 * 4 + 26 * (lnw - 5)) + q["qw_new"] * 26 * (lnw - 24)
    return base + grow + wq


def main():
    import spotzk as sz
    x3 = json.load(open(os.path.join(R, "x3_random.json")))
    pv = json.load(open(os.path.join(R, "proving.json")))
    sv = json.load(open(os.path.join(R, "serving.json")))
    p5 = json.load(open(os.path.join(R, "p5_weights.json")))
    gas = json.load(open(os.path.join(R, "gas.json")))
    small = []
    for name, d in x3.items():
        if name.startswith("_") or not isinstance(d, dict):
            continue
        L, KV, u = d["L"], d["KV"], 512
        kvu = 2 * KV * 64 // u
        for r in d["runs"]:
            small.append(dict(name=name, f=features(d["shape"], d["weights"], 127, L, kvu, u), p=parts(r["times"], r["native_s"]), total=r["native_s"]))
    co = fit(small)
    real_runs = pv["P1"]["128"]["runs"]
    p = dict(sz.PRESETS["real"], T=128)
    sh = sz.core.shape_only(REAL, p)
    W = nweights(REAL)
    f_real = features(sh, W, 127, 22, 1, 512)
    pred = predict(co, f_real)
    meas = float(np.median([r["native_s"] for r in real_runs]))
    real_parts = {k: float(np.median([parts(r["times"], r["native_s"])[k] for r in real_runs])) for k in PARTS}
    out = dict(coefficients=co, prediction_s=pred, measured_s=meas, factor=max(pred / meas, meas / pred), real_parts=real_parts,
               predicted_parts={k: co[k] * f_real[PARTS[k]] for k in PARTS})
    print("### X3\n\n| Part | scales with | predicted for 1.1B (s) | measured (s) |\n| --- | --- | --- | --- |")
    for k in PARTS:
        print(f"| {k} | {PARTS[k]} | {out['predicted_parts'][k]:.3f} | {real_parts[k]:.3f} |")
    print(f"| total | | {pred:.3f} | {meas:.3f} |\n")

    # ---- extrapolation (HYPOTHESIS)
    allr = small + [dict(name="real", f=f_real, p=parts(r["times"], r["native_s"]), total=r["native_s"]) for r in real_runs]
    co2 = fit(allr)
    serve = {T: min(sv[f"{k} T={T}"]["request_s"] for k in ("packed", "plain")) for T in (128, 512)}
    slope = pv["P2"]
    xs = np.array([1, 2, 4, 8], float)
    ys = np.array([slope[str(int(b))]["median_native_s"] for b in xs])
    M_real = float(np.polyfit(xs, ys, 1)[0])                      # measured per further column, T = 128
    peak = pv["peak_rss_gb_after_first_proof"] * 1e9
    cw_real, commit_real = p5["bytes_on_disk"], p5["seconds"]
    cl_real = float(np.median([r["bytes"] for r in real_runs]))
    ch_real = float(pv["chain"]["median_bytes"])
    exec_real = float(np.median([c["tx gas"] - 21000 - 16 * c["proof bytes"] for c in gas["cases"] if c["case"].startswith("real")]))
    pc = dict(sz.PRESETS["real"], T=128)
    pch = dict(sz.PRESETS["real-chain"], T=128)
    rD_real = request_rows(128, 22, 4, pc)
    base_rows = (sh["rows_witness"], sh["rows_weights"], rD_real, pc["qw"])
    per_col_real = predict(co2, f_real, PER_COLUMN)
    ext = {}
    for name, dims in {"1.1B": REAL, **BIG}.items():
        ub, L, d, f_, H, KV, V = dims
        Wb = nweights(dims)
        for T in (128, 512):
            shb = sz.core.shape_only(dims, dict(pc, T=T, lnw=40), key=False)      # sizes only: no key exists for 7B at T = 512 or for the wider models (PROTOCOL.md 7.3)
            lnw = 24 if name == "1.1B" else math.ceil(math.log2(shb["weight_coeffs"])) + 2
            fb = features(shb, Wb, T - 1, L, 2 * KV * 64 // 512, 512)
            p1 = predict(co2, fb) if name != "1.1B" else float(np.median([r["native_s"] for r in pv["P1"][str(T)]["runs"]]))
            M = M_real * predict(co2, fb, PER_COLUMN) / per_col_real
            F = p1 - M
            sv_T = Wb / W * serve[T]
            rD = request_rows(T, L, KV, pc)
            q_cl = dict(qs=pc["qs"], qD=pc["qD"], qw_new=weight_queries(pc, shb, lnw))
            q_ch = dict(qs=pch["qs"], qD=pch["qD"], qw_new=weight_queries(pch, shb, lnw))
            s_cl = proof_bytes(cl_real, pc, shb, q_cl, rD, lnw, base_rows) if T == 128 else None
            s_ch = proof_bytes(ch_real, pch, shb, q_ch, rD, lnw, (base_rows[0], base_rows[1], base_rows[2], pch["qw"])) if T == 128 else None
            reg_short = FIELD_BITS - math.ceil(math.log2(shb["weight_coeffs"]))
            cols = min(T - 2, 508)                                      # challengeable columns: 126 at T = 128, t <= 508 at T = 512
            nproofs = lambda k: -(-k // 64)                             # at most 64 columns per proof, each proof uses one random row (mD)
            full = nproofs(cols) * F + cols * M
            k99 = math.ceil(0.99 * cols)
            e = dict(weights=Wb, T=T, lnw=lnw, P1_s=p1, F_s=F, M_s=M, serving_s=sv_T, ratio=p1 / sv_T, full_s=full, full_ratio=full / sv_T,
                     k99_single_edit=k99, k99_cost_ratio_to_full=(nproofs(k99) * F + k99 * M) / full, proofs_for_all_columns=nproofs(cols),
                     rows_witness=shb["rows_witness"], rows_weights=shb["rows_weights"], weight_coeffs=shb["weight_coeffs"],
                     request_rows=rD, qw_client=q_cl["qw_new"], qw_chain=q_ch["qw_new"], registration_short_bits=reg_short,
                     registration_grinding_needed=max(0, math.ceil(100 - reg_short)),
                     codeword_bytes=cw_real * 2 ** (lnw - 24), commit_s=commit_real * 2 ** (lnw - 24), prover_memory_bytes=peak * Wb / W,
                     renewal_after_proofs=(65536 - 4000) // q_cl["qw_new"])
            e["renewal_s_per_proof"] = e["commit_s"] / e["renewal_after_proofs"]
            if s_cl:
                e.update(client_bytes=s_cl, chain_bytes=s_ch, chain_floor_7623=40 * s_ch, chain_floor_7976=64 * s_ch,
                         chain_gas_lower=21000 + 16 * s_ch + exec_real, fits_one_tx=(max(40 * s_ch, 21000 + 16 * s_ch + exec_real) <= CAP))
            ext[f"{name} T={T}"] = e
    out.update(extrapolation=ext, coefficients_with_real=co2, M_real=M_real, exec_gas_real=exec_real)

    print("### Extrapolation (HYPOTHESIS)\n")
    print("| Model | weights | T | P1 (s) | serving (s) | P1 / serving | F (s) | M per column (s) | all columns / serving | 99% on one edit / all |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for k, v in ext.items():
        print(f"| {k.split()[0]} | {v['weights'] / 1e9:.1f} G | {v['T']} | {v['P1_s']:.1f} | {v['serving_s']:.1f} | {v['ratio']:.3f} | {v['F_s']:.2f} | {v['M_s']:.3f} | "
              f"{v['full_ratio']:.2f} | {v['k99_cost_ratio_to_full']:.3f} |")
    print("\n| Model | weight code 2^lnw | qw (client, chain) | registration degree check (bits) | codeword on disk | commitment (one-time) | renewal after | renewal per proof | prover memory |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for k, v in ext.items():
        if v["T"] != 128:
            continue
        print(f"| {k.split()[0]} | 2^{v['lnw']} | {v['qw_client']}, {v['qw_chain']} | {v['registration_short_bits']:.1f} (+{v['registration_grinding_needed']} bits of grinding) | "
              f"{v['codeword_bytes'] / 1e12:.2f} TB | {v['commit_s'] / 3600:.2f} h | {v['renewal_after_proofs']} proofs | {v['renewal_s_per_proof']:.2f} s | {v['prover_memory_bytes'] / 1e9:.0f} GB |")
    print("\n| Model | rows of A, A2, D | client proof | chain proof | calldata floor, EIP-7623 (40/byte) | EIP-7976 (64/byte) | 16/byte + execution of 1.1B | one transaction? |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for k, v in ext.items():
        if v["T"] != 128:
            continue
        print(f"| {k.split()[0]} | {v['rows_witness']}, {v['rows_weights']}, {v['request_rows']} | {v['client_bytes'] / 1e3:.0f} KB | {v['chain_bytes'] / 1e3:.0f} KB | "
              f"{v['chain_floor_7623'] / 1e6:.1f} M | {v['chain_floor_7976'] / 1e6:.1f} M | ≥ {v['chain_gas_lower'] / 1e6:.1f} M | {'yes' if v['fits_one_tx'] else 'no'} |")
    json.dump(out, open(os.path.join(R, "x3_fit.json"), "w"), indent=1)
    x3["prediction_s"] = pred
    json.dump(x3, open(os.path.join(R, "x3_random.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
