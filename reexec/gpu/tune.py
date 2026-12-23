"""One tuning round without anybody watching. The card sits at its power limit and slows down as it gets warmer, so numbers taken one after
the other cannot be compared: here every comparison goes round, each candidate once per round, and medians over the rounds decide.
  1. every compiled matrix kernel for every matrix, in decode steps and in a prefill: the fastest exact FP16 one, the fastest int8 one and
     the fastest plain FP16 one for each matrix;
  2. whole jobs with one setting changed: warps per head group, chunk of rows, read-ahead; what gains at least 0.3% is kept;
  3. the settings of gpu/settings.json against the choice, then all configurations with the choice, and where the time goes.
Everything measured goes to --out; "set" in it is the choice. Exploratory: the verdicts come from final.py on a frozen commit.

  python gpu/tune.py --lib L --model M --tokens T --dev 0 --out tune.json"""
import argparse
import json

import numpy as np

from speed import G, B, Exact, Smi, summary

SMALL = [(0, 1, 2, 4, 1, 1, 3), (0, 1, 2, 2, 1, 1, 3), (0, 1, 2, 1, 1, 4, 3), (0, 1, 2, 2, 1, 4, 3),
         (1, 1, 2, 2, 1, 4, 3), (1, 1, 2, 4, 1, 4, 3),
         (1, 2, 2, 4, 1, 1, 3), (1, 2, 2, 2, 1, 1, 3), (1, 2, 2, 1, 1, 4, 3), (1, 2, 2, 2, 1, 4, 3), (1, 2, 2, 1, 1, 2, 3), (1, 2, 2, 2, 1, 2, 3),
         (1, 2, 2, 4, 1, 1, 4), (1, 2, 2, 2, 1, 1, 4), (1, 2, 2, 1, 1, 4, 4), (1, 2, 2, 2, 1, 4, 4), (1, 2, 2, 2, 1, 2, 4),
         (1, 4, 2, 2, 1, 1, 4), (1, 4, 2, 1, 1, 1, 4), (1, 4, 2, 1, 1, 2, 4), (1, 4, 2, 1, 1, 4, 4), (1, 4, 2, 2, 1, 1, 0), (1, 4, 2, 1, 1, 1, 0), (1, 4, 2, 1, 1, 2, 0), (1, 4, 2, 1, 1, 4, 0),
         (2, 1, 2, 4, 1, 1, 3), (2, 1, 2, 1, 1, 4, 3), (2, 1, 2, 2, 1, 4, 3)]
LARGE = [(0, 2, 2, 4, 2, 1, 0), (0, 2, 2, 4, 2, 1, 3),
         (1, 2, 4, 4, 2, 1, 0), (1, 2, 4, 4, 1, 1, 0), (1, 4, 4, 4, 2, 1, 5), (1, 4, 4, 4, 1, 1, 5), (1, 4, 4, 2, 2, 1, 5),
         (2, 2, 4, 4, 2, 1, 0), (2, 2, 4, 4, 2, 1, 1)]
KINDS = ("qkv", "o", "gu", "d", "lm")


def main():
    ap = argparse.ArgumentParser()
    for k in ("lib", "model", "tokens", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    x = Exact(a.lib, a.model, a.tokens, a.dev, formats=7)
    log = {"build": x.g.lib.ivg_build().decode(), "steps": []}

    def save():
        json.dump(log, open(a.out, "w"), indent=1)

    def note(what, **k):
        log["steps"].append({"what": what, **k})
        print(what, json.dumps(k)[:900], flush=True)
        save()

    def split(n, T=None):
        """seconds per kernel of one job with n tokens; every kernel followed by a wait"""
        x.g.capture(True); x.g.profile(True)
        x.g.job(x.prompts[:, :T], n, roots=True)
        p = x.g.profile_read()
        x.g.profile(False)
        return {k: v[0] for k, v in p.items()}

    def kernels(what, cands, which, measure):
        """median seconds per matrix for every candidate"""
        got = {v: [] for v in cands}
        for r in range(a.rounds + 1):                   # the first round only warms up
            for v in cands:
                x.configure({which: v})
                s = measure()
                if r:
                    got[v].append(s)
        out = {v: {k: float(np.median([s[k] for s in g])) for k in g[0]} for v, g in got.items()}
        for v in cands:
            note(what, kernel=v, ms={k: round(1e3 * s, 4) for k, s in out[v].items()})
        return out

    def decode():                                       # short prompts: the matrix kernels do not depend on the length
        one, job = split(1, 32), split(G, 32)
        return {k: (job["gemm_" + k] - one["gemm_" + k]) / (G - 1) for k in KINDS}

    def jobs(what, cands):
        """whole jobs in turns; cands {name: (settings, configuration)}. Medians, and the median of J relative to the first candidate"""
        got, smi = {k: [] for k in cands}, {}
        for r in range(a.rounds + 1):
            for k, (c, config) in cands.items():
                x.configure(c)
                m = Smi(a.dev, ms=100)
                p = x.pair(config)
                m = m.stop()
                if r:
                    got[k].append(p); smi.setdefault(k, []).append([m["clock_mhz"][1], m["power_w"][1], m["temp_c"][1]])
        first, out = np.array(got[next(iter(cands))]), {}
        for k in cands:
            g = np.array(got[k])
            out[k] = {**summary({"P": g[:, 0], "J": g[:, 1]}), "J_ratio": float(np.median(g[:, 1] / first[:, 1])), "P_ratio": float(np.median(g[:, 0] / first[:, 0]))}
            note(f"{what}: {k}", **out[k], clock_power_temp=np.median(smi[k], axis=0).tolist())
        return out

    def times(what, c):
        x.configure(c)
        q = [(split(1), split(G)) for _ in range(4)][1:]
        one, job = ({k: float(np.median([r[i][k] for r in q])) for k in q[0][i]} for i in (0, 1))
        note(f"time split, prefill (ms), {what}", split={k: round(1e3 * s, 3) for k, s in sorted(one.items(), key=lambda t: -t[1])}, total=round(1e3 * sum(one.values()), 1))
        d = {k: job[k] - one.get(k, 0) for k in job}
        note(f"time split, decode (ms per step), {what}", split={k: round(1e3 * s / (G - 1), 4) for k, s in sorted(d.items(), key=lambda t: -t[1])}, total=round(1e3 * sum(d.values()) / (G - 1), 3))

    x.configure({}); x.pair("E2")
    dec = kernels("decode, kernel (ms per step)", SMALL, "small", decode)
    pre = kernels("prefill, kernel (ms)", LARGE, "large", lambda: {k: s for k, s in ((k, v) for q in [split(1)] for k, v in ((k, q["gemm_" + k]) for k in KINDS[:4]))})

    def best(ar):
        s, l = [v for v in SMALL if v[0] in ar], [v for v in LARGE if v[0] in ar]
        return {"small": {k: min(s, key=lambda v: dec[v][k]) for k in KINDS}, "large": {k: min(l, key=lambda v: pre[v][k]) for k in KINDS[:4]} | {"lm": l[0]}}
    cur = best((1,))                                    # one arithmetic for all, so that the weights are on the card only once
    note("fastest kernels", set=cur)
    s, cands = x.g.set, {"fastest kernels": (cur, "E2")}
    for key, vals in (("attn", (1, 2, 4)), ("chunk", (1024, 2048, 3072, 4096)), ("pre", [{k: v for k in ("qkv", "gu", "lm")} | {"d": 2 * v} for v in (0, 256, 768)])):
        for v in vals:
            if v != s[key]:
                cands[f"{key} = {json.dumps(v)}"] = (cur | {key: v}, "E2")
    r = jobs("one setting changed", cands)
    for key in ("attn", "chunk", "pre"):
        w = min((k for k in r if k.startswith(key)), key=lambda k: r[k]["J_ratio"], default=None)
        if w and r[w]["J_ratio"] < 0.997:
            cur = cur | {key: cands[w][0][key]}
    more = {k: v for k, v in cur.items() if k in ("attn", "chunk", "pre")}
    log["int8_only"], log["plain"] = best((0,)) | more, best((2,)) | more
    r = jobs("start against choice", {"start": ({}, "E2"), "choice": (cur, "E2")})
    if r["choice"]["J_ratio"] > 1:                      # a choice that does not pay in a real job is not kept
        cur = {}
    log["set"] = cur
    note("chosen", set=cur)
    x.g.set["int8_only"], x.g.set["plain"] = x.g.set | log["int8_only"], x.g.set | log["plain"]
    x.configure(cur)
    jobs("configurations", {k: (cur, k) for k in ("E2", "E1", "E0", "E2int8", "E0plain")})
    note("clock and power by phase", **x.phases())
    for what, c in (("chosen", cur), ("int8 only", log["int8_only"]), ("plain FP16", log["plain"])):
        times(what, c)
    log["rows"] = {"prefill": B * x.prompts.shape[1], "decode": B * (G - 1)}
    save()


if __name__ == "__main__":
    main()
