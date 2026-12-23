"""Speed of exact serving (pre-registration 2, section 2). As a script: tuning runs with a time split. As a worker (--worker): waits
for JSON lines {"cmd": "block", "configs": ["E2", "E1", "E0"], "n": 10} or {"cmd": "split"} and answers each with one line "@@" + JSON, so that final.py can
alternate between this process and vLLM on the same card. Configurations of a block take turns pair by pair.

A timed run counts only if its tokens, and in E2 its roots, equal those of the CPU engine (results/gpu/refs.json)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py"))
sys.path.insert(0, HERE)
import ivg  # noqa: E402

B, T, G = (int(x) for x in os.environ.get("IVL_SPEED_SHAPE", "32,256,128").split(","))          # changed only for dry runs on the tiny model
REFS = os.environ.get("IVL_SPEED_REFS", os.path.join(HERE, "..", "results", "gpu", "refs.json"))
OTHER = {"E2int8": "int8_only", "E0plain": "plain", "E0plain44": "plain44"}                    # configurations with kernels of their own in settings.json


def speed_prompts(tok):
    return np.stack([np.concatenate([tok[(2 * i + j) % 128] for j in range(2)])[:T] for i in range(B)]).astype(np.int32)


class Smi:
    """samples clock, power and temperature of one card while it is active"""

    def __init__(self, dev, ms=250):
        self.rows, self.at, self.p = [], [], None
        if not shutil.which("nvidia-smi"):
            return
        self.p = subprocess.Popen(["nvidia-smi", f"--id={dev}", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits", "-lms", str(ms)],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.t = threading.Thread(target=self.read, daemon=True)
        self.t.start()

    def read(self):
        for line in self.p.stdout:
            try:
                self.rows.append([float(x) for x in line.split(",")])
                self.at.append(time.perf_counter())
            except ValueError:
                pass

    def stop(self):
        if self.p:
            self.p.kill(); self.t.join()
        a = np.array(self.rows) if self.rows else np.zeros((1, 5))
        return {k: [float(np.min(a[:, i])), float(np.median(a[:, i])), float(np.max(a[:, i]))] for i, k in enumerate(("clock_mhz", "mem_mhz", "power_w", "temp_c", "util"))} | {"samples": len(self.rows)}


class Exact:
    def __init__(self, lib, model, tokens, dev, cfg=None, formats=None):
        from ivl.engine import IntModel
        m = IntModel(model)
        self.g = ivg.Gpu(m, ivg.load(lib), dev, B=B, Tmax=(T + G + 31) // 32 * 32, maxrows=max(B * T, 64), maxlm=max(B, 32), formats=formats)
        self.prompts = speed_prompts(np.load(tokens)["prompts"])
        R = json.load(open(REFS))["speed"]
        self.gen = np.array([r["generated"] for r in R], np.int32)
        self.root, self.root1 = [r["root"] for r in R], [r["root1"] for r in R]
        self.g.capture(True); self.g.capture(False)         # allocate once
        self.configure(cfg or {})

    def configure(self, c):
        """gpu/settings.json with the entries of c changed"""
        self.cfg = c
        self.g.tune(**c)

    def pair(self, config):
        """one (P, J) pair; raises if a token or root is wrong. E2int8: E2 with matrix products on the int8 tensor cores only. E0plain,
        E0plain44: E0 with plain FP16 products that may round (tokens are not looked at), prefill in warps of 2 x 4 or 4 x 4 tiles: what
        the same engine would need without exactness"""
        if config.startswith("E0plain"):
            c = self.cfg
            self.g.capture(False)
            self.configure(self.g.set[OTHER[config]])
            out = [self.g.job(self.prompts, n)[2] for n in (1, G)]
            self.configure(c)
            return out
        if config == "E2int8":
            c = self.cfg
            self.configure(self.g.set["int8_only"])
            try:
                return self.pair("E2")
            finally:
                self.configure(c)
        self.g.capture(config != "E0")
        out = []
        for n, roots in ((1, self.root1), (G, self.root)):
            gen, r, s, first = self.g.job(self.prompts, n, roots=config == "E2")
            if not (gen == self.gen[:, :n]).all():
                raise SystemExit(f"{config}: tokens differ from the CPU engine")
            if config == "E2" and r != roots:
                raise SystemExit(f"{config}: roots differ from the CPU engine")
            out.append(s)
        return out

    def phases(self, n=8):
        """median clock (MHz) and power (W) during the prefill and during the decode of n jobs"""
        self.g.capture(True)
        smi, iv = Smi(self.g.dev, ms=50), []
        for _ in range(n):
            t = time.perf_counter()
            _, _, s, first = self.g.job(self.prompts, G, roots=True)
            iv += [("prefill", t + 0.05, t + first), ("decode", t + first + 0.05, t + s)]
        smi.stop()
        out = {}
        for ph in ("prefill", "decode"):
            r = [x for x, at in zip(smi.rows, smi.at) if any(p == ph and a <= at <= b for p, a, b in iv)]
            out[ph] = {"samples": len(r), "clock_mhz": float(np.median([x[0] for x in r])) if r else None, "power_w": float(np.median([x[2] for x in r])) if r else None}
        return out

    def split(self, config):
        """seconds per kernel for a prefill and for a whole job; every kernel is followed by a wait, so the sum is a little too high"""
        c, out = self.cfg, {}
        if config != "E2":
            self.configure(self.g.set[OTHER[config]])
        for what, n in (("P", 1), ("J", G)):
            self.g.capture(config[1] == "2")
            self.g.job(self.prompts, n, roots=config[1] == "2")
            self.g.profile(True)
            self.g.job(self.prompts, n, roots=config[1] == "2")
            out[what] = self.g.profile_read()
            self.g.profile(False)
        self.configure(c)
        return out

    def block(self, config, n):
        a = np.array([self.pair(config) for _ in range(n)])
        return {"P": a[:, 0].tolist(), "J": a[:, 1].tolist()}


def summary(b):
    P, J = float(np.median(b["P"])), float(np.median(b["J"]))
    return {"P": P, "D": J - P, "J": J}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--configs", nargs="+", default=["E0", "E1", "E2"])
    ap.add_argument("--sweep", type=json.loads, default=[{}], help="list of kernel settings to compare")
    ap.add_argument("--set", type=lambda t: json.load(open(t))["set"] if os.path.exists(t) else json.loads(t), default={}, help="kernel settings for a worker: JSON or the output file of tune.py")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--formats", type=int, help="weights to keep: 1 = for the int8 kernels, 2 = FP16, 4 = plain FP16, or a sum")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    x = Exact(a.lib, a.model, a.tokens, a.dev, a.set, a.formats)
    if a.worker:
        print("@@" + json.dumps({"ready": True, "build": x.g.lib.ivg_build().decode(), "bytes": x.g.lib.ivg_bytes(x.g.c)}), flush=True)
        for line in sys.stdin:
            q = json.loads(line)
            if q["cmd"] == "quit":
                break
            if q["cmd"] == "split":
                print("@@" + json.dumps({k: x.split(k) for k in ("E2", *OTHER)} | {"phases": x.phases()}), flush=True)
                continue
            smi = Smi(a.dev) if q.get("smi", True) else None
            r = {k: {"P": [], "J": []} for k in q["configs"]}
            for _ in range(q["n"]):
                for k in q["configs"]:
                    p, j = x.pair(k)
                    r[k]["P"].append(p); r[k]["J"].append(j)
            r["smi"] = smi.stop() if smi else None
            print("@@" + json.dumps(r), flush=True)
        return
    res = {"n": a.n, "device_bytes": x.g.lib.ivg_bytes(x.g.c), "sweep": []}
    for c in a.sweep:
        x.configure(c)
        x.pair("E2")
        r = {"set": c}
        for k in a.configs:
            l0 = x.g.lib.ivg_launches(x.g.c)
            smi = Smi(a.dev)
            b = x.block(k, a.n)
            r[k] = b | summary(b) | {"smi": smi.stop(), "launches": (x.g.lib.ivg_launches(x.g.c) - l0) / a.n}
            print(json.dumps(c), k, {q: round(v, 4) for q, v in summary(b).items()}, {q: r[k]["smi"][q] for q in ("clock_mhz", "power_w", "temp_c")}, flush=True)
        if a.profile:                       # every kernel followed by a wait: shares are right, the total is too high
            for what, n in (("prefill", 1), ("job", G)):
                x.g.capture(True)
                x.g.profile(True)
                x.g.job(x.prompts, n, roots=True)
                p = x.g.profile_read()
                x.g.profile(False)
                r["profile_" + what] = p
                tot = sum(s for s, _ in p.values())
                print(what, "sum", round(tot, 4), {q: (round(s * 1e3, 2), n) for q, (s, n) in sorted(p.items(), key=lambda t: -t[1][0])}, flush=True)
        res["sweep"].append(r)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
