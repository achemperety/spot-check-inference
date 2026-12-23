"""Did the set-up of the final run slow vLLM down? There vLLM shared the card with the idle exact engine, had its profiler configured (not
running) and nvidia-smi sampled the clock four times a second. In the tuning runs that chose the baseline it had none of these. Here the
conditions take turns on one card. Exploratory. argv[1]: JSON {"lib", "model", "tokens", "version", "variant", "dev", "n": pairs per block}"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from speed import Smi  # noqa: E402
from vllm_setup import OUT, Worker, checkpoint, vllm_worker  # noqa: E402


def main():
    a = json.loads(sys.argv[1])
    checkpoint()
    d, n = a.get("dev", 0), a.get("n", 2)
    var = {**a["variant"], "gmu": 0.3}                  # two servers and the exact engine have to fit
    res, w = {"args": a, "phases": {}}, {}

    def temp():
        r = subprocess.run(["nvidia-smi", f"--id={d}", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        return float(r) if r else None

    def phase(name, conditions, rounds, skip):
        """conditions: {label: (worker, sampled by nvidia-smi)}; the order rotates from round to round; the first rounds only warm the card up"""
        got = {k: [] for k in conditions}
        ks = list(conditions)
        for r in range(rounds + skip):
            for i in range(len(ks)):
                k = ks[(i + r) % len(ks)]
                who, sampled = conditions[k]
                if who == "exact":
                    q = w[who].ask(cmd="block", configs=["E2"], n=n, smi=sampled)["E2"]
                else:
                    s = Smi(d) if sampled else None
                    q = w[who].ask(cmd="block", n=n)
                    if s:
                        s.stop()
                if r >= skip:
                    got[k].append({"P": q["P"], "J": q["J"], "temp": temp()})
        out = {}
        for k in ks:
            m = {q: float(np.median(np.concatenate([b[q] for b in got[k]]))) for q in "PJ"}
            m["D"] = m["J"] - m["P"]
            m |= {f"{q} against {ks[0]}": float(np.median([np.median(x[q]) / np.median(y[q]) for x, y in zip(got[k], got[ks[0]])])) for q in "PJ"}
            out[k] = m | {"temp": float(np.median([b["temp"] or 0 for b in got[k]]))}
            print(f"{name:22s} {k:44s}", {q: round(v, 4) for q, v in out[k].items()}, flush=True)
        res["phases"][name] = {"medians": out, "blocks": got}
        json.dump(res, open(f"{OUT}/harness.json", "w"), indent=1)

    w["plain"] = vllm_worker(a["version"], var, d, f"{OUT}/harness_plain.log")
    phase("vLLM alone", {"vLLM": ("plain", False), "vLLM, sampled": ("plain", True)}, 8, 4)
    w["prof"] = vllm_worker(a["version"], var, d, f"{OUT}/harness_prof.log", profile=True)
    phase("two servers", {"vLLM": ("plain", False), "vLLM, profiler configured": ("prof", False), "vLLM, profiler configured, sampled": ("prof", True)}, 8, 1)
    w["exact"] = Worker([sys.executable, "-u", f"{HERE}/speed.py", "--worker", "--lib", a["lib"], "--model", a["model"], "--tokens", a["tokens"], "--dev", str(d), "--set", "{}"],
                        dict(os.environ), f"{OUT}/harness_exact.log")
    phase("with the exact engine", {"vLLM": ("plain", False), "vLLM, profiler configured, sampled": ("prof", True), "E2": ("exact", False), "E2, sampled": ("exact", True)}, 10, 2)
    for p in w.values():
        p.quit()


main()
